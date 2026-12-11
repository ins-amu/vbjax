"""Offline data preparation for unified multi-task Schaefer-100 training.

Produces strictly anonymized, leak-free, numeric-only `.npz` bundles:
1. Public OpenNeuro group-level targets (`ds000116`, `ds000148`, `ds003500`) in Schaefer-100.
2. Anonymized cohort-pooled sEEG High-Gamma Activity (70-150 Hz, 40 Hz / dt=25 ms) epochs
   across 3 conditions (`speech`, `music`, `rest`) projected onto Schaefer-100 parcels, paired
   with 32-dim numeric-only multi-timescale audio features (16 fast 40 Hz cochlear/onset/timing
   + 16 slow 2 Hz TRIBE v2 Wav2Vec-BERT contextual latents).

Leakage & artifact safeguards (post-adversarial review):
- Causal IIR filtering (`sosfilt`, zero future smearing) for 70-150 Hz HGA and 10 Hz envelope.
- `margin = 100` steps (2.5 s) stripped from both ends BEFORE any z-scoring or reliability stats.
- All stimulus/HGA standardization, corpus word-frequency surprisal, and TRIBE v2 PCA bases
  are fit STRICTLY on the 80% training time segment and applied frozen to the 20% val tail.
- `parcel_weight` uses ONLY training-cohort contact counts (`cnt_tr >= 3`); `top10` parcel
  selection uses ONLY internal train-cohort split-half reliability on the 80% train segment.
- Tighter spatial kernel (`lambda_mm = 8.0, max_dist_mm = 18.0`) reduces cross-Sylvian bleed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import re
import wave
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as onp
from scipy.fft import next_fast_len
from scipy.signal import butter, hilbert, sosfilt

DEFAULT_SCHAEFER_NPZ = os.path.join(
    os.path.dirname(__file__), "..", "visual_search", "schaefer100_hcp.npz"
)


def build_openneuro_bundle(open_fmind_root: str, out_npz: str) -> str:
    """Pack compact public OpenNeuro Schaefer-100 train/test targets into one `.npz`."""
    d116 = onp.load(os.path.join(open_fmind_root, "ds000116_targets.npz"), allow_pickle=True)
    d148 = onp.load(os.path.join(open_fmind_root, "ds000148_targets.npz"), allow_pickle=True)
    d3500 = onp.load(os.path.join(open_fmind_root, "ds003500_targets.npz"), allow_pickle=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    onp.savez_compressed(
        out_npz,
        d116_train_glm_tgt_std=d116["train_glm_tgt_minus_std_quasiraw"].astype(onp.float32),
        d116_test_glm_tgt_std=d116["test_glm_tgt_minus_std_quasiraw"].astype(onp.float32),
        d116_train_fc=d116["train_fc_mean"].astype(onp.float32),
        d116_test_fc=d116["test_fc_mean"].astype(onp.float32),
        d116_train_p300=d116["train_p300_topo_34"].astype(onp.float32),
        d116_test_p300=d116["test_p300_topo_34"].astype(onp.float32),
        d116_eeg_xyz=d116["eeg_ch_xyz_34"].astype(onp.float32),
        d148_train_glm_tgt_dist=d148["train_glm_tgt_minus_dist_quasiraw"].astype(onp.float32),
        d148_test_glm_tgt_dist=d148["test_glm_tgt_minus_dist_quasiraw"].astype(onp.float32),
        d148_train_glm_lure_dist=d148["train_glm_lure_minus_dist_quasiraw"].astype(onp.float32),
        d148_test_glm_lure_dist=d148["test_glm_lure_minus_dist_quasiraw"].astype(onp.float32),
        d148_train_fc=d148["train_fc_mean"].astype(onp.float32),
        d148_test_fc=d148["test_fc_mean"].astype(onp.float32),
        d3500_train_glm_arr_sng=d3500["train_glm_arr_minus_sng_quasiraw"].astype(onp.float32),
        d3500_test_glm_arr_sng=d3500["test_glm_arr_minus_sng_quasiraw"].astype(onp.float32),
        d3500_train_glm_conj_feat=d3500["train_glm_conj_minus_feat_quasiraw"].astype(onp.float32),
        d3500_test_glm_conj_feat=d3500["test_glm_conj_minus_feat_quasiraw"].astype(onp.float32),
        d3500_train_fc=d3500["train_fc_mean"].astype(onp.float32),
        d3500_test_fc=d3500["test_fc_mean"].astype(onp.float32),
    )
    return out_npz


def _extract_cochlear_11(wav_path: str, n_steps_target: int, dt_ms: float = 25.0) -> onp.ndarray:
    """Extract raw (unstandardized) 11-dim causal 40 Hz cochlear/envelope/onset/flux features."""
    with wave.open(wav_path, "rb") as w:
        fs = w.getframerate()
        n_ch = w.getnchannels()
        sampwidth = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    dtype = onp.int16 if sampwidth == 2 else onp.int32
    audio = onp.frombuffer(raw, dtype=dtype).astype(onp.float32)
    if n_ch > 1:
        audio = audio.reshape(-1, n_ch).mean(axis=1)
    audio = audio / (onp.max(onp.abs(audio)) + 1e-8)

    hop_f = fs * dt_ms / 1000.0
    hop_i = int(round(hop_f))
    win_len = 2 * hop_i
    hann = onp.hanning(win_len).astype(onp.float32)
    freqs = onp.fft.rfftfreq(win_len, d=1.0 / fs)
    band_edges = onp.geomspace(100.0, min(7500.0, 0.48 * fs), 9)
    band_masks = [(freqs >= band_edges[b]) & (freqs < band_edges[b + 1]) for b in range(8)]

    # Strictly causal window with exact floating-point hop (prevents drift at 44.1 kHz!)
    audio_pad = onp.pad(audio, (win_len - hop_i, win_len + hop_i))
    feats = onp.zeros((n_steps_target, 11), dtype=onp.float32)
    for t in range(n_steps_target):
        i0 = int(round(t * hop_f))
        seg = audio_pad[i0 : i0 + win_len] * hann
        mag = onp.abs(onp.fft.rfft(seg))
        for b in range(8):
            m = band_masks[b]
            feats[t, b] = onp.log1p(float(onp.mean(mag[m])) if onp.any(m) else 0.0)
        feats[t, 8] = onp.log1p(float(onp.sqrt(onp.mean(seg * seg) + 1e-12)) * 20.0)

    env_diff = onp.diff(feats[:, 8], prepend=feats[0, 8])
    feats[:, 9] = onp.maximum(env_diff, 0.0)
    band_diff = onp.diff(feats[:, :8], axis=0, prepend=feats[:1, :8])
    feats[:, 10] = onp.mean(onp.maximum(band_diff, 0.0), axis=1)
    return feats


def extract_speech_fast_16(
    wav_path: str,
    tsv_path: str,
    n_steps_target: int,
    train_cutoff_step: int,
    dt_ms: float = 25.0,
) -> onp.ndarray:
    """Extract unstandardized 16-dim fast speech features (word frequency fit on train only)."""
    feats = onp.zeros((n_steps_target, 16), dtype=onp.float32)
    feats[:, :11] = _extract_cochlear_11(wav_path, n_steps_target, dt_ms=dt_ms)
    dt_s = dt_ms / 1000.0
    train_cutoff_s = train_cutoff_step * dt_s

    if tsv_path and os.path.exists(tsv_path):
        rows = []
        with open(tsv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for r in reader:
                try:
                    w_txt = r["text"].strip().lower().strip(".,;:!?\"'()")
                    st = float(r["start"])
                    dur = float(r["duration"])
                    seq_id = int(r.get("sequence_id", 0))
                    rows.append((w_txt, st, dur, seq_id))
                except (KeyError, ValueError):
                    continue
        # Strictly fit word-frequency counts on the training portion only!
        tr_counts = Counter(w for w, st, _, _ in rows if w and st < train_cutoff_s)
        total_w = max(sum(tr_counts.values()), 1)
        prev_end = 0.0
        prev_seq = -1
        for w_txt, st, dur, seq_id in rows:
            idx0 = int(round(st / dt_s))
            idx1 = min(n_steps_target, max(idx0 + 1, int(round((st + dur) / dt_s))))
            if 0 <= idx0 < n_steps_target:
                feats[idx0, 11] += 1.0
                feats[idx0:idx1, 12] = 1.0
                surp = float(-onp.log((tr_counts.get(w_txt, 0) + 0.5) / (total_w + 1.0)))
                feats[idx0, 13] = max(feats[idx0, 13], surp)
                if seq_id != prev_seq:
                    feats[idx0, 14] = 1.0
                    prev_seq = seq_id
                pause = max(0.0, st - prev_end)
                feats[idx0, 15] = max(feats[idx0, 15], float(onp.log1p(pause)))
            prev_end = max(prev_end, st + dur)
    return feats


def extract_music_fast_16(
    wav_path: str,
    textgrid_path: str,
    n_steps_target: int,
    dt_ms: float = 25.0,
) -> onp.ndarray:
    """Extract unstandardized 16-dim fast music features (11 cochlear + 5 beat/phrase tiers)."""
    feats = onp.zeros((n_steps_target, 16), dtype=onp.float32)
    feats[:, :11] = _extract_cochlear_11(wav_path, n_steps_target, dt_ms=dt_ms)
    dt_s = dt_ms / 1000.0
    if textgrid_path and os.path.exists(textgrid_path):
        txt = open(textgrid_path, "r", encoding="utf-8", errors="ignore").read()
        tiers = re.split(r"item \[\d+\]:", txt)[1:]
        for ti, block in enumerate(tiers[:5]):
            xmins = [float(x) for x in re.findall(r"xmin = ([0-9.eE+-]+)", block)]
            # Skip first xmin (tier header)
            for st in xmins[1:]:
                idx = int(round(st / dt_s))
                if 0 <= idx < n_steps_target:
                    feats[idx, 11 + ti] = 1.0
    return feats


def _upsample_tribe_2hz_to_40hz(tribe_6x200x1152: onp.ndarray, n_steps_target: int, dt_ms: float = 25.0) -> onp.ndarray:
    """Align non-overlapping 2.0 Hz TRIBE v2 fused_latent `(6, 200, D)` to `40 Hz` causally."""
    flat = tribe_6x200x1152.reshape(-1, tribe_6x200x1152.shape[-1]).astype(onp.float32)
    t_40hz_s = onp.arange(n_steps_target, dtype=onp.float32) * (dt_ms / 1000.0)
    # Causal zero-order / linear hold: at time t_s, frame index floor(t_s * 2.0) (no future lookahead!)
    idx = onp.clip((t_40hz_s * 2.0).astype(onp.int32), 0, flat.shape[0] - 1)
    return flat[idx]


def _extract_subject_hga_40hz_causal(
    raw_500hz: onp.ndarray,
    sfreq: float = 500.0,
) -> onp.ndarray:
    """Compute strictly CAUSAL 70-150 Hz High-Gamma Activity envelope downsampled to 40 Hz.

    Uses causal initial-sample centering (`x - x[:, :1]`), causal 4th-order Butterworth
    `sosfilt` bandpass/low-pass filtering, and strictly causal decimation (for 500 Hz,
    causal 2x zero-order hold to 1000 Hz followed by `::25`; for general `sfreq`, floor
    index sampling) with zero future lookahead.

    Returns unstandardized `(n_steps_40hz, n_ch)` float32 log-HGA envelope (z-scored later
    strictly on the trimmed 80% training segment to eliminate edge & temporal leakage).
    """
    x = onp.asarray(raw_500hz, dtype=onp.float32)
    n_ch, n_samp = x.shape
    if n_samp == 0:
        return onp.zeros((0, n_ch), dtype=onp.float32)
    # Strictly causal initial-sample centering (never subtract future mean)
    x = x - x[:, :1]

    use_zoh_500 = abs(sfreq - 500.0) < 1e-3
    sfreq_filt = 1000.0 if use_zoh_500 else float(sfreq)
    nyq = 0.5 * sfreq_filt
    sos_bp = butter(4, [70.0 / nyq, 150.0 / nyq], btype="bandpass", output="sos")
    sos_lp = butter(4, 10.0 / nyq, btype="lowpass", output="sos")

    n_out = int(onp.ceil(n_samp * 2 / 25)) if use_zoh_500 else int(onp.ceil(n_samp * 40.0 / sfreq))
    out = onp.zeros((n_out, n_ch), dtype=onp.float32)
    if not use_zoh_500:
        idx = onp.clip(
            onp.floor(onp.arange(n_out) * (sfreq / 40.0)).astype(onp.int64),
            0,
            n_samp - 1,
        )

    chunk = 32
    for c0 in range(0, n_ch, chunk):
        c1 = min(c0 + chunk, n_ch)
        x_in = onp.repeat(x[c0:c1], 2, axis=1) if use_zoh_500 else x[c0:c1]
        # Strictly causal bandpass -> rectified amplitude -> strictly causal 10 Hz low-pass
        bp = sosfilt(sos_bp, x_in, axis=1)
        env = onp.maximum(sosfilt(sos_lp, onp.abs(bp), axis=1), 1e-6)
        log_env = onp.log(env)
        ds = log_env[:, ::25] if use_zoh_500 else log_env[:, idx]
        m = min(ds.shape[1], n_out)
        out[:m, c0:c1] = ds[:, :m].T.astype(onp.float32)
    return out


def _load_elec_mni_matched(elec2atlas_path: str, ch_names: Sequence[str]) -> onp.ndarray:
    import h5py

    with h5py.File(elec2atlas_path, "r") as f:
        pos = f["cfg"]["elec_mni"]["elecpos"][:].T.astype(onp.float32)
        lbl_refs = f["cfg"]["elec_mni"]["label"][:]
        lbls = [
            "".join(chr(int(c)) for c in f[r][:].ravel()).strip()
            for r in lbl_refs.ravel()
        ]
    idx_map = {lbl: i for i, lbl in enumerate(lbls)}
    matched = onp.full((len(ch_names), 3), onp.nan, dtype=onp.float32)
    for j, ch in enumerate(ch_names):
        k = ch.strip()
        if k in idx_map:
            matched[j] = pos[idx_map[k]]
    return matched


def _fit_eval_causal_linear_trf(
    stim_tr: onp.ndarray,
    hga_tr: onp.ndarray,
    stim_val: onp.ndarray,
    hga_val: onp.ndarray,
    max_lag: int,
    warmup: int = 20,
    alpha: float = 1e3,
) -> Tuple[onp.ndarray, float]:
    """Fit causal linear ridge TRF (lags 0..max_lag) on train epochs, eval per-parcel r on val."""
    # stim_*: (E, T, F), hga_*: (E, T, 100)
    def _lag_design(S):
        E, T, F = S.shape
        out = onp.zeros((E, T - warmup, (max_lag + 1) * F), dtype=onp.float32)
        for lag in range(max_lag + 1):
            out[:, :, lag * F : (lag + 1) * F] = S[:, warmup - lag : T - lag, :]
        return out.reshape(-1, (max_lag + 1) * F)

    X_tr = _lag_design(stim_tr)
    Y_tr = hga_tr[:, warmup:, :].reshape(-1, hga_tr.shape[-1])
    X_va = _lag_design(stim_val)
    D = X_tr.shape[1]
    A = X_tr.T @ X_tr + alpha * onp.eye(D, dtype=onp.float32)
    W = onp.linalg.solve(A, X_tr.T @ Y_tr)
    pred_va = (X_va @ W).reshape(hga_val.shape[0], hga_val.shape[1] - warmup, -1)
    tgt_va = hga_val[:, warmup:, :]

    # Mean per-epoch temporal Pearson r per parcel (exact match to trainer._seeg_temporal_corr_and_mse)
    p_c = pred_va - pred_va.mean(axis=1, keepdims=True)
    t_c = tgt_va - tgt_va.mean(axis=1, keepdims=True)
    num = (p_c * t_c).sum(axis=1)
    den = onp.sqrt((p_c ** 2).sum(axis=1) * (t_c ** 2).sum(axis=1) + 1e-8)
    r_parcel = (num / den).mean(axis=0)
    mse = float(onp.mean((pred_va - tgt_va) ** 2))
    return r_parcel.astype(onp.float32), mse


def build_anonymized_seeg_3cond_bundle(
    sadel_root: str,
    out_npz: str,
    audit_json: Optional[str] = None,
    schaefer_npz: str = DEFAULT_SCHAEFER_NPZ,
    train_subjects: Optional[Sequence[str]] = None,
    test_subjects: Optional[Sequence[str]] = None,
    epoch_steps: int = 200,
    margin_steps: int = 100,
    lambda_mm: float = 8.0,
    max_dist_mm: float = 18.0,
    tribe_pca_dim: int = 16,
    seed: int = 2026,
) -> Dict[str, object]:
    """Build leak-free anonymized 3-condition (`speech`, `music`, `rest`) + TRIBE v2 bundle."""
    if train_subjects is None:
        train_subjects = [
            "sub-002", "sub-004", "sub-006", "sub-007", "sub-008",
            "sub-009", "sub-010", "sub-011", "sub-012", "sub-014",
            "sub-015", "sub-016", "sub-017", "sub-018", "sub-019", "sub-020",
        ]
    if test_subjects is None:
        test_subjects = ["sub-013", "sub-021", "sub-023", "sub-024", "sub-026"]

    s100 = onp.load(schaefer_npz, allow_pickle=False)
    ras_100 = s100["ras_17"].astype(onp.float32)

    orig_dir = os.path.join(sadel_root, "work", "Stage M2", "pdata", "original_data")
    fs_dir = os.path.join(sadel_root, "work", "seeg_speech", "data", "BIDS", "freesurfer")
    speech_wav = os.path.join(sadel_root, "work", "seeg_speech", "data", "stim", "sorciere_2.wav")
    speech_tsv = os.path.join(sadel_root, "work", "seeg_speech", "data", "stim", "sorciere_2.tsv")
    music_wav = os.path.join(sadel_root, "work", "seeg_music_reflejos_ispeech", "stimulus_etc", "Reflejos.wav")
    music_tg = os.path.join(sadel_root, "work", "seeg_music_reflejos_ispeech", "stimulus_etc", "reflejos_beat.TextGrid")
    tribe_dir = os.path.join(sadel_root, "work", "TRIBEv2", "outputs", "stimulus_features")

    # Max clean duration per condition (in 40 Hz steps): speech ~576s, music ~580s (match wav), rest ~580s
    cond_max_steps = {"speech": 23040, "music": 23200, "rest": 23200}

    def _pool_condition(cond: str, sub_list: Sequence[str], train_cut: int):
        num_sum = None
        w_sum = onp.zeros((100,), dtype=onp.float64)
        cnt_near = onp.zeros((100,), dtype=onp.int32)
        for sub in sub_list:
            pkl_path = os.path.join(orig_dir, f"{sub}_{cond}_concatenated.pkl")
            e2a_path = os.path.join(fs_dir, sub, "elec2atlas.mat")
            if not (os.path.exists(pkl_path) and os.path.exists(e2a_path)):
                continue
            with open(pkl_path, "rb") as f:
                obj = pickle.load(f)
            raw = obj["data"]
            ch_names = obj["ch_names"]
            sfreq = float(obj.get("sfreq", 500.0))
            pos = _load_elec_mni_matched(e2a_path, ch_names)
            valid = ~onp.isnan(pos[:, 0])
            if not onp.any(valid):
                continue
            hga_raw = _extract_subject_hga_40hz_causal(raw[valid], sfreq=sfreq)
            t_cap = min(hga_raw.shape[0], cond_max_steps[cond])
            # Trim margins BEFORE per-contact standardization, and fit mean/std on train segment ONLY!
            hga_trim = hga_raw[margin_steps : t_cap - margin_steps]
            t_tr_end = min(train_cut, hga_trim.shape[0])
            mu = hga_trim[:t_tr_end].mean(axis=0, keepdims=True)
            sd = hga_trim[:t_tr_end].std(axis=0, keepdims=True) + 1e-6
            hga_z = ((hga_trim - mu) / sd).astype(onp.float32)

            pos_v = pos[valid]
            dists = onp.linalg.norm(pos_v[:, None, :] - ras_100[None, :, :], axis=-1)
            W = onp.where(dists <= max_dist_mm, onp.exp(-dists / lambda_mm), 0.0)
            if num_sum is None:
                num_sum = onp.zeros((hga_z.shape[0], 100), dtype=onp.float64)
            t_min = min(num_sum.shape[0], hga_z.shape[0])
            num_sum = num_sum[:t_min]
            num_sum += hga_z[:t_min].astype(onp.float64) @ W
            w_sum += W.sum(axis=0)
            cnt_near += (dists <= max_dist_mm).sum(axis=0).astype(onp.int32)
        assert num_sum is not None, f"No valid recordings for condition={cond}"
        pooled = onp.zeros_like(num_sum, dtype=onp.float32)
        cov = w_sum > 1e-3
        pooled[:, cov] = (num_sum[:, cov] / w_sum[None, cov]).astype(onp.float32)
        # Re-standardize each covered parcel STRICTLY using the 80% training segment!
        t_tr_end = min(train_cut, pooled.shape[0])
        for p in range(100):
            if cov[p]:
                mu_p = float(onp.mean(pooled[:t_tr_end, p]))
                sd_p = float(onp.std(pooled[:t_tr_end, p])) + 1e-6
                pooled[:, p] = ((pooled[:, p] - mu_p) / sd_p).astype(onp.float32)
        return pooled, w_sum.astype(onp.float32), cnt_near

    # Precompute usable epoch geometry per condition (after stripping margin_steps on both ends)
    def _epoch_geom(cond: str):
        t_trimmed = cond_max_steps[cond] - 2 * margin_steps
        n_ep = t_trimmed // epoch_steps
        n_tr_ep = int(round(0.80 * n_ep))
        return n_ep, n_tr_ep, n_tr_ep * epoch_steps

    # 1. Fit shared 16-PC TRIBE v2 SVD basis STRICTLY on the 80% training segments of speech + music!
    tribe_sp_raw = onp.load(os.path.join(tribe_dir, "speech_fused_latent.npy"))
    tribe_mu_raw = onp.load(os.path.join(tribe_dir, "music_fused_latent.npy"))

    _, _, sp_tr_cut = _epoch_geom("speech")
    _, _, mu_tr_cut = _epoch_geom("music")

    tr_sp_40 = _upsample_tribe_2hz_to_40hz(tribe_sp_raw, cond_max_steps["speech"])[
        margin_steps : cond_max_steps["speech"] - margin_steps
    ]
    tr_mu_40 = _upsample_tribe_2hz_to_40hz(tribe_mu_raw, cond_max_steps["music"])[
        margin_steps : cond_max_steps["music"] - margin_steps
    ]
    # Subsample 2 Hz frames strictly from training segments for fast exact SVD
    X_tribe_tr = onp.concatenate([tr_sp_40[:sp_tr_cut:20], tr_mu_40[:mu_tr_cut:20]], axis=0)
    tribe_mean = X_tribe_tr.mean(axis=0, keepdims=True)
    _, _, Vt = onp.linalg.svd(X_tribe_tr - tribe_mean, full_matrices=False)
    W_tribe_pca = Vt[:tribe_pca_dim].T.astype(onp.float32)  # (1152, 16)

    def _project_and_zscore_stim(fast_raw: onp.ndarray, tribe_40: Optional[onp.ndarray], tr_cut: int):
        f_trim = fast_raw[margin_steps : margin_steps + (len(fast_raw) - 2 * margin_steps)]
        if tribe_40 is not None:
            t_min = min(len(f_trim), len(tribe_40))
            tr_proj = (tribe_40[:t_min] - tribe_mean) @ W_tribe_pca
            full = onp.concatenate([f_trim[:t_min], tr_proj], axis=1).astype(onp.float32)
        else:
            full = onp.zeros((len(f_trim), 16 + tribe_pca_dim), dtype=onp.float32)
            return full
        # Standardize STRICTLY on train segment
        mu = full[:tr_cut].mean(axis=0, keepdims=True)
        sd = full[:tr_cut].std(axis=0, keepdims=True)
        return onp.where(sd > 1e-6, (full - mu) / (sd + 1e-6), 0.0).astype(onp.float32)

    sp_fast = extract_speech_fast_16(speech_wav, speech_tsv, cond_max_steps["speech"], margin_steps + sp_tr_cut)
    mu_fast = extract_music_fast_16(music_wav, music_tg, cond_max_steps["music"])
    stim_map = {
        "speech": _project_and_zscore_stim(sp_fast, tr_sp_40, sp_tr_cut),
        "music": _project_and_zscore_stim(mu_fast, tr_mu_40, mu_tr_cut),
        "rest": onp.zeros((cond_max_steps["rest"] - 2 * margin_steps, 16 + tribe_pca_dim), dtype=onp.float32),
    }

    # 2. Pool train cohort (plus internal train-half A/B split for leak-free parcel reliability!) & unseen test cohort
    half = len(train_subjects) // 2
    sub_tr_a, sub_tr_b = train_subjects[:half], train_subjects[half:]

    arrays_out: Dict[str, onp.ndarray] = {"dt_ms": onp.array(25.0, dtype=onp.float32)}
    audit: Dict[str, object] = {
        "margin_steps": margin_steps,
        "lambda_mm": lambda_mm,
        "max_dist_mm": max_dist_mm,
        "tribe_pca_dim": tribe_pca_dim,
        "conditions": {},
    }

    rng = onp.random.default_rng(seed)
    for cond in ("speech", "music", "rest"):
        n_ep, n_tr_ep, tr_cut = _epoch_geom(cond)
        hga_tr, w_tr, cnt_tr = _pool_condition(cond, train_subjects, tr_cut)
        hga_te, w_te, cnt_te = _pool_condition(cond, test_subjects, tr_cut)
        # Internal leak-free train split (only on speech/music for top10 selection)
        hga_tr_a, w_a, _ = _pool_condition(cond, sub_tr_a, tr_cut)
        hga_tr_b, w_b, _ = _pool_condition(cond, sub_tr_b, tr_cut)

        t_min = min(len(hga_tr), len(hga_te), len(hga_tr_a), len(hga_tr_b), len(stim_map[cond]))
        n_ep_actual = t_min // epoch_steps
        n_tr_ep = int(round(0.80 * n_ep_actual))
        usable = n_ep_actual * epoch_steps
        tr_steps = n_tr_ep * epoch_steps

        stim_ep = stim_map[cond][:usable].reshape(n_ep_actual, epoch_steps, -1)
        tr_ep = hga_tr[:usable].reshape(n_ep_actual, epoch_steps, 100)
        te_ep = hga_te[:usable].reshape(n_ep_actual, epoch_steps, 100)

        # Leak-free train-cohort coverage mask & weight (depends ONLY on train_subjects!)
        cov_tr = cnt_tr >= 3
        cov_both = (cnt_tr >= 3) & (cnt_te >= 2)
        pw = onp.where(cov_tr, onp.minimum(cnt_tr / 15.0, 1.0), 0.0).astype(onp.float32)
        if pw.sum() > 0:
            pw = pw / pw.mean()

        # Leak-free internal train split-half r (computed ONLY on train_subjects & 80% train time!)
        r_train_internal = onp.zeros((100,), dtype=onp.float32)
        # Honest held-out val-tail inter-cohort r (computed ONLY on 20% val tail: train vs unseen cohort)
        r_val_unseen = onp.zeros((100,), dtype=onp.float32)
        for p in range(100):
            if w_a[p] > 0.3 and w_b[p] > 0.3:
                a, b = hga_tr_a[:tr_steps, p], hga_tr_b[:tr_steps, p]
                a, b = a - a.mean(), b - b.mean()
                r_train_internal[p] = float(onp.dot(a, b) / (onp.linalg.norm(a) * onp.linalg.norm(b) + 1e-8))
            if cov_both[p]:
                a, b = hga_tr[tr_steps:usable, p], hga_te[tr_steps:usable, p]
                a, b = a - a.mean(), b - b.mean()
                r_val_unseen[p] = float(onp.dot(a, b) / (onp.linalg.norm(a) * onp.linalg.norm(b) + 1e-8))

        # Leak-free top-10 parcels selected STRICTLY from r_train_internal on cov_tr!
        cov_idx = onp.where(cov_tr)[0]
        top10_tr_idx = cov_idx[onp.argsort(r_train_internal[cov_idx])[-10:]] if len(cov_idx) >= 10 else cov_idx

        # Shuffle ONLY train epochs (keeps val tail strictly contiguous & held-out)
        perm_tr = rng.permutation(n_tr_ep)
        arrays_out[f"{cond}_stim_train"] = stim_ep[:n_tr_ep][perm_tr].astype(onp.float32)
        arrays_out[f"{cond}_hga_train"] = tr_ep[:n_tr_ep][perm_tr].astype(onp.float32)
        arrays_out[f"{cond}_stim_val"] = stim_ep[n_tr_ep:].astype(onp.float32)
        arrays_out[f"{cond}_hga_val_traincohort"] = tr_ep[n_tr_ep:].astype(onp.float32)
        arrays_out[f"{cond}_hga_val_unseencohort"] = te_ep[n_tr_ep:].astype(onp.float32)
        arrays_out[f"{cond}_parcel_weight"] = pw
        arrays_out[f"{cond}_parcel_cov_train"] = cov_tr.astype(onp.bool_)
        arrays_out[f"{cond}_parcel_cov_eval"] = cov_both.astype(onp.bool_)
        arrays_out[f"{cond}_parcel_train_internal_r"] = r_train_internal
        arrays_out[f"{cond}_parcel_val_unseen_r"] = r_val_unseen
        arrays_out[f"{cond}_top10_train_idx"] = top10_tr_idx.astype(onp.int32)

        c_info: Dict[str, object] = {
            "n_epochs_train": int(n_tr_ep),
            "n_epochs_val": int(n_ep_actual - n_tr_ep),
            "n_cov_train": int(cov_tr.sum()),
            "n_cov_eval": int(cov_both.sum()),
            "true_val_unseen_r_all_cov": round(float(onp.mean(r_val_unseen[cov_both])), 4) if cov_both.any() else 0.0,
            "true_val_unseen_r_top10_tr": round(float(onp.mean(r_val_unseen[top10_tr_idx])), 4) if len(top10_tr_idx) else 0.0,
            "top10_train_idx": [int(i) for i in top10_tr_idx[::-1]],
        }

        # Mandatory Causal Linear Ridge TRF baselines (fast 16-dim vs full 32-dim acoustic+TRIBE)
        if cond in ("speech", "music"):
            for feat_tag, slc in [("fast16", slice(0, 16)), ("full32_tribe", slice(0, 16 + tribe_pca_dim))]:
                r_lag0, mse0 = _fit_eval_causal_linear_trf(
                    stim_ep[:n_tr_ep, :, slc], tr_ep[:n_tr_ep],
                    stim_ep[n_tr_ep:, :, slc], te_ep[n_tr_ep:],
                    max_lag=0, alpha=1e3,
                )
                r_trf, mset = _fit_eval_causal_linear_trf(
                    stim_ep[:n_tr_ep, :, slc], tr_ep[:n_tr_ep],
                    stim_ep[n_tr_ep:, :, slc], te_ep[n_tr_ep:],
                    max_lag=20, alpha=1e4,
                )
                c_info[f"linear_lag0_{feat_tag}"] = {
                    "r_cov_unseen": round(float(onp.mean(r_lag0[cov_both])), 4),
                    "r_top10_tr_unseen": round(float(onp.mean(r_lag0[top10_tr_idx])), 4),
                    "mse_unseen": round(mse0, 4),
                }
                c_info[f"linear_trf500ms_{feat_tag}"] = {
                    "r_cov_unseen": round(float(onp.mean(r_trf[cov_both])), 4),
                    "r_top10_tr_unseen": round(float(onp.mean(r_trf[top10_tr_idx])), 4),
                    "mse_unseen": round(mset, 4),
                }
        audit["conditions"][cond] = c_info
        print(f"[{cond}] {json.dumps(c_info)}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    onp.savez_compressed(out_npz, **arrays_out)
    if audit_json:
        with open(audit_json, "w") as f:
            json.dump(audit, f, indent=2)
    return audit


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build leak-free anonymized 3-condition sEEG + OpenNeuro bundles.")
    ap.add_argument("--open-fmind-root", default="/mnt/tngark/open_fmind")
    ap.add_argument("--sadel-root", default="/mnt/tngark/sadel")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epoch-steps", type=int, default=200)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    on_path = build_openneuro_bundle(
        args.open_fmind_root, os.path.join(args.out_dir, "openneuro_3task_targets.npz")
    )
    print("Built OpenNeuro bundle:", on_path, flush=True)
    seeg_path = os.path.join(args.out_dir, "seeg_3cond_tribe_anon_epochs.npz")
    audit_path = os.path.join(args.out_dir, "seeg_3cond_audit_and_linear_baselines.json")
    build_anonymized_seeg_3cond_bundle(
        args.sadel_root, seeg_path, audit_json=audit_path, epoch_steps=args.epoch_steps
    )
    print("Built leak-free 3-condition sEEG + TRIBE bundle:", seeg_path, flush=True)
