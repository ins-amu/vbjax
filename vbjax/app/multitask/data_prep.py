"""Offline data preparation for unified 4-task Schaefer-100 multi-task training.

Produces strictly anonymized, numeric-only `.npz` bundles:
1. Public OpenNeuro group-level targets (`ds000116`, `ds000148`, `ds003500`) in Schaefer-100.
2. Anonymized cohort-pooled sEEG High-Gamma Activity (70-150 Hz, 40 Hz / dt=25 ms) epochs
   projected onto Schaefer-100 parcels, paired with numeric-only acoustic/onset/surprisal
   stimulus features (zero subject IDs, zero electrode labels, zero coordinates, zero text).
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
import wave
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as onp
from scipy.fft import next_fast_len
from scipy.signal import butter, filtfilt, hilbert, resample_poly

DEFAULT_SCHAEFER_NPZ = os.path.join(
    os.path.dirname(__file__), "..", "visual_search", "schaefer100_hcp.npz"
)


def build_openneuro_bundle(
    open_fmind_root: str,
    out_npz: str,
) -> str:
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


def extract_speech_stimulus_features(
    wav_path: str,
    tsv_path: str,
    n_steps_target: int,
    dt_ms: float = 25.0,
) -> onp.ndarray:
    """Extract purely numeric `(n_steps_target, 16)` acoustic + lexical-timing features at 40 Hz.

    Channels:
      0..7  : 8 log-spaced cochlear band envelopes (100 Hz .. 7500 Hz), z-scored
      8     : broadband acoustic envelope
      9     : half-wave rectified acoustic onset edge (d(env)/dt > 0)
      10    : spectral flux (positive frame-to-frame band energy increase)
      11    : word-onset impulse (Gaussian-smoothed, sigma = 25 ms)
      12    : active-word indicator (1 during word duration)
      13    : numeric corpus self-information proxy (-log p(word_type)) at word onsets
      14    : sentence-onset impulse
      15    : preceding inter-word silence duration (log1p seconds) at word onset
    """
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

    # Frame-based 8-band log-spaced FFT filterbank aligned to dt_ms (25 ms hop, 50 ms Hann window)
    hop = int(round(fs * dt_ms / 1000.0))
    win_len = 2 * hop
    hann = onp.hanning(win_len).astype(onp.float32)
    freqs = onp.fft.rfftfreq(win_len, d=1.0 / fs)
    band_edges = onp.geomspace(100.0, min(7500.0, 0.48 * fs), 9)
    band_masks = [
        (freqs >= band_edges[b]) & (freqs < band_edges[b + 1]) for b in range(8)
    ]

    feats = onp.zeros((n_steps_target, 16), dtype=onp.float32)
    pad_len = max(0, (n_steps_target - 1) * hop + win_len - len(audio))
    if pad_len > 0:
        audio = onp.pad(audio, (0, pad_len))

    for t in range(n_steps_target):
        i0 = t * hop
        seg = audio[i0 : i0 + win_len] * hann
        mag = onp.abs(onp.fft.rfft(seg))
        for b in range(8):
            m = band_masks[b]
            feats[t, b] = onp.log1p(float(onp.mean(mag[m])) if onp.any(m) else 0.0)
        feats[t, 8] = onp.log1p(float(onp.sqrt(onp.mean(seg * seg) + 1e-12)) * 20.0)

    # Acoustic onset edge & spectral flux
    env_diff = onp.diff(feats[:, 8], prepend=feats[0, 8])
    feats[:, 9] = onp.maximum(env_diff, 0.0)
    band_diff = onp.diff(feats[:, :8], axis=0, prepend=feats[:1, :8])
    feats[:, 10] = onp.mean(onp.maximum(band_diff, 0.0), axis=1)

    # Purely numeric word timing & frequency-based self-information (zero text retained)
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
        counts = Counter(w for w, _, _, _ in rows if w)
        total_w = max(sum(counts.values()), 1)
        prev_end = 0.0
        prev_seq = -1
        dt_s = dt_ms / 1000.0
        for w_txt, st, dur, seq_id in rows:
            idx0 = int(round(st / dt_s))
            idx1 = min(n_steps_target, max(idx0 + 1, int(round((st + dur) / dt_s))))
            if 0 <= idx0 < n_steps_target:
                feats[idx0, 11] += 1.0
                feats[idx0:idx1, 12] = 1.0
                surp = float(-onp.log((counts.get(w_txt, 1) + 0.5) / (total_w + 1.0)))
                feats[idx0, 13] = max(feats[idx0, 13], surp)
                if seq_id != prev_seq:
                    feats[idx0, 14] = 1.0
                    prev_seq = seq_id
                pause = max(0.0, st - prev_end)
                feats[idx0, 15] = max(feats[idx0, 15], float(onp.log1p(pause)))
            prev_end = max(prev_end, st + dur)

    # Z-score each feature channel safely
    mu = feats.mean(axis=0, keepdims=True)
    sd = feats.std(axis=0, keepdims=True)
    feats = onp.where(sd > 1e-6, (feats - mu) / (sd + 1e-6), 0.0).astype(onp.float32)
    return feats


def _extract_subject_hga_40hz(
    raw_500hz: onp.ndarray,
    sfreq: float = 500.0,
    target_fs: float = 40.0,
) -> onp.ndarray:
    """Compute z-scored 70-150 Hz High-Gamma Activity envelope downsampled to 40 Hz.

    Args:
        raw_500hz: `(n_ch, n_samples)` sEEG recording at `sfreq` Hz.
    Returns:
        `(n_steps_40hz, n_ch)` float32 z-scored log-HGA envelope.
    """
    x = onp.asarray(raw_500hz, dtype=onp.float32)
    x = x - onp.mean(x, axis=1, keepdims=True)
    nyq = 0.5 * sfreq
    # 70-150 Hz bandpass (4th-order zero-phase Butterworth)
    b_bp, a_bp = butter(4, [70.0 / nyq, 150.0 / nyq], btype="bandpass")
    # 10 Hz low-pass envelope smoother before decimation to 40 Hz
    b_lp, a_lp = butter(4, 10.0 / nyq, btype="lowpass")

    n_ch, n_samp = x.shape
    n_fft = next_fast_len(n_samp)
    # Process in modest channel chunks for low RAM & fast vectorized FFT
    up, down = 2, 25
    n_out = int(onp.ceil(n_samp * up / down))
    out = onp.zeros((n_out, n_ch), dtype=onp.float32)
    chunk = 32
    for c0 in range(0, n_ch, chunk):
        c1 = min(c0 + chunk, n_ch)
        bp = filtfilt(b_bp, a_bp, x[c0:c1], axis=1)
        env = onp.abs(hilbert(bp, N=n_fft, axis=1)[:, :n_samp])
        env = onp.maximum(filtfilt(b_lp, a_lp, env, axis=1), 1e-6)
        log_env = onp.log(env)
        ds = resample_poly(log_env, up, down, axis=1)
        m = min(ds.shape[1], n_out)
        seg = ds[:, :m]
        mu = onp.mean(seg, axis=1, keepdims=True)
        sd = onp.std(seg, axis=1, keepdims=True) + 1e-6
        out[:m, c0:c1] = ((seg - mu) / sd).T.astype(onp.float32)
    return out


def _load_elec_mni_matched(
    elec2atlas_path: str,
    ch_names: Sequence[str],
) -> onp.ndarray:
    """Match pkl channel names to MNI305 coordinates `(n_ch, 3)` in mm."""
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


def build_anonymized_seeg_epochs(
    sadel_root: str,
    out_npz: str,
    schaefer_npz: str = DEFAULT_SCHAEFER_NPZ,
    train_subjects: Optional[Sequence[str]] = None,
    test_subjects: Optional[Sequence[str]] = None,
    epoch_steps: int = 200,
    lambda_mm: float = 12.0,
    max_dist_mm: float = 25.0,
    seed: int = 2026,
) -> Dict[str, float]:
    """Build strictly anonymized Schaefer-100 HGA speech epochs (train vs. held-out cohort).

    Outputs a numeric-only `.npz` containing ZERO subject IDs, channel names, electrode
    coordinates, or transcript text:
      - `stim_epochs_train`: `(N_ep_tr, T_ep, 16)`
      - `hga_epochs_train` : `(N_ep_tr, T_ep, 100)` cohort-pooled train-subject Schaefer-100 HGA
      - `stim_epochs_val`  : `(N_ep_val, T_ep, 16)` held-out story tail epochs
      - `hga_epochs_val_traincohort`: `(N_ep_val, T_ep, 100)`
      - `hga_epochs_val_testcohort` : `(N_ep_val, T_ep, 100)` unseen-subject cohort HGA
      - `hga_epochs_train_testcohort`: `(N_ep_tr, T_ep, 100)` unseen-subject cohort HGA on train story
      - `parcel_weight`    : `(100,)` normalized coverage/reliability weight per parcel
      - `parcel_split_r`   : `(100,)` train-vs-test cohort HGA split-half Pearson r per parcel
    """
    if train_subjects is None:
        train_subjects = [
            "sub-002", "sub-004", "sub-006", "sub-007", "sub-008",
            "sub-009", "sub-010", "sub-011", "sub-012", "sub-014",
            "sub-015", "sub-016", "sub-017", "sub-018", "sub-019", "sub-020",
        ]
    if test_subjects is None:
        test_subjects = ["sub-013", "sub-021", "sub-023", "sub-024", "sub-026"]

    s100 = onp.load(schaefer_npz, allow_pickle=False)
    ras_100 = s100["ras_17"].astype(onp.float32)  # (100, 3)

    orig_dir = os.path.join(sadel_root, "work", "Stage M2", "pdata", "original_data")
    fs_dir = os.path.join(sadel_root, "work", "seeg_speech", "data", "BIDS", "freesurfer")
    wav_path = os.path.join(sadel_root, "work", "seeg_speech", "data", "stim", "sorciere_2.wav")
    tsv_path = os.path.join(sadel_root, "work", "seeg_speech", "data", "stim", "sorciere_2.tsv")

    def _pool_cohort(sub_list: Sequence[str]):
        num_sum = None
        w_sum = onp.zeros((100,), dtype=onp.float64)
        n_contacts_near = onp.zeros((100,), dtype=onp.int32)
        for sub in sub_list:
            pkl_path = os.path.join(orig_dir, f"{sub}_speech_concatenated.pkl")
            e2a_path = os.path.join(fs_dir, sub, "elec2atlas.mat")
            if not (os.path.exists(pkl_path) and os.path.exists(e2a_path)):
                continue
            with open(pkl_path, "rb") as f:
                obj = pickle.load(f)
            raw = obj["data"]
            ch_names = obj["ch_names"]
            sfreq = float(obj.get("sfreq", 500.0))
            pos = _load_elec_mni_matched(e2a_path, ch_names)  # (C, 3)
            valid = ~onp.isnan(pos[:, 0])
            if not onp.any(valid):
                continue
            hga = _extract_subject_hga_40hz(raw[valid], sfreq=sfreq, target_fs=40.0)  # (T, Cv)
            pos_v = pos[valid]
            # Distance-based spatial kernel (Cv, 100) with strict locality cutoff
            dists = onp.linalg.norm(pos_v[:, None, :] - ras_100[None, :, :], axis=-1)
            W = onp.where(dists <= max_dist_mm, onp.exp(-dists / lambda_mm), 0.0)  # (Cv, 100)
            if num_sum is None:
                num_sum = onp.zeros((hga.shape[0], 100), dtype=onp.float64)
            t_min = min(num_sum.shape[0], hga.shape[0])
            num_sum[:t_min] += hga[:t_min].astype(onp.float64) @ W
            w_sum += W.sum(axis=0)
            n_contacts_near += (dists <= max_dist_mm).sum(axis=0).astype(onp.int32)
        assert num_sum is not None, "No valid sEEG recordings loaded"
        pooled = onp.zeros_like(num_sum, dtype=onp.float32)
        cov = w_sum > 1e-3
        pooled[:, cov] = (num_sum[:, cov] / w_sum[None, cov]).astype(onp.float32)
        # Re-standardize each covered parcel over time
        for p in range(100):
            if cov[p]:
                s = onp.std(pooled[:, p])
                if s > 1e-6:
                    pooled[:, p] = (pooled[:, p] - onp.mean(pooled[:, p])) / s
        return pooled, w_sum.astype(onp.float32), n_contacts_near

    hga_tr_cohort, w_tr, cnt_tr = _pool_cohort(train_subjects)
    hga_te_cohort, w_te, cnt_te = _pool_cohort(test_subjects)
    t_total = min(hga_tr_cohort.shape[0], hga_te_cohort.shape[0])
    hga_tr_cohort = hga_tr_cohort[:t_total]
    hga_te_cohort = hga_te_cohort[:t_total]

    # Split-half parcel reliability between train and unseen test cohorts
    parcel_r = onp.zeros((100,), dtype=onp.float32)
    for p in range(100):
        if w_tr[p] > 0.5 and w_te[p] > 0.5:
            a, b = hga_tr_cohort[:, p], hga_te_cohort[:, p]
            den = float(onp.linalg.norm(a) * onp.linalg.norm(b)) + 1e-8
            parcel_r[p] = float(onp.dot(a, b) / den)

    # Parcel loss weight: covered in both cohorts (with smooth saturation by contact count)
    both_cov = (cnt_tr >= 3) & (cnt_te >= 2)
    parcel_weight = onp.where(both_cov, onp.minimum(cnt_tr / 15.0, 1.0), 0.0).astype(onp.float32)
    if parcel_weight.sum() > 0:
        parcel_weight = parcel_weight / parcel_weight.mean()

    stim_feats = extract_speech_stimulus_features(wav_path, tsv_path, t_total, dt_ms=25.0)

    # Slice into anonymized non-overlapping epochs (skip initial/final 50 steps edge effects)
    margin = 50
    n_ep = (t_total - 2 * margin) // epoch_steps
    usable = n_ep * epoch_steps
    stim_ep = stim_feats[margin : margin + usable].reshape(n_ep, epoch_steps, 16)
    hga_tr_ep = hga_tr_cohort[margin : margin + usable].reshape(n_ep, epoch_steps, 100)
    hga_te_ep = hga_te_cohort[margin : margin + usable].reshape(n_ep, epoch_steps, 100)

    # Temporal split: first 80% story epochs for training, final 20% strictly held out
    n_tr_ep = int(round(0.80 * n_ep))
    # Shuffle ONLY the training epoch order (anonymizing chronological position within train)
    rng = onp.random.default_rng(seed)
    perm_tr = rng.permutation(n_tr_ep)

    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    onp.savez_compressed(
        out_npz,
        stim_epochs_train=stim_ep[:n_tr_ep][perm_tr].astype(onp.float32),
        hga_epochs_train=hga_tr_ep[:n_tr_ep][perm_tr].astype(onp.float32),
        hga_epochs_train_unseen_cohort=hga_te_ep[:n_tr_ep][perm_tr].astype(onp.float32),
        stim_epochs_val=stim_ep[n_tr_ep:].astype(onp.float32),
        hga_epochs_val_train_cohort=hga_tr_ep[n_tr_ep:].astype(onp.float32),
        hga_epochs_val_unseen_cohort=hga_te_ep[n_tr_ep:].astype(onp.float32),
        parcel_weight=parcel_weight.astype(onp.float32),
        parcel_split_r=parcel_r.astype(onp.float32),
        parcel_covered_mask=both_cov.astype(onp.bool_),
        dt_ms=onp.array(25.0, dtype=onp.float32),
    )

    cov_r = parcel_r[both_cov]
    top10_r = onp.sort(cov_r)[-10:] if len(cov_r) >= 10 else cov_r
    summary = {
        "n_epochs_total": int(n_ep),
        "n_epochs_train": int(n_tr_ep),
        "n_epochs_val": int(n_ep - n_tr_ep),
        "epoch_steps": int(epoch_steps),
        "epoch_seconds": float(epoch_steps * 0.025),
        "n_covered_parcels": int(both_cov.sum()),
        "mean_split_r_covered": round(float(onp.mean(cov_r)), 4) if len(cov_r) else 0.0,
        "top10_split_r_mean": round(float(onp.mean(top10_r)), 4) if len(top10_r) else 0.0,
        "max_split_r": round(float(onp.max(cov_r)), 4) if len(cov_r) else 0.0,
    }
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build anonymized 4-task Schaefer-100 bundles.")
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
    seeg_path = os.path.join(args.out_dir, "seeg_speech_anon_epochs.npz")
    info = build_anonymized_seeg_epochs(
        args.sadel_root, seeg_path, epoch_steps=args.epoch_steps
    )
    print("Built anonymized sEEG bundle:", seeg_path, info, flush=True)
