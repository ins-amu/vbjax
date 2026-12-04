#!/usr/bin/env python3
"""Multimodal fitting & evaluation harness for OpenNeuro ds000116 (Visual Oddball EEG+fMRI+RT).

Streams central foveal standard (small green circle) vs. rare target oddball (large red circle)
across trials without eye movements (pos = (0, 0), 200 ms ON + 400 ms blank reverberation at
dt = 10 ms) so CT-MHSA fast associative weights M accumulate expectation across consecutive
standards and emit P300 + BOLD context-updating surprise alongside button RT.
"""

import argparse
import csv
import glob
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as np
import numpy as onp
import optax
from scipy.stats import norm as scipy_norm

from vbjax.app.visual_search.data import IMAGE_SIZE
from vbjax.app.visual_search.empirical_bridge import (
    build_schaefer100_mappings,
    compute_split_glm_metrics,
    masked_vec_cosine,
    predict_differentiable_rt,
    simulate_continuous_run_bold,
    spm_hrf_np,
)
from vbjax.app.visual_search.forward_monitors import (
    build_custom_eeg_leadfield,
    build_schaefer100_eeg_leadfield,
    compute_bold_drive,
    compute_erp_dipole,
)
from vbjax.app.visual_search.model import (
    VisualSearchHyperparameters,
    VisualSearchParams,
    default_visual_search_hp,
    init_visual_search,
    load_right_connectome,
    make_fresh_state,
    make_optimizer,
    sample_connectome,
    save_checkpoint,
)
from vbjax.app.visual_search.run_next_experiments import (
    _corr,
    _flat_triu_corr,
    _make_ou_noise,
    _vec_cosine,
)
from vbjax.app.visual_search.schaefer100_connectome import load_schaefer100_connectome
from vbjax.app.visual_search.train import make_stream_rollout

DATA_ROOT = os.environ.get("OPEN_FMIND_ROOT", "/mnt/tngark/open_fmind")
TARGETS_116_NPZ = os.path.join(DATA_ROOT, "ds000116_targets.npz")
TARGETS_116_JSON = os.path.join(DATA_ROOT, "ds000116_targets_summary.json")

_YY, _XX = onp.ogrid[:IMAGE_SIZE, :IMAGE_SIZE]
_R2_CENTER = (_YY - IMAGE_SIZE * 0.5) ** 2 + (_XX - IMAGE_SIZE * 0.5) ** 2
_MASK_SMALL = (_R2_CENTER <= 5.0 ** 2).astype(onp.float32)[:, :, None]
_MASK_MED = (_R2_CENTER <= 9.0 ** 2).astype(onp.float32)[:, :, None]
_MASK_LARGE = (_R2_CENTER <= 14.0 ** 2).astype(onp.float32)[:, :, None]

_COL_GREEN = onp.array([0.15, 0.92, 0.20], dtype=onp.float32)[None, None, :]
_COL_RED = onp.array([0.95, 0.15, 0.15], dtype=onp.float32)[None, None, :]


def dprime_scalar(hit_rate: float, fa_rate: float) -> float:
    h = float(onp.clip(hit_rate, 0.01, 0.99))
    f = float(onp.clip(fa_rate, 0.01, 0.99))
    return float(scipy_norm.ppf(h) - scipy_norm.ppf(f))


def _render_oddball_pair(stim_mode: str) -> Tuple[onp.ndarray, onp.ndarray]:
    """Return (std_img, tgt_img) templates (H, W, 3) for canonical, size_equated, or swapped modes."""
    if stim_mode == "canonical":
        return _MASK_SMALL * _COL_GREEN, _MASK_LARGE * _COL_RED
    if stim_mode == "size_equated":
        return _MASK_MED * _COL_GREEN, _MASK_MED * _COL_RED
    if stim_mode == "color_size_swapped":
        return _MASK_LARGE * _COL_RED, _MASK_SMALL * _COL_GREEN
    raise ValueError(f"Unknown ds000116 stim_mode: {stim_mode!r}")


def make_ds000116_stream_batch(
    rng: onp.random.Generator,
    batch_size: int,
    seq_len: int = 16,
    p_target: float = 0.20,
    stim_mode: str = "canonical",
    force_min_targets: int = 1,
) -> Dict[str, Any]:
    """Generate (B, L_seq, H, W, 3) central oddball stimulus streams matching Walz et al. (2013).

    First 2 trials are always Standard (matching ds000116 protocol). Labels are 0=Standard, 1=Target.
    """
    std_tmpl, tgt_tmpl = _render_oddball_pair(stim_mode)
    imgs = onp.zeros((batch_size, seq_len, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=onp.float32)
    tids = onp.zeros((batch_size, seq_len), dtype=onp.int32)
    labels = onp.zeros((batch_size, seq_len), dtype=onp.int32)
    n_prev_std = onp.zeros((batch_size, seq_len), dtype=onp.int32)

    for b in range(batch_size):
        row = (rng.random(seq_len) < p_target).astype(onp.int32)
        row[:2] = 0
        if force_min_targets > 0 and int(onp.sum(row[2:])) < force_min_targets and seq_len > 3:
            cand = rng.choice(onp.arange(2, seq_len), size=min(force_min_targets, seq_len - 2), replace=False)
            row[cand] = 1
        cnt_std = 0
        for t in range(seq_len):
            n_prev_std[b, t] = cnt_std
            if row[t] == 1:
                imgs[b, t] = tgt_tmpl
                labels[b, t] = 1
                cnt_std = 0
            else:
                imgs[b, t] = std_tmpl
                labels[b, t] = 0
                cnt_std += 1

    return {
        "images_seq": jax.device_put(imgs),
        "task_ids_seq": jax.device_put(tids),
        "labels": labels,
        "labels_jax": jax.device_put(labels),
        "n_prev_std": n_prev_std,
    }


def make_ds000116_probe_stream(stim_mode: str = "canonical") -> Dict[str, Any]:
    """Deterministic B=4, L=14 oddball probe covering Short (1-2), Med (3-4), and Long (5+) trains."""
    std_tmpl, tgt_tmpl = _render_oddball_pair(stim_mode)
    patterns = [
        [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1],
        [0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0],
    ]
    B, L = len(patterns), len(patterns[0])
    imgs = onp.zeros((B, L, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=onp.float32)
    tids = onp.zeros((B, L), dtype=onp.int32)
    lbls = onp.asarray(patterns, dtype=onp.int32)
    nps = onp.zeros((B, L), dtype=onp.int32)
    for b in range(B):
        cnt = 0
        for t in range(L):
            nps[b, t] = cnt
            if lbls[b, t] == 1:
                imgs[b, t] = tgt_tmpl
                cnt = 0
            else:
                imgs[b, t] = std_tmpl
                cnt += 1

    # Condition masks (t >= 2): 0=Std_Short, 1=Std_Long, 2=Tgt_Short, 3=Tgt_Long
    valid = onp.zeros_like(lbls, dtype=bool)
    valid[:, 2:] = True
    m_c0 = valid & (lbls == 0) & (nps <= 1)
    m_c1 = valid & (lbls == 0) & (nps >= 2)
    m_c2 = valid & (lbls == 1) & (nps <= 2)
    m_c3 = valid & (lbls == 1) & (nps >= 3)
    cond_masks = onp.stack([m_c0, m_c1, m_c2, m_c3], axis=0).astype(onp.float32)  # (4, B, L)
    w_std = (valid & (lbls == 0)).astype(onp.float32)
    w_tgt = (valid & (lbls == 1)).astype(onp.float32)
    w_t_short = (valid & (lbls == 1) & (nps >= 1) & (nps <= 2)).astype(onp.float32)
    w_t_med = (valid & (lbls == 1) & (nps >= 3) & (nps <= 4)).astype(onp.float32)
    w_t_long = (valid & (lbls == 1) & (nps >= 5)).astype(onp.float32)

    return {
        "images_seq": jax.device_put(imgs),
        "task_ids_seq": jax.device_put(tids),
        "labels": lbls,
        "n_prev_std": nps,
        "cond_masks_jax": jax.device_put(cond_masks),
        "w_std_jax": jax.device_put(w_std),
        "w_tgt_jax": jax.device_put(w_tgt),
        "w_t_short": w_t_short,
        "w_t_med": w_t_med,
        "w_t_long": w_t_long,
    }


def _parse_116_behav_trials(beh_path: str) -> List[Tuple[float, str]]:
    trials: List[Tuple[float, str]] = []
    with open(beh_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    for l in lines[1:]:
        p = l.split()
        if len(p) >= 3:
            trials.append((float(p[0]), p[2].strip().lower()))
    return trials


def collect_ds000116_schedules(
    n_ens: int = 8,
    dt_bold_s: float = 0.05,
    n_vols: int = 170,
    tr_s: float = 2.0,
) -> List[Dict[str, Any]]:
    """Build exact 340s scanner schedules & matched GLM design matrices from ds000116 behav logs."""
    beh_dir = os.path.join(DATA_ROOT, "top5_tasks/ds000116/behav_all")
    paths = sorted(glob.glob(os.path.join(beh_dir, "*_behavdata.txt")))
    if not paths:
        raise FileNotFoundError(f"No ds000116 behavdata.txt found in {beh_dir}")

    total_s = n_vols * tr_s
    n_steps = int(round(total_s / dt_bold_s))
    t_steps = onp.arange(n_steps, dtype=onp.float64) * dt_bold_s
    dt_hrf = 0.05
    step_hrf = int(round(tr_s / dt_hrf))
    t_h = onp.arange(int(round(total_s / dt_hrf)), dtype=onp.float64) * dt_hrf
    hrf = spm_hrf_np(dt_hrf)

    out: List[Dict[str, Any]] = []
    for p in paths[:n_ens]:
        trials = _parse_116_behav_trials(p)
        sched = onp.full((n_steps,), -1, dtype=onp.int32)
        blk = onp.full((n_steps,), -1, dtype=onp.int32)
        c_tgt = onp.zeros((len(t_h),), dtype=onp.float32)
        c_std = onp.zeros((len(t_h),), dtype=onp.float32)
        n_prev = 0
        for on, stim in trials:
            m_b = (t_steps >= on) & (t_steps < on + 0.60)
            m_h = (t_h >= on) & (t_h < on + 0.50)
            if stim == "standard":
                sched[m_b] = 0 if n_prev <= 1 else 1
                c_std[m_h] = 1.0
                n_prev += 1
            elif stim == "target":
                sched[m_b] = 2 if n_prev <= 2 else 3
                c_tgt[m_h] = 1.0
                n_prev = 0
        if trials:
            blk[(t_steps >= trials[0][0]) & (t_steps < min(total_s, trials[-1][0] + 2.0))] = 0
        x_t = onp.convolve(c_tgt, hrf)[: len(t_h)][::step_hrf]
        x_s = onp.convolve(c_std, hrf)[: len(t_h)][::step_hrf]
        X = onp.column_stack([0.5 * (x_t + x_s), x_t - x_s]).astype(onp.float32)
        out.append({"path": p, "sched": sched, "blk": blk, "X": X})
    return out


def build_ds000116_hp(
    atlas_mode: str = "cocomac76",
    prior_new_mean: Optional[float] = None,
) -> VisualSearchHyperparameters:
    pnm = (-6.2 if atlas_mode == "schaefer100" else -3.8) if prior_new_mean is None else prior_new_mean
    n_reg = 100 if atlas_mode == "schaefer100" else 76
    return default_visual_search_hp(
        n_regions=n_reg,
        n_tasks=1,
        n_classes=2,
        dt=10.0,
        v_c=10.0,
        lam=0.25,
        steps_per_token=20,
        prior_anat_std=0.45,
        prior_new_mean=pnm,
        bilateral_mode=True,
        symmetric_motor=False,
        use_periph_radial=True,
        use_topdown_gain=True,
        timescale_mode="hierarchical",
        allow_new_pos_edges=True,
        atlas_mode=atlas_mode,
    )


def _oddball_decision_logits(step_logits_s: jax.Array) -> jax.Array:
    """Pool oddball categorization logits across the active visual-to-P300 window [120..360ms)."""
    return np.mean(step_logits_s[:, :, 12:36, :], axis=2)


def _compute_eeg_dipole_from_mode(
    x_seq: jax.Array, y_seq: jax.Array, surp_seq: jax.Array, dipole_mode: str
) -> jax.Array:
    if dipole_mode == "combined":
        return compute_erp_dipole(x_seq, y_seq, surp_seq, surp_weight=0.45, firing_weight=0.55)
    if dipole_mode == "surprise_only":
        return compute_erp_dipole(x_seq, y_seq, surp_seq, surp_weight=1.0, firing_weight=0.0)
    if dipole_mode == "firing_only":
        return compute_erp_dipole(x_seq, y_seq, surp_seq, surp_weight=0.0, firing_weight=1.0)
    raise ValueError(f"Unknown dipole_mode: {dipole_mode!r}")


def _compute_bold_drive_mode(
    x_mat: jax.Array, y_mat: jax.Array, surp_mat: jax.Array, bold_mode: str
) -> jax.Array:
    d_inv = 1.0 / np.sqrt(float(y_mat.shape[-1]))
    dx = 0.30 * np.sqrt(np.sum(x_mat * x_mat, axis=-1) + 1e-8) * d_inv
    dy = 0.55 * np.sqrt(np.sum(y_mat * y_mat, axis=-1) + 1e-8) * d_inv
    ds = 6.0 * np.sum(surp_mat, axis=-1)
    if bold_mode == "metabolic":
        return 1.15 * np.tanh(dx + dy + ds)
    if bold_mode in ("surprise_global", "surprise_only"):
        return 1.15 * np.tanh(8.0 * np.sum(surp_mat, axis=-1))
    if bold_mode == "firing_only":
        return 1.15 * np.tanh(dx + dy)
    raise ValueError(f"Unknown bold_mode: {bold_mode!r}")


def _extract_probe_drives_and_eeg(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    st_proto: Any,
    lags: Optional[jax.Array],
    probe: Dict[str, Any],
    gain_34: jax.Array,
    new_edge_scale: jax.Array,
    reset_each_trial: bool = False,
    dipole_mode: str = "combined",
    bold_mode: str = "metabolic",
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run differentiable oddball probe stream returning (cond_drives(4,N), rest_d(N), tonic_d(1,N), c_eff, erp_tgt(34,60), erp_std(34,60), mean_abs_y)."""
    N = hp.mhsa.n_regions
    B = int(probe["images_seq"].shape[0])
    roll_tr = make_stream_rollout(
        hp, post_blank_steps=40, deterministic_conn=True, return_traces=True, reset_each_trial=reset_each_trial
    )
    st_b = make_fresh_state(st_proto, B)

    @jax.checkpoint
    def _run_probe(p):
        _, _, _, surp_s, _, x_s, y_s = roll_tr(
            p, st_b, lags, probe["images_seq"], probe["task_ids_seq"], None, cue_scale=1.0,
            new_edge_scale_override=new_edge_scale,
        )
        return x_s, y_s, surp_s

    x_s, y_s, surp_s = _run_probe(params)  # (B, L, 60, N, D)

    # BOLD drives per trial over active response window [60..420ms) -> aggregate into 4 conditions
    d_trial = jax.vmap(
        jax.vmap(lambda x, y, s: np.mean(_compute_bold_drive_mode(x, y, s, bold_mode), axis=0))
    )(x_s[:, :, 6:42], y_s[:, :, 6:42], surp_s[:, :, 6:42])  # (B, L, N)
    cm = probe["cond_masks_jax"]  # (4, B, L)
    c_sums = np.sum(cm[:, :, :, None] * d_trial[None, :, :, :], axis=(1, 2))
    c_cnts = np.maximum(np.sum(cm, axis=(1, 2)), 1e-6)[:, None]
    cond_drives = c_sums / c_cnts  # (4, N)

    # Rest + tonic baseline via single blank-screen run
    c_eff_b, _ = sample_connectome(params, hp, None, 1, deterministic=True, new_edge_scale_override=new_edge_scale)
    roll_rest = make_stream_rollout(hp, post_blank_steps=0, deterministic_conn=True, return_traces=True)
    blank_seq = np.zeros((1, 2, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
    blank_tids = np.zeros((1, 2), dtype=np.int32)
    st_1 = make_fresh_state(st_proto, 1)
    _, _, _, sr_r, _, xr_r, yr_r = roll_rest(
        params, st_1, lags, blank_seq, blank_tids, None, cue_scale=0.0, new_edge_scale_override=new_edge_scale
    )
    _, _, _, sr_t, _, xr_t, yr_t = roll_rest(
        params, st_1, lags, blank_seq, blank_tids, None, cue_scale=0.65, new_edge_scale_override=new_edge_scale
    )
    rest_d = np.mean(_compute_bold_drive_mode(xr_r[0, 1], yr_r[0, 1], sr_r[0, 1], bold_mode), axis=0)
    tonic_d = np.mean(_compute_bold_drive_mode(xr_t[0, 1], yr_t[0, 1], sr_t[0, 1], bold_mode), axis=0)[None, :]

    # 34-channel CAR EEG waveforms (baseline-corrected to preceding trial blank tail [550..600ms))
    dip = _compute_eeg_dipole_from_mode(x_s, y_s, surp_s, dipole_mode)  # (B, L, 60, N)
    eeg_tr = np.einsum("cn,blkn->blkc", gain_34, dip)  # (B, L, 60, 34)
    pre_iti = np.mean(eeg_tr[:, :, -5:, :], axis=2, keepdims=True)
    pre_base = np.concatenate([pre_iti[:, :1], pre_iti[:, :-1]], axis=1)
    eeg_tr = eeg_tr - pre_base
    wt = probe["w_tgt_jax"][:, :, None, None]
    ws = probe["w_std_jax"][:, :, None, None]
    erp_tgt = np.sum(wt * eeg_tr, axis=(0, 1)) / (np.sum(probe["w_tgt_jax"]) + 1e-6)  # (60, 34)
    erp_std = np.sum(ws * eeg_tr, axis=(0, 1)) / (np.sum(probe["w_std_jax"]) + 1e-6)  # (60, 34)
    return cond_drives, rest_d, tonic_d, c_eff_b[0], erp_tgt.T, erp_std.T, np.mean(np.abs(y_s))


def fit_ds000116_arm(
    arm_name: str,
    atlas_mode: str = "cocomac76",
    reset_each_trial: bool = False,
    use_neuro_loss: bool = True,
    s_new_end: float = 0.20,
    steps_stage1: int = 160,
    steps_stage2: int = 120,
    seed: int = 116,
    smoke: bool = False,
) -> Tuple[VisualSearchParams, VisualSearchHyperparameters, Optional[jax.Array], Dict[str, Any]]:
    """Train one ds000116 Visual Oddball arm on Train cohort targets."""
    if smoke:
        steps_stage1 = min(steps_stage1, 45)
        steps_stage2 = min(steps_stage2, 20)

    emp = onp.load(TARGETS_116_NPZ)
    emp_json = json.load(open(TARGETS_116_JSON, "r", encoding="utf-8"))
    roi_labels = [str(x) for x in emp["roi_labels_100"]]
    maps = build_schaefer100_mappings(roi_labels)
    ch_names = [str(x) for x in emp["eeg_ch_names_34"]]
    ch_xyz = onp.asarray(emp["eeg_ch_xyz_34"], dtype=onp.float32)

    hp = build_ds000116_hp(atlas_mode=atlas_mode)
    if atlas_mode == "schaefer100":
        c_init, l_init, _, _ = load_schaefer100_connectome(sym_deg_normalize=True)
        P_out_j = jax.device_put(onp.eye(100, dtype=onp.float32))
        lf = build_schaefer100_eeg_leadfield(ch_xyz, common_avg_ref=True)
    else:
        c_init, l_init, _ = load_right_connectome(76)
        P_out_j = maps["P_homol_jax"]
        lf = build_custom_eeg_leadfield(ch_xyz, n_regions=76, common_avg_ref=True)
    gain_34 = lf["gain_jax"]

    params, st_proto, lags = init_visual_search(hp, jax.random.PRNGKey(seed), c_init, l_init)
    F_dct_j = jax.device_put(emp["F_dct"].astype(onp.float32))
    train_fc_j = jax.device_put(emp["train_fc_mean"].astype(onp.float32))
    train_ts_j = jax.device_put(emp["train_glm_tgt_minus_std_quasiraw"].astype(onp.float32))
    train_p300_j = jax.device_put(emp["train_p300_topo_34"].astype(onp.float32))
    train_erp_diff_j = jax.device_put(emp["train_erp_diff"].astype(onp.float32))
    nonvis_idx_j = jax.device_put(onp.asarray(maps["groups"]["nonvis"], dtype=onp.int32))
    pz_i, cz_i = ch_names.index("PZ"), ch_names.index("CZ")
    tri = onp.triu_indices(100, k=1)

    train_rt_targ = float(emp_json["cohorts"]["train"]["behavior"]["tgt_rt"]["mean"])
    B_beh, L_seq = (6, 12) if smoke else (8, 14)
    st_beh = make_fresh_state(st_proto, B_beh)
    roll_beh = make_stream_rollout(
        hp, post_blank_steps=40, deterministic_conn=False, return_traces=False, reset_each_trial=reset_each_trial
    )

    def beh_loss_fn(p: VisualSearchParams, imgs_s, tids_s, lbls_s, k_step, s_new_val, kl_w: jax.Array):
        _, step_logits_s, _, _, kl_conn = roll_beh(
            p, st_beh, lags, imgs_s, tids_s, k_step, cue_scale=1.0, new_edge_scale_override=s_new_val
        )
        # Valid post-burn-in trials t >= 2; supervise active sensory-to-P300 window [120..360ms)
        dec_mean = _oddball_decision_logits(step_logits_s)[:, 2:, :]  # (B, L-2, 2)
        dec_steps = step_logits_s[:, 2:, 12:36:4, :]  # (B, L-2, 6, 2)
        oh = jax.nn.one_hot(lbls_s[:, 2:], 2)
        oh_steps = np.broadcast_to(oh[:, :, None, :], dec_steps.shape)
        w_cls = np.where(lbls_s[:, 2:] == 1, 2.8, 1.0)
        ce_steps = optax.softmax_cross_entropy(dec_steps, oh_steps) * w_cls[:, :, None]
        ce_mean = optax.softmax_cross_entropy(dec_mean, oh) * w_cls
        cls_loss = 0.55 * (np.sum(ce_steps) / (np.sum(w_cls) * dec_steps.shape[2] + 1e-6)) + 0.45 * (
            np.sum(ce_mean) / (np.sum(w_cls) + 1e-6)
        )

        # Differentiable hazard RT on target trials over active window [80..440ms)
        probs_rt = jax.nn.softmax(step_logits_s[:, 2:, 8:44:3, :], axis=-1).reshape(-1, 12, 2)
        rt_pred = predict_differentiable_rt(probs_rt, t0_s=0.22, dt_fix_s=0.030, thresh=0.68, temp=0.08)
        m_tgt = (lbls_s[:, 2:].reshape(-1) == 1).astype(np.float32)
        mean_rt_tgt = np.sum(rt_pred * m_tgt) / (np.sum(m_tgt) + 1e-6)
        rt_loss = 0.50 * (mean_rt_tgt - train_rt_targ) ** 2

        pred_tgt = np.argmax(dec_mean, axis=-1) == 1
        true_tgt = lbls_s[:, 2:] == 1
        hit = np.sum(pred_tgt & true_tgt) / np.maximum(np.sum(true_tgt), 1)
        fa = np.sum(pred_tgt & (~true_tgt)) / np.maximum(np.sum(~true_tgt), 1)
        loss = cls_loss + rt_loss + kl_w * kl_conn
        return loss, {"cls": cls_loss, "hit": hit, "fa": fa, "rt": mean_rt_tgt, "kl": kl_conn}

    rng_np = onp.random.default_rng(seed + 1000)
    lr1 = optax.warmup_cosine_decay_schedule(0.0, 6e-4, min(20, max(1, steps_stage1 // 8)), max(steps_stage1, 2), 1e-4)
    opt1 = make_optimizer(params, lr1, hp=hp)
    ost1 = opt1.init(params)

    @jax.jit
    def step_s1(p, ost, imgs, tids, lbls, k_s, kl_w):
        (l, aux), g = jax.value_and_grad(beh_loss_fn, has_aux=True)(
            p, imgs, tids, lbls, k_s, np.array(1.0, np.float32), kl_w
        )
        u, ost = opt1.update(g, ost, p)
        return optax.apply_updates(p, u), ost, l, aux

    t0 = time.time()
    key = jax.random.PRNGKey(seed + 1)
    hist: List[Dict[str, float]] = []
    print(f"\n[{arm_name}] Stage 1 Behavioral Stream ({steps_stage1} steps, atlas={atlas_mode}, reset={reset_each_trial})...", flush=True)
    for s in range(steps_stage1):
        kl_w = np.array(5e-5 * min(1.0, (s + 1.0) / max(10.0, 0.5 * steps_stage1)), dtype=np.float32)
        b = make_ds000116_stream_batch(rng_np, B_beh, seq_len=L_seq, p_target=0.20, stim_mode="canonical")
        key, k_s = jax.random.split(key)
        params, ost1, l1, aux1 = step_s1(params, ost1, b["images_seq"], b["task_ids_seq"], b["labels_jax"], k_s, kl_w)
        if s % max(1, steps_stage1 // 4) == 0 or s == steps_stage1 - 1:
            print(
                f"  S1 {s:03d}: L={float(l1):.3f} Hit={float(aux1['hit']):.3f} FA={float(aux1['fa']):.3f} RT={float(aux1['rt']):.3f}s ({time.time()-t0:.1f}s)",
                flush=True,
            )
            hist.append({"stage": 1, "step": s, "loss": float(l1), "hit": float(aux1["hit"]), "fa": float(aux1["fa"])})

    if not use_neuro_loss or steps_stage2 <= 0:
        return params, hp, lags, {"history": hist, "s_new_final": 1.0}

    # Stage 2: Joint Behavior + 34-ch EEG P300 + Continuous 340s BOLD/FC Homotopy
    probe = make_ds000116_probe_stream("canonical")
    scheds = collect_ds000116_schedules(n_ens=2 if smoke else 4, dt_bold_s=0.10)
    sched_j = jax.device_put(onp.stack([s["sched"] for s in scheds], axis=0))
    blk_j = jax.device_put(onp.stack([s["blk"] for s in scheds], axis=0))
    X_j = jax.device_put(onp.stack([s["X"] for s in scheds], axis=0))
    noise_j = jax.device_put(
        onp.stack([_make_ou_noise(scheds[i]["sched"].shape[0], hp.mhsa.n_regions, 0.10, 11600 + i) for i in range(len(scheds))], axis=0)
    )

    def _neuro_loss_fn(p: VisualSearchParams, s_new_val):
        cond_d, rest_d, tonic_d, c_eff, erp_t, erp_s, mean_y = _extract_probe_drives_and_eeg(
            p, hp, st_proto, lags, probe, gain_34, s_new_val, reset_each_trial=reset_each_trial
        )
        erp_diff = erp_t - erp_s  # (34, 60)
        p300_sim = np.mean(erp_diff[:, 30:50], axis=1)
        eeg_topo_cos = _vec_cosine(p300_sim, train_p300_j)
        pz_cos = _vec_cosine(erp_diff[pz_i, 15:60], train_erp_diff_j[pz_i, 25:70])
        cz_cos = _vec_cosine(erp_diff[cz_i, 15:60], train_erp_diff_j[cz_i, 25:70])
        eeg_loss = (1.0 - eeg_topo_cos) + 0.5 * (1.0 - 0.5 * (pz_cos + cz_cos))

        # Single-run OU-driven FC + noise-free expected GLM contrast across 340s schedule
        deg_f = 1e-3 if atlas_mode == "schaefer100" else 1.0
        sim_fc = jax.vmap(
            lambda sc, bl, ns: simulate_continuous_run_bold(
                cond_d, sc, rest_d, ns, 0.10, 2.0, P_out_j,
                F_filter=F_dct_j, X_glm=None, warmup_steps=80, c_eff_76=c_eff,
                block_schedule_idx=bl, tonic_drives_76=tonic_d, drive_tau_s=1.2,
                resolvent_order=3, g_sar=0.58, deg_floor=deg_f,
            )
        )(sched_j, blk_j, noise_j)
        sim_glm = simulate_continuous_run_bold(
            cond_d, sched_j[0], rest_d, None, 0.10, 2.0, P_out_j,
            F_filter=F_dct_j, X_glm=X_j[0], warmup_steps=80, c_eff_76=c_eff,
            block_schedule_idx=blk_j[0], tonic_drives_76=tonic_d, drive_tau_s=1.2,
            resolvent_order=3, g_sar=0.58, deg_floor=deg_f,
        )
        fc_sim = np.mean(sim_fc["fc_100"], axis=0)
        glm_ts = sim_glm["glm_betas_100"][:, 1]

        fc_corr = _flat_triu_corr(fc_sim, train_fc_j, tri)
        fc_loss = (1.0 - fc_corr) + 0.4 * np.mean((fc_sim[tri] - train_fc_j[tri]) ** 2)
        glm_nv = masked_vec_cosine(glm_ts, train_ts_j, nonvis_idx_j)
        glm_all = _vec_cosine(glm_ts, train_ts_j)
        glm_loss = 1.0 - (0.65 * glm_nv + 0.35 * glm_all)

        met_pen = 0.02 * mean_y + 0.15 * np.maximum(np.mean(sim_fc["r1_frac"]) - 0.45, 0.0)
        tot_n = 2.2 * eeg_loss + 2.5 * fc_loss + 2.2 * glm_loss + met_pen
        aux_n = {"eeg_r": eeg_topo_cos, "pz_r": pz_cos, "fc_r": fc_corr, "glm_nv": glm_nv, "glm_all": glm_all}
        return tot_n, aux_n

    ft_zero_116 = jax.tree_util.tree_map(lambda _: False, params)._replace(
        head_answer_w=True, head_answer_b=True
    )
    lr2 = optax.warmup_cosine_decay_schedule(0.0, 1.8e-4, min(15, max(1, steps_stage2 // 6)), max(steps_stage2, 2), 4e-5)
    opt2 = optax.chain(
        optax.masked(optax.set_to_zero(), ft_zero_116),
        make_optimizer(params, lr2, hp=hp),
    )
    ost2 = opt2.init(params)

    @jax.jit
    def step_s2(p, ost, imgs, tids, lbls, k_s, s_new_val, w_n):
        (lb, aux_b), gb = jax.value_and_grad(
            lambda pm: beh_loss_fn(pm, imgs, tids, lbls, k_s, s_new_val, np.array(5e-5, dtype=np.float32)),
            has_aux=True,
        )(p)
        (ln, aux_n), gn = jax.value_and_grad(_neuro_loss_fn, has_aux=True)(p, s_new_val)
        gn_norm = np.sqrt(sum(np.sum(np.square(x)) for x in jax.tree_util.tree_leaves(gn)) + 1e-12)
        gn_scale = np.minimum(1.0, 1.5 / gn_norm)
        g = jax.tree_util.tree_map(lambda a, b: a + (w_n * gn_scale) * b, gb, gn)
        u, ost = opt2.update(g, ost, p)
        return optax.apply_updates(p, u), ost, lb + w_n * ln, {**aux_b, **aux_n}

    print(f"[{arm_name}] Stage 2 Multimodal EEG+BOLD Homotopy ({steps_stage2} steps, s_new->{s_new_end})...", flush=True)
    for s in range(steps_stage2):
        prog = float(s) / max(1, steps_stage2 - 1)
        s_new_val = np.array(1.0 + (s_new_end - 1.0) * min(1.0, prog / 0.70), dtype=np.float32)
        w_n = np.array(min(1.0, (s + 1.0) / max(10.0, 0.35 * steps_stage2)), dtype=np.float32)
        b = make_ds000116_stream_batch(rng_np, B_beh, seq_len=L_seq, p_target=0.20, stim_mode="canonical")
        key, k_s = jax.random.split(key)
        params, ost2, l2, aux2 = step_s2(params, ost2, b["images_seq"], b["task_ids_seq"], b["labels_jax"], k_s, s_new_val, w_n)
        if s % max(1, steps_stage2 // 4) == 0 or s == steps_stage2 - 1:
            print(
                f"  S2 {s:03d}: L={float(l2):.3f} Hit={float(aux2['hit']):.3f} FA={float(aux2['fa']):.3f} "
                f"EEG={float(aux2['eeg_r']):+.3f} PZ={float(aux2['pz_r']):+.3f} FC={float(aux2['fc_r']):+.3f} NV={float(aux2['glm_nv']):+.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
            hist.append({"stage": 2, "step": s, "loss": float(l2), "eeg_r": float(aux2["eeg_r"]), "fc_r": float(aux2["fc_r"]), "glm_nv": float(aux2["glm_nv"])})

    return params, hp, lags, {"history": hist, "s_new_final": s_new_end}


def evaluate_ds000116_arm(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    lags: Optional[jax.Array],
    s_new_val: float = 0.20,
    reset_each_trial: bool = False,
    stim_mode: str = "canonical",
    dipole_mode: str = "combined",
    bold_mode: str = "metabolic",
    eval_episodes: int = 32,
    seed: int = 777,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Evaluate trained oddball model strictly against Held-Out Test targets (beh, EEG, BOLD/FC)."""
    emp = onp.load(TARGETS_116_NPZ)
    roi_labels = [str(x) for x in emp["roi_labels_100"]]
    maps = build_schaefer100_mappings(roi_labels)
    ch_names = [str(x) for x in emp["eeg_ch_names_34"]]
    ch_xyz = onp.asarray(emp["eeg_ch_xyz_34"], dtype=onp.float32)

    if getattr(hp, "atlas_mode", "cocomac76") == "schaefer100":
        P_out_j = jax.device_put(onp.eye(100, dtype=onp.float32))
        lf = build_schaefer100_eeg_leadfield(ch_xyz, common_avg_ref=True)
        c_100, l_100, _, _ = load_schaefer100_connectome(sym_deg_normalize=True)
        _, st_proto, _ = init_visual_search(hp, jax.random.PRNGKey(0), c_100, l_100)
    else:
        P_out_j = maps["P_homol_jax"]
        lf = build_custom_eeg_leadfield(ch_xyz, n_regions=76, common_avg_ref=True)
        c_76, l_76, _ = load_right_connectome(76)
        _, st_proto, _ = init_visual_search(hp, jax.random.PRNGKey(0), c_76, l_76)
    gain_34 = lf["gain_jax"]

    # 1. Held-out Behavioral + Preceding-Standard Train-Length Curve (EEG/Surprise/RT)
    rng_np = onp.random.default_rng(seed)
    L_eval = 24 if not smoke else 16
    B_eval = min(16, eval_episodes) if smoke else eval_episodes
    b_ev = make_ds000116_stream_batch(rng_np, B_eval, seq_len=L_eval, p_target=0.20, stim_mode=stim_mode, force_min_targets=2)
    roll_ev = make_stream_rollout(
        hp, post_blank_steps=40, deterministic_conn=True, return_traces=True, reset_each_trial=reset_each_trial
    )
    st_ev = make_fresh_state(st_proto, B_eval)
    logits_s, step_logits_s, _, surp_s, _, x_s, y_s = jax.jit(
        lambda p: roll_ev(p, st_ev, lags, b_ev["images_seq"], b_ev["task_ids_seq"], None, 1.0,
                          new_edge_scale_override=np.array(s_new_val, np.float32))
    )(params)

    dec_logits = _oddball_decision_logits(step_logits_s)
    probs_rt = jax.nn.softmax(step_logits_s[:, :, 8:44:3, :], axis=-1).reshape(-1, 12, 2)
    rt_all = onp.asarray(predict_differentiable_rt(probs_rt, t0_s=0.22, dt_fix_s=0.030, thresh=0.68, temp=0.08)).reshape(B_eval, L_eval)
    preds = onp.argmax(onp.asarray(dec_logits), axis=-1)
    lbls = b_ev["labels"]
    nps = b_ev["n_prev_std"]
    # Mean ||Delta M||_F across micro-steps & cortical regions per trial
    surp_trial = onp.mean(onp.sum(onp.asarray(surp_s), axis=-1), axis=(2, 3))  # (B, L)

    dip_ev = onp.asarray(_compute_eeg_dipole_from_mode(x_s, y_s, surp_s, dipole_mode))
    eeg_ev = onp.einsum("cn,blkn->blkc", lf["gain"], dip_ev)
    pre_iti_ev = onp.mean(eeg_ev[:, :, -5:, :], axis=2, keepdims=True)
    pre_base_ev = onp.concatenate([pre_iti_ev[:, :1], pre_iti_ev[:, :-1]], axis=1)
    eeg_ev = eeg_ev - pre_base_ev

    valid = onp.zeros_like(lbls, dtype=bool)
    valid[:, 2:] = True
    m_tgt = valid & (lbls == 1)
    m_std = valid & (lbls == 0)
    hit = float(onp.mean(preds[m_tgt] == 1))
    fa = float(onp.mean(preds[m_std] == 1))
    rt_tgt_m = float(onp.mean(rt_all[m_tgt]))

    pz_i, cz_i = ch_names.index("PZ"), ch_names.index("CZ")
    erp_tgt_mean = onp.mean(eeg_ev[m_tgt], axis=0).T  # (34, 60)
    erp_std_mean = onp.mean(eeg_ev[m_std], axis=0).T  # (34, 60)
    erp_diff_sim = erp_tgt_mean - erp_std_mean
    p300_topo_sim = onp.mean(erp_diff_sim[:, 30:50], axis=1)
    n1_topo_sim = onp.mean(erp_diff_sim[:, 11:17], axis=1)

    train_len_stats = {}
    for key_t, mask_t in [
        ("std_short", m_std & (nps <= 1)),
        ("std_long", m_std & (nps >= 3)),
        ("tgt_short", m_tgt & (nps >= 1) & (nps <= 2)),
        ("tgt_med", m_tgt & (nps >= 3) & (nps <= 4)),
        ("tgt_long", m_tgt & (nps >= 5)),
    ]:
        if int(onp.sum(mask_t)) >= 2:
            w_sub = onp.mean(eeg_ev[mask_t], axis=0).T - erp_std_mean
            train_len_stats[key_t] = {
                "n": int(onp.sum(mask_t)),
                "surprise": float(onp.mean(surp_trial[mask_t])),
                "rt_s": float(onp.mean(rt_all[mask_t])),
                "pz_p300": float(onp.mean(w_sub[pz_i, 30:50])),
                "cz_p300": float(onp.mean(w_sub[cz_i, 30:50])),
            }

    # 2. High-res Continuous 340s BOLD/FC Evaluation on Held-Out Test Targets
    probe = make_ds000116_probe_stream(stim_mode=stim_mode)
    cond_d, rest_d, tonic_d, c_eff, _, _, _ = _extract_probe_drives_and_eeg(
        params, hp, st_proto, lags, probe, gain_34, np.array(s_new_val, np.float32),
        reset_each_trial=reset_each_trial, dipole_mode=dipole_mode, bold_mode=bold_mode,
    )
    dt_b = 0.05
    scheds = collect_ds000116_schedules(n_ens=2 if smoke else 8, dt_bold_s=dt_b)
    F_dct_j = jax.device_put(emp["F_dct"].astype(onp.float32))
    F_pre_j = jax.device_put(emp["F_pre"].astype(onp.float32))
    fc_list, glm_q_list, glm_p_list, ts_list, r1_list, er_list = [], [], [], [], [], []
    deg_f = 1e-3 if getattr(hp, "atlas_mode", "cocomac76") == "schaefer100" else 1.0
    for i, sc in enumerate(scheds):
        ns_fc_j = jax.device_put(_make_ou_noise(sc["sched"].shape[0], hp.mhsa.n_regions, dt_b, 21600 + i, sigma_base=0.075))
        sim_fc = simulate_continuous_run_bold(
            cond_d, jax.device_put(sc["sched"]), rest_d, ns_fc_j, dt_b, 2.0, P_out_j,
            F_filter=F_dct_j, X_glm=None, warmup_steps=160,
            c_eff_76=c_eff, block_schedule_idx=jax.device_put(sc["blk"]),
            tonic_drives_76=tonic_d, drive_tau_s=1.2, resolvent_order=3, g_sar=0.58, deg_floor=deg_f,
        )
        fc_list.append(onp.asarray(sim_fc["fc_100"]))
        r1_list.append(float(sim_fc["r1_frac"]))
        er_list.append(float(sim_fc["eff_rank"]))

        ns_glm_j = jax.device_put(_make_ou_noise(sc["sched"].shape[0], hp.mhsa.n_regions, dt_b, 31600 + i, sigma_base=0.015))
        sim_r = simulate_continuous_run_bold(
            cond_d, jax.device_put(sc["sched"]), rest_d, ns_glm_j, dt_b, 2.0, P_out_j,
            F_filter=F_dct_j, X_glm=jax.device_put(sc["X"]), warmup_steps=160,
            c_eff_76=c_eff, block_schedule_idx=jax.device_put(sc["blk"]),
            tonic_drives_76=tonic_d, drive_tau_s=1.2, resolvent_order=3, g_sar=0.58, deg_floor=deg_f,
        )
        glm_q_list.append(onp.asarray(sim_r["glm_betas_100"][:, 1]))
        ts_list.append(onp.asarray(sim_r["bold_100_filt"]))
        sim_p = simulate_continuous_run_bold(
            cond_d, jax.device_put(sc["sched"]), rest_d, ns_glm_j, dt_b, 2.0, P_out_j,
            F_filter=F_pre_j, X_glm=jax.device_put(sc["X"]), warmup_steps=160,
            c_eff_76=c_eff, block_schedule_idx=jax.device_put(sc["blk"]),
            tonic_drives_76=tonic_d, drive_tau_s=1.2, resolvent_order=3, g_sar=0.58, deg_floor=deg_f,
        )
        glm_p_list.append(onp.asarray(sim_p["glm_betas_100"][:, 1]))

    fc_sim = onp.mean(fc_list, axis=0)
    glm_sim_q = onp.mean(glm_q_list, axis=0)
    glm_sim_p = onp.mean(glm_p_list, axis=0)
    tri = onp.triu_indices(100, k=1)
    test_fc = emp["test_fc_mean"]
    test_q = emp["test_glm_tgt_minus_std_quasiraw"]
    test_p = emp["test_glm_tgt_minus_std_preproc"]
    split_q = compute_split_glm_metrics(glm_sim_q, test_q, maps["groups"])
    split_p = compute_split_glm_metrics(glm_sim_p, test_p, maps["groups"])

    test_p300 = emp["test_p300_topo_34"]
    test_n1 = emp["test_n1_topo_34"]
    test_erp_diff = emp["test_erp_diff"]
    ts_trace_r_vis, ts_trace_r_nv = 0.0, 0.0
    if "test_ts_quasiraw" in emp:
        ts_emp_mean = onp.asarray(emp["test_ts_quasiraw"])
        ts_sim_mean = onp.mean(ts_list, axis=0)
        ts_trace_r_vis = _corr(onp.mean(ts_sim_mean[maps["groups"]["vis"]], axis=0), onp.mean(ts_emp_mean[maps["groups"]["vis"]], axis=0))
        ts_trace_r_nv = _corr(onp.mean(ts_sim_mean[maps["groups"]["exec_all"]], axis=0), onp.mean(ts_emp_mean[maps["groups"]["exec_all"]], axis=0))

    return {
        "behavior": {"tgt_hit": hit, "std_fa": fa, "d_prime": dprime_scalar(hit, fa), "tgt_rt_mean": rt_tgt_m},
        "train_length_curve": train_len_stats,
        "eeg": {
            "p300_topo_34_r": _corr(p300_topo_sim, test_p300),
            "n1_topo_34_r": _corr(n1_topo_sim, test_n1),
            "pz_diff_wave_r": _corr(erp_diff_sim[pz_i, 15:60], test_erp_diff[pz_i, 25:70]),
            "cz_diff_wave_r": _corr(erp_diff_sim[cz_i, 15:60], test_erp_diff[cz_i, 25:70]),
            "sim_p300_topo_34": p300_topo_sim.tolist(),
            "sim_erp_diff_34x60": erp_diff_sim.tolist(),
        },
        "fmri": {
            "test_fc_r": _corr(fc_sim[tri], test_fc[tri]),
            "r1_frac": float(onp.mean(r1_list)),
            "eff_rank": float(onp.mean(er_list)),
            "tgt_minus_std_quasiraw": split_q,
            "tgt_minus_std_preproc": split_p,
            "ts_trace_vis_r": ts_trace_r_vis,
            "ts_trace_exec_r": ts_trace_r_nv,
            "sim_glm_q_100": glm_sim_q.tolist(),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description="ds000116 Visual Oddball EEG+fMRI+RT harness")
    p.add_argument("--out-dir", type=str, default="runs/ds000116_proto")
    p.add_argument("--atlas", type=str, default="cocomac76", choices=["cocomac76", "schaefer100"])
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    prm, hp, lgs, info = fit_ds000116_arm("arm1_2_joint", atlas_mode=args.atlas, smoke=args.smoke)
    res = evaluate_ds000116_arm(prm, hp, lgs, smoke=args.smoke)
    save_checkpoint(os.path.join(args.out_dir, "checkpoint.pkl"), prm, hp, lgs, extra=info)
    with open(os.path.join(args.out_dir, "eval.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "eeg"}, indent=2))
    print("EEG summary:", {k: v for k, v in res["eeg"].items() if not isinstance(v, list)})


if __name__ == "__main__":
    main()
