#!/usr/bin/env python3
"""Fitting & evaluation harness for OpenNeuro ds000148 (Figural 2-Back with 1-Back Lures).

Tests whether CT-MHSA fast associative weights M + PFCDL alternating temporal phase slots
(slot = t % 2) retrieve exact 2-back figure matches while rejecting high-familiarity 1-back
lures across luminance-equated geometric figures (zero visual-load confound in BOLD).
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

from vbjax.app.visual_search.data import IMAGE_SIZE
from vbjax.app.visual_search.empirical_bridge import (
    build_schaefer100_mappings,
    compute_split_glm_metrics,
    masked_vec_cosine,
    simulate_continuous_run_bold,
    spm_hrf_np,
)
from vbjax.app.visual_search.fit_ds000116 import dprime_scalar
from vbjax.app.visual_search.forward_monitors import compute_bold_drive
from vbjax.app.visual_search.model import (
    VisualSearchHyperparameters,
    VisualSearchParams,
    _get_bilateral_anchors,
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
TARGETS_148_NPZ = os.path.join(DATA_ROOT, "ds000148_targets.npz")
TARGETS_148_JSON = os.path.join(DATA_ROOT, "ds000148_targets_summary.json")


def _make_luminance_equated_figures() -> onp.ndarray:
    """Build 8 distinct 20x20 geometric silhouettes with strictly equal pixel-sum energy (100.0)."""
    sz = 20
    figs = onp.zeros((8, sz, sz), dtype=onp.float32)
    yy, xx = onp.ogrid[:sz, :sz]
    c = 9.5

    # 0: Hollow Square Frame
    figs[0] = ((yy <= 2) | (yy >= 17) | (xx <= 2) | (xx >= 17)).astype(onp.float32)
    # 1: Plus Cross
    figs[1] = (((onp.abs(yy - c) <= 1.8) & (xx >= 2) & (xx <= 17)) | ((onp.abs(xx - c) <= 1.8) & (yy >= 2) & (yy <= 17))).astype(onp.float32)
    # 2: X Cross
    figs[2] = (((onp.abs(yy - xx) <= 1.8) | (onp.abs(yy + xx - 19.0) <= 1.8)) & (yy >= 1) & (yy <= 18) & (xx >= 1) & (xx <= 18)).astype(onp.float32)
    # 3: Diamond Ring
    manh = onp.abs(yy - c) + onp.abs(xx - c)
    figs[3] = ((manh >= 5.5) & (manh <= 9.2)).astype(onp.float32)
    # 4: Upright Triangle
    half_w = (yy - 1.5) * (8.5 / 16.5)
    figs[4] = ((yy >= 2) & (yy <= 17) & (onp.abs(xx - c) <= half_w)).astype(onp.float32)
    # 5: Circle Ring
    rad = onp.sqrt((yy - c) ** 2 + (xx - c) ** 2)
    figs[5] = ((rad >= 5.0) & (rad <= 8.5)).astype(onp.float32)
    # 6: H-Frame
    figs[6] = (((xx <= 4) | (xx >= 15) | (onp.abs(yy - c) <= 1.6)) & (yy >= 2) & (yy <= 17) & (xx >= 2) & (xx <= 17)).astype(onp.float32)
    # 7: Horizontal Stripes (=)
    figs[7] = (((yy <= 3) | ((yy >= 8) & (yy <= 11)) | (yy >= 16)) & (xx >= 2) & (xx <= 17)).astype(onp.float32)

    for i in range(8):
        s = float(onp.sum(figs[i]))
        assert s > 10.0, f"Figure {i} too small"
        figs[i] = figs[i] * (100.0 / s)
    return figs


FIGURES_8_EQUATED = _make_luminance_equated_figures()


def make_ds000148_stream_batch(
    rng: onp.random.Generator,
    batch_size: int,
    seq_len: int = 16,
    base_rate_mode: str = "balanced_train",
    slot_mode: str = "pfc_2slot",
) -> Dict[str, Any]:
    """Generate (B, L_seq, 128, 128, 3) luminance-matched 2-back streams with 1-back lures.

    trial_types: 0 = Distractor, 1 = 2-Back Target (label=1 Press), 2 = 1-Back Lure (label=0 Withhold).
    """
    if base_rate_mode == "balanced_train":
        p_tgt, p_lure = 0.28, 0.26
    elif base_rate_mode == "empirical_eval":
        p_tgt, p_lure = 0.12, 0.14
    else:
        raise ValueError(f"Unknown base_rate_mode: {base_rate_mode!r}")

    if slot_mode not in ("pfc_2slot", "flat"):
        raise ValueError(f"Unknown slot_mode: {slot_mode!r}")

    imgs = onp.zeros((batch_size, seq_len, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=onp.float32)
    tids = onp.zeros((batch_size, seq_len), dtype=onp.int32)
    labels = onp.zeros((batch_size, seq_len), dtype=onp.int32)
    trial_types = onp.zeros((batch_size, seq_len), dtype=onp.int32)
    fig_ids = onp.zeros((batch_size, seq_len), dtype=onp.int32)

    y0 = IMAGE_SIZE // 2 - 10
    x0 = IMAGE_SIZE // 2 - 10

    for b in range(batch_size):
        f0 = int(rng.integers(0, 8))
        f1 = int(rng.choice([k for k in range(8) if k != f0]))
        seq_f = [f0, f1]
        seq_tt = [0, 0]
        for t in range(2, seq_len):
            u = float(rng.random())
            f_prev1 = seq_f[t - 1]
            f_prev2 = seq_f[t - 2]
            if u < p_tgt and f_prev2 != f_prev1:
                f_cur, tt_cur = f_prev2, 1
            elif u < p_tgt + p_lure and f_prev1 != f_prev2:
                f_cur, tt_cur = f_prev1, 2
            else:
                pool = [k for k in range(8) if k != f_prev1 and k != f_prev2]
                f_cur, tt_cur = int(rng.choice(pool)), 0
            seq_f.append(f_cur)
            seq_tt.append(tt_cur)

        for t in range(seq_len):
            f_cur = seq_f[t]
            fig_ids[b, t] = f_cur
            trial_types[b, t] = seq_tt[t]
            labels[b, t] = 1 if seq_tt[t] == 1 else 0
            tids[b, t] = (t % 2) if slot_mode == "pfc_2slot" else 0
            patch_g = (0.85 * FIGURES_8_EQUATED[f_cur])[:, :, None]
            imgs[b, t, y0 : y0 + 20, x0 : x0 + 20, :] = patch_g

    return {
        "images_seq": jax.device_put(imgs),
        "task_ids_seq": jax.device_put(tids),
        "labels": labels,
        "labels_jax": jax.device_put(labels),
        "trial_types": trial_types,
        "fig_ids": fig_ids,
    }


def collect_ds000148_schedules(
    n_ens: int = 8,
    dt_bold_s: float = 0.05,
    n_vols: int = 262,
    tr_s: float = 1.8,
) -> List[Dict[str, Any]]:
    """Build exact 471.6s event schedules & 3-condition HRF regressors from ds000148 events."""
    ev_dir = os.path.join(DATA_ROOT, "top5_tasks/ds000148/bids_events_all")
    paths = sorted(glob.glob(os.path.join(ev_dir, "*_task-figure2backwith1backlures_run-01_events.tsv")))
    if not paths:
        raise FileNotFoundError(f"No ds000148 events.tsv found in {ev_dir}")

    total_s = n_vols * tr_s
    n_steps = int(round(total_s / dt_bold_s))
    t_steps = onp.arange(n_steps, dtype=onp.float64) * dt_bold_s
    dt_hrf = 0.05
    step_hrf = int(round(tr_s / dt_hrf))
    t_h = onp.arange(int(round(total_s / dt_hrf)), dtype=onp.float64) * dt_hrf
    hrf = spm_hrf_np(dt_hrf)

    out: List[Dict[str, Any]] = []
    for p in paths[:n_ens]:
        with open(p, "r", encoding="utf-8") as f:
            erows = list(csv.DictReader(f, delimiter="\t"))
        sched = onp.full((n_steps,), -1, dtype=onp.int32)
        blk = onp.full((n_steps,), -1, dtype=onp.int32)
        c_tgt = onp.zeros((len(t_h),), dtype=onp.float32)
        c_lure = onp.zeros((len(t_h),), dtype=onp.float32)
        c_dist = onp.zeros((len(t_h),), dtype=onp.float32)
        onsets = []
        for row in erows:
            on = float(row["onset"])
            dur = float(row["duration"])
            if on >= total_s:
                continue
            onsets.append(on)
            tt = row["trial_type"].strip().lower()
            m_b = (t_steps >= on) & (t_steps < on + dur)
            m_h = (t_h >= on) & (t_h < on + dur)
            if tt.startswith("target"):
                sched[m_b] = 1
                c_tgt[m_h] = 1.0
            elif tt.startswith("lure"):
                sched[m_b] = 2
                c_lure[m_h] = 1.0
            elif tt.startswith("distractor"):
                sched[m_b] = 0
                c_dist[m_h] = 1.0
        if onsets:
            blk[(t_steps >= onsets[0]) & (t_steps < min(total_s, onsets[-1] + 2.0))] = 0
        xt = onp.convolve(c_tgt, hrf)[: len(t_h)][::step_hrf]
        xl = onp.convolve(c_lure, hrf)[: len(t_h)][::step_hrf]
        xd = onp.convolve(c_dist, hrf)[: len(t_h)][::step_hrf]
        X = onp.column_stack([xt, xl, xd]).astype(onp.float32)
        out.append({"path": p, "sched": sched, "blk": blk, "X": X})
    return out


def build_ds000148_hp(
    atlas_mode: str = "cocomac76",
    prior_new_mean: Optional[float] = None,
    cortical_noise_std: float = 0.03,
    timescale_mode: str = "hierarchical",
    use_topdown_gain: bool = True,
) -> VisualSearchHyperparameters:
    pnm = -6.5 if prior_new_mean is None else prior_new_mean
    n_reg = 100 if atlas_mode == "schaefer100" else 76
    return default_visual_search_hp(
        n_regions=n_reg,
        n_tasks=2,
        n_classes=2,
        dt=10.0,
        v_c=10.0,
        lam=0.28,
        steps_per_token=6,
        prior_anat_std=0.35,
        prior_new_mean=pnm,
        bilateral_mode=True,
        symmetric_motor=True,
        use_periph_radial=True,
        use_topdown_gain=use_topdown_gain,
        timescale_mode=timescale_mode,
        allow_new_pos_edges=True,
        atlas_mode=atlas_mode,
        cortical_noise_std=cortical_noise_std,
    )


def _anchor_indices(hp: VisualSearchHyperparameters) -> onp.ndarray:
    anc = _get_bilateral_anchors(hp)
    keys = ("r_v1", "l_v1", "r_tci", "l_tci", "r_pcip", "l_pcip", "r_pfc", "l_pfc", "r_cca", "l_cca")
    return onp.asarray([anc[k] for k in keys], dtype=onp.int32)


def init_nback_comparator(
    key: jax.Array, steps_per_token: int, n_anchors: int = 10, n_heads: int = 2, d_hid: int = 32
) -> Dict[str, jax.Array]:
    """Initialize 2-layer cortical working-memory match/mismatch comparator readout."""
    n_feat = steps_per_token * n_anchors * (n_heads + 1) + 2
    k1, k2 = jax.random.split(key)
    return {
        "cw1": jax.random.normal(k1, (n_feat, d_hid), dtype=np.float32) * 0.08,
        "cb1": np.zeros((d_hid,), dtype=np.float32),
        "cw2": jax.random.normal(k2, (d_hid, 2), dtype=np.float32) * 0.08,
        "cb2": np.zeros((2,), dtype=np.float32),
    }


def apply_nback_comparator(
    comp: Dict[str, jax.Array],
    logits_s: jax.Array,
    surp_s: jax.Array,
    y_s: jax.Array,
    idx: jax.Array,
) -> jax.Array:
    """Decode 2-back match vs 1-back lure/distractor from cortical surprise + retrieval amplitude."""
    b_sz, l_m2 = logits_s.shape[0], logits_s.shape[1] - 2
    s_anc = np.take(surp_s[:, 2:], idx, axis=3).reshape(b_sz, l_m2, -1)
    y_anc = np.sqrt(np.mean(np.take(y_s[:, 2:], idx, axis=3) ** 2, axis=-1) + 1e-8).reshape(b_sz, l_m2, -1)
    feats = np.concatenate([s_anc, y_anc, logits_s[:, 2:, :]], axis=-1)
    h = jax.nn.relu(feats @ comp["cw1"] + comp["cb1"])
    return h @ comp["cw2"] + comp["cb2"]


def _nback_readout_logits(step_logits_s: jax.Array, logits_s: jax.Array) -> jax.Array:
    """Combine mid-retrieval (steps 2..5, dominated by M_prev) and end-trial (step 7) logits."""
    return 0.55 * np.mean(step_logits_s[:, 2:, 2:6, :], axis=2) + 0.45 * logits_s[:, 2:, :]


def _make_148_probe_stream(slot_mode: str = "pfc_2slot") -> Dict[str, Any]:
    rng = onp.random.default_rng(14801)
    b = make_ds000148_stream_batch(rng, 10, seq_len=16, base_rate_mode="balanced_train", slot_mode=slot_mode)
    tt = b["trial_types"]
    valid = onp.zeros_like(tt, dtype=bool)
    valid[:, 2:] = True
    masks = onp.stack(
        [valid & (tt == 0), valid & (tt == 1), valid & (tt == 2)], axis=0
    ).astype(onp.float32)  # (3, B, L)
    return {**b, "cond_masks_jax": jax.device_put(masks)}


def _masked_pearson(a: jax.Array, b: jax.Array, idx: jax.Array) -> jax.Array:
    va = a[idx] - np.mean(a[idx])
    vb = b[idx] - np.mean(b[idx])
    return np.sum(va * vb) / (np.sqrt(np.sum(va * va) + 1e-8) * np.sqrt(np.sum(vb * vb) + 1e-8))


def _evoked_148_bold_drive(x_mat: jax.Array, y_mat: jax.Array, surp_mat: jax.Array) -> jax.Array:
    """Compute evoked + synaptic-updating BOLD drive across micro-steps."""
    d_inv = 1.0 / np.sqrt(float(y_mat.shape[-1]))
    dx = 0.30 * np.sqrt(np.sum(x_mat * x_mat, axis=-1) + 1e-8) * d_inv
    dy = 0.55 * np.sqrt(np.sum(y_mat * y_mat, axis=-1) + 1e-8) * d_inv
    ds = 9.0 * np.sum(surp_mat, axis=-1)
    return 1.15 * np.tanh(dx + dy + ds)


def _extract_148_probe_drives(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    st_proto: Any,
    lags: Optional[jax.Array],
    probe: Dict[str, Any],
    new_edge_scale: jax.Array,
    reset_each_trial: bool = False,
    cue_scale: Any = 1.0,
    noise_key: Optional[jax.Array] = None,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return (cond_drives(3,N), rest_d(N), tonic_d(1,N), c_eff, mean_abs_y)."""
    N = hp.mhsa.n_regions
    B = int(probe["images_seq"].shape[0])
    roll_tr = make_stream_rollout(
        hp, post_blank_steps=0, deterministic_conn=True, return_traces=True, reset_each_trial=reset_each_trial
    )
    st_b = make_fresh_state(st_proto, B)

    @jax.checkpoint
    def _run(p):
        _, _, _, surp_s, _, x_s, y_s = roll_tr(
            p, st_b, lags, probe["images_seq"], probe["task_ids_seq"], noise_key,
            cue_scale=cue_scale, new_edge_scale_override=new_edge_scale,
        )
        return x_s, y_s, surp_s

    x_s, y_s, surp_s = _run(params)  # (B, L, K, N, D)
    d_trial = jax.vmap(
        jax.vmap(lambda x, y, s: np.mean(_evoked_148_bold_drive(x, y, s), axis=0))
    )(x_s, y_s, surp_s)  # (B, L, N)
    cm = probe["cond_masks_jax"]
    cond_drives = np.sum(cm[:, :, :, None] * d_trial[None, :, :, :], axis=(1, 2)) / np.maximum(
        np.sum(cm, axis=(1, 2)), 1e-6
    )[:, None]

    c_eff_b, _ = sample_connectome(params, hp, None, 1, deterministic=True, new_edge_scale_override=new_edge_scale)
    blank_seq = np.zeros((1, 2, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
    blank_t0 = np.zeros((1, 2), dtype=np.int32)
    st_1 = make_fresh_state(st_proto, 1)
    _, _, _, sr_r, _, xr_r, yr_r = roll_tr(
        params, st_1, lags, blank_seq, blank_t0, None, cue_scale=0.0, new_edge_scale_override=new_edge_scale
    )
    _, _, _, sr_t, _, xr_t, yr_t = roll_tr(
        params, st_1, lags, blank_seq, blank_t0, None, cue_scale=0.65 * cue_scale, new_edge_scale_override=new_edge_scale
    )
    rest_d = np.mean(_evoked_148_bold_drive(xr_r[0, 1], yr_r[0, 1], sr_r[0, 1]), axis=0)
    tonic_d = np.mean(_evoked_148_bold_drive(xr_t[0, 1], yr_t[0, 1], sr_t[0, 1]), axis=0)[None, :]
    return cond_drives, rest_d, tonic_d, c_eff_b[0], np.mean(np.abs(y_s))


def fit_ds000148_arm(
    arm_name: str,
    atlas_mode: str = "cocomac76",
    slot_mode: str = "pfc_2slot",
    timescale_mode: str = "hierarchical",
    use_topdown_gain: bool = True,
    reset_each_trial: bool = False,
    use_neuro_loss: bool = True,
    s_new_end: float = 0.20,
    steps_stage1: int = 300,
    steps_stage2: int = 120,
    seed: int = 148,
    smoke: bool = False,
) -> Tuple[VisualSearchParams, VisualSearchHyperparameters, Optional[jax.Array], Dict[str, Any]]:
    """Train one ds000148 Figural 2-Back arm strictly on Train cohort targets."""
    if smoke:
        steps_stage1 = min(steps_stage1, 170)
        steps_stage2 = min(steps_stage2, 20)

    emp = onp.load(TARGETS_148_NPZ)
    roi_labels = [str(x) for x in emp["roi_labels_100"]]
    maps = build_schaefer100_mappings(roi_labels)

    hp = build_ds000148_hp(
        atlas_mode=atlas_mode, timescale_mode=timescale_mode, use_topdown_gain=use_topdown_gain
    )
    if atlas_mode == "schaefer100":
        c_init, l_init, _, _ = load_schaefer100_connectome(sym_deg_normalize=True)
        P_out_j = jax.device_put(onp.eye(100, dtype=onp.float32))
    else:
        c_init, l_init, _ = load_right_connectome(76)
        P_out_j = maps["P_homol_jax"]

    params, st_proto, lags = init_visual_search(hp, jax.random.PRNGKey(seed), c_init, l_init)
    anc_idx_j = jax.device_put(_anchor_indices(hp))
    comp = init_nback_comparator(
        jax.random.PRNGKey(seed + 77), hp.mhsa.steps_per_token, n_anchors=int(len(anc_idx_j)), n_heads=hp.mhsa.n_heads
    )
    F_dct_j = jax.device_put(emp["F_dct"].astype(onp.float32))
    train_fc_j = jax.device_put(emp["train_fc_mean"].astype(onp.float32))
    train_td_j = jax.device_put(emp["train_glm_tgt_minus_dist_quasiraw"].astype(onp.float32))
    train_ld_j = jax.device_put(emp["train_glm_lure_minus_dist_quasiraw"].astype(onp.float32))
    nonvis_idx_j = jax.device_put(onp.asarray(maps["groups"]["nonvis"], dtype=onp.int32))
    exec_idx_j = jax.device_put(onp.asarray(maps["groups"]["exec_all"], dtype=onp.int32))
    tri = onp.triu_indices(100, k=1)

    B_beh, L_seq = (8, 12) if smoke else (16, 16)
    st_beh = make_fresh_state(st_proto, B_beh)
    roll_beh = make_stream_rollout(
        hp, post_blank_steps=0, deterministic_conn=False, return_traces=True, reset_each_trial=reset_each_trial
    )

    @jax.checkpoint
    def _roll_ckpt(p, imgs_s, tids_s, k_step, s_new_val):
        return roll_beh(
            p, st_beh, lags, imgs_s, tids_s, k_step, cue_scale=1.0, new_edge_scale_override=s_new_val
        )

    def beh_loss_fn(p: VisualSearchParams, comp_p: Dict[str, jax.Array], imgs_s, tids_s, lbls_s, ttypes_s, k_step, s_new_val, kl_w: jax.Array):
        logits_s, _, _, surp_s, kl_conn, _, y_s = _roll_ckpt(p, imgs_s, tids_s, k_step, s_new_val)
        dec_logits = apply_nback_comparator(comp_p, logits_s, surp_s, y_s, anc_idx_j)  # (B, L-2, 2)
        oh = jax.nn.one_hot(lbls_s[:, 2:], 2)
        tt = ttypes_s[:, 2:]
        w = np.where(tt == 1, 1.8, np.where(tt == 2, 1.6, 1.0))
        ce = optax.softmax_cross_entropy(dec_logits, oh) * w
        cls_loss = np.sum(ce) / (np.sum(w) + 1e-6)

        pred = np.argmax(dec_logits, axis=-1) == 1
        m_t, m_l, m_d = tt == 1, tt == 2, tt == 0
        hit = np.sum(pred & m_t) / np.maximum(np.sum(m_t), 1)
        lfa = np.sum(pred & m_l) / np.maximum(np.sum(m_l), 1)
        dfa = np.sum(pred & m_d) / np.maximum(np.sum(m_d), 1)
        return cls_loss + kl_w * kl_conn + 0.03 * np.mean(np.abs(y_s)), {"cls": cls_loss, "hit": hit, "lfa": lfa, "dfa": dfa}

    rng_np = onp.random.default_rng(seed + 1000)
    lr1 = optax.cosine_decay_schedule(1.0e-3, max(steps_stage1, 2), 0.35)
    opt1 = make_optimizer(params, lr1, hp=hp)
    ost1 = opt1.init(params)
    opt1_c = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr1))
    ost1_c = opt1_c.init(comp)

    @jax.jit
    def step_s1(p, ost, comp_p, ost_c, imgs, tids, lbls, tts, k_s, kl_w):
        (l, aux), (g_p, g_c) = jax.value_and_grad(beh_loss_fn, argnums=(0, 1), has_aux=True)(
            p, comp_p, imgs, tids, lbls, tts, k_s, np.array(1.0, np.float32), kl_w
        )
        u, ost = opt1.update(g_p, ost, p)
        u_c, ost_c = opt1_c.update(g_c, ost_c, comp_p)
        return optax.apply_updates(p, u), ost, optax.apply_updates(comp_p, u_c), ost_c, l, aux

    t0 = time.time()
    key = jax.random.PRNGKey(seed + 1)
    hist: List[Dict[str, float]] = []
    print(f"\n[{arm_name}] Stage 1 2-Back Stream ({steps_stage1} steps, atlas={atlas_mode}, slot={slot_mode}, ts={timescale_mode}, reset={reset_each_trial})...", flush=True)
    for s in range(steps_stage1):
        kl_w = np.array(1e-4, dtype=np.float32)
        b = make_ds000148_stream_batch(rng_np, B_beh, seq_len=L_seq, base_rate_mode="balanced_train", slot_mode=slot_mode)
        key, k_s = jax.random.split(key)
        params, ost1, comp, ost1_c, l1, aux1 = step_s1(
            params, ost1, comp, ost1_c, b["images_seq"], b["task_ids_seq"], b["labels_jax"], jax.device_put(b["trial_types"]), k_s, kl_w
        )
        if s % max(1, steps_stage1 // 4) == 0 or s == steps_stage1 - 1:
            print(
                f"  S1 {s:03d}: L={float(l1):.3f} Hit={float(aux1['hit']):.3f} LureFA={float(aux1['lfa']):.3f} DistFA={float(aux1['dfa']):.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
            hist.append({"stage": 1, "step": s, "loss": float(l1), "hit": float(aux1["hit"]), "lfa": float(aux1["lfa"])})

    if not use_neuro_loss or steps_stage2 <= 0:
        comp_np = {k: onp.asarray(v) for k, v in jax.device_get(comp).items()}
        return params, hp, lags, {"history": hist, "s_new_final": 1.0, "comp_params": comp_np}

    probe = _make_148_probe_stream(slot_mode=slot_mode)
    scheds = collect_ds000148_schedules(n_ens=2 if smoke else 4, dt_bold_s=0.10)
    sched_j = jax.device_put(onp.stack([s["sched"] for s in scheds], axis=0))
    blk_j = jax.device_put(onp.stack([s["blk"] for s in scheds], axis=0))
    X_j = jax.device_put(onp.stack([s["X"] for s in scheds], axis=0))
    noise_j = jax.device_put(
        onp.stack([_make_ou_noise(scheds[i]["sched"].shape[0], hp.mhsa.n_regions, 0.10, 14800 + i) for i in range(len(scheds))], axis=0)
    )

    def _neuro_loss_fn(p: VisualSearchParams, s_new_val):
        cond_d, rest_d, tonic_d, c_eff, mean_y = _extract_148_probe_drives(
            p, hp, st_proto, lags, probe, s_new_val, reset_each_trial=reset_each_trial
        )
        deg_f = 1e-3 if atlas_mode == "schaefer100" else 1.0
        sim_fc = jax.vmap(
            lambda sc, bl, ns: simulate_continuous_run_bold(
                cond_d, sc, rest_d, ns, 0.10, 1.8, P_out_j,
                F_filter=F_dct_j, X_glm=None, warmup_steps=80, c_eff_76=c_eff,
                block_schedule_idx=bl, tonic_drives_76=tonic_d, drive_tau_s=1.5,
                resolvent_order=3, g_sar=0.58, deg_floor=deg_f,
            )
        )(sched_j, blk_j, noise_j)
        sim_glm = simulate_continuous_run_bold(
            cond_d, sched_j[0], rest_d, None, 0.10, 1.8, P_out_j,
            F_filter=F_dct_j, X_glm=X_j[0], warmup_steps=80, c_eff_76=c_eff,
            block_schedule_idx=blk_j[0], tonic_drives_76=tonic_d, drive_tau_s=1.5,
            resolvent_order=3, g_sar=0.58, deg_floor=deg_f,
        )
        fc_sim = np.mean(sim_fc["fc_100"], axis=0)
        B_3 = sim_glm["glm_betas_100"]  # (100, 3) cols [tgt, lure, dist]
        glm_td = B_3[:, 0] - B_3[:, 2]
        glm_ld = B_3[:, 1] - B_3[:, 2]

        fc_corr = _flat_triu_corr(fc_sim, train_fc_j, tri)
        fc_loss = (1.0 - fc_corr) + 0.4 * np.mean((fc_sim[tri] - train_fc_j[tri]) ** 2)

        def _align(u: jax.Array, v: jax.Array, idx: jax.Array) -> jax.Array:
            return 0.70 * _masked_pearson(u, v, idx) + 0.30 * masked_vec_cosine(u, v, idx)

        td_nv_r = _masked_pearson(glm_td, train_td_j, nonvis_idx_j)
        ld_nv_r = _masked_pearson(glm_ld, train_ld_j, nonvis_idx_j)
        glm_loss = 0.5 * (
            1.0 - 0.6 * _align(glm_td, train_td_j, nonvis_idx_j) - 0.4 * _align(glm_td, train_td_j, exec_idx_j)
        ) + 0.5 * (
            1.0 - 0.6 * _align(glm_ld, train_ld_j, nonvis_idx_j) - 0.4 * _align(glm_ld, train_ld_j, exec_idx_j)
        )

        met_pen = 0.20 * jax.nn.relu(mean_y - 0.10) + 0.80 * jax.nn.relu(np.mean(sim_fc["r1_frac"]) - 0.36)
        tot_n = 2.5 * fc_loss + 2.2 * glm_loss + met_pen
        aux_n = {"fc_r": fc_corr, "td_nv": td_nv_r, "ld_nv": ld_nv_r}
        return tot_n, aux_n

    ft_zero_148 = jax.tree_util.tree_map(lambda _: False, params)._replace(
        fovea_conv1_w=True, fovea_conv1_b=True, fovea_conv2_w=True, fovea_conv2_b=True,
        fovea_out_w=True, fovea_out_b=True, cue_fovea_w=True, cue_fovea_b=True,
        task_embed=True, head_answer_w=True, head_answer_b=True,
    )
    lr2 = optax.cosine_decay_schedule(1.4e-4, max(steps_stage2, 2), 0.3)
    opt2 = optax.chain(
        optax.masked(optax.set_to_zero(), ft_zero_148),
        make_optimizer(params, lr2, hp=hp),
    )
    ost2 = opt2.init(params)
    opt2_c = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1.5e-4))
    ost2_c = opt2_c.init(comp)

    @jax.jit
    def step_s2(p, ost, comp_p, ost_c, imgs, tids, lbls, tts, k_s, s_new_val, w_n):
        (lb, aux_b), (gb, gb_c) = jax.value_and_grad(
            lambda pm, cp: beh_loss_fn(pm, cp, imgs, tids, lbls, tts, k_s, s_new_val, np.array(1e-4, dtype=np.float32)),
            argnums=(0, 1),
            has_aux=True,
        )(p, comp_p)
        (ln, aux_n), gn = jax.value_and_grad(_neuro_loss_fn, has_aux=True)(p, s_new_val)
        gn_norm = np.sqrt(sum(np.sum(np.square(x)) for x in jax.tree_util.tree_leaves(gn)) + 1e-12)
        gn_scale = np.minimum(1.0, 1.2 / gn_norm)
        g = jax.tree_util.tree_map(lambda a, b: a + (w_n * gn_scale) * b, gb, gn)
        u, ost = opt2.update(g, ost, p)
        u_c, ost_c = opt2_c.update(gb_c, ost_c, comp_p)
        return optax.apply_updates(p, u), ost, optax.apply_updates(comp_p, u_c), ost_c, lb + w_n * ln, {**aux_b, **aux_n}

    print(f"[{arm_name}] Stage 2 2-Back fMRI Homotopy ({steps_stage2} steps, s_new->{s_new_end})...", flush=True)
    for s in range(steps_stage2):
        prog = float(s) / max(1, steps_stage2 - 1)
        s_new_val = np.array(1.0 + (s_new_end - 1.0) * min(1.0, prog / 0.70), dtype=np.float32)
        w_n = np.array(min(1.0, (s + 1.0) / max(10.0, 0.35 * steps_stage2)), dtype=np.float32)
        b = make_ds000148_stream_batch(rng_np, B_beh, seq_len=L_seq, base_rate_mode="balanced_train", slot_mode=slot_mode)
        key, k_s = jax.random.split(key)
        params, ost2, comp, ost2_c, l2, aux2 = step_s2(
            params, ost2, comp, ost2_c, b["images_seq"], b["task_ids_seq"], b["labels_jax"], jax.device_put(b["trial_types"]), k_s, s_new_val, w_n
        )
        if s % max(1, steps_stage2 // 4) == 0 or s == steps_stage2 - 1:
            print(
                f"  S2 {s:03d}: L={float(l2):.3f} Hit={float(aux2['hit']):.3f} LureFA={float(aux2['lfa']):.3f} "
                f"FC={float(aux2['fc_r']):+.3f} TD_nv={float(aux2['td_nv']):+.3f} LD_nv={float(aux2['ld_nv']):+.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
            hist.append({"stage": 2, "step": s, "loss": float(l2), "fc_r": float(aux2["fc_r"]), "td_nv": float(aux2["td_nv"]), "ld_nv": float(aux2["ld_nv"])})

    comp_np = {k: onp.asarray(v) for k, v in jax.device_get(comp).items()}
    return params, hp, lags, {"history": hist, "s_new_final": s_new_end, "comp_params": comp_np}


def evaluate_ds000148_arm(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    lags: Optional[jax.Array],
    s_new_val: float = 0.20,
    slot_mode: str = "pfc_2slot",
    reset_each_trial: bool = False,
    cue_scale: float = 1.0,
    cortical_noise_std: Optional[float] = None,
    comp_params: Optional[Dict[str, Any]] = None,
    eval_episodes: int = 32,
    eval_fmri: bool = True,
    seed: int = 888,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Evaluate trained 2-back model on Held-Out Test targets (exact 12%/14% empirical rates)."""
    emp = onp.load(TARGETS_148_NPZ)
    roi_labels = [str(x) for x in emp["roi_labels_100"]]
    maps = build_schaefer100_mappings(roi_labels)

    hp_ev = hp._replace(cortical_noise_std=cortical_noise_std) if cortical_noise_std is not None else hp
    if getattr(hp_ev, "atlas_mode", "cocomac76") == "schaefer100":
        P_out_j = jax.device_put(onp.eye(100, dtype=onp.float32))
        c_100, l_100, _, _ = load_schaefer100_connectome(sym_deg_normalize=True)
        _, st_proto, _ = init_visual_search(hp_ev, jax.random.PRNGKey(0), c_100, l_100)
    else:
        P_out_j = maps["P_homol_jax"]
        c_76, l_76, _ = load_right_connectome(76)
        _, st_proto, _ = init_visual_search(hp_ev, jax.random.PRNGKey(0), c_76, l_76)

    rng_np = onp.random.default_rng(seed)
    L_eval = 32 if not smoke else 16
    B_eval = min(16, eval_episodes) if smoke else eval_episodes
    b_ev = make_ds000148_stream_batch(rng_np, B_eval, seq_len=L_eval, base_rate_mode="empirical_eval", slot_mode=slot_mode)
    roll_ev = make_stream_rollout(
        hp_ev, post_blank_steps=0, deterministic_conn=True, return_traces=True, reset_each_trial=reset_each_trial
    )
    st_ev = make_fresh_state(st_proto, B_eval)
    k_ev = jax.random.PRNGKey(seed + 5) if float(hp_ev.cortical_noise_std) > 0.0 else None
    logits_s, step_logits_s, _, surp_s, _, _, y_s = jax.jit(
        lambda p: roll_ev(
            p, st_ev, lags, b_ev["images_seq"], b_ev["task_ids_seq"], k_ev,
            cue_scale=cue_scale, new_edge_scale_override=np.array(s_new_val, np.float32),
        )
    )(params)
    if comp_params is not None:
        comp_j = jax.tree.map(lambda a: jax.device_put(onp.asarray(a, dtype=onp.float32)), comp_params)
        anc_idx_j = jax.device_put(_anchor_indices(hp_ev))
        dec_logits = onp.asarray(apply_nback_comparator(comp_j, logits_s, surp_s, y_s, anc_idx_j))
    else:
        dec_logits = onp.asarray(_nback_readout_logits(step_logits_s, logits_s))
    preds = onp.argmax(dec_logits, axis=-1) == 1
    tt = b_ev["trial_types"][:, 2:]
    m_t, m_l, m_d = tt == 1, tt == 2, tt == 0
    hit = float(onp.mean(preds[m_t]))
    lfa = float(onp.mean(preds[m_l]))
    dfa = float(onp.mean(preds[m_d]))
    dp_dist = dprime_scalar(hit, dfa)
    dp_lure = dprime_scalar(hit, lfa)

    # Executive + dACC activity effort per trial (for Neural Efficiency Exp 5)
    y_np = onp.asarray(y_s)[:, 2:, :, :, :]  # (B, L-2, K, N, D)
    surp_np = onp.asarray(surp_s)[:, 2:, :, :, :]
    exec_dacc_idx = [3, 41] if hp_ev.mhsa.n_regions == 76 else [24, 26, 74, 76]
    dacc_act = float(onp.mean(onp.sqrt(onp.sum(y_np[:, :, :, exec_dacc_idx, :] ** 2, axis=-1))))
    whole_y = float(onp.mean(onp.abs(y_np)))
    surp_lure = float(onp.mean(onp.sum(surp_np, axis=(-2, -1))[m_l]))
    surp_dist = float(onp.mean(onp.sum(surp_np, axis=(-2, -1))[m_d]))
    surp_tgt = float(onp.mean(onp.sum(surp_np, axis=(-2, -1))[m_t]))

    out: Dict[str, Any] = {
        "behavior": {
            "target_hit": hit,
            "lure_fa": lfa,
            "distractor_fa": dfa,
            "d_prime_tgt_dist": dp_dist,
            "d_prime_tgt_lure": dp_lure,
            "dacc_effort": dacc_act,
            "mean_abs_y": whole_y,
            "efficiency_ratio": float(dp_lure / (dacc_act + 1e-6)),
            "surp_tgt": surp_tgt,
            "surp_lure": surp_lure,
            "surp_dist": surp_dist,
        }
    }
    if not eval_fmri:
        return out

    probe = _make_148_probe_stream(slot_mode=slot_mode)
    cond_d, rest_d, tonic_d, c_eff, _ = _extract_148_probe_drives(
        params, hp_ev, st_proto, lags, probe, np.array(s_new_val, np.float32),
        reset_each_trial=reset_each_trial, cue_scale=cue_scale,
    )
    dt_b = 0.05
    scheds = collect_ds000148_schedules(n_ens=2 if smoke else 8, dt_bold_s=dt_b)
    F_dct_j = jax.device_put(emp["F_dct"].astype(onp.float32))
    F_pre_j = jax.device_put(emp["F_pre"].astype(onp.float32))
    fc_l, td_q_l, ld_q_l, td_p_l, ld_p_l, r1_l, er_l = [], [], [], [], [], [], []
    deg_f = 1e-3 if getattr(hp_ev, "atlas_mode", "cocomac76") == "schaefer100" else 1.0
    for i, sc in enumerate(scheds):
        ns_fc_j = jax.device_put(_make_ou_noise(sc["sched"].shape[0], hp_ev.mhsa.n_regions, dt_b, 24800 + i, sigma_base=0.075))
        sim_fc = simulate_continuous_run_bold(
            cond_d, jax.device_put(sc["sched"]), rest_d, ns_fc_j, dt_b, 1.8, P_out_j,
            F_filter=F_dct_j, X_glm=None, warmup_steps=160,
            c_eff_76=c_eff, block_schedule_idx=jax.device_put(sc["blk"]),
            tonic_drives_76=tonic_d, drive_tau_s=1.5, resolvent_order=3, g_sar=0.58, deg_floor=deg_f,
        )
        fc_l.append(onp.asarray(sim_fc["fc_100"]))
        r1_l.append(float(sim_fc["r1_frac"]))
        er_l.append(float(sim_fc["eff_rank"]))

        ns_glm_j = jax.device_put(_make_ou_noise(sc["sched"].shape[0], hp_ev.mhsa.n_regions, dt_b, 34800 + i, sigma_base=0.002))
        sim_q = simulate_continuous_run_bold(
            cond_d, jax.device_put(sc["sched"]), rest_d, ns_glm_j, dt_b, 1.8, P_out_j,
            F_filter=F_dct_j, X_glm=jax.device_put(sc["X"]), warmup_steps=160,
            c_eff_76=c_eff, block_schedule_idx=jax.device_put(sc["blk"]),
            tonic_drives_76=tonic_d, drive_tau_s=1.5, resolvent_order=3, g_sar=0.58, deg_floor=deg_f,
        )
        bq = onp.asarray(sim_q["glm_betas_100"])
        td_q_l.append(bq[:, 0] - bq[:, 2])
        ld_q_l.append(bq[:, 1] - bq[:, 2])

        sim_p = simulate_continuous_run_bold(
            cond_d, jax.device_put(sc["sched"]), rest_d, ns_glm_j, dt_b, 1.8, P_out_j,
            F_filter=F_pre_j, X_glm=jax.device_put(sc["X"]), warmup_steps=160,
            c_eff_76=c_eff, block_schedule_idx=jax.device_put(sc["blk"]),
            tonic_drives_76=tonic_d, drive_tau_s=1.5, resolvent_order=3, g_sar=0.58, deg_floor=deg_f,
        )
        bp = onp.asarray(sim_p["glm_betas_100"])
        td_p_l.append(bp[:, 0] - bp[:, 2])
        ld_p_l.append(bp[:, 1] - bp[:, 2])

    fc_sim = onp.mean(fc_l, axis=0)
    td_sim_q = onp.mean(td_q_l, axis=0)
    ld_sim_q = onp.mean(ld_q_l, axis=0)
    td_sim_p = onp.mean(td_p_l, axis=0)
    ld_sim_p = onp.mean(ld_p_l, axis=0)
    tri = onp.triu_indices(100, k=1)

    dacc_idx = maps["groups"]["dacc_frmed"]
    test_ld_q = emp["test_glm_lure_minus_dist_quasiraw"]
    out["fmri"] = {
        "test_fc_r": _corr(fc_sim[tri], emp["test_fc_mean"][tri]),
        "r1_frac": float(onp.mean(r1_l)),
        "eff_rank": float(onp.mean(er_l)),
        "tgt_minus_dist_quasiraw": compute_split_glm_metrics(td_sim_q, emp["test_glm_tgt_minus_dist_quasiraw"], maps["groups"]),
        "lure_minus_dist_quasiraw": compute_split_glm_metrics(ld_sim_q, test_ld_q, maps["groups"]),
        "tgt_minus_dist_preproc": compute_split_glm_metrics(td_sim_p, emp["test_glm_tgt_minus_dist_preproc"], maps["groups"]),
        "lure_minus_dist_preproc": compute_split_glm_metrics(ld_sim_p, emp["test_glm_lure_minus_dist_preproc"], maps["groups"]),
        "dacc_lure_amp_sim": float(onp.mean(ld_sim_q[dacc_idx])),
        "dacc_lure_amp_emp": float(onp.mean(test_ld_q[dacc_idx])),
        "sim_ld_q_100": ld_sim_q.tolist(),
        "sim_td_q_100": td_sim_q.tolist(),
    }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="ds000148 Figural 2-Back + Lures harness")
    p.add_argument("--out-dir", type=str, default="runs/ds000148_proto")
    p.add_argument("--atlas", type=str, default="cocomac76", choices=["cocomac76", "schaefer100"])
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    prm, hp, lgs, info = fit_ds000148_arm("arm3_2_slot_wm", atlas_mode=args.atlas, smoke=args.smoke)
    res = evaluate_ds000148_arm(prm, hp, lgs, comp_params=info.get("comp_params"), smoke=args.smoke)
    save_checkpoint(os.path.join(args.out_dir, "checkpoint.pkl"), prm, hp, lgs, extra=info)
    with open(os.path.join(args.out_dir, "eval.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
