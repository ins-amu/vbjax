#!/usr/bin/env python3
"""Fit whole-brain 76-region CT-MHSA to empirical ds003500 (Feature/Conjunction Search & Go/No-Go)
fMRI + behavioral RTs + error rates on Train healthy subjects (n=18) and evaluate on Held-Out
Test healthy subjects (n=8) + clinical ADHD cohort (n=12).
"""

import argparse
import csv
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as onp
import optax

from vbjax.app.visual_search.data import IMAGE_SIZE, TrialBatch
from vbjax.app.visual_search.empirical_bridge import (
    build_schaefer100_mappings,
    predict_differentiable_rt,
    simulate_continuous_run_bold,
    spm_hrf_np,
)
from vbjax.app.visual_search.forward_monitors import compute_bold_drive
from vbjax.app.visual_search.model import (
    _REGION_NAMES_76,
    VisualSearchParams,
    agent_step,
    default_visual_search_hp,
    extract_patches,
    init_visual_search,
    load_right_connectome,
    make_fresh_state,
    make_optimizer,
    sample_connectome,
    save_checkpoint,
    summarize_connectome_posterior,
)
from vbjax.app.visual_search.train import (
    gaussian_log_prob,
    make_passive_rollout,
    make_rollout,
    sample_uniform_babbling_scanpaths,
)

DATA_ROOT = os.environ.get("OPEN_FMIND_ROOT", "/mnt/tngark/open_fmind")
TARGETS_NPZ = os.path.join(DATA_ROOT, "ds003500_targets.npz")
TARGETS_JSON = os.path.join(DATA_ROOT, "ds003500_targets_summary.json")
STIM_EV_SUB213_SEL = os.path.join(DATA_ROOT, "top5_tasks/ds003500/bids_events_all/sub-213_task-Conj19Sel_acq-a_events.tsv")
STIM_EV_SUB213_INH = os.path.join(DATA_ROOT, "top5_tasks/ds003500/bids_events_all/sub-213_task-Conj1Inh_acq-a_events.tsv")

# Colors: 0=Yellow, 1=Red, 2=Blue
_COLORS = onp.array(
    [[1.0, 0.92, 0.05], [0.95, 0.12, 0.12], [0.12, 0.36, 0.95]], dtype=onp.float32
)

# 3x3 slot centers in normalized [-1, 1] space: center (0,0) + 8 surround at +-0.48
_ARRAY9_SLOTS = onp.array(
    [
        [0.0, 0.0],
        [-0.48, -0.48],
        [0.0, -0.48],
        [0.48, -0.48],
        [-0.48, 0.0],
        [0.48, 0.0],
        [-0.48, 0.48],
        [0.0, 0.48],
        [0.48, 0.48],
    ],
    dtype=onp.float32,
)


def _make_shape_templates() -> Tuple[onp.ndarray, onp.ndarray]:
    """15x15 triangle (shape=0) and trapezoid (shape=1) silhouettes for IMAGE_SIZE=128."""
    sz = 15
    tri = onp.zeros((sz, sz), dtype=onp.float32)
    trap = onp.zeros((sz, sz), dtype=onp.float32)
    c0 = 7.0
    for r in range(sz):
        # Triangle: narrow apex (row 0 = 1 px) widening linearly to full base (row 14 = 15 px)
        half_w = (r + 1) * (7.0 / 15.0)
        for c in range(sz):
            if abs(c - c0) <= half_w:
                tri[r, c] = 1.0
        # Trapezoid: wide flat top (7 px at row 2) expanding smoothly to 13 px at row 12
        if 2 <= r <= 12:
            hw_t = 3.1 + 0.35 * (r - 2)
            for c in range(sz):
                if abs(c - c0) <= hw_t:
                    trap[r, c] = 1.0
    return tri, trap


_TRI_MASK, _TRAP_MASK = _make_shape_templates()


def _stamp_shape(canvas: onp.ndarray, cx_norm: float, cy_norm: float, color_idx: int, shape_id: int) -> None:
    mask = _TRI_MASK if shape_id == 0 else _TRAP_MASK
    px_x = int(round((cx_norm + 1.0) * 0.5 * IMAGE_SIZE)) - 7
    px_y = int(round((cy_norm + 1.0) * 0.5 * IMAGE_SIZE)) - 7
    px_x = max(0, min(IMAGE_SIZE - 15, px_x))
    px_y = max(0, min(IMAGE_SIZE - 15, px_y))
    col = _COLORS[color_idx]
    patch = mask[:, :, None] * col[None, None, :]
    canvas[px_y : px_y + 15, px_x : px_x + 15, :] = onp.maximum(
        canvas[px_y : px_y + 15, px_x : px_x + 15, :], patch
    )


def _fill_ds003500_samples(
    rng: onp.random.Generator,
    mode: str,
    n_samples: int,
) -> Tuple[onp.ndarray, onp.ndarray, onp.ndarray, onp.ndarray, onp.ndarray]:
    """Generate numpy arrays for n_samples trials of a single ds003500 mode."""
    is_conj = mode.startswith("conj")
    is_array9 = "_9_" in mode
    is_sel = mode.endswith("sel")
    is_go = mode.endswith("_go")
    if is_sel:
        tid = 1 if is_conj else 0
    elif is_go:
        tid = 4 if is_conj else 2
    else:
        tid = 5 if is_conj else 3

    imgs = onp.zeros((n_samples, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=onp.float32)
    tcoords = onp.zeros((n_samples, 2), dtype=onp.float32)
    labels = onp.zeros((n_samples,), dtype=onp.int32)
    tids = onp.full((n_samples,), tid, dtype=onp.int32)
    ocoords = onp.zeros((n_samples, 9, 2), dtype=onp.float32)

    for b in range(n_samples):
        present = True if is_go else bool(rng.random() < 0.5)
        n_items = 9 if is_array9 else 1
        t_slot = int(rng.integers(0, n_items))

        for s in range(n_items):
            cx, cy = (_ARRAY9_SLOTS[s] if is_array9 else _ARRAY9_SLOTS[0]).copy()
            cx += float(rng.uniform(-0.025, 0.025))
            cy += float(rng.uniform(-0.025, 0.025))
            ocoords[b, s] = [cx, cy]

            if present and s == t_slot and not is_go:
                tcoords[b] = [cx, cy]
                if not is_conj:
                    col = 0  # yellow
                    shp = int(rng.integers(0, 2))
                else:
                    col = 1  # red
                    shp = 0  # triangle
            elif is_go and s == t_slot:
                tcoords[b] = [cx, cy]
                col = 0 if not is_conj else 1
                shp = int(rng.integers(0, 2)) if not is_conj else 0
            else:
                if rng.random() < 0.5:
                    col, shp = 2, 0
                else:
                    col, shp = 1, 1
            _stamp_shape(imgs[b], cx, cy, col, shp)

        if not present:
            tcoords[b] = [-2.0, -2.0]

        if is_sel:
            labels[b] = 0 if present else 1
        elif is_go:
            labels[b] = 0
        else:
            labels[b] = 2 if present else 0

    return imgs, tcoords, labels, tids, ocoords


def make_ds003500_batch(
    rng: onp.random.Generator,
    batch_size: int,
    mode: str,
) -> TrialBatch:
    imgs, tcoords, labels, tids, ocoords = _fill_ds003500_samples(rng, mode, batch_size)
    return TrialBatch(
        images=jax.device_put(imgs),
        target_coords=jax.device_put(tcoords),
        labels=jax.device_put(labels),
        task_ids=jax.device_put(tids),
        object_coords=jax.device_put(ocoords),
    )


def make_ds003500_mixed_batch(
    rng: onp.random.Generator,
    per_mode: int,
    modes_all: List[str],
    rt_target_map: Dict[str, float],
) -> Tuple[TrialBatch, jax.Array]:
    """Generate a single balanced mixed-mode batch containing all 8 ds003500 conditions."""
    img_l, tc_l, lb_l, td_l, oc_l, rt_l = [], [], [], [], [], []
    for m in modes_all:
        imgs, tcoords, labels, tids, ocoords = _fill_ds003500_samples(rng, m, per_mode)
        img_l.append(imgs)
        tc_l.append(tcoords)
        lb_l.append(labels)
        td_l.append(tids)
        oc_l.append(ocoords)
        rt_l.append(onp.full((per_mode,), rt_target_map[m], dtype=onp.float32))
    return (
        TrialBatch(
            images=jax.device_put(onp.concatenate(img_l, axis=0)),
            target_coords=jax.device_put(onp.concatenate(tc_l, axis=0)),
            labels=jax.device_put(onp.concatenate(lb_l, axis=0)),
            task_ids=jax.device_put(onp.concatenate(td_l, axis=0)),
            object_coords=jax.device_put(onp.concatenate(oc_l, axis=0)),
        ),
        jax.device_put(onp.concatenate(rt_l, axis=0)),
    )


def build_ds003500_scanner_schedules(
    dt_bold_s: float = 0.05, n_vols: int = 156, tr_s: float = 3.0
) -> Dict[str, Any]:
    """Build exact 468s scanner condition schedules & matched GLM regressors from sub-213 events."""
    total_s = n_vols * tr_s
    n_steps = int(round(total_s / dt_bold_s))
    t_steps = onp.arange(n_steps, dtype=onp.float64) * dt_bold_s

    def _from_events(ev_path: str, base_offset: int) -> Tuple[onp.ndarray, onp.ndarray]:
        sched = onp.full((n_steps,), -1, dtype=onp.int32)
        c_mod = onp.zeros((int(round(total_s / 0.25)),), dtype=onp.float32)
        with open(ev_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        for r in rows:
            on = float(r["onset"])
            dur = float(r["duration"])
            btype = r.get("block_type_performed", r.get("block_type_intended", "")).strip()
            cond = base_offset + (0 if btype in ("single", "go") else 1)
            for k in range(18):
                t_st = on + 2.6 + k * 2.0
                t_en = min(on + dur, t_st + 1.4)
                m = (t_steps >= t_st) & (t_steps < t_en)
                sched[m] = cond
            m_hrf = (onp.arange(len(c_mod)) * 0.25 >= on) & (onp.arange(len(c_mod)) * 0.25 < on + dur)
            c_mod[m_hrf] = 1.0 if btype in ("array", "no-go") else -1.0

        hrf = spm_hrf_np(0.25)
        x_mod = onp.convolve(c_mod, hrf)[: len(c_mod)][:: int(round(tr_s / 0.25))]
        c_on = onp.ones_like(c_mod)
        x_on = onp.convolve(c_on, hrf)[: len(c_mod)][:: int(round(tr_s / 0.25))]
        return sched, onp.column_stack([x_on, x_mod]).astype(onp.float32)

    sched_sel_conj, X_sel = _from_events(STIM_EV_SUB213_SEL, base_offset=2)
    sched_inh_conj, X_inh = _from_events(STIM_EV_SUB213_INH, base_offset=6)

    rng = onp.random.default_rng(12345)
    raw_n = rng.normal(0.0, 1.0, size=(n_steps, 76)).astype(onp.float32)
    noise = onp.zeros_like(raw_n)
    alpha = float(dt_bold_s / 1.2)
    sigma_innov = onp.sqrt(2.0 * alpha) * 0.075
    for k in range(1, n_steps):
        noise[k] = (1.0 - alpha) * noise[k - 1] + sigma_innov * raw_n[k]

    return {
        "sched_sel": jax.device_put(sched_sel_conj),
        "sched_inh": jax.device_put(sched_inh_conj),
        "X_sel": jax.device_put(X_sel),
        "X_inh": jax.device_put(X_inh),
        "noise": jax.device_put(noise),
    }


def _vec_cosine(a: jax.Array, b: jax.Array) -> jax.Array:
    return np.sum(a * b) / (np.sqrt(np.sum(a * a) + 1e-8) * np.sqrt(np.sum(b * b) + 1e-8))


def _flat_triu_corr(a: jax.Array, b: jax.Array, tri: Tuple[onp.ndarray, onp.ndarray]) -> jax.Array:
    va = a[tri] - np.mean(a[tri])
    vb = b[tri] - np.mean(b[tri])
    return np.sum(va * vb) / (np.sqrt(np.sum(va * va) + 1e-8) * np.sqrt(np.sum(vb * vb) + 1e-8))


def run_fit_ds003500(out_dir: str, smoke: bool = False) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    emp = onp.load(TARGETS_NPZ)
    emp_json = json.load(open(TARGETS_JSON, "r", encoding="utf-8"))
    roi_labels = list(emp["roi_labels_100"])
    maps = build_schaefer100_mappings(roi_labels)

    P_homol_j = maps["P_homol_jax"]
    P_euclid_j = maps["P_euclid_jax"]
    support_j = maps["homol_support_jax"]
    F_dct_j = jax.device_put(emp["F_dct"].astype(onp.float32))
    F_none_j = jax.device_put(onp.eye(156, dtype=onp.float32))
    tri = onp.triu_indices(100, k=1)

    train_fc_j = jax.device_put(emp["train_fc_mean"].astype(onp.float32))
    train_arr_sng_j = jax.device_put(emp["train_glm_arr_minus_sng_quasiraw"].astype(onp.float32))
    train_nogo_go_j = jax.device_put(emp["train_glm_nogo_minus_go_quasiraw"].astype(onp.float32))

    test_fc_np = emp["test_fc_mean"].astype(onp.float32)
    test_arr_sng_np = emp["test_glm_arr_minus_sng_quasiraw"].astype(onp.float32)
    test_nogo_go_np = emp["test_glm_nogo_minus_go_quasiraw"].astype(onp.float32)
    adhd_fc_np = emp["adhd_fc_mean"].astype(onp.float32)

    scheds = build_ds003500_scanner_schedules(dt_bold_s=0.05)
    scheds_train = build_ds003500_scanner_schedules(dt_bold_s=0.15)
    c76_j, l76_j, _ = load_right_connectome(76)

    hp_base = default_visual_search_hp(
        n_regions=76,
        n_tasks=6,
        n_classes=3,
        steps_per_token=8,
        prior_anat_std=0.45,
        prior_new_mean=-3.8,
        bilateral_mode=True,
        symmetric_motor=True,
        use_periph_radial=True,
        use_topdown_gain=True,
        timescale_mode="hierarchical",
        allow_new_pos_edges=True,
    )

    n_saccades = 4
    per_mode = 2 if smoke else 3
    batch_b = per_mode * 8  # 16 in smoke, 24 in full
    warmup_steps = 32 if smoke else 400
    stage2a_steps = 32 if smoke else 400
    stage2b_steps = 32 if smoke else 220
    cold_steps = 32 if smoke else 220
    eval_episodes = 64 if smoke else 256
    fc_w_target = 24.0
    glm_w_target = 5.0
    class_weights = np.array([0.8, 1.25, 2.2], dtype=np.float32)

    modes_all = [
        "feat_1_sel", "feat_9_sel", "conj_1_sel", "conj_9_sel",
        "feat_1_go", "feat_9_nogo", "conj_1_go", "conj_9_nogo",
    ]
    tr_beh = emp_json["cohorts"]["train"]["behavior"]
    rt_target_map = {
        "feat_1_sel": tr_beh["Feat19Sel_single_rt"]["mean"],
        "feat_9_sel": tr_beh["Feat19Sel_array_rt"]["mean"],
        "conj_1_sel": tr_beh["Conj19Sel_single_rt"]["mean"],
        "conj_9_sel": tr_beh["Conj19Sel_array_rt"]["mean"],
        "feat_1_go": tr_beh["Feat1Inh_go_rt"]["mean"],
        "feat_9_nogo": tr_beh["Feat9Inh_no-go_rt"]["mean"],
        "conj_1_go": tr_beh["Conj1Inh_go_rt"]["mean"],
        "conj_9_nogo": tr_beh["Conj9Inh_no-go_rt"]["mean"],
    }

    # Single batched probe display tensor (8 conditions * 2 + 2 RestFix = 18 items)
    rng_np = onp.random.default_rng(202601)
    bs_p = 2
    probe_conds = ["feat_1_sel", "feat_9_sel", "conj_1_sel", "conj_9_sel", "feat_1_go", "feat_9_nogo", "conj_1_go", "conj_9_nogo"]
    n_conds = len(probe_conds)
    p_batches = [make_ds003500_batch(rng_np, bs_p, m) for m in probe_conds]
    rest_img = onp.zeros((2, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=onp.float32)
    c_mid = IMAGE_SIZE // 2
    rest_img[:, c_mid - 2 : c_mid + 2, c_mid - 1 : c_mid + 1, :] = 0.25
    rest_img[:, c_mid - 1 : c_mid + 1, c_mid - 2 : c_mid + 2, :] = 0.25
    rest_tids = onp.zeros((2,), dtype=onp.int32)

    probe_all_imgs = jax.device_put(onp.concatenate([onp.asarray(b.images) for b in p_batches] + [rest_img], axis=0))
    probe_all_tids = jax.device_put(onp.concatenate([onp.asarray(b.task_ids) for b in p_batches] + [rest_tids], axis=0))
    B_probe_tot = int(probe_all_imgs.shape[0])

    _, st_proto, lags = init_visual_search(hp_base, jax.random.PRNGKey(0), c76_j, l76_j)
    st_probe_all = make_fresh_state(st_proto, B_probe_tot)
    st_beh = make_fresh_state(st_proto, batch_b)
    st_ev = make_fresh_state(st_proto, eval_episodes)

    rollout_tr_probe = make_rollout(hp_base, n_saccades=2, deterministic=True, return_traces=True)

    def _extract_drives_and_ceff(params: VisualSearchParams, new_edge_scale: jax.Array):
        r = rollout_tr_probe(
            params, st_probe_all, lags, probe_all_imgs, probe_all_tids, None, new_edge_scale_override=new_edge_scale
        )
        n_t = r[8].shape[1] * r[8].shape[2]
        x_b = r[8].reshape(B_probe_tot, n_t, 76, 64)
        y_b = r[9].reshape(B_probe_tot, n_t, 76, 64)
        s_b = r[6].reshape(B_probe_tot, n_t, 76, 2)
        d_b = jax.vmap(lambda x, y, s: np.mean(compute_bold_drive(x, y, s, mode="metabolic"), axis=0))(x_b, y_b, s_b)
        cond_drives = np.mean(d_b[: n_conds * bs_p].reshape(n_conds, bs_p, 76), axis=1)
        rest_drive = np.mean(d_b[n_conds * bs_p :], axis=0)
        c_eff_b, _ = sample_connectome(params, hp_base, None, 1, deterministic=True, new_edge_scale_override=new_edge_scale)
        return cond_drives, rest_drive, c_eff_b[0], np.mean(np.abs(y_b))

    def _run_bold_from_drives(
        cond_drives: jax.Array,
        rest_drive: jax.Array,
        c_eff: Optional[jax.Array],
        mean_abs_y: jax.Array,
        P_mat: jax.Array,
        F_mat: jax.Array,
        dt_bold_s: float = 0.05,
    ) -> Dict[str, jax.Array]:
        sc = scheds if abs(dt_bold_s - 0.05) < 1e-6 else scheds_train
        w_steps = int(round(5.0 / dt_bold_s))
        out_sel = simulate_continuous_run_bold(
            cond_drives, sc["sched_sel"], rest_drive, sc["noise"],
            dt_bold_s=dt_bold_s, tr_s=3.0, P_100_76=P_mat, F_filter=F_mat, X_glm=sc["X_sel"], warmup_steps=w_steps, c_eff_76=c_eff,
        )
        out_inh = simulate_continuous_run_bold(
            cond_drives, sc["sched_inh"], rest_drive, sc["noise"],
            dt_bold_s=dt_bold_s, tr_s=3.0, P_100_76=P_mat, F_filter=F_mat, X_glm=sc["X_inh"], warmup_steps=w_steps, c_eff_76=c_eff,
        )
        fc_avg = 0.5 * (out_sel["fc_100"] + out_inh["fc_100"])
        eigs = np.maximum(np.linalg.eigvalsh(fc_avg), 0.0)
        esum = np.sum(eigs) + 1e-12
        pe = eigs / esum
        r1 = np.max(eigs) / esum
        effr = np.exp(-np.sum(np.where(pe > 1e-8, pe * np.log(np.maximum(pe, 1e-8)), 0.0)))
        return {
            "fc_100": fc_avg,
            "glm_arr_sng": out_sel["glm_betas_100"][:, 1],
            "glm_nogo_go": out_inh["glm_betas_100"][:, 1],
            "ts_sel": out_sel["bold_100_filt"],
            "ts_inh": out_inh["bold_100_filt"],
            "r1_frac": r1,
            "eff_rank": effr,
            "mean_abs_y": mean_abs_y,
        }

    def compute_forward_neuro(
        params: VisualSearchParams,
        P_mat: jax.Array,
        F_mat: jax.Array,
        new_edge_scale: jax.Array,
        zero_iti_zero: bool = False,
        dt_bold_s: float = 0.05,
    ) -> Dict[str, jax.Array]:
        cond_drives, rest_drive, c_eff, met_y = _extract_drives_and_ceff(params, new_edge_scale)
        r_d = np.zeros((76,), dtype=np.float32) if zero_iti_zero else rest_drive
        c_u = None if zero_iti_zero else c_eff
        return _run_bold_from_drives(cond_drives, r_d, c_u, met_y, P_mat, F_mat, dt_bold_s=dt_bold_s)

    # Hoisted JIT functions compiled ONCE
    eval_roll_det_jit = jax.jit(make_rollout(hp_base, n_saccades=n_saccades, deterministic=True))
    eval_neuro_jit = jax.jit(
        lambda p, P_m, F_m, s_n, zf: compute_forward_neuro(p, P_m, F_m, s_n, zero_iti_zero=zf, dt_bold_s=0.05),
        static_argnames=("zf",),
    )
    extract_drives_jit = jax.jit(_extract_drives_and_ceff)

    def _neuro_losses_train(p, s_new_val):
        nf = compute_forward_neuro(p, P_homol_j, F_dct_j, s_new_val, zero_iti_zero=False, dt_bold_s=0.15)
        l_fc = 1.0 - _flat_triu_corr(nf["fc_100"], train_fc_j, tri) + 0.5 * np.mean((nf["fc_100"] - train_fc_j) ** 2)
        l_g1 = 1.0 - _vec_cosine(nf["glm_arr_sng"], train_arr_sng_j)
        l_g2 = 1.0 - _vec_cosine(nf["glm_nogo_go"], train_nogo_go_j)
        l_spec = 0.25 * nf["r1_frac"] + 0.02 * nf["mean_abs_y"]
        return l_fc, 0.5 * (l_g1 + l_g2) + l_spec

    def _gnorm(tree):
        sq = sum(np.sum(np.square(x)) for x in jax.tree_util.tree_leaves(tree))
        return np.sqrt(sq + 1e-12)

    @jax.jit
    def diag_neuro_gnorms(p, s_new_val):
        gf = jax.grad(lambda prm: _neuro_losses_train(prm, s_new_val)[0])(p)
        gg = jax.grad(lambda prm: _neuro_losses_train(prm, s_new_val)[1])(p)
        return _gnorm(gf), _gnorm(gg)

    # Passive balanced warmup loss: trains ventral categorization + left/right motor head
    p_roll = make_passive_rollout(hp_base, deterministic_conn=False)

    def warmup_loss_fn(params, imgs, tids, lbls, tcoords, scans, key_c, kl_s):
        logits_all, kl_conn = p_roll(params, st_beh, lags, imgs, tids, scans, key_c)
        c_b, _ = sample_connectome(params, hp_base, key_c, batch_b, deterministic=True)
        pos0 = np.zeros((batch_b, 2), dtype=np.float32)
        patches0 = extract_patches(imgs, pos0, hp_base.patch_size)
        _, (_, sac0, _, _) = agent_step(params, st_beh, imgs, patches0, pos0, tids, c_b, lags, hp_base)
        present_m = (tcoords[:, 0] > -1.5).astype(np.float32)[:, None]
        sac_loss = np.sum(present_m * (sac0 - tcoords) ** 2) / (np.sum(present_m) + 1e-4)

        oh = jax.nn.one_hot(lbls, 3)
        sw = class_weights[lbls]
        ce_T = -np.sum(oh * jax.nn.log_softmax(logits_all[:, -1, :], axis=-1), axis=-1)
        ce_all = -np.sum(oh[:, None, :] * jax.nn.log_softmax(logits_all, axis=-1), axis=-1)
        l_final = np.mean(sw * ce_T)
        l_mid = np.mean(sw[:, None] * ce_all)
        acc_T = np.mean((np.argmax(logits_all[:, -1, :], axis=-1) == lbls).astype(np.float32))
        loss = l_final + 0.25 * l_mid + 1.5 * sac_loss + 1e-4 * kl_s * kl_conn
        return loss, {"acc_T": acc_T, "sac_loss": sac_loss}

    roll_rl = make_rollout(hp_base, n_saccades=n_saccades, deterministic=False)

    def beh_rt_loss_fn(params, imgs, tids, lbls, rt_targets_vec, key_rl, new_edge_scale, min_log_std):
        logits_all, mu_seq, actions_seq, pos_all, _, values_all, _, kl_conn = roll_rl(
            params, st_beh, lags, imgs, tids, key_rl, new_edge_scale_override=new_edge_scale
        )
        oh = jax.nn.one_hot(lbls, 3)
        sw = class_weights[lbls]
        ce_T = -np.sum(oh * jax.nn.log_softmax(logits_all[:, -1, :], axis=-1), axis=-1)
        ce_mid = -np.sum(oh[:, None, :] * jax.nn.log_softmax(logits_all[:, :-1, :], axis=-1), axis=-1)
        l_cls = np.mean(sw * ce_T) + 0.12 * np.mean(sw[:, None] * ce_mid)

        probs_all = jax.nn.softmax(logits_all, axis=-1)
        preds_T = np.argmax(logits_all[:, -1, :], axis=-1)
        corr_r = (preds_T == lbls).astype(np.float32) * 1.5
        logp_t = jax.lax.stop_gradient(np.sum(oh[:, None, :] * jax.nn.log_softmax(logits_all, axis=-1), axis=-1))
        info_gain = np.maximum(logp_t[:, 1:] - logp_t[:, :-1], 0.0)
        rewards = 2.0 * info_gain - 0.02
        rewards = rewards.at[:, -1].add(corr_r)

        rets = []
        acc_r = jax.lax.stop_gradient(values_all[:, -1]) * 0.0
        for t in reversed(range(n_saccades)):
            acc_r = rewards[:, t] + 0.96 * acc_r
            rets.append(acc_r)
        returns = np.stack(list(reversed(rets)), axis=1)
        adv = jax.lax.stop_gradient(returns - values_all[:, :-1])
        clamped_ls = np.maximum(params.saccade_log_std, min_log_std)
        lp_eff = gaussian_log_prob(jax.lax.stop_gradient(actions_seq), mu_seq, clamped_ls)
        l_pg = -np.mean(lp_eff * adv)
        l_val = 0.5 * np.mean((values_all[:, :-1] - jax.lax.stop_gradient(returns)) ** 2)

        rt_pred = predict_differentiable_rt(probs_all, t0_s=0.34, dt_fix_s=0.17)
        l_rt = np.mean((rt_pred - rt_targets_vec) ** 2)
        acc_T = np.mean((preds_T == lbls).astype(np.float32))
        l_beh = l_cls + l_pg + l_val
        return l_beh, l_rt, acc_T, np.mean(rt_pred), kl_conn

    def evaluate_arm(
        arm_name: str,
        params: VisualSearchParams,
        P_mat: jax.Array,
        F_mat: jax.Array,
        new_edge_scale: float,
        zero_iti_zero: bool = False,
        topdown_cue_mult: float = 1.0,
    ) -> Dict[str, Any]:
        prm_e = params
        if abs(topdown_cue_mult - 1.0) > 1e-6:
            # Prefrontal catecholaminergic SNR sweep: attenuate task cues + PFCDL decision columns (128:256)
            haw_mod = np.concatenate(
                [
                    params.head_answer_w[:128, :] * (0.5 * (1.0 + topdown_cue_mult)),
                    params.head_answer_w[128:, :] * topdown_cue_mult,
                ],
                axis=0,
            )
            prm_e = params._replace(
                task_embed=params.task_embed * topdown_cue_mult,
                cue_fovea_w=params.cue_fovea_w * topdown_cue_mult,
                cue_periph_w=params.cue_periph_w * topdown_cue_mult,
                head_answer_b=params.head_answer_b * topdown_cue_mult,
                head_answer_w=haw_mod,
            )

        eval_rng = onp.random.default_rng(9991)
        beh_out = {}
        cond_eval_list = [
            ("Feat19Sel_single", "feat_1_sel"),
            ("Feat19Sel_array", "feat_9_sel"),
            ("Conj19Sel_single", "conj_1_sel"),
            ("Conj19Sel_array", "conj_9_sel"),
            ("Conj1Inh_go", "conj_1_go"),
            ("Conj9Inh_no-go", "conj_9_nogo"),
            ("Feat1Inh_go", "feat_1_go"),
            ("Feat9Inh_no-go", "feat_9_nogo"),
        ]
        s_new_j = np.array(new_edge_scale, dtype=np.float32)
        for label_k, m_k in cond_eval_list:
            b = make_ds003500_batch(eval_rng, eval_episodes, m_k)
            logits_all, _, _, _, _, _, _, _ = eval_roll_det_jit(
                prm_e, st_ev, lags, b.images, b.task_ids, None, new_edge_scale_override=s_new_j
            )
            preds = onp.argmax(logits_all[:, -1, :], axis=-1)
            lbl_np = onp.asarray(b.labels)
            acc = float(onp.mean(preds == lbl_np))
            probs = jax.nn.softmax(logits_all, axis=-1)
            rt_p = float(onp.mean(onp.asarray(predict_differentiable_rt(probs, t0_s=0.34, dt_fix_s=0.17))))
            if "no-go" in label_k:
                fp_mask = lbl_np == 2
                fp_rate = float(onp.mean(preds[fp_mask] != 2)) if onp.any(fp_mask) else 0.0
            else:
                fp_mask = lbl_np == 1
                fp_rate = float(onp.mean(preds[fp_mask] == 0)) if onp.any(fp_mask) else 0.0
            beh_out[label_k] = {"acc": acc, "rt": rt_p, "fp_rate": fp_rate}

        neuro = eval_neuro_jit(prm_e, P_mat, F_mat, s_new_j, zero_iti_zero)
        fc_np = onp.asarray(neuro["fc_100"])
        arr_sng_np = onp.asarray(neuro["glm_arr_sng"])
        nogo_go_np = onp.asarray(neuro["glm_nogo_go"])

        def _corr(u, v):
            return 0.0 if (onp.std(u) < 1e-8 or onp.std(v) < 1e-8) else float(onp.corrcoef(u, v)[0, 1])

        res = {
            "arm": arm_name,
            "behavior": beh_out,
            "test_fc_r": _corr(fc_np[tri], test_fc_np[tri]),
            "test_arr_sng_r": _corr(arr_sng_np, test_arr_sng_np),
            "test_nogo_go_r": _corr(nogo_go_np, test_nogo_go_np),
            "r1_frac": float(neuro["r1_frac"]),
            "eff_rank": float(neuro["eff_rank"]),
            "mean_abs_y": float(neuro["mean_abs_y"]),
            "fc_100": fc_np,
            "glm_arr_sng": arr_sng_np,
            "glm_nogo_go": nogo_go_np,
            "ts_sel": onp.asarray(neuro["ts_sel"]),
        }
        print(
            f"  [Eval {arm_name:<22}] Conj9Acc={beh_out['Conj19Sel_array']['acc']:.3f} "
            f"Conj9RT={beh_out['Conj19Sel_array']['rt']:.3f}s (Feat9={beh_out['Feat19Sel_array']['rt']:.3f}s) "
            f"NoGo9FP={beh_out['Conj9Inh_no-go']['fp_rate']:.3f} | "
            f"Test FC r={res['test_fc_r']:+.3f} Arr>Sng r={res['test_arr_sng_r']:+.3f} "
            f"NoGo>Go r={res['test_nogo_go_r']:+.3f} r1={res['r1_frac']:.3f} effR={res['eff_rank']:.2f}",
            flush=True,
        )
        return res

    # Stage 1 Balanced Sensorimotor Warmup (50% target-guided final fixation + mixed 8 modes)
    key = jax.random.PRNGKey(3500)
    key, k_init = jax.random.split(key)
    p_init, _, _ = init_visual_search(hp_base, k_init, c76_j, l76_j)

    wu_w = min(40, max(1, warmup_steps // 5))
    sched_w = optax.warmup_cosine_decay_schedule(0.0, 8e-4, warmup_steps=wu_w, decay_steps=max(wu_w + 2, warmup_steps), end_value=1e-4)
    opt_w = make_optimizer(p_init, sched_w, hp=hp_base)
    ost_w = opt_w.init(p_init)

    @jax.jit
    def w_step(p, ost, imgs, tids, lbls, tc, scans, kc, kl_s):
        (l, aux), g = jax.value_and_grad(warmup_loss_fn, has_aux=True)(p, imgs, tids, lbls, tc, scans, kc, kl_s)
        u, ost = opt_w.update(g, ost, p)
        return optax.apply_updates(p, u), ost, l, aux

    rng_train = onp.random.default_rng(777)
    p_warm = p_init
    print("\n=== ds003500 Stage 1: Balanced Mixed-Mode Sensorimotor Warmup ===", flush=True)
    for s in range(warmup_steps):
        b, _ = make_ds003500_mixed_batch(rng_train, per_mode, modes_all, rt_target_map)
        key, ks, kc = jax.random.split(key, 3)
        scans_np = onp.asarray(sample_uniform_babbling_scanpaths(ks, batch_b, n_steps=n_saccades + 1, bound=0.60)).copy()
        tc_np = onp.asarray(b.target_coords)
        present_mask = tc_np[:, 0] > -1.5
        guide_mask = present_mask & (rng_train.random(batch_b) < 0.5)
        if onp.any(guide_mask):
            jit_xy = rng_train.uniform(-0.04, 0.04, size=(int(onp.sum(guide_mask)), 2)).astype(onp.float32)
            scans_np[guide_mask, -1, :] = onp.clip(tc_np[guide_mask] + jit_xy, -0.75, 0.75)
        scans_j = jax.device_put(scans_np)
        kl_s = np.array(min(1.0, float(s + 1) / max(1, warmup_steps // 2)), dtype=np.float32)
        p_warm, ost_w, l_w, aux_w = w_step(p_warm, ost_w, b.images, b.task_ids, b.labels, b.target_coords, scans_j, kc, kl_s)
        if s % max(1, warmup_steps // 4) == 0 or s == warmup_steps - 1:
            print(f"  [Warmup {s:04d}] loss={float(l_w):.4f} accT={float(aux_w['acc_T']):.3f} sacMSE={float(aux_w['sac_loss']):.4f}", flush=True)

    def train_arm(
        arm_tag: str,
        p_start: VisualSearchParams,
        n_steps_2a: int,
        n_steps_2b: int,
        fc_weight: float,
        glm_weight: float,
        cold_start: bool,
    ) -> Tuple[VisualSearchParams, List[Dict[str, float]]]:
        print(f"\n=== ds003500 Training {arm_tag} (steps={n_steps_2a}+{n_steps_2b}, fc_w={fc_weight}, glm_w={glm_weight}) ===", flush=True)
        total_st = max(1, n_steps_2a + n_steps_2b)
        wu = min(40, max(1, total_st // 5))
        sched = optax.warmup_cosine_decay_schedule(0.0, 5e-4, warmup_steps=wu, decay_steps=max(wu + 2, total_st), end_value=6e-5)
        opt = make_optimizer(p_start, sched, hp=hp_base)
        ost = opt.init(p_start)

        def beh_only(prm, imgs, tids, lbls, rt_vec, kr, s_new_val, mls, kl_w):
            lb, lr, acc_t, rtp, klc = beh_rt_loss_fn(prm, imgs, tids, lbls, rt_vec, kr, s_new_val, mls)
            return lb + 15.0 * lr + kl_w * klc, (acc_t, rtp, lb, lr)

        @jax.jit
        def step_beh_only(p, o_st, imgs, tids, lbls, rt_vec, kr, s_new_val, mls, kl_w):
            (_, (acc_t, rtp, lb_raw, lr_raw)), g_b = jax.value_and_grad(beh_only, has_aux=True)(
                p, imgs, tids, lbls, rt_vec, kr, s_new_val, mls, kl_w
            )
            u, o_st_new = opt.update(g_b, o_st, p)
            p_new = optax.apply_updates(p, u)
            return p_new, o_st_new, {"acc_T": acc_t, "rt_pred": rtp, "l_beh": lb_raw, "l_rt": lr_raw, "g_beh": _gnorm(g_b)}

        @jax.jit
        def step_joint(p, o_st, imgs, tids, lbls, rt_vec, kr, s_new_val, mls, w_fc, w_glm, kl_w):
            def neuro_combo(prm):
                lf, lg = _neuro_losses_train(prm, s_new_val)
                return w_fc * lf + w_glm * lg

            (_, (acc_t, rtp, lb_raw, lr_raw)), g_b = jax.value_and_grad(beh_only, has_aux=True)(
                p, imgs, tids, lbls, rt_vec, kr, s_new_val, mls, kl_w
            )
            g_n = jax.grad(neuro_combo)(p)
            g_tot = jax.tree_util.tree_map(lambda a, b: a + b, g_b, g_n)
            u, o_st_new = opt.update(g_tot, o_st, p)
            p_new = optax.apply_updates(p, u)
            return p_new, o_st_new, {"acc_T": acc_t, "rt_pred": rtp, "l_beh": lb_raw, "l_rt": lr_raw, "g_beh": _gnorm(g_b)}

        p_cur = p_start
        hist = []
        k_loc = jax.random.PRNGKey(4400 + hash(arm_tag) % 997)
        log_every = max(1, total_st // 8)
        for stp in range(total_st):
            b, rt_vec = make_ds003500_mixed_batch(rng_train, per_mode, modes_all, rt_target_map)
            k_loc, kr = jax.random.split(k_loc)
            min_std = max(0.14, 0.34 * (1.0 - 0.58 * stp / max(1, total_st)))
            mls = np.array(onp.log(min_std), dtype=np.float32)

            if cold_start:
                s_new_val = np.array(0.20, dtype=np.float32)
                w_fc = np.array(fc_weight, dtype=np.float32)
                w_glm = np.array(glm_weight, dtype=np.float32)
                kl_w = np.array(3e-4, dtype=np.float32)
            elif stp < n_steps_2a:
                frac = float(stp) / max(1, n_steps_2a - 1)
                s_new_val = np.array(1.0 - 0.80 * frac, dtype=np.float32)
                w_fc = np.array(0.0, dtype=np.float32)
                w_glm = np.array(0.0, dtype=np.float32)
                kl_w = np.array(1e-4 + 2e-4 * frac, dtype=np.float32)
            else:
                frac_b = float(stp - n_steps_2a) / max(1, n_steps_2b - 1)
                s_new_val = np.array(0.20, dtype=np.float32)
                w_fc = np.array(fc_weight * frac_b, dtype=np.float32)
                w_glm = np.array(glm_weight * frac_b, dtype=np.float32)
                kl_w = np.array(3e-4, dtype=np.float32)

            if float(w_fc) > 0.0 or float(w_glm) > 0.0:
                p_cur, ost, diag = step_joint(
                    p_cur, ost, b.images, b.task_ids, b.labels, rt_vec, kr, s_new_val, mls, w_fc, w_glm, kl_w
                )
            else:
                p_cur, ost, diag = step_beh_only(
                    p_cur, ost, b.images, b.task_ids, b.labels, rt_vec, kr, s_new_val, mls, kl_w
                )
            if stp % log_every == 0 or stp == total_st - 1:
                g_fc_v, g_glm_v = diag_neuro_gnorms(p_cur, s_new_val)
                row = {
                    "step": stp,
                    **{k: float(v) for k, v in diag.items()},
                    "g_fc": float(g_fc_v),
                    "g_glm": float(g_glm_v),
                    "s_new": float(s_new_val),
                    "w_fc": float(w_fc),
                }
                hist.append(row)
                print(
                    f"  [{arm_tag} s={stp:04d} mixed] acc={row['acc_T']:.3f} rt={row['rt_pred']:.3f} "
                    f"|g_beh|={row['g_beh']:.2f} |g_fc|={row['g_fc']:.2f} |g_glm|={row['g_glm']:.2f} s_new={row['s_new']:.2f}",
                    flush=True,
                )
        return p_cur, hist

    # Controlled Arms 0, 1, 2 (true cold start from p_init), 3 (annealed homotopy from p_warm)
    p_beh_only, hist_beh = train_arm("arm1_beh_rt_only", p_warm, stage2a_steps, stage2b_steps // 2, fc_weight=0.0, glm_weight=0.0, cold_start=False)
    res_arm0_naive = evaluate_arm("arm0_naive_euclid", p_beh_only, P_euclid_j, F_none_j, new_edge_scale=1.0, zero_iti_zero=True)
    res_arm1 = evaluate_arm("arm1_beh_matched", p_beh_only, P_homol_j, F_dct_j, new_edge_scale=0.0, zero_iti_zero=False)

    p_cold, hist_cold = train_arm("arm2_cold_start", p_init, 0, cold_steps, fc_weight=fc_w_target, glm_weight=glm_w_target, cold_start=True)
    res_arm2 = evaluate_arm("arm2_cold_start", p_cold, P_homol_j, F_dct_j, new_edge_scale=0.20)

    p_homo, hist_homo = train_arm("arm3_annealed_homo", p_warm, stage2a_steps, stage2b_steps, fc_weight=fc_w_target, glm_weight=glm_w_target, cold_start=False)
    res_arm3 = evaluate_arm("arm3_annealed_homo", p_homo, P_homol_j, F_dct_j, new_edge_scale=0.20)
    res_arm3_strict_cocomac = evaluate_arm("diag_arm3_strict_cocomac", p_homo, P_homol_j, F_dct_j, new_edge_scale=0.0)
    save_checkpoint(os.path.join(out_dir, "checkpoint_arm3.pkl"), p_homo, hp_base, lags)

    # Precomputed-drive local constrained P_adapt sensitivity test (fast, no inner CT-MHSA rollout)
    cond_d_fix, rest_d_fix, c_eff_fix, met_y_fix = extract_drives_jit(p_homo, np.array(0.20, dtype=np.float32))
    p_logits = np.log(np.maximum(P_homol_j, 1e-6))
    opt_p = optax.adam(5e-2)
    ost_p = opt_p.init(p_logits)

    @jax.jit
    def adapt_p_step(pl, op):
        def lp(x):
            P_soft = jax.nn.softmax(x - 1e6 * (1.0 - support_j), axis=1)
            nf = _run_bold_from_drives(cond_d_fix, rest_d_fix, c_eff_fix, met_y_fix, P_soft, F_dct_j, dt_bold_s=0.15)
            return (
                (1.0 - _flat_triu_corr(nf["fc_100"], train_fc_j, tri))
                + 0.8 * (1.0 - _vec_cosine(nf["glm_arr_sng"], train_arr_sng_j))
                + 0.5 * (1.0 - _vec_cosine(nf["glm_nogo_go"], train_nogo_go_j))
                + 0.05 * np.mean((P_soft - P_homol_j) ** 2)
            )
        _, g = jax.value_and_grad(lp)(pl)
        u, op = opt_p.update(g, op, pl)
        return optax.apply_updates(pl, u), op

    for _ in range(40 if smoke else 120):
        p_logits, ost_p = adapt_p_step(p_logits, ost_p)
    P_adapt_j = jax.nn.softmax(p_logits - 1e6 * (1.0 - support_j), axis=1)
    res_arm3_padapt = evaluate_arm("arm3_p_adapt_test", p_homo, P_adapt_j, F_dct_j, new_edge_scale=0.20)

    # Arm 4: ADHD Executive Prefrontal SNR Attenuation Sweep (1.0 -> 0.38)
    print("\n=== ds003500 Arm 4: ADHD Executive Gain Attenuation Sweep ===", flush=True)
    adhd_sweep = []
    for cmult in (1.0, 0.75, 0.55, 0.38):
        ra = evaluate_arm(f"adhd_cue_{cmult:.2f}", p_homo, P_homol_j, F_dct_j, new_edge_scale=0.20, topdown_cue_mult=cmult)
        adhd_sweep.append({
            "cue_mult": cmult,
            "conj9_acc": ra["behavior"]["Conj19Sel_array"]["acc"],
            "conj9_rt": ra["behavior"]["Conj19Sel_array"]["rt"],
            "nogo9_fp": ra["behavior"]["Conj9Inh_no-go"]["fp_rate"],
            "fc_corr_adhd": float(onp.corrcoef(ra["fc_100"][tri], adhd_fc_np[tri])[0, 1]),
        })

    def _clean(r):
        return {k: v for k, v in r.items() if k not in ("fc_100", "glm_arr_sng", "glm_nogo_go", "ts_sel")}

    post_summary = summarize_connectome_posterior(p_homo, hp_base, _REGION_NAMES_76, top_k=12)
    out_json = {
        "noise_ceilings": emp_json["noise_ceilings_train_vs_test"],
        "arms": [_clean(res_arm0_naive), _clean(res_arm1), _clean(res_arm2), _clean(res_arm3), _clean(res_arm3_strict_cocomac), _clean(res_arm3_padapt)],
        "histories": {"beh": hist_beh, "cold": hist_cold, "homo": hist_homo},
        "posterior_edges": post_summary,
        "adhd_sweep": adhd_sweep,
    }
    with open(os.path.join(out_dir, "ds003500_results.json"), "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    _plot_ds003500_figures(
        out_dir, emp_json, emp, res_arm0_naive, res_arm1, res_arm2, res_arm3, res_arm3_padapt, hist_cold, hist_homo, adhd_sweep, maps
    )
    return out_json


def _plot_ds003500_figures(
    out_dir, emp_json, emp, res0, res1, res2, res3, res3p, hist_cold, hist_homo, adhd_sweep, maps
) -> None:
    test_beh = emp_json["cohorts"]["test"]["behavior"]
    adhd_beh = emp_json["cohorts"]["adhd"]["behavior"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    cond_keys = ["Feat19Sel_single", "Feat19Sel_array", "Conj19Sel_single", "Conj19Sel_array", "Conj1Inh_go", "Conj9Inh_no-go"]
    short = ["Feat1", "Feat9", "Conj1", "Conj9", "Go1", "NoGo9"]
    emp_acc = [test_beh[k + "_acc"]["mean"] for k in cond_keys]
    m1_acc = [res1["behavior"][k]["acc"] for k in cond_keys]
    m2_acc = [res2["behavior"][k]["acc"] for k in cond_keys]
    m3_acc = [res3["behavior"][k]["acc"] for k in cond_keys]
    x = onp.arange(len(short))
    w = 0.2
    axes[0].bar(x - 1.5 * w, emp_acc, w, label="Human Test (n=8)")
    axes[0].bar(x - 0.5 * w, m1_acc, w, label="Arm 1 BehOnly")
    axes[0].bar(x + 0.5 * w, m2_acc, w, label="Arm 2 ColdStart")
    axes[0].bar(x + 1.5 * w, m3_acc, w, label="Arm 3 Homotopy")
    axes[0].set_xticks(x, short)
    axes[0].set_ylim(0.25, 1.05)
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("ds003500 Held-Out Behavioral Accuracy")
    axes[0].legend(fontsize=7)

    n_x = [1, 9]
    axes[1].plot(n_x, [test_beh["Feat19Sel_single_rt"]["mean"], test_beh["Feat19Sel_array_rt"]["mean"]], "o--", label="Human Test Feat")
    axes[1].plot(n_x, [test_beh["Conj19Sel_single_rt"]["mean"], test_beh["Conj19Sel_array_rt"]["mean"]], "s--", label="Human Test Conj")
    axes[1].plot(n_x, [res3["behavior"]["Feat19Sel_single"]["rt"], res3["behavior"]["Feat19Sel_array"]["rt"]], "o-", label="Arm 3 Feat")
    axes[1].plot(n_x, [res3["behavior"]["Conj19Sel_single"]["rt"], res3["behavior"]["Conj19Sel_array"]["rt"]], "s-", label="Arm 3 Conj")
    axes[1].set_xticks([1, 9], ["1 item", "3x3 (9)"])
    axes[1].set_ylabel("Mean Reaction Time (s)")
    axes[1].set_title("Visual Search RT Slope (Feature vs Conj)")
    axes[1].legend(fontsize=7)

    lbls_c = ["Healthy Test", "Arm 3 Intact", "ADHD Empirical", "Arm 4 SNR=0.38"]
    fp_vals = [
        test_beh["Conj9Inh_no-go_fp_rate"]["mean"],
        adhd_sweep[0]["nogo9_fp"],
        adhd_beh["Conj9Inh_no-go_fp_rate"]["mean"],
        adhd_sweep[-1]["nogo9_fp"],
    ]
    axes[2].bar(onp.arange(4), fp_vals, color=["#2b7bba", "#44a044", "#d95f02", "#e7298a"])
    axes[2].set_xticks(onp.arange(4), lbls_c, rotation=14, fontsize=8)
    axes[2].set_ylabel("Conj9 No-Go False-Alarm Rate")
    axes[2].set_title("Response Inhibition Breakdown")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ds003500_behavior_and_rt.png"), dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    emp_fc = emp["test_fc_mean"]
    sim_fc = res3["fc_100"]
    comb = onp.tril(sim_fc, -1) + onp.triu(emp_fc, 1) + onp.eye(100)
    im = axes[0].imshow(comb, cmap="RdBu_r", vmin=-0.8, vmax=0.8)
    axes[0].set_title(f"Schaefer-100 FC (Upper=Test, Lower=Arm 3)\nr={res3['test_fc_r']:+.3f} (ceiling=0.939)")
    axes[0].set_xlabel("ROI 0..99 (LH then RH)")
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    grp = maps["groups"]
    ts_emp = onp.mean(emp["test_ts_quasiraw_Conj19Sel"][grp["vis"]], axis=0)
    ts_sim = onp.mean(res3["ts_sel"][grp["vis"]], axis=0)
    tr_t = onp.arange(156) * 3.0
    axes[1].plot(tr_t, ts_emp, label="Human Test VisCent (Conj19Sel)", lw=1.6)
    axes[1].plot(tr_t, ts_sim, label="Model Arm 3 VisCent", lw=1.5, alpha=0.85)
    axes[1].set_xlabel("Scanner Time (s)")
    axes[1].set_ylabel("Normalized BOLD (z)")
    r_ts = float(onp.corrcoef(ts_emp, ts_sim)[0, 1]) if onp.std(ts_sim) > 1e-6 else 0.0
    axes[1].set_title(f"Continuous 468s Scanner BOLD (r={r_ts:+.3f})")
    axes[1].legend(fontsize=8)

    g_emp = emp["test_glm_arr_minus_sng_quasiraw"]
    g_sim = res3["glm_arr_sng"]
    axes[2].scatter(g_emp, g_sim, alpha=0.75, s=22)
    axes[2].scatter(g_emp[grp["vis"]], g_sim[grp["vis"]], c="red", s=28, label="Visual")
    axes[2].scatter(g_emp[grp["dmn"]], g_sim[grp["dmn"]], c="gray", s=26, label="DMN")
    axes[2].axhline(0, color="k", lw=0.5, ls="--")
    axes[2].axvline(0, color="k", lw=0.5, ls="--")
    axes[2].set_xlabel("Human Held-Out Test Array9 > Single1")
    axes[2].set_ylabel("Arm 3 Simulated GLM")
    axes[2].set_title(
        f"100-ROI Array>Single GLM\n(r={res3['test_arr_sng_r']:+.3f}, P_adapt={res3p['test_arr_sng_r']:+.3f})",
        fontsize=10,
    )
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ds003500_bold_glm_and_fc.png"), dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    arms = [res0, res1, res2, res3, res3p]
    anames = ["Arm0\nNaive", "Arm1\nBehOnly", "Arm2\nColdStart", "Arm3\nHomotopy", "Arm3+\nP_adapt"]
    xa = onp.arange(len(arms))
    axes[0].bar(xa - 0.25, [r["test_fc_r"] for r in arms], 0.25, label="Test FC r")
    axes[0].bar(xa, [r["test_arr_sng_r"] for r in arms], 0.25, label="Array>Single r")
    axes[0].bar(xa + 0.25, [r["test_nogo_go_r"] for r in arms], 0.25, label="NoGo>Go r")
    axes[0].set_xticks(xa, anames, fontsize=8)
    axes[0].set_ylabel("Held-Out Test Correlation (r)")
    axes[0].set_title("ds003500 Failure-Mode Waterfall")
    axes[0].legend(fontsize=7)

    sc = [h["step"] for h in hist_cold]
    sh = [h["step"] for h in hist_homo]
    axes[1].plot(sc, [h["g_beh"] for h in hist_cold], "--", label="Cold |g_beh|")
    axes[1].plot(sc, [h["g_fc"] * 24.0 for h in hist_cold], "--", label="Cold w*|g_fc|")
    axes[1].plot(sh, [h["g_beh"] for h in hist_homo], "-", label="Homo |g_beh|")
    axes[1].plot(sh, [h["g_glm"] * 5.0 for h in hist_homo], "-", label="Homo w*|g_glm|")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Training Step")
    axes[1].set_ylabel("Gradient L2 Norm (log)")
    axes[1].set_title("Multi-Objective Gradient Balance")
    axes[1].legend(fontsize=7)

    cm = [r["cue_mult"] for r in adhd_sweep]
    axes[2].plot(cm, [r["conj9_rt"] for r in adhd_sweep], "o-", label="Model Conj9 RT (s)")
    axes[2].axhline(adhd_beh["Conj19Sel_array_rt"]["mean"], ls="--", color="tab:orange", label="Human ADHD RT")
    axes[2].invert_xaxis()
    axes[2].set_xlabel("Executive Prefrontal SNR Multiplier")
    axes[2].set_ylabel("Conj9 Array RT (s)")
    axes[2].set_title("ADHD Prefrontal SNR Perturbation")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ds003500_failure_modes_and_adhd.png"), dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/fit_ds003500")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    run_fit_ds003500(args.out, smoke=args.smoke)
    print(f"\nfit_ds003500 finished in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
