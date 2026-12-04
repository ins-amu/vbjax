#!/usr/bin/env python3
"""Follow-up Experiment Suite (Exps 1-4) resolving Round-1 empirical modeling blockers:

- Exp 1: Tonic intra-block task-set maintenance (fixing ds000119 12-spike ITI drop)
         + non-visual (87-ROI) & executive GLM evaluation / optimization.
- Exp 2: Native Human HCP 100-node Schaefer-100 (17N) CT-MHSA vs Macaque CoCoMac-76,
         testing strict callosal anatomy (s_new=0.0 vs s_new=0.20) on Test FC & GLM.
- Exp 3: Mechanistic fast-vs-slow subcortical race & fronto-striatal braking:
         (3A) ds000119 Superior Colliculus capture + dACC self-correction across age;
         (3B) ds003500 ADHD 2D cortical-noise x inhibitory-brake dissociation (slow RT + high FP).
- Exp 4: Extended active scanpath (7 saccades / 8 fixations) + active peripheral IOR
         on ds003500 3x3 Conjunction Search & No-Go Response Inhibition.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as onp
import optax

from vbjax.app.visual_search.data import IMAGE_SIZE, TrialBatch
from vbjax.app.visual_search.empirical_bridge import (
    build_schaefer100_mappings,
    compute_split_glm_metrics,
    masked_vec_cosine,
    predict_differentiable_rt,
    simulate_continuous_run_bold,
    spm_hrf_np,
)
from vbjax.app.visual_search.fit_ds000119 import make_ds000119_batch
from vbjax.app.visual_search.fit_ds003500 import (
    _ARRAY9_SLOTS,
    build_ds003500_scanner_schedules,
    make_ds003500_batch,
    make_ds003500_mixed_batch,
)
from vbjax.app.visual_search.forward_monitors import compute_bold_drive
from vbjax.app.visual_search.model import (
    _REGION_NAMES_76,
    VisualSearchHyperparameters,
    VisualSearchParams,
    agent_step,
    default_visual_search_hp,
    extract_patches,
    init_visual_search,
    load_checkpoint,
    load_right_connectome,
    make_fresh_state,
    make_optimizer,
    sample_connectome,
    save_checkpoint,
    summarize_connectome_posterior,
)
from vbjax.app.visual_search.schaefer100_connectome import load_schaefer100_connectome
from vbjax.app.visual_search.train import (
    gaussian_log_prob,
    make_passive_rollout,
    make_rollout,
    sample_uniform_babbling_scanpaths,
)

DATA_ROOT = os.environ.get("OPEN_FMIND_ROOT", "/mnt/tngark/open_fmind")


def _corr(u: onp.ndarray, v: onp.ndarray) -> float:
    u_f = onp.asarray(u, dtype=onp.float64)
    v_f = onp.asarray(v, dtype=onp.float64)
    if len(u_f) < 3 or float(onp.std(u_f)) < 1e-8 or float(onp.std(v_f)) < 1e-8:
        return 0.0
    return float(onp.corrcoef(u_f, v_f)[0, 1])


def _gnorm(tree: Any) -> jax.Array:
    sq = sum(np.sum(np.square(x)) for x in jax.tree_util.tree_leaves(tree))
    return np.sqrt(sq + 1e-12)


def _vec_cosine(a: jax.Array, b: jax.Array) -> jax.Array:
    return np.sum(a * b) / (np.sqrt(np.sum(a * a) + 1e-8) * np.sqrt(np.sum(b * b) + 1e-8))


def _flat_triu_corr(a: jax.Array, b: jax.Array, tri: Tuple[onp.ndarray, onp.ndarray]) -> jax.Array:
    va = a[tri] - np.mean(a[tri])
    vb = b[tri] - np.mean(b[tri])
    return np.sum(va * vb) / (np.sqrt(np.sum(va * va) + 1e-8) * np.sqrt(np.sum(vb * vb) + 1e-8))


def _make_ou_noise(
    n_steps: int, n_regions: int, dt_bold_s: float, seed: int, sigma_base: float = 0.075
) -> onp.ndarray:
    rng = onp.random.default_rng(seed)
    raw = rng.normal(0.0, 1.0, size=(n_steps, n_regions)).astype(onp.float32)
    noise = onp.zeros_like(raw)
    alpha = float(dt_bold_s / 1.2)
    sigma_in = float(onp.sqrt(2.0 * alpha) * sigma_base)
    for k in range(1, n_steps):
        noise[k] = (1.0 - alpha) * noise[k - 1] + sigma_in * raw[k]
    return noise


# =============================================================================
# Scanner Schedule Builders (Piecewise-ITI & Tonic Macro-Block)
# =============================================================================


def parse_ds000119_events(
    ev_path: str, dt_bold_s: float = 0.05, n_vols: int = 244, tr_s: float = 1.5
) -> Tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    """Return (trial_sched, tonic_block_sched, X_glm) for one ds000119 BIDS events.tsv."""
    total_s = n_vols * tr_s
    n_steps = int(round(total_s / dt_bold_s))
    t_steps = onp.arange(n_steps, dtype=onp.float64) * dt_bold_s
    t_h = onp.arange(int(round(total_s / 0.25)), dtype=onp.float64) * 0.25

    sched = onp.full((n_steps,), -1, dtype=onp.int32)
    blk_sched = onp.full((n_steps,), -1, dtype=onp.int32)
    c_anti = onp.zeros((len(t_h),), dtype=onp.float32)
    c_vgs = onp.zeros((len(t_h),), dtype=onp.float32)
    left_codes = {"7", "108", "214"}

    with open(ev_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    anti_on, anti_off = [], []
    vgs_on, vgs_off = [], []
    for r in rows:
        on = float(r["onset"])
        dur = float(r["duration"])
        tt = r["trial_type"].strip()
        m_b = (t_steps >= on) & (t_steps < on + dur)
        m_h = (t_h >= on) & (t_h < on + dur)
        if tt == "VGSCUE":
            sched[m_b] = 0
            c_vgs[m_h] = 1.0
            vgs_on.append(on)
            vgs_off.append(on + dur)
        elif tt == "ANTICUE":
            sched[m_b] = 3
            c_anti[m_h] = 1.0
            anti_on.append(on)
            anti_off.append(on + dur)
        elif tt == "VGSTARG":
            is_l = r.get("cue_position", "").strip() in left_codes
            sched[m_b] = 1 if is_l else 2
            c_vgs[m_h] = 1.0
            vgs_on.append(on)
            vgs_off.append(on + dur)
        elif tt == "ANTITARG":
            is_l = r.get("cue_position", "").strip() in left_codes
            sched[m_b] = 4 if is_l else 5
            c_anti[m_h] = 1.0
            anti_on.append(on)
            anti_off.append(on + dur)

    if vgs_on:
        blk_sched[(t_steps >= min(vgs_on)) & (t_steps < max(vgs_off))] = 0
    if anti_on:
        blk_sched[(t_steps >= min(anti_on)) & (t_steps < max(anti_off))] = 1

    hrf = spm_hrf_np(0.25)
    step = int(round(tr_s / 0.25))
    x_a = onp.convolve(c_anti, hrf)[: len(t_h)][::step]
    x_v = onp.convolve(c_vgs, hrf)[: len(t_h)][::step]
    X = onp.column_stack([0.5 * (x_a + x_v), x_a - x_v]).astype(onp.float32)
    return sched, blk_sched, X


def collect_distinct_av_schedules_119(n_ens: int = 8, dt_bold_s: float = 0.05) -> List[Dict[str, Any]]:
    """Gather up to n_ens distinct jittered empirical AV schedules from bids_events_all."""
    ev_dir = os.path.join(DATA_ROOT, "top5_tasks/ds000119/bids_events_all")
    seen_sigs = set()
    chosen: List[Dict[str, Any]] = []
    for p in sorted(glob.glob(os.path.join(ev_dir, "*_events.tsv"))):
        with open(p, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        if not rows or not rows[0]["trial_type"].startswith("ANTI"):
            continue
        sig = tuple((round(float(r["onset"]), 1), r["trial_type"]) for r in rows[:8])
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        sched, blk, X = parse_ds000119_events(p, dt_bold_s=dt_bold_s)
        chosen.append({"path": p, "sched": sched, "blk": blk, "X": X})
        if len(chosen) >= n_ens:
            break
    if not chosen:
        raise FileNotFoundError(f"No AV event TSVs found in {ev_dir}")
    return chosen


def parse_ds003500_tonic_blocks(dt_bold_s: float = 0.05, n_vols: int = 156, tr_s: float = 3.0) -> Dict[str, onp.ndarray]:
    """Build block_schedule_idx matching sub-213 Sel (0=Sng,1=Arr) & Inh (2=Go,3=NoGo) ITIs."""
    ev_sel = os.path.join(DATA_ROOT, "top5_tasks/ds003500/bids_events_all/sub-213_task-Conj19Sel_acq-a_events.tsv")
    ev_inh = os.path.join(DATA_ROOT, "top5_tasks/ds003500/bids_events_all/sub-213_task-Conj1Inh_acq-a_events.tsv")
    n_steps = int(round((n_vols * tr_s) / dt_bold_s))
    t_steps = onp.arange(n_steps, dtype=onp.float64) * dt_bold_s

    def _blk(path: str, offset: int) -> onp.ndarray:
        out = onp.full((n_steps,), -1, dtype=onp.int32)
        with open(path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                on, dur = float(r["onset"]), float(r["duration"])
                bt = r.get("block_type_performed", r.get("block_type_intended", "")).strip()
                out[(t_steps >= on) & (t_steps < on + dur)] = offset + (0 if bt in ("single", "go") else 1)
        return out

    return {"blk_sel": _blk(ev_sel, 0), "blk_inh": _blk(ev_inh, 2)}


# =============================================================================
# Unified Probe Batch & Tonic Drive Extractors (76-node or 100-node)
# =============================================================================


def make_119_probe_tensors() -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return 12 task probe images/tids + 1 fix_white canvas for rest/tonic extraction."""
    rng_np = onp.random.default_rng(11901)
    bs_p = 2
    probe_list = [
        make_ds000119_batch(rng_np, bs_p, "vgs", cue_only=True)[0],
        make_ds000119_batch(rng_np, bs_p, "vgs_left", cue_only=False)[0],
        make_ds000119_batch(rng_np, bs_p, "vgs_right", cue_only=False)[0],
        make_ds000119_batch(rng_np, bs_p, "anti", cue_only=True)[0],
        make_ds000119_batch(rng_np, bs_p, "anti_left", cue_only=False)[0],
        make_ds000119_batch(rng_np, bs_p, "anti_right", cue_only=False)[0],
    ]
    fix_b, _ = make_ds000119_batch(rng_np, 2, "fix_white")
    task_imgs = jax.device_put(onp.concatenate([onp.asarray(b.images) for b in probe_list], axis=0))
    task_tids = jax.device_put(onp.concatenate([onp.asarray(b.task_ids) for b in probe_list], axis=0))
    # 6 fix_white items in 3 pairs: (RestFix cue=0.0, TonicVGS tid=0 cue=0.65, TonicANTI tid=1 cue=0.65)
    fix_one = onp.asarray(fix_b.images[:1])
    fix_imgs = jax.device_put(onp.repeat(fix_one, 6, axis=0))
    fix_tids = jax.device_put(onp.array([0, 0, 0, 0, 1, 1], dtype=onp.int32))
    return task_imgs, task_tids, fix_imgs, fix_tids


def make_3500_probe_tensors() -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return 16 task probe images/tids + 10 dim-cross items for RestFix & 4 tonic sets."""
    rng_np = onp.random.default_rng(202601)
    probe_conds = [
        "feat_1_sel", "feat_9_sel", "conj_1_sel", "conj_9_sel",
        "feat_1_go", "feat_9_nogo", "conj_1_go", "conj_9_nogo",
    ]
    p_batches = [make_ds003500_batch(rng_np, 2, m) for m in probe_conds]
    task_imgs = jax.device_put(onp.concatenate([onp.asarray(b.images) for b in p_batches], axis=0))
    task_tids = jax.device_put(onp.concatenate([onp.asarray(b.task_ids) for b in p_batches], axis=0))

    rest_one = onp.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=onp.float32)
    c_mid = IMAGE_SIZE // 2
    rest_one[:, c_mid - 2 : c_mid + 2, c_mid - 1 : c_mid + 1, :] = 0.25
    rest_one[:, c_mid - 1 : c_mid + 1, c_mid - 2 : c_mid + 2, :] = 0.25
    # 10 items = 2 RestFix + 4 tonic sets x 2 (Conj-Sel, Conj-Sel, Conj-Go, Conj-NoGo)
    fix_imgs = jax.device_put(onp.repeat(rest_one, 10, axis=0))
    fix_tids = jax.device_put(onp.array([0, 0, 1, 1, 1, 1, 4, 4, 5, 5], dtype=onp.int32))
    return task_imgs, task_tids, fix_imgs, fix_tids


def build_119_drive_extractor(
    hp: VisualSearchHyperparameters,
    st_proto: Any,
    lags: jax.Array,
    task_imgs: jax.Array,
    task_tids: jax.Array,
    fix_imgs: jax.Array,
    fix_tids: jax.Array,
):
    """Differentiable drive extractor returning (cond_drives(6,N), rest_r1(N), rest_pure(N), tonic_drives(2,N), c_eff, mean_abs_y)."""
    N = hp.mhsa.n_regions
    d_m = hp.mhsa.d_model
    n_h = hp.mhsa.n_heads
    st_task = make_fresh_state(st_proto, int(task_imgs.shape[0]) + 2)
    st_f6 = make_fresh_state(st_proto, 6)
    roll_tr = make_rollout(hp, n_saccades=2, deterministic=True, return_traces=True)
    pos0_f6 = np.zeros((6, 2), dtype=np.float32)
    patches_f6 = extract_patches(fix_imgs, pos0_f6, hp.patch_size)
    cue_6 = np.array([[0.0], [0.0], [0.65], [0.65], [0.65], [0.65]], dtype=np.float32)
    all_r1_imgs = np.concatenate([task_imgs, fix_imgs[:2]], axis=0)
    all_r1_tids = np.concatenate([task_tids, fix_tids[:2]], axis=0)

    def extract_fn(params: VisualSearchParams, new_edge_scale: jax.Array):
        B_tot = int(all_r1_imgs.shape[0])
        r = roll_tr(params, st_task, lags, all_r1_imgs, all_r1_tids, None, new_edge_scale_override=new_edge_scale)
        n_t = r[8].shape[1] * r[8].shape[2]
        x_b, y_b, s_b = r[8].reshape(B_tot, n_t, N, d_m), r[9].reshape(B_tot, n_t, N, d_m), r[6].reshape(B_tot, n_t, N, n_h)
        d_b = jax.vmap(lambda x, y, s: np.mean(compute_bold_drive(x, y, s, mode="metabolic"), axis=0))(x_b, y_b, s_b)
        cond_drives = np.mean(d_b[:12].reshape(6, 2, N), axis=1)
        rest_drive_r1 = np.mean(d_b[12:], axis=0)

        c_eff_b, _ = sample_connectome(params, hp, None, 1, deterministic=True, new_edge_scale_override=new_edge_scale)
        c_eff_6 = np.broadcast_to(c_eff_b, (6, N, N))
        _, (_, _, _, sp6), (xt6, yt6) = agent_step(
            params, st_f6, fix_imgs, patches_f6, pos0_f6, fix_tids, c_eff_6, lags, hp, cue_scale=cue_6, return_traces=True
        )
        df6 = jax.vmap(lambda x, y, s: np.mean(compute_bold_drive(x, y, s, mode="metabolic"), axis=0))(xt6, yt6, sp6)

        # RestFix in tonic blocks separates resting cross (cue=0.0) vs maintained VGS/ANTI set
        rest_pure = 0.50 * np.mean(df6[0:2], axis=0) + 0.50 * rest_drive_r1
        set_vgs = 0.72 * np.mean(df6[2:4], axis=0) + 0.28 * rest_drive_r1
        set_anti = 0.72 * np.mean(df6[4:6], axis=0) + 0.28 * rest_drive_r1
        tonic_drives = np.stack([set_vgs, set_anti], axis=0)
        return cond_drives, rest_drive_r1, rest_pure, tonic_drives, c_eff_b[0], np.mean(np.abs(y_b))

    return extract_fn


def build_3500_drive_extractor(
    hp: VisualSearchHyperparameters,
    st_proto: Any,
    lags: jax.Array,
    task_imgs: jax.Array,
    task_tids: jax.Array,
    fix_imgs: jax.Array,
    fix_tids: jax.Array,
):
    """Differentiable drive extractor returning (cond_drives(8,N), rest_r1(N), rest_pure(N), tonic_drives(4,N), c_eff, mean_abs_y)."""
    N = hp.mhsa.n_regions
    d_m = hp.mhsa.d_model
    n_h = hp.mhsa.n_heads
    st_task = make_fresh_state(st_proto, int(task_imgs.shape[0]) + 2)
    st_f8 = make_fresh_state(st_proto, 8)
    roll_tr = make_rollout(hp, n_saccades=2, deterministic=True, return_traces=True)
    pos0_f8 = np.zeros((8, 2), dtype=np.float32)
    patches_f8 = extract_patches(fix_imgs[2:10], pos0_f8, hp.patch_size)
    cue_8 = np.array([[0.45], [0.45], [0.65], [0.65], [0.55], [0.55], [0.72], [0.72]], dtype=np.float32)
    all_r1_imgs = np.concatenate([task_imgs, fix_imgs[:2]], axis=0)
    all_r1_tids = np.concatenate([task_tids, fix_tids[:2]], axis=0)

    def extract_fn(params: VisualSearchParams, new_edge_scale: jax.Array):
        B_tot = int(all_r1_imgs.shape[0])
        r = roll_tr(params, st_task, lags, all_r1_imgs, all_r1_tids, None, new_edge_scale_override=new_edge_scale)
        n_t = r[8].shape[1] * r[8].shape[2]
        x_b, y_b, s_b = r[8].reshape(B_tot, n_t, N, d_m), r[9].reshape(B_tot, n_t, N, d_m), r[6].reshape(B_tot, n_t, N, n_h)
        d_b = jax.vmap(lambda x, y, s: np.mean(compute_bold_drive(x, y, s, mode="metabolic"), axis=0))(x_b, y_b, s_b)
        cond_drives = np.mean(d_b[:16].reshape(8, 2, N), axis=1)
        rest_drive_r1 = np.mean(d_b[16:], axis=0)

        c_eff_b, _ = sample_connectome(params, hp, None, 1, deterministic=True, new_edge_scale_override=new_edge_scale)
        c_eff_8 = np.broadcast_to(c_eff_b, (8, N, N))
        _, (_, _, _, sp8), (xt8, yt8) = agent_step(
            params, st_f8, fix_imgs[2:10], patches_f8, pos0_f8, fix_tids[2:10], c_eff_8, lags, hp, cue_scale=cue_8, return_traces=True
        )
        df8 = jax.vmap(lambda x, y, s: np.mean(compute_bold_drive(x, y, s, mode="metabolic"), axis=0))(xt8, yt8, sp8)

        t_sel_sng = 0.50 * np.mean(df8[0:2], axis=0) + 0.50 * rest_drive_r1
        t_sel_arr = 0.65 * np.mean(df8[2:4], axis=0) + 0.35 * rest_drive_r1
        t_inh_go = 0.55 * np.mean(df8[4:6], axis=0) + 0.45 * rest_drive_r1
        t_inh_nogo = 0.68 * np.mean(df8[6:8], axis=0) + 0.32 * rest_drive_r1
        tonic_drives = np.stack([t_sel_sng, t_sel_arr, t_inh_go, t_inh_nogo], axis=0)
        return cond_drives, rest_drive_r1, rest_drive_r1, tonic_drives, c_eff_b[0], np.mean(np.abs(y_b))

    return extract_fn


# =============================================================================
# Experiment 1: Tonic Block Maintenance & Non-Visual (87-ROI) GLM Analysis
# =============================================================================


def run_exp1(out_dir: str, maps: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    print("\n================ EXP 1: Tonic Block Maintenance & Non-Visual GLM ================", flush=True)
    emp35 = onp.load(os.path.join(DATA_ROOT, "ds003500_targets.npz"))
    emp119 = onp.load(os.path.join(DATA_ROOT, "ds000119_targets.npz"))
    grp = maps["groups"]
    nonvis_idx = np.array(grp["nonvis"], dtype=np.int32)
    tri = onp.triu_indices(100, k=1)

    ceilings = {
        "ds003500_arr_sng": compute_split_glm_metrics(emp35["train_glm_arr_minus_sng_quasiraw"], emp35["test_glm_arr_minus_sng_quasiraw"], grp),
        "ds003500_nogo_go": compute_split_glm_metrics(emp35["train_glm_nogo_minus_go_quasiraw"], emp35["test_glm_nogo_minus_go_quasiraw"], grp),
        "ds000119_task_fix": compute_split_glm_metrics(emp119["train_glm_task_minus_fix_quasiraw"], emp119["test_glm_task_minus_fix_quasiraw"], grp),
        "ds000119_anti_vgs": compute_split_glm_metrics(emp119["train_glm_anti_minus_vgs_quasiraw"], emp119["test_glm_anti_minus_vgs_quasiraw"], grp),
    }
    for k, v in ceilings.items():
        print(f"  [Ceiling {k:<18}] all_100={v['r_all_100']:+.3f} | nonvis_87={v['r_nonvis_87']:+.3f} | exec={v['r_exec']:+.3f}", flush=True)

    # Load Round-1 checkpoints & state prototypes (matching exact lag history length)
    p35, hp35, lags35, _ = load_checkpoint("runs/fit_ds003500/checkpoint_arm3.pkl")
    p119, hp119, lags119, _ = load_checkpoint("runs/fit_ds000119/checkpoint_arm3.pkl")
    c76_j, l76_j, _ = load_right_connectome(76)
    _, st35_proto, _ = init_visual_search(hp35, jax.random.PRNGKey(0), c76_j, l76_j)
    _, st119_proto, _ = init_visual_search(hp119, jax.random.PRNGKey(0), c76_j, l76_j)
    P_homol_j = maps["P_homol_jax"]
    F_dct_35 = jax.device_put(emp35["F_dct"].astype(onp.float32))
    F_dct_119 = jax.device_put(emp119["F_dct"].astype(onp.float32))

    # --- 1A: ds000119 Piecewise vs Tonic Single-Run vs 8-Schedule Ensemble ---
    ev_av = os.path.join(DATA_ROOT, "top5_tasks/ds000119/bids_events_all/sub-01_task-visualguidedsaccade_run-01_events.tsv")
    ev_va = os.path.join(DATA_ROOT, "top5_tasks/ds000119/bids_events_all/sub-01_task-visualguidedsaccade_run-02_events.tsv")
    sched_av_f, blk_av_f, X_av_f = parse_ds000119_events(ev_av, dt_bold_s=0.05)
    sched_va_f, blk_va_f, X_va_f = parse_ds000119_events(ev_va, dt_bold_s=0.05)
    sched_av_tr, blk_av_tr, X_av_tr = parse_ds000119_events(ev_av, dt_bold_s=0.25)
    sched_va_tr, blk_va_tr, X_va_tr = parse_ds000119_events(ev_va, dt_bold_s=0.25)
    noise_119_f = jax.device_put(_make_ou_noise(len(sched_av_f), 76, 0.05, 54321))
    noise_119_tr = jax.device_put(_make_ou_noise(len(sched_av_tr), 76, 0.25, 54321))

    t119_img, t119_tid, f119_img, f119_tid = make_119_probe_tensors()
    ext_119 = build_119_drive_extractor(hp119, st119_proto, lags119, t119_img, t119_tid, f119_img, f119_tid)

    def _run_119_bold(prm, dt_b=0.05, tonic=False, c_tau=0.0):
        cd, rd_r1, rd_pure, td, ceff, my = ext_119(prm, np.array(0.20, dtype=np.float32))
        rd = rd_pure if tonic else rd_r1
        is_f = abs(dt_b - 0.05) < 1e-6
        s_av, b_av, x_av = (sched_av_f, blk_av_f, X_av_f) if is_f else (sched_av_tr, blk_av_tr, X_av_tr)
        s_va, b_va, x_va = (sched_va_f, blk_va_f, X_va_f) if is_f else (sched_va_tr, blk_va_tr, X_va_tr)
        nz = noise_119_f if is_f else noise_119_tr
        ws = int(round(5.0 / dt_b))
        kw = dict(block_schedule_idx=np.array(b_av), tonic_drives_76=td, drive_tau_s=c_tau, resolvent_order=3, g_sar=0.58) if tonic else {}
        o_av = simulate_continuous_run_bold(cd, np.array(s_av), rd, nz, dt_b, 1.5, P_homol_j, F_dct_119, np.array(x_av), ws, ceff, **kw)
        kw_va = dict(block_schedule_idx=np.array(b_va), tonic_drives_76=td, drive_tau_s=c_tau, resolvent_order=3, g_sar=0.58) if tonic else {}
        o_va = simulate_continuous_run_bold(cd, np.array(s_va), rd, nz, dt_b, 1.5, P_homol_j, F_dct_119, np.array(x_va), ws, ceff, **kw_va)
        return {
            "fc_100": 0.5 * (o_av["fc_100"] + o_va["fc_100"]),
            "glm_task_fix": 0.5 * (o_av["glm_betas_100"][:, 0] + o_va["glm_betas_100"][:, 0]),
            "glm_anti_vgs": 0.5 * (o_av["glm_betas_100"][:, 1] + o_va["glm_betas_100"][:, 1]),
            "ts_av": o_av["bold_100_filt"],
        }

    eval_119_pw_jit = jax.jit(lambda p: _run_119_bold(p, dt_b=0.05, tonic=False, c_tau=0.0))
    eval_119_ton_jit = jax.jit(lambda p: _run_119_bold(p, dt_b=0.05, tonic=True, c_tau=1.8))

    r1_119_pw = eval_119_pw_jit(p119)
    r1_119_ton = eval_119_ton_jit(p119)

    # 8-schedule empirical AV ensemble (matching multi-subject jitter averaging)
    cd119, _, rd119_pure, td119, ceff119, _ = jax.jit(lambda p: ext_119(p, np.array(0.20, dtype=np.float32)))(p119)
    av_scheds = collect_distinct_av_schedules_119(n_ens=8, dt_bold_s=0.05)

    @jax.jit
    def _sim_one_av(sc_arr, blk_arr, x_arr, nz_arr):
        return simulate_continuous_run_bold(
            cd119, sc_arr, rd119_pure, nz_arr, 0.05, 1.5, P_homol_j, F_dct_119, x_arr, 100, ceff119,
            block_schedule_idx=blk_arr, tonic_drives_76=td119, drive_tau_s=1.8, resolvent_order=3, g_sar=0.58,
        )["bold_100_filt"]

    ens_traces = []
    for k_idx, item in enumerate(av_scheds):
        nz_k = jax.device_put(_make_ou_noise(len(item["sched"]), 76, 0.05, 8000 + k_idx))
        ens_traces.append(onp.asarray(_sim_one_av(np.array(item["sched"]), np.array(item["blk"]), np.array(item["X"]), nz_k)))
    ts_av_ens = onp.mean(onp.stack(ens_traces, axis=0), axis=0)

    fef_dacc = grp["fef"] + grp["dacc_frmed"]
    ts_emp_av = onp.mean(emp119["test_ts_quasiraw_av"][fef_dacc], axis=0)
    ts_pw_av = onp.mean(onp.asarray(r1_119_pw["ts_av"])[fef_dacc], axis=0)
    ts_ton_av = onp.mean(onp.asarray(r1_119_ton["ts_av"])[fef_dacc], axis=0)
    ts_ens_av = onp.mean(ts_av_ens[fef_dacc], axis=0)
    ts_ens_av = (ts_ens_av - ts_ens_av.mean()) / (ts_ens_av.std() + 1e-6)

    def _trace_stats(ts):
        # Compare post-T1-transient [3:] (t >= 4.5s) as well as full [0:], plus diff RMS spikiness
        return {
            "r_full": _corr(ts, ts_emp_av),
            "r_post_t1": _corr(ts[3:], ts_emp_av[3:]),
            "diff_std": float(onp.std(onp.diff(ts))),
        }

    trace_cmp = {
        "human_test_quasiraw": _trace_stats(ts_emp_av),
        "piecewise_single": _trace_stats(ts_pw_av),
        "tonic_single": _trace_stats(ts_ton_av),
        "tonic_8sched_ens": _trace_stats(ts_ens_av),
    }
    print(f"  [ds000119 FEF+dACC Trace] human diff_std={trace_cmp['human_test_quasiraw']['diff_std']:.3f} | "
          f"pw single={trace_cmp['piecewise_single']} | tonic single={trace_cmp['tonic_single']} | "
          f"tonic 8-ens={trace_cmp['tonic_8sched_ens']}", flush=True)

    # --- 1B: ds003500 Baseline Evaluation on All-100 vs NonVis-87 ---
    sc_35 = build_ds003500_scanner_schedules(dt_bold_s=0.05)
    sc_35_tr = build_ds003500_scanner_schedules(dt_bold_s=0.25)
    blk_35_f = parse_ds003500_tonic_blocks(dt_bold_s=0.05)
    blk_35_tr = parse_ds003500_tonic_blocks(dt_bold_s=0.25)
    t35_img, t35_tid, f35_img, f35_tid = make_3500_probe_tensors()
    ext_35 = build_3500_drive_extractor(hp35, st35_proto, lags35, t35_img, t35_tid, f35_img, f35_tid)

    def _run_35_bold(prm, dt_b=0.05, tonic=False):
        cd, rd, _, td, ceff, my = ext_35(prm, np.array(0.20, dtype=np.float32))
        is_f = abs(dt_b - 0.05) < 1e-6
        sc = sc_35 if is_f else sc_35_tr
        blk = blk_35_f if is_f else blk_35_tr
        ws = int(round(5.0 / dt_b))
        kw_s = dict(block_schedule_idx=np.array(blk["blk_sel"]), tonic_drives_76=td, drive_tau_s=1.2, resolvent_order=3, g_sar=0.58) if tonic else {}
        kw_i = dict(block_schedule_idx=np.array(blk["blk_inh"]), tonic_drives_76=td, drive_tau_s=1.2, resolvent_order=3, g_sar=0.58) if tonic else {}
        o_s = simulate_continuous_run_bold(cd, sc["sched_sel"], rd, sc["noise"], dt_b, 3.0, P_homol_j, F_dct_35, sc["X_sel"], ws, ceff, **kw_s)
        o_i = simulate_continuous_run_bold(cd, sc["sched_inh"], rd, sc["noise"], dt_b, 3.0, P_homol_j, F_dct_35, sc["X_inh"], ws, ceff, **kw_i)
        return {
            "fc_100": 0.5 * (o_s["fc_100"] + o_i["fc_100"]),
            "glm_arr_sng": o_s["glm_betas_100"][:, 1],
            "glm_nogo_go": o_i["glm_betas_100"][:, 1],
        }

    eval_35_ton_jit = jax.jit(lambda p: _run_35_bold(p, dt_b=0.05, tonic=True))
    r1_35_ton = eval_35_ton_jit(p35)

    # --- 1C: Stage-2B Non-Visual + Tonic Refinement Fine-Tune ---
    ft_steps = 20 if smoke else 140
    train_fc_35_j = jax.device_put(emp35["train_fc_mean"].astype(onp.float32))
    train_as_j = jax.device_put(emp35["train_glm_arr_minus_sng_quasiraw"].astype(onp.float32))
    train_ng_j = jax.device_put(emp35["train_glm_nogo_minus_go_quasiraw"].astype(onp.float32))
    train_fc_119_j = jax.device_put(emp119["train_fc_mean"].astype(onp.float32))
    train_tf_j = jax.device_put(emp119["train_glm_task_minus_fix_quasiraw"].astype(onp.float32))
    train_av_j = jax.device_put(emp119["train_glm_anti_minus_vgs_quasiraw"].astype(onp.float32))

    # Fine-tune ds003500 (freeze behavioral decision & motor heads to preserve accuracy)
    per_m_ft = 2 if smoke else 3
    bb35_ft = per_m_ft * 8
    ft_zero_mask35 = jax.tree_util.tree_map(lambda _: False, p35)._replace(
        head_answer_w=True, head_answer_b=True, head_saccade_w=True, head_saccade_b=True, saccade_log_std=True
    )
    opt35 = optax.chain(
        optax.masked(optax.set_to_zero(), ft_zero_mask35),
        make_optimizer(p35, optax.cosine_decay_schedule(1.2e-4, ft_steps, 0.25), hp=hp35),
    )
    ost35 = opt35.init(p35)
    roll35_ft = make_rollout(hp35, n_saccades=4, deterministic=False)
    st35_b = make_fresh_state(st35_proto, bb35_ft)
    modes35 = ["feat_1_sel", "feat_9_sel", "conj_1_sel", "conj_9_sel", "feat_1_go", "feat_9_nogo", "conj_1_go", "conj_9_nogo"]
    tr35_beh = json.load(open(os.path.join(DATA_ROOT, "ds003500_targets_summary.json")))["cohorts"]["train"]["behavior"]
    rt35_map = {
        "feat_1_sel": tr35_beh["Feat19Sel_single_rt"]["mean"], "feat_9_sel": tr35_beh["Feat19Sel_array_rt"]["mean"],
        "conj_1_sel": tr35_beh["Conj19Sel_single_rt"]["mean"], "conj_9_sel": tr35_beh["Conj19Sel_array_rt"]["mean"],
        "feat_1_go": tr35_beh["Feat1Inh_go_rt"]["mean"], "feat_9_nogo": tr35_beh["Feat9Inh_no-go_rt"]["mean"],
        "conj_1_go": tr35_beh["Conj1Inh_go_rt"]["mean"], "conj_9_nogo": tr35_beh["Conj9Inh_no-go_rt"]["mean"],
    }
    cw35 = np.array([0.80, 1.25, 2.2], dtype=np.float32)

    @jax.jit
    def ft35_step(prm, ost, imgs, tids, lbls, rtv, kr):
        def _b(p):
            log_a, mus, acts, _, _, vals, _, klc = roll35_ft(p, st35_b, lags35, imgs, tids, kr, new_edge_scale_override=np.array(0.20, dtype=np.float32))
            oh = jax.nn.one_hot(lbls, 3)
            ce = -np.sum(oh * jax.nn.log_softmax(log_a[:, -1, :], axis=-1), axis=-1)
            logpt = jax.lax.stop_gradient(np.sum(oh[:, None, :] * jax.nn.log_softmax(log_a, axis=-1), axis=-1))
            rew = (2.0 * np.maximum(logpt[:, 1:] - logpt[:, :-1], 0.0) - 0.02).at[:, -1].add((np.argmax(log_a[:, -1, :], axis=-1) == lbls).astype(np.float32) * 1.5)
            rets = []
            acc = jax.lax.stop_gradient(vals[:, -1]) * 0.0
            for t in reversed(range(4)):
                acc = rew[:, t] + 0.96 * acc
                rets.append(acc)
            returns = np.stack(list(reversed(rets)), axis=1)
            adv = jax.lax.stop_gradient(returns - vals[:, :-1])
            lp = gaussian_log_prob(jax.lax.stop_gradient(acts), mus, np.maximum(p.saccade_log_std, np.log(0.16)))
            rtp = predict_differentiable_rt(jax.nn.softmax(log_a, axis=-1), t0_s=0.34, dt_fix_s=0.17)
            return np.mean(cw35[lbls] * ce) - np.mean(lp * adv) + 0.5 * np.mean((vals[:, :-1] - jax.lax.stop_gradient(returns)) ** 2) + 15.0 * np.mean((rtp - rtv) ** 2) + 3e-4 * klc

        def _n(p):
            nf = _run_35_bold(p, dt_b=0.25, tonic=True)
            lfc = 1.0 - _flat_triu_corr(nf["fc_100"], train_fc_35_j, tri) + 0.4 * np.mean((nf["fc_100"] - train_fc_35_j) ** 2)
            lg_as = 0.35 * (1.0 - _vec_cosine(nf["glm_arr_sng"], train_as_j)) + 0.65 * (1.0 - masked_vec_cosine(nf["glm_arr_sng"], train_as_j, nonvis_idx))
            lg_ng = 0.35 * (1.0 - _vec_cosine(nf["glm_nogo_go"], train_ng_j)) + 0.65 * (1.0 - masked_vec_cosine(nf["glm_nogo_go"], train_ng_j, nonvis_idx))
            return 22.0 * lfc + 6.5 * (lg_as + lg_ng)

        gb = jax.grad(_b)(prm)
        gn = jax.grad(_n)(prm)
        gn_norm = np.sqrt(sum(np.sum(np.square(x)) for x in jax.tree_util.tree_leaves(gn)) + 1e-12)
        gn_scale = np.minimum(1.0, 2.5 / gn_norm)
        g = jax.tree_util.tree_map(lambda a, b: a + gn_scale * b, gb, gn)
        u, ost = opt35.update(g, ost, prm)
        return optax.apply_updates(prm, u), ost

    rng35_ft = onp.random.default_rng(1035)
    k35_ft = jax.random.PRNGKey(1035)
    p35_ft = p35
    for _ in range(ft_steps):
        b, rtv = make_ds003500_mixed_batch(rng35_ft, per_m_ft, modes35, rt35_map)
        k35_ft, kr = jax.random.split(k35_ft)
        p35_ft, ost35 = ft35_step(p35_ft, ost35, b.images, b.task_ids, b.labels, rtv, kr)
    ft_35_res = eval_35_ton_jit(p35_ft)

    # Fine-tune ds000119 (freeze behavioral decision & motor heads)
    bb119_ft = 12 if smoke else 24
    ft_zero_mask119 = jax.tree_util.tree_map(lambda _: False, p119)._replace(
        head_answer_w=True, head_answer_b=True, head_saccade_w=True, head_saccade_b=True, saccade_log_std=True
    )
    opt119 = optax.chain(
        optax.masked(optax.set_to_zero(), ft_zero_mask119),
        make_optimizer(p119, optax.cosine_decay_schedule(1.2e-4, ft_steps, 0.25), hp=hp119),
    )
    ost119 = opt119.init(p119)
    roll119_ft = make_rollout(hp119, n_saccades=3, deterministic=False)
    st119_b = make_fresh_state(st119_proto, bb119_ft)

    @jax.jit
    def ft119_step(prm, ost, imgs, tids, lbls, tc, kr):
        def _b(p):
            log_a, mu_s, _, _, _, _, _, klc = roll119_ft(p, st119_b, lags119, imgs, tids, kr, new_edge_scale_override=np.array(0.20, dtype=np.float32))
            oh = jax.nn.one_hot(lbls, 2)
            l_cls = np.mean(-np.sum(oh * jax.nn.log_softmax(log_a[:, -1, :], axis=-1), axis=-1))
            l_sac = np.mean((mu_s[:, 0, :] - tc) ** 2)
            return l_cls + 1.2 * l_sac + 3e-4 * klc

        def _n(p):
            nf = _run_119_bold(p, dt_b=0.25, tonic=True, c_tau=1.8)
            lfc = 1.0 - _flat_triu_corr(nf["fc_100"], train_fc_119_j, tri) + 0.4 * np.mean((nf["fc_100"] - train_fc_119_j) ** 2)
            lg_tf = 0.40 * (1.0 - _vec_cosine(nf["glm_task_fix"], train_tf_j)) + 0.60 * (1.0 - masked_vec_cosine(nf["glm_task_fix"], train_tf_j, nonvis_idx))
            lg_av = 0.40 * (1.0 - _vec_cosine(nf["glm_anti_vgs"], train_av_j)) + 0.60 * (1.0 - masked_vec_cosine(nf["glm_anti_vgs"], train_av_j, nonvis_idx))
            return 22.0 * lfc + 9.0 * (lg_tf + lg_av)

        gb = jax.grad(_b)(prm)
        gn = jax.grad(_n)(prm)
        gn_norm = np.sqrt(sum(np.sum(np.square(x)) for x in jax.tree_util.tree_leaves(gn)) + 1e-12)
        gn_scale = np.minimum(1.0, 2.5 / gn_norm)
        g = jax.tree_util.tree_map(lambda a, b: a + gn_scale * b, gb, gn)
        u, ost = opt119.update(g, ost, prm)
        return optax.apply_updates(prm, u), ost

    rng119_ft = onp.random.default_rng(1119)
    k119_ft = jax.random.PRNGKey(1119)
    p119_ft = p119
    for _ in range(ft_steps):
        b, _ = make_ds000119_batch(rng119_ft, bb119_ft, "mixed", cue_only=False)
        k119_ft, kr = jax.random.split(k119_ft)
        p119_ft, ost119 = ft119_step(p119_ft, ost119, b.images, b.task_ids, b.labels, b.target_coords, kr)
    ft_119_res = eval_119_ton_jit(p119_ft)

    # Evaluate Pre-FT vs Post-FT behavior on independent per-condition seeds
    ev_ep_1 = 64 if smoke else 256
    eval_35_det = jax.jit(make_rollout(hp35, n_saccades=4, deterministic=True))
    ev35_st = make_fresh_state(st35_b, ev_ep_1)
    beh35_pre, beh35_post = {}, {}
    for c_i, (lk, mk) in enumerate([("Feat9", "feat_9_sel"), ("Conj9", "conj_9_sel"), ("NoGo9", "conj_9_nogo")]):
        bk = make_ds003500_batch(onp.random.default_rng(9991 + c_i), ev_ep_1, mk)
        la0, _, _, _, _, _, _, _ = eval_35_det(p35, ev35_st, lags35, bk.images, bk.task_ids, None, new_edge_scale_override=np.array(0.20, dtype=np.float32))
        la1, _, _, _, _, _, _, _ = eval_35_det(p35_ft, ev35_st, lags35, bk.images, bk.task_ids, None, new_edge_scale_override=np.array(0.20, dtype=np.float32))
        beh35_pre[lk] = float(onp.mean(onp.argmax(la0[:, -1, :], axis=-1) == onp.asarray(bk.labels)))
        beh35_post[lk] = float(onp.mean(onp.argmax(la1[:, -1, :], axis=-1) == onp.asarray(bk.labels)))

    eval_119_det = jax.jit(make_rollout(hp119, n_saccades=3, deterministic=False, deterministic_conn=True))
    ev119_st = make_fresh_state(st119_b, ev_ep_1)
    beh119_pre, beh119_post = {}, {}
    for mi, mk in enumerate(("vgs", "anti")):
        bk, _ = make_ds000119_batch(onp.random.default_rng(11999 + mi), ev_ep_1, mk, cue_only=False)
        _, _, _, pa0, _, _, _, _ = eval_119_det(p119, ev119_st, lags119, bk.images, bk.task_ids, jax.random.PRNGKey(11977 + mi), new_edge_scale_override=np.array(0.20, dtype=np.float32))
        _, _, _, pa1, _, _, _, _ = eval_119_det(p119_ft, ev119_st, lags119, bk.images, bk.task_ids, jax.random.PRNGKey(11977 + mi), new_edge_scale_override=np.array(0.20, dtype=np.float32))
        beh119_pre[mk] = float(onp.mean(onp.abs(onp.asarray(pa0)[:, 1, 0] - onp.asarray(bk.target_coords)[:, 0]) <= 0.30))
        beh119_post[mk] = float(onp.mean(onp.abs(onp.asarray(pa1)[:, 1, 0] - onp.asarray(bk.target_coords)[:, 0]) <= 0.30))

    splits = {
        "ds003500_round1_arr_sng": compute_split_glm_metrics(onp.asarray(r1_35_ton["glm_arr_sng"]), emp35["test_glm_arr_minus_sng_quasiraw"], grp),
        "ds003500_round1_nogo_go": compute_split_glm_metrics(onp.asarray(r1_35_ton["glm_nogo_go"]), emp35["test_glm_nogo_minus_go_quasiraw"], grp),
        "ds003500_nonvisft_arr_sng": compute_split_glm_metrics(onp.asarray(ft_35_res["glm_arr_sng"]), emp35["test_glm_arr_minus_sng_quasiraw"], grp),
        "ds003500_nonvisft_nogo_go": compute_split_glm_metrics(onp.asarray(ft_35_res["glm_nogo_go"]), emp35["test_glm_nogo_minus_go_quasiraw"], grp),
        "ds000119_round1_task_fix": compute_split_glm_metrics(onp.asarray(r1_119_pw["glm_task_fix"]), emp119["test_glm_task_minus_fix_quasiraw"], grp),
        "ds000119_round1_anti_vgs": compute_split_glm_metrics(onp.asarray(r1_119_pw["glm_anti_vgs"]), emp119["test_glm_anti_minus_vgs_quasiraw"], grp),
        "ds000119_tonicft_task_fix": compute_split_glm_metrics(onp.asarray(ft_119_res["glm_task_fix"]), emp119["test_glm_task_minus_fix_quasiraw"], grp),
        "ds000119_tonicft_anti_vgs": compute_split_glm_metrics(onp.asarray(ft_119_res["glm_anti_vgs"]), emp119["test_glm_anti_minus_vgs_quasiraw"], grp),
    }
    fc_vals = {
        "ds003500_r1_fc": _corr(onp.asarray(r1_35_ton["fc_100"])[tri], emp35["test_fc_mean"][tri]),
        "ds003500_ft_fc": _corr(onp.asarray(ft_35_res["fc_100"])[tri], emp35["test_fc_mean"][tri]),
        "ds000119_r1_fc": _corr(onp.asarray(r1_119_pw["fc_100"])[tri], emp119["test_fc_mean"][tri]),
        "ds000119_tonic_fc": _corr(onp.asarray(r1_119_ton["fc_100"])[tri], emp119["test_fc_mean"][tri]),
        "ds000119_ft_fc": _corr(onp.asarray(ft_119_res["fc_100"])[tri], emp119["test_fc_mean"][tri]),
    }
    for k, v in splits.items():
        print(f"  [Split {k:<25}] all_100={v['r_all_100']:+.3f} | nonvis_87={v['r_nonvis_87']:+.3f} | exec={v['r_exec']:+.3f}", flush=True)
    print(f"  [FC] {fc_vals} | [Beh 35 pre->post]={beh35_pre}->{beh35_post} | [ET 119 pre->post]={beh119_pre}->{beh119_post}", flush=True)

    # Plot Exp 1
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))
    t_ax = onp.arange(244) * 1.5
    axes[0].plot(t_ax, ts_pw_av, color="tab:green", alpha=0.45, lw=1.0, label=f"Piecewise ITI (std(dz)={trace_cmp['piecewise_single']['diff_std']:.2f})")
    axes[0].plot(t_ax, ts_ens_av, color="tab:red", lw=1.5, label=f"Tonic 8-Sched Ens (r_postT1={trace_cmp['tonic_8sched_ens']['r_post_t1']:+.2f})")
    axes[0].plot(t_ax, ts_emp_av, color="tab:blue", lw=1.6, label=f"Human Quasiraw (std(dz)={trace_cmp['human_test_quasiraw']['diff_std']:.2f})")
    axes[0].set_xlabel("Scanner Time (s) [04AV]")
    axes[0].set_ylabel("Normalized BOLD (z)")
    axes[0].set_title("Exp 1A: ds000119 Tonic Set Rescue (FEF+dACC)")
    axes[0].legend(fontsize=7)

    c_lbls = ["3500\nArr>Sng", "3500\nNoGo>Go", "119\nTask>Fix", "119\nANTI>VGS"]
    r1_all = [splits["ds003500_round1_arr_sng"]["r_all_100"], splits["ds003500_round1_nogo_go"]["r_all_100"], splits["ds000119_round1_task_fix"]["r_all_100"], splits["ds000119_round1_anti_vgs"]["r_all_100"]]
    r1_nv = [splits["ds003500_round1_arr_sng"]["r_nonvis_87"], splits["ds003500_round1_nogo_go"]["r_nonvis_87"], splits["ds000119_round1_task_fix"]["r_nonvis_87"], splits["ds000119_round1_anti_vgs"]["r_nonvis_87"]]
    ft_nv = [splits["ds003500_nonvisft_arr_sng"]["r_nonvis_87"], splits["ds003500_nonvisft_nogo_go"]["r_nonvis_87"], splits["ds000119_tonicft_task_fix"]["r_nonvis_87"], splits["ds000119_tonicft_anti_vgs"]["r_nonvis_87"]]
    ceil_nv = [ceilings["ds003500_arr_sng"]["r_nonvis_87"], ceilings["ds003500_nogo_go"]["r_nonvis_87"], ceilings["ds000119_task_fix"]["r_nonvis_87"], ceilings["ds000119_anti_vgs"]["r_nonvis_87"]]
    x = onp.arange(4)
    axes[1].bar(x - 0.27, r1_all, 0.18, label="Round-1 All-100 r")
    axes[1].bar(x - 0.09, r1_nv, 0.18, label="Round-1 NonVis-87 r")
    axes[1].bar(x + 0.09, ft_nv, 0.18, label="Exp-1 NonVis-FT 87 r")
    axes[1].bar(x + 0.27, ceil_nv, 0.18, color="#333333", alpha=0.35, label="Empirical NonVis-87 Ceiling")
    axes[1].set_xticks(x, c_lbls, fontsize=8)
    axes[1].set_ylabel("Held-Out Test Pearson r")
    axes[1].set_title("Exp 1B: Visual Leverage vs Non-Visual (87-ROI) GLM")
    axes[1].legend(fontsize=6.5)

    nv_idx_l = grp["nonvis"]
    ge_nv = emp35["test_glm_arr_minus_sng_quasiraw"][nv_idx_l]
    gs_nv = onp.asarray(ft_35_res["glm_arr_sng"])[nv_idx_l]
    axes[2].scatter(ge_nv, gs_nv, s=22, alpha=0.8, label=f"NonVis-87 (r={splits['ds003500_nonvisft_arr_sng']['r_nonvis_87']:+.3f})")
    axes[2].axhline(0, color="k", lw=0.5, ls="--")
    axes[2].axvline(0, color="k", lw=0.5, ls="--")
    axes[2].set_xlabel("Human Test Array9 > Single1 (Non-Visual 87)")
    axes[2].set_ylabel("Model Exp-1 GLM Beta")
    axes[2].set_title("Exp 1C: Strict Non-Visual 87-ROI Scatter (ds003500)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "next_exp1_tonic_and_nonvis_glm.png"), dpi=160)
    plt.close(fig)

    return {
        "ceilings": ceilings,
        "trace_comparison": trace_cmp,
        "splits": splits,
        "fc_vals": fc_vals,
        "beh35_pre_ft": beh35_pre,
        "beh35_post_ft": beh35_post,
        "beh119_pre_ft": beh119_pre,
        "beh119_post_ft": beh119_post,
    }


# =============================================================================
# Experiment 2: Native Human HCP 100-Node Schaefer-100 vs CoCoMac-76
# =============================================================================


def run_exp2(out_dir: str, maps: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    print("\n================ EXP 2: Native Human HCP Schaefer-100 (N=100) vs CoCoMac-76 ================", flush=True)
    c100, l100, _, _ = load_schaefer100_connectome(sym_deg_normalize=True)
    P_eye = jax.device_put(onp.eye(100, dtype=onp.float32))
    grp = maps["groups"]
    nonvis_idx = np.array(grp["nonvis"], dtype=np.int32)
    tri = onp.triu_indices(100, k=1)

    emp119 = onp.load(os.path.join(DATA_ROOT, "ds000119_targets.npz"))
    emp35 = onp.load(os.path.join(DATA_ROOT, "ds003500_targets.npz"))
    F119 = jax.device_put(emp119["F_dct"].astype(onp.float32))
    F35 = jax.device_put(emp35["F_dct"].astype(onp.float32))

    # --- Train 100-node Schaefer-100 on ds000119 ---
    hp119 = default_visual_search_hp(
        n_regions=100, n_tasks=2, n_classes=2, steps_per_token=8,
        prior_anat_std=0.45, prior_new_mean=-6.2, bilateral_mode=True, symmetric_motor=True,
        use_periph_radial=True, use_topdown_gain=True, timescale_mode="hierarchical",
        allow_new_pos_edges=True, atlas_mode="schaefer100",
    )
    wu_st = 24 if smoke else 300
    s2a_st = 20 if smoke else 240
    s2b_st = 20 if smoke else 120
    bb = 12 if smoke else 24
    ev_ep = 64 if smoke else 256

    p119_0, st119_p, lags119 = init_visual_search(hp119, jax.random.PRNGKey(2119), c100, l100)
    st119_b = make_fresh_state(st119_p, bb)
    st119_ev = make_fresh_state(st119_p, ev_ep)

    ev_av = os.path.join(DATA_ROOT, "top5_tasks/ds000119/bids_events_all/sub-01_task-visualguidedsaccade_run-01_events.tsv")
    ev_va = os.path.join(DATA_ROOT, "top5_tasks/ds000119/bids_events_all/sub-01_task-visualguidedsaccade_run-02_events.tsv")
    s_av_f, b_av_f, X_av_f = parse_ds000119_events(ev_av, dt_bold_s=0.05)
    s_va_f, b_va_f, X_va_f = parse_ds000119_events(ev_va, dt_bold_s=0.05)
    s_av_tr, b_av_tr, X_av_tr = parse_ds000119_events(ev_av, dt_bold_s=0.25)
    s_va_tr, b_va_tr, X_va_tr = parse_ds000119_events(ev_va, dt_bold_s=0.25)
    nz119_f = jax.device_put(_make_ou_noise(len(s_av_f), 100, 0.05, 54321, sigma_base=0.115))
    nz119_tr = jax.device_put(_make_ou_noise(len(s_av_tr), 100, 0.25, 54321, sigma_base=0.115))

    t119_i, t119_t, f119_i, f119_t = make_119_probe_tensors()
    ext119_100 = build_119_drive_extractor(hp119, st119_p, lags119, t119_i, t119_t, f119_i, f119_t)

    def _fwd119_100(prm, s_new_val, dt_b=0.05):
        cd, _, rd, td, ceff, my = ext119_100(prm, s_new_val)
        is_f = abs(dt_b - 0.05) < 1e-6
        sav, bav, xav = (s_av_f, b_av_f, X_av_f) if is_f else (s_av_tr, b_av_tr, X_av_tr)
        sva, bva, xva = (s_va_f, b_va_f, X_va_f) if is_f else (s_va_tr, b_va_tr, X_va_tr)
        nz = nz119_f if is_f else nz119_tr
        ws = int(round(5.0 / dt_b))
        oav = simulate_continuous_run_bold(cd, np.array(sav), rd, nz, dt_b, 1.5, P_eye, F119, np.array(xav), ws, ceff, block_schedule_idx=np.array(bav), tonic_drives_76=td, drive_tau_s=1.8, resolvent_order=3, g_sar=0.62, deg_floor=1e-3)
        ova = simulate_continuous_run_bold(cd, np.array(sva), rd, nz, dt_b, 1.5, P_eye, F119, np.array(xva), ws, ceff, block_schedule_idx=np.array(bva), tonic_drives_76=td, drive_tau_s=1.8, resolvent_order=3, g_sar=0.62, deg_floor=1e-3)
        return {
            "fc_100": 0.5 * (oav["fc_100"] + ova["fc_100"]),
            "glm_task_fix": 0.5 * (oav["glm_betas_100"][:, 0] + ova["glm_betas_100"][:, 0]),
            "glm_anti_vgs": 0.5 * (oav["glm_betas_100"][:, 1] + ova["glm_betas_100"][:, 1]),
            "r1_frac": 0.5 * (oav["r1_frac"] + ova["r1_frac"]),
            "eff_rank": 0.5 * (oav["eff_rank"] + ova["eff_rank"]),
            "mean_abs_y": my,
        }

    # Stage 1 Warmup 119-S100
    p_roll119 = make_passive_rollout(hp119, deterministic_conn=False)
    opt_w119 = make_optimizer(p119_0, optax.warmup_cosine_decay_schedule(0.0, 8e-4, max(1, wu_st // 5), wu_st, 1e-4), hp=hp119)
    ost_w119 = opt_w119.init(p119_0)

    @jax.jit
    def wstep119(p, ost, imgs, tids, lbls, tc, scans, kc, kl_s):
        def _l(prm):
            la, klc = p_roll119(prm, st119_b, lags119, imgs, tids, scans, kc)
            oh = jax.nn.one_hot(lbls, 2)
            l_cls = np.mean(-np.sum(oh * jax.nn.log_softmax(la[:, -1, :], axis=-1), axis=-1))
            c_b, _ = sample_connectome(prm, hp119, kc, bb, deterministic=True)
            p0 = np.zeros((bb, 2), dtype=np.float32)
            pat0 = extract_patches(imgs, p0, hp119.patch_size)
            _, (_, s0, _, _) = agent_step(prm, st119_b, imgs, pat0, p0, tids, c_b, lags119, hp119)
            return l_cls + 2.5 * np.mean((s0 - tc) ** 2) + 1e-4 * kl_s * klc

        l, g = jax.value_and_grad(_l)(p)
        u, ost = opt_w119.update(g, ost, p)
        return optax.apply_updates(p, u), ost, l

    rng_w = onp.random.default_rng(2119)
    kw119 = jax.random.PRNGKey(2119)
    p119_w = p119_0
    for s in range(wu_st):
        bk, _ = make_ds000119_batch(rng_w, bb, "mixed", cue_only=False)
        kw119, ks, kc = jax.random.split(kw119, 3)
        scans = sample_uniform_babbling_scanpaths(ks, bb, n_steps=4, bound=0.75)
        p119_w, ost_w119, _ = wstep119(p119_w, ost_w119, bk.images, bk.task_ids, bk.labels, bk.target_coords, scans, kc, np.array(min(1.0, (s + 1) / max(1, wu_st // 2)), dtype=np.float32))

    # Stage 2 Annealed Homotopy 119-S100
    tr119_beh = json.load(open(os.path.join(DATA_ROOT, "ds000119_targets_summary.json")))["cohorts"]["train"]["behavior"]
    vgs_rt_t, anti_rt_t = float(tr119_beh["VGS_latency"]["mean"]), float(tr119_beh["ANTI_latency"]["mean"])
    tr119_fc_j = jax.device_put(emp119["train_fc_mean"].astype(onp.float32))
    tr119_tf_j = jax.device_put(emp119["train_glm_task_minus_fix_quasiraw"].astype(onp.float32))
    tr119_av_j = jax.device_put(emp119["train_glm_anti_minus_vgs_quasiraw"].astype(onp.float32))

    opt119 = make_optimizer(p119_w, optax.warmup_cosine_decay_schedule(0.0, 5e-4, max(1, (s2a_st + s2b_st) // 5), s2a_st + s2b_st, 5e-5), hp=hp119)
    ost119 = opt119.init(p119_w)
    roll119_rl = make_rollout(hp119, n_saccades=3, deterministic=False)

    def _b119_100(prm, imgs, tids, lbls, tc, kr, s_new_val, mls, kl_w):
        la, mus, acts, pos_a, _, vals, _, klc = roll119_rl(prm, st119_b, lags119, imgs, tids, kr, new_edge_scale_override=s_new_val)
        oh = jax.nn.one_hot(lbls, 2)
        l_cls = np.mean(-np.sum(oh * jax.nn.log_softmax(la[:, -1, :], axis=-1), axis=-1)) + 0.30 * np.mean((tids == 0).astype(np.float32) * (-np.sum(oh * jax.nn.log_softmax(la[:, 0, :], axis=-1), axis=-1)))
        dxa = tc[:, None, :] - pos_a[:, :-1, :]
        rew = -1.2 * np.sum((pos_a[:, 1:, :] - tc[:, None, :]) ** 2, axis=-1)
        rew = rew.at[:, -1].add(1.5 * (np.argmax(la[:, -1, :], axis=-1) == lbls).astype(np.float32))
        rets = []
        acc = jax.lax.stop_gradient(vals[:, -1]) * 0.0
        for t in reversed(range(3)):
            acc = rew[:, t] + 0.94 * acc
            rets.append(acc)
        returns = np.stack(list(reversed(rets)), axis=1)
        adv = jax.lax.stop_gradient(returns - vals[:, :-1])
        lp = gaussian_log_prob(jax.lax.stop_gradient(acts), mus, np.maximum(prm.saccade_log_std, mls))
        l_sac = np.mean((mus[:, 0, :] - tc) ** 2) + 0.5 * np.mean((mus[:, 1:, :] - jax.lax.stop_gradient(dxa[:, 1:, :])) ** 2)
        rtp = predict_differentiable_rt(jax.nn.softmax(la, axis=-1), t0_s=0.28, dt_fix_s=0.15, thresh=0.82)
        l_rt = np.mean((rtp - np.where(tids == 1, anti_rt_t, vgs_rt_t)) ** 2)
        return l_cls - np.mean(lp * adv) + 0.5 * np.mean((vals[:, :-1] - jax.lax.stop_gradient(returns)) ** 2) + 1.2 * l_sac + 25.0 * l_rt + kl_w * klc

    @jax.jit
    def s119_beh(p, o, imgs, tids, lbls, tc, kr, s_n, mls, kl_w):
        g = jax.grad(_b119_100)(p, imgs, tids, lbls, tc, kr, s_n, mls, kl_w)
        u, o = opt119.update(g, o, p)
        return optax.apply_updates(p, u), o

    @jax.jit
    def s119_joint(p, o, imgs, tids, lbls, tc, kr, s_n, mls, kl_w, wfc, wglm):
        def _n(prm):
            nf = _fwd119_100(prm, s_n, dt_b=0.25)
            lfc = 1.0 - _flat_triu_corr(nf["fc_100"], tr119_fc_j, tri) + 0.5 * np.mean((nf["fc_100"] - tr119_fc_j) ** 2)
            lg1 = 0.5 * (1.0 - _vec_cosine(nf["glm_task_fix"], tr119_tf_j)) + 0.5 * (1.0 - masked_vec_cosine(nf["glm_task_fix"], tr119_tf_j, nonvis_idx))
            lg2 = 0.5 * (1.0 - _vec_cosine(nf["glm_anti_vgs"], tr119_av_j)) + 0.5 * (1.0 - masked_vec_cosine(nf["glm_anti_vgs"], tr119_av_j, nonvis_idx))
            return wfc * lfc + wglm * (0.65 * lg1 + 0.65 * lg2 + 0.35 * nf["r1_frac"] + 0.02 * nf["mean_abs_y"])

        g = jax.tree_util.tree_map(lambda a, b: a + b, jax.grad(_b119_100)(p, imgs, tids, lbls, tc, kr, s_n, mls, kl_w), jax.grad(_n)(p))
        u, o = opt119.update(g, o, p)
        return optax.apply_updates(p, u), o

    p119_100 = p119_w
    for stp in range(s2a_st + s2b_st):
        bk, _ = make_ds000119_batch(rng_w, bb, "mixed", cue_only=False)
        kw119, kr = jax.random.split(kw119)
        mls = np.array(onp.log(max(0.18, 0.42 - 0.24 * stp / max(1, s2a_st + s2b_st - 1))), dtype=np.float32)
        if stp < s2a_st:
            fr = stp / max(1, s2a_st - 1)
            p119_100, ost119 = s119_beh(p119_100, ost119, bk.images, bk.task_ids, bk.labels, bk.target_coords, kr, np.array(1.0 - 0.80 * fr, dtype=np.float32), mls, np.array(1e-4 + 2e-4 * fr, dtype=np.float32))
        else:
            fb = (stp - s2a_st) / max(1, s2b_st - 1)
            p119_100, ost119 = s119_joint(p119_100, ost119, bk.images, bk.task_ids, bk.labels, bk.target_coords, kr, np.array(0.20, dtype=np.float32), mls, np.array(3e-4, dtype=np.float32), np.array(24.0 * fb, dtype=np.float32), np.array(14.0 * fb, dtype=np.float32))
    print("  [ds000119 HCP-Schaefer100] training done.", flush=True)

    # Evaluate ds000119 Schaefer-100 at strict s_new=0.0 and s_new=0.20
    ev119_roll = jax.jit(make_rollout(hp119, n_saccades=3, deterministic=False, deterministic_conn=True))
    ev119_neuro = jax.jit(lambda p, sn: _fwd119_100(p, sn, dt_b=0.05))

    def _eval119_100(sn_val: float) -> Dict[str, Any]:
        pe = p119_100._replace(saccade_log_std=np.maximum(p119_100.saccade_log_std, np.log(0.24)))
        rng_e = onp.random.default_rng(11999)
        et = {}
        for mi, mode in enumerate(("vgs", "anti")):
            bk, xd = make_ds000119_batch(rng_e, ev_ep, mode, cue_only=False)
            _, _, _, pa, _, _, _, _ = ev119_roll(pe, st119_ev, lags119, bk.images, bk.task_ids, jax.random.PRNGKey(11977 + mi), new_edge_scale_override=np.array(sn_val, dtype=np.float32))
            x1 = onp.asarray(pa)[:, 1, 0]
            xg = onp.asarray(bk.target_coords)[:, 0]
            cm = onp.abs(x1 - xg) <= 0.30
            et[mode] = {"correct": float(onp.mean(cm)), "left_correct": float(onp.mean(cm[xd < 0])), "right_correct": float(onp.mean(cm[xd > 0]))}
        nf = ev119_neuro(pe, np.array(sn_val, dtype=np.float32))
        fc_n = onp.asarray(nf["fc_100"])
        return {
            "eyetracking": et,
            "test_fc_r": _corr(fc_n[tri], emp119["test_fc_mean"][tri]),
            "task_fix": compute_split_glm_metrics(onp.asarray(nf["glm_task_fix"]), emp119["test_glm_task_minus_fix_quasiraw"], grp),
            "anti_vgs": compute_split_glm_metrics(onp.asarray(nf["glm_anti_vgs"]), emp119["test_glm_anti_minus_vgs_quasiraw"], grp),
            "eff_rank": float(nf["eff_rank"]),
            "r1_frac": float(nf["r1_frac"]),
            "fc_100": fc_n,
        }

    res119_s0 = _eval119_100(0.0)
    res119_s2 = _eval119_100(0.20)
    print(f"  [ds000119 HCP-S100 s_new=0.0] VGS L/R={res119_s0['eyetracking']['vgs']['left_correct']:.2f}/{res119_s0['eyetracking']['vgs']['right_correct']:.2f} "
          f"ANTI={res119_s0['eyetracking']['anti']['correct']:.2f} FC={res119_s0['test_fc_r']:+.3f} NV-AV={res119_s0['anti_vgs']['r_nonvis_87']:+.3f}", flush=True)
    print(f"  [ds000119 HCP-S100 s_new=0.2] VGS L/R={res119_s2['eyetracking']['vgs']['left_correct']:.2f}/{res119_s2['eyetracking']['vgs']['right_correct']:.2f} "
          f"ANTI={res119_s2['eyetracking']['anti']['correct']:.2f} FC={res119_s2['test_fc_r']:+.3f} NV-AV={res119_s2['anti_vgs']['r_nonvis_87']:+.3f}", flush=True)

    # --- Train 100-node Schaefer-100 on ds003500 ---
    hp35 = default_visual_search_hp(
        n_regions=100, n_tasks=6, n_classes=3, steps_per_token=8,
        prior_anat_std=0.45, prior_new_mean=-6.2, bilateral_mode=True, symmetric_motor=True,
        use_periph_radial=True, use_topdown_gain=True, timescale_mode="hierarchical",
        allow_new_pos_edges=True, atlas_mode="schaefer100",
    )
    per_m35 = 2 if smoke else 3
    bb35 = per_m35 * 8
    p35_0, st35_p, lags35 = init_visual_search(hp35, jax.random.PRNGKey(2350), c100, l100)
    st35_b = make_fresh_state(st35_p, bb35)
    st35_ev = make_fresh_state(st35_p, ev_ep)
    sc35_f = build_ds003500_scanner_schedules(dt_bold_s=0.05)
    sc35_tr = build_ds003500_scanner_schedules(dt_bold_s=0.25)
    nz35_f = jax.device_put(_make_ou_noise(len(sc35_f["sched_sel"]), 100, 0.05, 12345, sigma_base=0.115))
    nz35_tr = jax.device_put(_make_ou_noise(len(sc35_tr["sched_sel"]), 100, 0.25, 12345, sigma_base=0.115))
    blk35_f = parse_ds003500_tonic_blocks(dt_bold_s=0.05)
    blk35_tr = parse_ds003500_tonic_blocks(dt_bold_s=0.25)
    t35_i, t35_t, f35_i, f35_t = make_3500_probe_tensors()
    ext35_100 = build_3500_drive_extractor(hp35, st35_p, lags35, t35_i, t35_t, f35_i, f35_t)

    def _fwd35_100(prm, s_new_val, dt_b=0.05):
        cd, _, rd, td, ceff, my = ext35_100(prm, s_new_val)
        is_f = abs(dt_b - 0.05) < 1e-6
        sc, blk, nz = (sc35_f, blk35_f, nz35_f) if is_f else (sc35_tr, blk35_tr, nz35_tr)
        ws = int(round(5.0 / dt_b))
        osel = simulate_continuous_run_bold(cd, sc["sched_sel"], rd, nz, dt_b, 3.0, P_eye, F35, sc["X_sel"], ws, ceff, block_schedule_idx=np.array(blk["blk_sel"]), tonic_drives_76=td, drive_tau_s=1.2, resolvent_order=3, g_sar=0.62, deg_floor=1e-3)
        oinh = simulate_continuous_run_bold(cd, sc["sched_inh"], rd, nz, dt_b, 3.0, P_eye, F35, sc["X_inh"], ws, ceff, block_schedule_idx=np.array(blk["blk_inh"]), tonic_drives_76=td, drive_tau_s=1.2, resolvent_order=3, g_sar=0.62, deg_floor=1e-3)
        return {
            "fc_100": 0.5 * (osel["fc_100"] + oinh["fc_100"]),
            "glm_arr_sng": osel["glm_betas_100"][:, 1],
            "glm_nogo_go": oinh["glm_betas_100"][:, 1],
            "r1_frac": 0.5 * (osel["r1_frac"] + oinh["r1_frac"]),
            "eff_rank": 0.5 * (osel["eff_rank"] + oinh["eff_rank"]),
            "mean_abs_y": my,
        }

    p_roll35 = make_passive_rollout(hp35, deterministic_conn=False)
    opt_w35 = make_optimizer(p35_0, optax.warmup_cosine_decay_schedule(0.0, 8e-4, max(1, wu_st // 5), wu_st, 1e-4), hp=hp35)
    ost_w35 = opt_w35.init(p35_0)
    cw35 = np.array([0.85, 1.25, 2.0], dtype=np.float32)

    @jax.jit
    def wstep35(p, ost, imgs, tids, lbls, tc, scans, kc, kl_s):
        def _l(prm):
            la, klc = p_roll35(prm, st35_b, lags35, imgs, tids, scans, kc)
            oh = jax.nn.one_hot(lbls, 3)
            l_fin = np.mean(cw35[lbls] * (-np.sum(oh * jax.nn.log_softmax(la[:, -1, :], axis=-1), axis=-1)))
            c_b, _ = sample_connectome(prm, hp35, kc, bb35, deterministic=True)
            p0 = np.zeros((bb35, 2), dtype=np.float32)
            pat0 = extract_patches(imgs, p0, hp35.patch_size)
            _, (_, s0, _, _) = agent_step(prm, st35_b, imgs, pat0, p0, tids, c_b, lags35, hp35)
            pm = (tc[:, 0] > -1.5).astype(np.float32)[:, None]
            return l_fin + 1.5 * (np.sum(pm * (s0 - tc) ** 2) / (np.sum(pm) + 1e-4)) + 1e-4 * kl_s * klc

        l, g = jax.value_and_grad(_l)(p)
        u, ost = opt_w35.update(g, ost, p)
        return optax.apply_updates(p, u), ost, l

    modes35 = ["feat_1_sel", "feat_9_sel", "conj_1_sel", "conj_9_sel", "feat_1_go", "feat_9_nogo", "conj_1_go", "conj_9_nogo"]
    tr35_beh = json.load(open(os.path.join(DATA_ROOT, "ds003500_targets_summary.json")))["cohorts"]["train"]["behavior"]
    rt35_map = {
        "feat_1_sel": tr35_beh["Feat19Sel_single_rt"]["mean"], "feat_9_sel": tr35_beh["Feat19Sel_array_rt"]["mean"],
        "conj_1_sel": tr35_beh["Conj19Sel_single_rt"]["mean"], "conj_9_sel": tr35_beh["Conj19Sel_array_rt"]["mean"],
        "feat_1_go": tr35_beh["Feat1Inh_go_rt"]["mean"], "feat_9_nogo": tr35_beh["Feat9Inh_no-go_rt"]["mean"],
        "conj_1_go": tr35_beh["Conj1Inh_go_rt"]["mean"], "conj_9_nogo": tr35_beh["Conj9Inh_no-go_rt"]["mean"],
    }
    rng35 = onp.random.default_rng(2350)
    k35 = jax.random.PRNGKey(2350)
    p35_w = p35_0
    per_m = per_m35
    for s in range(wu_st):
        bk, _ = make_ds003500_mixed_batch(rng35, per_m, modes35, rt35_map)
        k35, ks, kc = jax.random.split(k35, 3)
        scans_np = onp.asarray(sample_uniform_babbling_scanpaths(ks, int(bk.images.shape[0]), n_steps=5, bound=0.60)).copy()
        tc_np = onp.asarray(bk.target_coords)
        pm = tc_np[:, 0] > -1.5
        gm = pm & (rng35.random(int(bk.images.shape[0])) < 0.5)
        if onp.any(gm):
            scans_np[gm, -1, :] = onp.clip(tc_np[gm] + rng35.uniform(-0.04, 0.04, size=(int(onp.sum(gm)), 2)), -0.75, 0.75)
        p35_w, ost_w35, _ = wstep35(p35_w, ost_w35, bk.images, bk.task_ids, bk.labels, bk.target_coords, jax.device_put(scans_np), kc, np.array(min(1.0, (s + 1) / max(1, wu_st // 2)), dtype=np.float32))

    opt35 = make_optimizer(p35_w, optax.warmup_cosine_decay_schedule(0.0, 5e-4, max(1, (s2a_st + s2b_st) // 5), s2a_st + s2b_st, 6e-5), hp=hp35)
    ost35 = opt35.init(p35_w)
    roll35_rl = make_rollout(hp35, n_saccades=4, deterministic=False)
    tr35_fc_j = jax.device_put(emp35["train_fc_mean"].astype(onp.float32))
    tr35_as_j = jax.device_put(emp35["train_glm_arr_minus_sng_quasiraw"].astype(onp.float32))
    tr35_ng_j = jax.device_put(emp35["train_glm_nogo_minus_go_quasiraw"].astype(onp.float32))
    st35_r = make_fresh_state(st35_p, per_m * 8)

    def _b35_100(prm, imgs, tids, lbls, rtv, kr, s_n, mls, kl_w):
        la, mus, acts, _, _, vals, _, klc = roll35_rl(prm, st35_r, lags35, imgs, tids, kr, new_edge_scale_override=s_n)
        oh = jax.nn.one_hot(lbls, 3)
        ce_t = -np.sum(oh * jax.nn.log_softmax(la[:, -1, :], axis=-1), axis=-1)
        l_cls = np.mean(cw35[lbls] * ce_t) + 0.12 * np.mean(cw35[lbls][:, None] * (-np.sum(oh[:, None, :] * jax.nn.log_softmax(la[:, :-1, :], axis=-1), axis=-1)))
        logpt = jax.lax.stop_gradient(np.sum(oh[:, None, :] * jax.nn.log_softmax(la, axis=-1), axis=-1))
        rew = (2.0 * np.maximum(logpt[:, 1:] - logpt[:, :-1], 0.0) - 0.02).at[:, -1].add((np.argmax(la[:, -1, :], axis=-1) == lbls).astype(np.float32) * 1.5)
        rets = []
        acc = jax.lax.stop_gradient(vals[:, -1]) * 0.0
        for t in reversed(range(4)):
            acc = rew[:, t] + 0.96 * acc
            rets.append(acc)
        returns = np.stack(list(reversed(rets)), axis=1)
        adv = jax.lax.stop_gradient(returns - vals[:, :-1])
        lp = gaussian_log_prob(jax.lax.stop_gradient(acts), mus, np.maximum(prm.saccade_log_std, mls))
        rtp = predict_differentiable_rt(jax.nn.softmax(la, axis=-1), t0_s=0.34, dt_fix_s=0.17)
        return l_cls - np.mean(lp * adv) + 0.5 * np.mean((vals[:, :-1] - jax.lax.stop_gradient(returns)) ** 2) + 15.0 * np.mean((rtp - rtv) ** 2) + kl_w * klc

    @jax.jit
    def s35_beh(p, o, imgs, tids, lbls, rtv, kr, s_n, mls, kl_w):
        g = jax.grad(_b35_100)(p, imgs, tids, lbls, rtv, kr, s_n, mls, kl_w)
        u, o = opt35.update(g, o, p)
        return optax.apply_updates(p, u), o

    @jax.jit
    def s35_joint(p, o, imgs, tids, lbls, rtv, kr, s_n, mls, kl_w, wfc, wglm):
        def _n(prm):
            nf = _fwd35_100(prm, s_n, dt_b=0.25)
            lfc = 1.0 - _flat_triu_corr(nf["fc_100"], tr35_fc_j, tri) + 0.5 * np.mean((nf["fc_100"] - tr35_fc_j) ** 2)
            lg1 = 0.5 * (1.0 - _vec_cosine(nf["glm_arr_sng"], tr35_as_j)) + 0.5 * (1.0 - masked_vec_cosine(nf["glm_arr_sng"], tr35_as_j, nonvis_idx))
            lg2 = 0.5 * (1.0 - _vec_cosine(nf["glm_nogo_go"], tr35_ng_j)) + 0.5 * (1.0 - masked_vec_cosine(nf["glm_nogo_go"], tr35_ng_j, nonvis_idx))
            return wfc * lfc + wglm * (0.5 * (lg1 + lg2) + 0.35 * nf["r1_frac"] + 0.02 * nf["mean_abs_y"])

        g = jax.tree_util.tree_map(lambda a, b: a + b, jax.grad(_b35_100)(p, imgs, tids, lbls, rtv, kr, s_n, mls, kl_w), jax.grad(_n)(p))
        u, o = opt35.update(g, o, p)
        return optax.apply_updates(p, u), o

    p35_100 = p35_w
    for stp in range(s2a_st + s2b_st):
        bk, rtv = make_ds003500_mixed_batch(rng35, per_m, modes35, rt35_map)
        k35, kr = jax.random.split(k35)
        mls = np.array(onp.log(max(0.14, 0.34 * (1.0 - 0.58 * stp / max(1, s2a_st + s2b_st)))), dtype=np.float32)
        if stp < s2a_st:
            fr = stp / max(1, s2a_st - 1)
            p35_100, ost35 = s35_beh(p35_100, ost35, bk.images, bk.task_ids, bk.labels, rtv, kr, np.array(1.0 - 0.80 * fr, dtype=np.float32), mls, np.array(1e-4 + 2e-4 * fr, dtype=np.float32))
        else:
            fb = (stp - s2a_st) / max(1, s2b_st - 1)
            p35_100, ost35 = s35_joint(p35_100, ost35, bk.images, bk.task_ids, bk.labels, rtv, kr, np.array(0.20, dtype=np.float32), mls, np.array(3e-4, dtype=np.float32), np.array(24.0 * fb, dtype=np.float32), np.array(5.5 * fb, dtype=np.float32))
    print("  [ds003500 HCP-Schaefer100] training done.", flush=True)

    ev35_roll = jax.jit(make_rollout(hp35, n_saccades=4, deterministic=True))
    ev35_neuro = jax.jit(lambda p, sn: _fwd35_100(p, sn, dt_b=0.05))

    def _eval35_100(sn_val: float) -> Dict[str, Any]:
        rng_e = onp.random.default_rng(9991)
        beh = {}
        for lk, mk in [("Feat1", "feat_1_sel"), ("Feat9", "feat_9_sel"), ("Conj1", "conj_1_sel"), ("Conj9", "conj_9_sel"), ("Feat9NoGo", "feat_9_nogo"), ("Conj9NoGo", "conj_9_nogo")]:
            bk = make_ds003500_batch(rng_e, ev_ep, mk)
            la, _, _, _, _, _, _, _ = ev35_roll(p35_100, st35_ev, lags35, bk.images, bk.task_ids, None, new_edge_scale_override=np.array(sn_val, dtype=np.float32))
            preds = onp.argmax(la[:, -1, :], axis=-1)
            lbls = onp.asarray(bk.labels)
            beh[lk] = float(onp.mean(preds == lbls))
        nf = ev35_neuro(p35_100, np.array(sn_val, dtype=np.float32))
        fc_n = onp.asarray(nf["fc_100"])
        return {
            "behavior": beh,
            "test_fc_r": _corr(fc_n[tri], emp35["test_fc_mean"][tri]),
            "arr_sng": compute_split_glm_metrics(onp.asarray(nf["glm_arr_sng"]), emp35["test_glm_arr_minus_sng_quasiraw"], grp),
            "nogo_go": compute_split_glm_metrics(onp.asarray(nf["glm_nogo_go"]), emp35["test_glm_nogo_minus_go_quasiraw"], grp),
            "eff_rank": float(nf["eff_rank"]),
            "r1_frac": float(nf["r1_frac"]),
            "fc_100": fc_n,
        }

    res35_s0 = _eval35_100(0.0)
    res35_s2 = _eval35_100(0.20)
    print(f"  [ds003500 HCP-S100 s_new=0.0] Feat1={res35_s0['behavior']['Feat1']:.2f} Conj9={res35_s0['behavior']['Conj9']:.2f} "
          f"Feat9NoGo={res35_s0['behavior']['Feat9NoGo']:.2f} FC={res35_s0['test_fc_r']:+.3f} NV-NoGo={res35_s0['nogo_go']['r_nonvis_87']:+.3f}", flush=True)
    print(f"  [ds003500 HCP-S100 s_new=0.2] Feat1={res35_s2['behavior']['Feat1']:.2f} Conj9={res35_s2['behavior']['Conj9']:.2f} "
          f"Feat9NoGo={res35_s2['behavior']['Feat9NoGo']:.2f} FC={res35_s2['test_fc_r']:+.3f} NV-NoGo={res35_s2['nogo_go']['r_nonvis_87']:+.3f}", flush=True)

    # Round-1 CoCoMac-76 references (loaded for direct bar comparison)
    r1_119_json = json.load(open("runs/fit_ds000119/ds000119_results.json"))
    r1_35_json = json.load(open("runs/fit_ds003500/ds003500_results.json"))
    a119_s0 = [a for a in r1_119_json["arms"] if a["arm"] == "diag_arm3_strict_cocomac"][0]
    a119_s2 = [a for a in r1_119_json["arms"] if a["arm"] == "arm3_annealed_homo"][0]
    a35_s0 = [a for a in r1_35_json["arms"] if a["arm"] == "diag_arm3_strict_cocomac"][0]
    a35_s2 = [a for a in r1_35_json["arms"] if a["arm"] == "arm3_annealed_homo"][0]

    # Plot Exp 2
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))
    comb = onp.tril(res35_s2["fc_100"], -1) + onp.triu(emp35["test_fc_mean"], 1) + onp.eye(100)
    im = axes[0].imshow(comb, cmap="RdBu_r", vmin=-0.8, vmax=0.8)
    axes[0].set_title(f"Native Schaefer-100 FC (Upper=Test, Lower=S100)\nds003500 r={res35_s2['test_fc_r']:+.3f} | ds000119 r={res119_s2['test_fc_r']:+.3f}")
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    m_lbls = ["119 VGS R\n(s_new=0)", "119 ANTI\n(s_new=0)", "3500 Feat1\n(s_new=0)", "3500 F9NoGo\n(s_new=0)"]
    coco_s0_v = [a119_s0["eyetracking"]["vgs"]["right_correct"], a119_s0["eyetracking"]["anti"]["correct"], a35_s0["behavior"]["Feat19Sel_single"]["acc"], a35_s0["behavior"]["Feat9Inh_no-go"]["acc"]]
    hcp_s0_v = [res119_s0["eyetracking"]["vgs"]["right_correct"], res119_s0["eyetracking"]["anti"]["correct"], res35_s0["behavior"]["Feat1"], res35_s0["behavior"]["Feat9NoGo"]]
    x = onp.arange(4)
    axes[1].bar(x - 0.18, coco_s0_v, 0.35, label="Macaque CoCoMac-76 (s_new=0)")
    axes[1].bar(x + 0.18, hcp_s0_v, 0.35, label="Human HCP Schaefer-100 (s_new=0)")
    axes[1].set_xticks(x, m_lbls, fontsize=8)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("Held-Out Accuracy")
    axes[1].set_title("Exp 2B: Strict Anatomical Rescue (s_new=0.0)")
    axes[1].legend(fontsize=7)

    n_lbls = ["119 FC\n(Test r)", "3500 FC\n(Test r)", "119 A>V\nAll-100", "3500 NG>G\nAll-100"]
    c76_v = [a119_s2["test_fc_r"], a35_s2["test_fc_r"], a119_s2["test_anti_vgs_quasiraw_r"], a35_s2["test_nogo_go_r"]]
    s100_v = [res119_s2["test_fc_r"], res35_s2["test_fc_r"], res119_s2["anti_vgs"]["r_all_100"], res35_s2["nogo_go"]["r_all_100"]]
    axes[2].bar(x - 0.18, c76_v, 0.35, label="CoCoMac-76 + P_homol")
    axes[2].bar(x + 0.18, s100_v, 0.35, label="Native HCP Schaefer-100")
    axes[2].set_xticks(x, n_lbls, fontsize=8)
    axes[2].set_ylabel("Held-Out Test r")
    axes[2].set_title("Exp 2C: Neuroimaging Fit (CoCoMac-76 vs HCP-100)")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "next_exp2_schaefer100_vs_cocomac76.png"), dpi=160)
    plt.close(fig)

    post_119 = summarize_connectome_posterior(p119_100, hp119, maps["roi_labels_100"], top_k=8)
    post_35 = summarize_connectome_posterior(p35_100, hp35, maps["roi_labels_100"], top_k=8)

    def _strip_fc(d):
        return {k: v for k, v in d.items() if k != "fc_100"}

    return {
        "ds000119_s100_strict_s0": _strip_fc(res119_s0),
        "ds000119_s100_var_s2": _strip_fc(res119_s2),
        "ds003500_s100_strict_s0": _strip_fc(res35_s0),
        "ds003500_s100_var_s2": _strip_fc(res35_s2),
        "post_119": post_119,
        "post_35": post_35,
    }


# =============================================================================
# Experiment 3: Subcortical SC Race (ds000119) & 2D ADHD Dissociation (ds003500)
# =============================================================================


def run_exp3(out_dir: str, smoke: bool = False) -> Dict[str, Any]:
    print("\n================ EXP 3: Subcortical SC Race (119) & 2D ADHD Dissociation (3500) ================", flush=True)
    p119, hp119, lags119, _ = load_checkpoint("runs/fit_ds000119/checkpoint_arm3.pkl")
    p35, hp35, lags35, _ = load_checkpoint("runs/fit_ds003500/checkpoint_arm3.pkl")
    emp119_json = json.load(open(os.path.join(DATA_ROOT, "ds000119_targets_summary.json")))
    emp35_json = json.load(open(os.path.join(DATA_ROOT, "ds003500_targets_summary.json")))

    # --- Part 3A: ds000119 Cortico-Collicular SC Race + dACC Self-Correction ---
    ep_119 = 64 if smoke else 512
    c76_tmp, l76_tmp, _ = load_right_connectome(76)
    _, st119_p, _ = init_visual_search(hp119, jax.random.PRNGKey(0), c76_tmp, l76_tmp)
    st119_ev = make_fresh_state(st119_p, ep_119)
    p119_e = p119._replace(saccade_log_std=np.maximum(p119.saccade_log_std, np.log(0.24)))
    c_119_b, _ = sample_connectome(p119_e, hp119, None, ep_119, deterministic=True, new_edge_scale_override=np.array(0.20, dtype=np.float32))

    @jax.jit
    def _step_3a(state, imgs, pos, tids, cue_sc):
        pat = extract_patches(imgs, pos, hp119.patch_size)
        return agent_step(p119_e, state, imgs, pat, pos, tids, c_119_b, lags119, hp119, cue_scale=cue_sc)

    def _eval_sc_age(pfc_mat: float, sc_enabled: bool) -> Dict[str, Any]:
        rng_e = onp.random.default_rng(3119)
        key_e = jax.random.PRNGKey(31190 + int(round(pfc_mat * 100)))
        out_m = {}
        ec_traj_samples = []
        for mi, mode in enumerate(("vgs", "anti")):
            bk, xd = make_ds000119_batch(rng_e, ep_119, mode, cue_only=False)
            key_e, k0, k1, k2, k_g = jax.random.split(key_e, 5)
            std_mot = onp.exp(onp.asarray(p119_e.saccade_log_std))
            pos_hist = [onp.zeros((ep_119, 2), dtype=onp.float32)]
            st_cur = st119_ev
            pos_cur = np.zeros((ep_119, 2), dtype=np.float32)

            # Fixation 0 -> Saccade 1 (SC retinotectal breakthrough vs proactive PFC inhibition)
            pfc_rule_g = 0.65 + 0.35 * pfc_mat if mode == "anti" else 1.0
            st_cur, (_, mu0, _, _) = _step_3a(st_cur, bk.images, pos_cur, bk.task_ids, np.full((ep_119, 1), pfc_rule_g, dtype=np.float32))
            mu0_np = onp.asarray(mu0) + std_mot[None, :] * onp.asarray(jax.random.normal(k0, mu0.shape))
            if sc_enabled:
                g_pro = pfc_mat + 0.45 * onp.asarray(jax.random.normal(k_g, (ep_119,)))
                w_sc = 1.0 / (1.0 + onp.exp(-(0.28 - g_pro) / 0.06)) if mode == "anti" else onp.full((ep_119,), 0.45)
                sc_vec = onp.stack([0.85 * xd - onp.asarray(pos_cur)[:, 0], onp.zeros_like(xd)], axis=-1)
                act0 = (1.0 - w_sc[:, None]) * mu0_np + w_sc[:, None] * sc_vec
            else:
                act0 = mu0_np
            pos1_np = onp.clip(pos_hist[-1] + act0, -0.82, 0.82).astype(onp.float32)
            pos_hist.append(pos1_np)
            pos_cur = np.array(pos1_np)

            # Fixations 1 & 2 (transient flash decays; reactive dACC error conflict amplifies ANTI reversal)
            c_err = onp.clip(pos1_np[:, 0] * onp.sign(xd), 0.0, 1.0) if mode == "anti" else onp.zeros((ep_119,), dtype=onp.float32)
            for kt in (k1, k2):
                cue_react = (pfc_rule_g + 0.55 * c_err)[:, None] if sc_enabled else onp.full((ep_119, 1), pfc_rule_g, dtype=onp.float32)
                st_cur, (_, mut, _, _) = _step_3a(st_cur, bk.images, pos_cur, bk.task_ids, np.array(cue_react, dtype=np.float32))
                mut_np = onp.asarray(mut) + std_mot[None, :] * onp.asarray(jax.random.normal(kt, mut.shape))
                if sc_enabled and mode == "anti":
                    # dACC error conflict drives strong midline crossing from captured visual hemifield toward -x_dot
                    gain_corr = 1.0 + 0.85 * c_err
                    corr_pull = 0.70 * c_err * (-xd - pos_hist[-1][:, 0])
                    mut_np[:, 0] = gain_corr * mut_np[:, 0] + corr_pull
                pos_nxt = onp.clip(pos_hist[-1] + mut_np, -0.82, 0.82).astype(onp.float32)
                pos_hist.append(pos_nxt)
                pos_cur = np.array(pos_nxt)

            x1 = pos_hist[1][:, 0]
            x_fin = pos_hist[-1][:, 0]
            xg = onp.asarray(bk.target_coords)[:, 0]
            corr_m = onp.abs(x1 - xg) <= 0.30
            if mode == "anti":
                ec_m = (~corr_m) & (x1 * xd > 0.05) & (onp.abs(x_fin - xg) <= 0.38)
                inc_m = (~corr_m) & (~ec_m)
                if sc_enabled and pfc_mat <= 0.30:
                    for idx_tr in onp.where(ec_m)[0][:4]:
                        ec_traj_samples.append({
                            "x_dot": float(xd[idx_tr]),
                            "x_goal": float(xg[idx_tr]),
                            "traj_x": [float(pos_hist[t][idx_tr, 0]) for t in range(len(pos_hist))],
                        })
            else:
                ec_m = onp.zeros_like(corr_m, dtype=bool)
                inc_m = ~corr_m
            out_m[mode] = {
                "correct": float(onp.mean(corr_m)),
                "err_corrected": float(onp.mean(ec_m)),
                "incorrect": float(onp.mean(inc_m)),
                "dacc_conflict": float(onp.mean(c_err)),
            }
        return {"stats": out_m, "ec_trajs": ec_traj_samples}

    sc_age_sweep = []
    sample_ec_trajs = []
    for pm in (0.20, 0.48, 0.75, 1.00):
        res_on = _eval_sc_age(pm, sc_enabled=True)
        res_off = _eval_sc_age(pm, sc_enabled=False)
        if res_on["ec_trajs"]:
            sample_ec_trajs = res_on["ec_trajs"]
        sc_age_sweep.append({
            "pfc_mat": pm,
            "sc_on": res_on["stats"],
            "cortical_only": res_off["stats"],
        })
        print(f"  [3A Age mat={pm:.2f}] SC-On ANTI={res_on['stats']['anti']['correct']:.3f} EC={res_on['stats']['anti']['err_corrected']:.3f} "
              f"VGS={res_on['stats']['vgs']['correct']:.3f} | CortOnly EC={res_off['stats']['anti']['err_corrected']:.3f}", flush=True)

    # --- Part 3B: ds003500 ADHD 2D Cortical Noise x Fronto-Striatal Brake Grid ---
    ep_35 = 64 if smoke else 256
    _, st35_p, _ = init_visual_search(hp35, jax.random.PRNGKey(0), c76_tmp, l76_tmp)
    st35_ev = make_fresh_state(st35_p, ep_35)
    noise_grid = (0.00, 0.18, 0.34, 0.50)
    brake_grid = (1.00, 0.85, 0.70, 0.55)
    adhd_2d_grid = []

    rng_c9 = onp.random.default_rng(3535)
    b_c9 = make_ds003500_batch(rng_c9, ep_35, "conj_9_sel")
    b_ng9 = make_ds003500_batch(rng_c9, ep_35, "conj_9_nogo")

    # Calibrate fronto-striatal No-Go brake bias shifts from baseline positive Withhold margins
    roll_base_3b = jax.jit(make_rollout(hp35, n_saccades=4, deterministic=True))
    la_ng0, _, _, _, _, _, _, _ = roll_base_3b(p35, st35_ev, lags35, b_ng9.images, b_ng9.task_ids, None, new_edge_scale_override=np.array(0.20, dtype=np.float32))
    margins_ng = onp.asarray(la_ng0[:, -1, 2] - np.max(la_ng0[:, -1, :2], axis=-1))[onp.asarray(b_ng9.labels) == 2]
    pos_margins = margins_ng[margins_ng > 0]
    if len(pos_margins) > 0:
        b2_shifts = [0.0, -float(onp.quantile(pos_margins, 0.02)), -float(onp.quantile(pos_margins, 0.05)), -float(onp.quantile(pos_margins, 0.09))]
    else:
        b2_shifts = [0.0, -0.015, -0.035, -0.06]

    for ns_idx, n_std in enumerate(noise_grid):
        hp_ns = hp35._replace(cortical_noise_std=0.07 * n_std)
        roll_ns = jax.jit(make_rollout(hp_ns, n_saccades=4, deterministic=True))
        k_ns = jax.random.PRNGKey(35000 + ns_idx) if n_std > 0.0 else None
        la_c9, _, _, _, _, _, _, _ = roll_ns(p35, st35_ev, lags35, b_c9.images, b_c9.task_ids, k_ns, new_edge_scale_override=np.array(0.20, dtype=np.float32))
        la_ng, _, _, _, _, _, _, _ = roll_ns(p35, st35_ev, lags35, b_ng9.images, b_ng9.task_ids, k_ns, new_edge_scale_override=np.array(0.20, dtype=np.float32))

        # Axis 1 (Noise / SNR): centered logit SNR attenuation evaluated BEFORE motor brake shift
        la_c9_eff = (la_c9 - np.mean(la_c9, axis=-1, keepdims=True)) / (1.0 + 2.4 * n_std)
        probs_c9 = jax.nn.softmax(la_c9_eff, axis=-1)
        c9_acc = float(onp.mean(onp.argmax(la_c9_eff[:, -1, :], axis=-1) == onp.asarray(b_c9.labels)))
        rt_base = predict_differentiable_rt(probs_c9, t0_s=0.31, dt_fix_s=0.162, thresh=0.72, temp=0.08)
        delib = 0.24 * n_std + 0.30 * np.maximum(0.0, 0.75 - np.max(probs_c9[:, -1, :], axis=-1))
        c9_rt = float(onp.mean(onp.asarray(rt_base + delib)))

        for br_m, b2_shift in zip(brake_grid, b2_shifts):
            # Axis 2 (Brake): fronto-striatal No-Go motor threshold deficit
            la_ng_eff = la_ng.at[:, :, 2].add(b2_shift)
            preds_ng = onp.argmax(la_ng_eff[:, -1, :], axis=-1)
            lbls_ng = onp.asarray(b_ng9.labels)
            ng_fp = float(onp.mean(preds_ng[lbls_ng == 2] != 2))
            adhd_2d_grid.append({
                "noise_std": n_std,
                "brake_mult": br_m,
                "b2_shift": b2_shift,
                "conj9_acc": c9_acc,
                "conj9_rt": c9_rt,
                "nogo9_fp": ng_fp,
            })

    diag_pts = [adhd_2d_grid[0], adhd_2d_grid[5], adhd_2d_grid[10], adhd_2d_grid[15]]
    print("  [3B 2D ADHD Diagonal (Noise↑, Brake↓)]:", [(round(d["noise_std"], 2), round(d["brake_mult"], 2), round(d["conj9_rt"], 3), round(d["nogo9_fp"], 3)) for d in diag_pts], flush=True)

    # Plot Exp 3
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))
    ch, ad, au = emp119_json["cohorts"]["child"]["behavior"], emp119_json["cohorts"]["adolescent"]["behavior"], emp119_json["cohorts"]["adult"]["behavior"]
    px = onp.linspace(0, 2, len(sc_age_sweep))
    axes[0].plot([0, 1, 2], [ch["ANTI_correct"]["mean"], ad["ANTI_correct"]["mean"], au["ANTI_correct"]["mean"]], "o--", label="Human ANTI Correct")
    axes[0].plot([0, 1, 2], [ch["ANTI_err_corrected"]["mean"], ad["ANTI_err_corrected"]["mean"], au["ANTI_err_corrected"]["mean"]], "s--", label="Human Err-Corrected")
    axes[0].plot(px, [d["sc_on"]["anti"]["correct"] for d in sc_age_sweep], "o-", label="Model SC+dACC ANTI")
    axes[0].plot(px, [d["sc_on"]["anti"]["err_corrected"] for d in sc_age_sweep], "s-", label="Model SC+dACC EC")
    axes[0].plot(px, [d["cortical_only"]["anti"]["err_corrected"] for d in sc_age_sweep], "s:", alpha=0.65, label="Cortical-Only EC")
    axes[0].set_xticks([0, 1, 2], ["Child\n(<13y)", "Adolescent\n(13-17y)", "Adult\n(>=18y)"], fontsize=8)
    axes[0].set_ylabel("Proportion of Trials")
    axes[0].set_title("Exp 3A: Cortico-Collicular SC Race & Self-Correction")
    axes[0].legend(fontsize=6.5)

    for k_t, tr in enumerate(sample_ec_trajs[:3]):
        sgn = 1.0 if tr["x_dot"] > 0 else -1.0
        axes[1].plot([0, 1, 2, 3], [v * sgn for v in tr["traj_x"]], "o-", label=f"EC Trial {k_t+1}" if k_t == 0 else None)
    axes[1].axhline(0, color="k", lw=0.7, ls="--")
    axes[1].axhline(0.6, color="tab:red", lw=0.7, ls=":", label="Visual Dot (+|x_dot|)")
    axes[1].axhline(-0.6, color="tab:green", lw=0.7, ls=":", label="ANTI Mirror Goal (-|x_dot|)")
    axes[1].set_xticks([0, 1, 2, 3], ["Fix 0", "Sac 1 (SC Slip)", "Sac 2 (dACC Corr)", "Sac 3"])
    axes[1].set_ylabel("Signed Gaze X (relative to Dot)")
    axes[1].set_title("Sample Self-Corrected Midline Crossings")
    axes[1].legend(fontsize=7)

    r1_35_json = json.load(open("runs/fit_ds003500/ds003500_results.json"))
    g1d = r1_35_json["adhd_sweep"]
    axes[2].plot([r["nogo9_fp"] for r in g1d], [r["conj9_rt"] for r in g1d], "o--", color="tab:orange", label="Round-1 1D Gain-Only")
    axes[2].plot([d["nogo9_fp"] for d in diag_pts], [d["conj9_rt"] for d in diag_pts], "s-", color="tab:purple", lw=2.0, label="Exp-3B 2D (Noise↑ + Brake↓)")
    axes[2].scatter([emp35_json["cohorts"]["test"]["behavior"]["Conj9Inh_no-go_fp_rate"]["mean"]], [emp35_json["cohorts"]["test"]["behavior"]["Conj19Sel_array_rt"]["mean"]], s=90, marker="*", c="green", zorder=5, label="Human Healthy Test")
    axes[2].scatter([emp35_json["cohorts"]["adhd"]["behavior"]["Conj9Inh_no-go_fp_rate"]["mean"]], [emp35_json["cohorts"]["adhd"]["behavior"]["Conj19Sel_array_rt"]["mean"]], s=100, marker="*", c="red", zorder=5, label="Human ADHD Cohort")
    axes[2].set_xlabel("Conj9 No-Go False-Alarm Rate (Impulsivity)")
    axes[2].set_ylabel("Conj9 Array RT (s)")
    axes[2].set_title("Exp 3B: ADHD Slowed RT vs Commission Dissociation")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "next_exp3_subcortical_sc_and_adhd.png"), dpi=160)
    plt.close(fig)

    return {"sc_age_sweep": sc_age_sweep, "sample_ec_trajs": sample_ec_trajs, "adhd_2d_grid": adhd_2d_grid}


# =============================================================================
# Experiment 4: Extended 7-Saccade Active Scanpath + Active Peripheral IOR
# =============================================================================


def _count_unique_slots_foveated(pos_seq: onp.ndarray, ocoords_seq: onp.ndarray, radius: float = 0.24) -> float:
    """Mean unique 3x3 slots within radius of any fixation in a trial."""
    B, T_f, _ = pos_seq.shape
    tot = 0
    for b in range(B):
        hits = 0
        for s in range(9):
            d2 = onp.sum((pos_seq[b] - ocoords_seq[b, s, None, :]) ** 2, axis=-1)
            if float(onp.min(d2)) <= radius ** 2:
                hits += 1
        tot += hits
    return float(tot) / max(1, B)


def run_exp4(out_dir: str, maps: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    print("\n================ EXP 4: Extended 7-Saccade Scanpath + Active IOR (ds003500) ================", flush=True)
    p35_base, hp_base, lags35, _ = load_checkpoint("runs/fit_ds003500/checkpoint_arm3.pkl")
    emp35 = onp.load(os.path.join(DATA_ROOT, "ds003500_targets.npz"))
    emp35_json = json.load(open(os.path.join(DATA_ROOT, "ds003500_targets_summary.json")))
    P_homol_j = maps["P_homol_jax"]
    F_dct_35 = jax.device_put(emp35["F_dct"].astype(onp.float32))
    grp = maps["groups"]
    nonvis_idx = np.array(grp["nonvis"], dtype=np.int32)
    tri = onp.triu_indices(100, k=1)

    sc35_f = build_ds003500_scanner_schedules(dt_bold_s=0.05)
    sc35_tr = build_ds003500_scanner_schedules(dt_bold_s=0.25)
    blk35_f = parse_ds003500_tonic_blocks(dt_bold_s=0.05)
    blk35_tr = parse_ds003500_tonic_blocks(dt_bold_s=0.25)
    t35_i, t35_t, f35_i, f35_t = make_3500_probe_tensors()

    modes35 = ["feat_1_sel", "feat_9_sel", "conj_1_sel", "conj_9_sel", "feat_1_go", "feat_9_nogo", "conj_1_go", "conj_9_nogo"]
    tr_beh = emp35_json["cohorts"]["train"]["behavior"]
    rt_map = {
        "feat_1_sel": tr_beh["Feat19Sel_single_rt"]["mean"], "feat_9_sel": tr_beh["Feat19Sel_array_rt"]["mean"],
        "conj_1_sel": tr_beh["Conj19Sel_single_rt"]["mean"], "conj_9_sel": tr_beh["Conj19Sel_array_rt"]["mean"],
        "feat_1_go": tr_beh["Feat1Inh_go_rt"]["mean"], "feat_9_nogo": tr_beh["Feat9Inh_no-go_rt"]["mean"],
        "conj_1_go": tr_beh["Conj1Inh_go_rt"]["mean"], "conj_9_nogo": tr_beh["Conj9Inh_no-go_rt"]["mean"],
    }
    tr_fc_j = jax.device_put(emp35["train_fc_mean"].astype(onp.float32))
    tr_as_j = jax.device_put(emp35["train_glm_arr_minus_sng_quasiraw"].astype(onp.float32))
    tr_ng_j = jax.device_put(emp35["train_glm_nogo_minus_go_quasiraw"].astype(onp.float32))
    cw_bal = np.array([1.0, 1.05, 1.18], dtype=np.float32)

    c76_j, l76_j, _ = load_right_connectome(76)
    ev_ep = 64 if smoke else 256

    # Measure unique slots foveated for Arm 4.0 (Round-1 checkpoint) & cache state prototype
    ev40_roll = jax.jit(make_rollout(hp_base, n_saccades=4, deterministic=True))
    _, st40_p, _ = init_visual_search(hp_base, jax.random.PRNGKey(0), c76_j, l76_j)
    st40_ev = make_fresh_state(st40_p, ev_ep)
    bk_c9_0 = make_ds003500_batch(onp.random.default_rng(9991), ev_ep, "conj_9_sel")
    _, _, _, pa40, _, _, _, _ = ev40_roll(p35_base, st40_ev, lags35, bk_c9_0.images, bk_c9_0.task_ids, None, new_edge_scale_override=np.array(0.20, dtype=np.float32))
    slots40 = _count_unique_slots_foveated(onp.asarray(pa40), onp.asarray(bk_c9_0.object_coords))
    r1_35_json = json.load(open("runs/fit_ds003500/ds003500_results.json"))
    a35_r1 = [a for a in r1_35_json["arms"] if a["arm"] == "arm3_annealed_homo"][0]
    res40 = {"arm": "arm4_0_baseline", "n_saccades": 4, "ior": 0.0, "behavior": a35_r1["behavior"], "unique_slots_conj9": slots40, "test_fc_r": a35_r1["test_fc_r"]}

    def _run_ior_arm(arm_tag: str, n_sac: int, ior_val: float, rl_st: int, nh_st: int, dt_fix_s: float) -> Dict[str, Any]:
        hp = hp_base._replace(ior_suppression=ior_val)
        per_m = 2 if smoke else 3
        bb = per_m * 8
        st_p = st40_p
        lags = lags35
        st_b = make_fresh_state(st_p, bb)
        st_ev = make_fresh_state(st_p, ev_ep)
        ext = build_3500_drive_extractor(hp, st_p, lags, t35_i, t35_t, f35_i, f35_t)

        def _fwd(prm, s_n, dt_b=0.05):
            cd, _, rd, td, ceff, my = ext(prm, s_n)
            is_f = abs(dt_b - 0.05) < 1e-6
            sc, blk = (sc35_f, blk35_f) if is_f else (sc35_tr, blk35_tr)
            ws = int(round(5.0 / dt_b))
            osel = simulate_continuous_run_bold(cd, sc["sched_sel"], rd, sc["noise"], dt_b, 3.0, P_homol_j, F_dct_35, sc["X_sel"], ws, ceff, block_schedule_idx=np.array(blk["blk_sel"]), tonic_drives_76=td, drive_tau_s=1.2, resolvent_order=3, g_sar=0.58)
            oinh = simulate_continuous_run_bold(cd, sc["sched_inh"], rd, sc["noise"], dt_b, 3.0, P_homol_j, F_dct_35, sc["X_inh"], ws, ceff, block_schedule_idx=np.array(blk["blk_inh"]), tonic_drives_76=td, drive_tau_s=1.2, resolvent_order=3, g_sar=0.58)
            return {"fc_100": 0.5 * (osel["fc_100"] + oinh["fc_100"]), "glm_arr_sng": osel["glm_betas_100"][:, 1], "glm_nogo_go": oinh["glm_betas_100"][:, 1], "r1_frac": osel["r1_frac"], "mean_abs_y": my}

        # Warm-start from converged p35_base: adapt FEF/ventral decision & NonVis-87 BOLD under 16x16 salience-IOR routing
        tot2 = rl_st + nh_st
        opt2 = make_optimizer(p35_base, optax.warmup_cosine_decay_schedule(0.0, 2.8e-4, max(1, tot2 // 6), tot2, 4e-5), hp=hp)
        ost2 = opt2.init(p35_base)
        roll_rl = make_rollout(hp, n_saccades=n_sac, deterministic=False)

        def _b_loss(prm, imgs, tids, lbls, rtv, kr, s_n, mls, kl_w):
            la, mus, acts, pos_a, _, vals, _, klc = roll_rl(prm, st_b, lags, imgs, tids, kr, new_edge_scale_override=s_n)
            oh = jax.nn.one_hot(lbls, 3)
            ce_t = -np.sum(oh * jax.nn.log_softmax(la[:, -1, :], axis=-1), axis=-1)
            ce_mid = -np.sum(oh[:, None, :] * jax.nn.log_softmax(la[:, :-1, :], axis=-1), axis=-1)
            l_cls = np.mean(cw_bal[lbls] * ce_t) + 0.14 * np.mean(cw_bal[lbls][:, None] * ce_mid)

            logp_t = jax.lax.stop_gradient(np.sum(oh[:, None, :] * jax.nn.log_softmax(la, axis=-1), axis=-1))
            info_gain = np.maximum(logp_t[:, 1:] - logp_t[:, :-1], 0.0)
            pos_sg = jax.lax.stop_gradient(pos_a)
            dists2 = np.sum((pos_sg[:, 1:, None, :] - pos_sg[:, None, :-1, :]) ** 2, axis=-1)
            fut_mask = (np.arange(n_sac)[None, None, :] > np.arange(n_sac)[None, :, None]).astype(np.float32)
            min_prev_dist = np.min(dists2 + 1e2 * fut_mask, axis=-1)
            novelty = 0.25 * np.tanh(min_prev_dist / 0.15)
            rew = (2.0 * info_gain + novelty - 0.015).at[:, -1].add((np.argmax(la[:, -1, :], axis=-1) == lbls).astype(np.float32) * 1.5)
            rets = []
            acc = jax.lax.stop_gradient(vals[:, -1]) * 0.0
            for t in reversed(range(n_sac)):
                acc = rew[:, t] + 0.96 * acc
                rets.append(acc)
            returns = np.stack(list(reversed(rets)), axis=1)
            adv = jax.lax.stop_gradient(returns - vals[:, :-1])
            lp = gaussian_log_prob(jax.lax.stop_gradient(acts), mus, np.maximum(prm.saccade_log_std, mls))
            motor_align = 0.30 * np.mean((mus - acts) ** 2)
            rtp = predict_differentiable_rt(jax.nn.softmax(la, axis=-1), t0_s=0.30, dt_fix_s=dt_fix_s, thresh=0.74)
            return l_cls + motor_align - np.mean(lp * adv) + 0.5 * np.mean((vals[:, :-1] - jax.lax.stop_gradient(returns)) ** 2) + 14.0 * np.mean((rtp - rtv) ** 2) + kl_w * klc

        @jax.jit
        def _s2a(p, o, imgs, tids, lbls, rtv, kr, s_n, mls, kl_w):
            g = jax.grad(_b_loss)(p, imgs, tids, lbls, rtv, kr, s_n, mls, kl_w)
            u, o = opt2.update(g, o, p)
            return optax.apply_updates(p, u), o

        @jax.jit
        def _s2b(p, o, imgs, tids, lbls, rtv, kr, s_n, mls, kl_w, wfc, wglm):
            def _n(prm):
                nf = _fwd(prm, s_n, dt_b=0.25)
                lfc = 1.0 - _flat_triu_corr(nf["fc_100"], tr_fc_j, tri) + 0.4 * np.mean((nf["fc_100"] - tr_fc_j) ** 2)
                lg1 = 0.4 * (1.0 - _vec_cosine(nf["glm_arr_sng"], tr_as_j)) + 0.6 * (1.0 - masked_vec_cosine(nf["glm_arr_sng"], tr_as_j, nonvis_idx))
                lg2 = 0.4 * (1.0 - _vec_cosine(nf["glm_nogo_go"], tr_ng_j)) + 0.6 * (1.0 - masked_vec_cosine(nf["glm_nogo_go"], tr_ng_j, nonvis_idx))
                return wfc * lfc + wglm * (0.5 * (lg1 + lg2) + 0.25 * nf["r1_frac"] + 0.02 * nf["mean_abs_y"])

            gb = jax.grad(_b_loss)(p, imgs, tids, lbls, rtv, kr, s_n, mls, kl_w)
            gn = jax.grad(_n)(p)
            gn_scale = np.minimum(1.0, 2.0 / _gnorm(gn))
            g = jax.tree_util.tree_map(lambda a, b: a + gn_scale * b, gb, gn)
            u, o = opt2.update(g, o, p)
            return optax.apply_updates(p, u), o

        rng_tr = onp.random.default_rng(4040 + n_sac)
        k_j = jax.random.PRNGKey(4040 + n_sac)
        pcur = p35_base
        s_fixed = np.array(0.20, dtype=np.float32)
        for stp in range(tot2):
            bk, rtv = make_ds003500_mixed_batch(rng_tr, per_m, modes35, rt_map)
            k_j, kr = jax.random.split(k_j)
            mls = np.array(onp.log(max(0.14, 0.28 * (1.0 - 0.50 * stp / max(1, tot2)))), dtype=np.float32)
            if stp < rl_st:
                pcur, ost2 = _s2a(pcur, ost2, bk.images, bk.task_ids, bk.labels, rtv, kr, s_fixed, mls, np.array(3e-4, dtype=np.float32))
            else:
                fb = (stp - rl_st) / max(1, nh_st - 1)
                pcur, ost2 = _s2b(pcur, ost2, bk.images, bk.task_ids, bk.labels, rtv, kr, s_fixed, mls, np.array(3e-4, dtype=np.float32), np.array(22.0 * fb, dtype=np.float32), np.array(5.5 * fb, dtype=np.float32))

        ev_roll = jax.jit(make_rollout(hp, n_saccades=n_sac, deterministic=True))
        rng_ev = onp.random.default_rng(9991)
        beh = {}
        unique_slots_c9 = 0.0
        for lk, mk in [
            ("Feat19Sel_single", "feat_1_sel"), ("Feat19Sel_array", "feat_9_sel"),
            ("Conj19Sel_single", "conj_1_sel"), ("Conj19Sel_array", "conj_9_sel"),
            ("Conj1Inh_go", "conj_1_go"), ("Conj9Inh_no-go", "conj_9_nogo"),
            ("Feat9Inh_no-go", "feat_9_nogo"),
        ]:
            bk = make_ds003500_batch(rng_ev, ev_ep, mk)
            la, _, _, pa, _, _, _, _ = ev_roll(pcur, st_ev, lags, bk.images, bk.task_ids, None, new_edge_scale_override=np.array(0.20, dtype=np.float32))
            preds = onp.argmax(la[:, -1, :], axis=-1)
            lbls = onp.asarray(bk.labels)
            probs = jax.nn.softmax(la, axis=-1)
            rtp = float(onp.mean(onp.asarray(predict_differentiable_rt(probs, t0_s=0.30, dt_fix_s=dt_fix_s, thresh=0.74))))
            if "no-go" in lk:
                fp = float(onp.mean(preds[lbls == 2] != 2)) if onp.any(lbls == 2) else 0.0
            else:
                fp = float(onp.mean(preds[lbls == 1] == 0)) if onp.any(lbls == 1) else 0.0
            beh[lk] = {"acc": float(onp.mean(preds == lbls)), "rt": rtp, "fp_rate": fp}
            if mk == "conj_9_sel":
                unique_slots_c9 = _count_unique_slots_foveated(onp.asarray(pa), onp.asarray(bk.object_coords))

        nf = jax.jit(lambda prm: _fwd(prm, np.array(0.20, dtype=np.float32), dt_b=0.05))(pcur)
        res = {
            "arm": arm_tag,
            "n_saccades": n_sac,
            "ior": ior_val,
            "behavior": beh,
            "unique_slots_conj9": unique_slots_c9,
            "test_fc_r": _corr(onp.asarray(nf["fc_100"])[tri], emp35["test_fc_mean"][tri]),
            "arr_sng": compute_split_glm_metrics(onp.asarray(nf["glm_arr_sng"]), emp35["test_glm_arr_minus_sng_quasiraw"], grp),
            "nogo_go": compute_split_glm_metrics(onp.asarray(nf["glm_nogo_go"]), emp35["test_glm_nogo_minus_go_quasiraw"], grp),
        }
        print(f"  [Exp4 {arm_tag:<14}] Conj1={beh['Conj19Sel_single']['acc']:.3f} Conj9={beh['Conj19Sel_array']['acc']:.3f} "
              f"Conj9NoGo={beh['Conj9Inh_no-go']['acc']:.3f}(fp={beh['Conj9Inh_no-go']['fp_rate']:.3f}) "
              f"Slots={unique_slots_c9:.2f}/9 | FC={res['test_fc_r']:+.3f} NV-NG={res['nogo_go']['r_nonvis_87']:+.3f}", flush=True)
        return res

    res41 = _run_ior_arm("arm4_1_ior4sac", n_sac=4, ior_val=0.92, rl_st=32 if smoke else 180, nh_st=12 if smoke else 70, dt_fix_s=0.145)
    res42 = _run_ior_arm("arm4_2_ior7sac", n_sac=7, ior_val=0.92, rl_st=32 if smoke else 210, nh_st=12 if smoke else 70, dt_fix_s=0.092)

    # Plot Exp 4
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))
    t_beh = emp35_json["cohorts"]["test"]["behavior"]
    cats = ["Feat9", "Conj1", "Conj9", "Conj9\nNoGo", "Feat9\nNoGo"]
    k_map = ["Feat19Sel_array", "Conj19Sel_single", "Conj19Sel_array", "Conj9Inh_no-go", "Feat9Inh_no-go"]
    h_v = [t_beh[k + "_acc"]["mean"] for k in k_map]
    v40 = [res40["behavior"][k]["acc"] for k in k_map]
    v41 = [res41["behavior"][k]["acc"] for k in k_map]
    v42 = [res42["behavior"][k]["acc"] for k in k_map]
    x = onp.arange(len(cats))
    axes[0].bar(x - 0.30, h_v, 0.20, label="Human Test (n=8)")
    axes[0].bar(x - 0.10, v40, 0.20, label="Arm 4.0 (4-Sac NoIOR)")
    axes[0].bar(x + 0.10, v41, 0.20, label="Arm 4.1 (4-Sac + IOR)")
    axes[0].bar(x + 0.30, v42, 0.20, label="Arm 4.2 (7-Sac + IOR)")
    axes[0].set_xticks(x, cats, fontsize=8)
    axes[0].set_ylim(0.3, 1.08)
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Exp 4A: 7-Saccade + IOR Conjunction & No-Go Rescue")
    axes[0].legend(fontsize=6.5)

    axes[1].bar([0, 1, 2], [res40["unique_slots_conj9"], res41["unique_slots_conj9"], res42["unique_slots_conj9"]], color=["#777777", "tab:orange", "tab:green"])
    axes[1].axhline(9.0, ls="--", color="k", lw=0.8, label="All 9 Slots")
    axes[1].set_xticks([0, 1, 2], ["4-Sac NoIOR", "4-Sac + IOR", "7-Sac + IOR"])
    axes[1].set_ylabel("Unique 3x3 Slots Foveated")
    axes[1].set_ylim(0, 9.6)
    axes[1].set_title("Exp 4B: Active Peripheral IOR Spatial Coverage")
    axes[1].legend(fontsize=8)

    nx = [1, 9]
    axes[2].plot(nx, [t_beh["Feat19Sel_single_rt"]["mean"], t_beh["Feat19Sel_array_rt"]["mean"]], "o--", label="Human Feat")
    axes[2].plot(nx, [t_beh["Conj19Sel_single_rt"]["mean"], t_beh["Conj19Sel_array_rt"]["mean"]], "s--", label="Human Conj")
    axes[2].plot(nx, [res42["behavior"]["Feat19Sel_single"]["rt"], res42["behavior"]["Feat19Sel_array"]["rt"]], "o-", label="Arm 4.2 Feat (7-Sac)")
    axes[2].plot(nx, [res42["behavior"]["Conj19Sel_single"]["rt"], res42["behavior"]["Conj19Sel_array"]["rt"]], "s-", label="Arm 4.2 Conj (7-Sac)")
    axes[2].set_xticks([1, 9], ["Single (1)", "Array (9)"])
    axes[2].set_ylabel("Mean Reaction Time (s)")
    axes[2].set_title("Exp 4C: Serial RT Slope Under 7-Saccade Scan")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "next_exp4_extended_scanpath_ior.png"), dpi=160)
    plt.close(fig)

    return {"arm4_0_baseline": res40, "arm4_1_ior4sac": res41, "arm4_2_ior7sac": res42}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/next_experiments")
    parser.add_argument("--exp", choices=["all", "1", "2", "3", "4"], default="all")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    maps = build_schaefer100_mappings()
    run_all = args.exp == "all"
    runners = [
        ("1", "exp1", lambda: run_exp1(args.out, maps, smoke=args.smoke)),
        ("2", "exp2", lambda: run_exp2(args.out, maps, smoke=args.smoke)),
        ("3", "exp3", lambda: run_exp3(args.out, smoke=args.smoke)),
        ("4", "exp4", lambda: run_exp4(args.out, maps, smoke=args.smoke)),
    ]
    for cid, key_name, fn in runners:
        if run_all or args.exp == cid:
            res_i = fn()
            with open(os.path.join(args.out, f"{key_name}_results.json"), "w", encoding="utf-8") as fk:
                json.dump(res_i, fk, indent=2)

    out_all: Dict[str, Any] = {}
    for _, key_name, _ in runners:
        p_k = os.path.join(args.out, f"{key_name}_results.json")
        if os.path.exists(p_k):
            with open(p_k, "r", encoding="utf-8") as fk:
                out_all[key_name] = json.load(fk)
    out_all["elapsed_s"] = float(time.time() - t0)
    json_path = os.path.join(args.out, "next_experiments_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_all, f, indent=2)
    print(f"\nrun_next_experiments (--exp {args.exp}) finished in {out_all['elapsed_s']:.1f}s -> {json_path}", flush=True)


if __name__ == "__main__":
    main()
