#!/usr/bin/env python3
"""Fit bilateral 76-region CT-MHSA to empirical ds000119 (Pro-Saccade VGS vs Anti-Saccade)
fMRI (quasiraw DCT + preproc comparison) and eye-tracking outcomes (accuracy, error-corrected
rate, saccadic latency) on Train subjects (n=51), evaluated on Held-Out Test subjects (n=22)
and developmental age cohorts (Child -> Adolescent -> Adult).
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
    VisualSearchHyperparameters,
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
TARGETS_NPZ = os.path.join(DATA_ROOT, "ds000119_targets.npz")
TARGETS_JSON = os.path.join(DATA_ROOT, "ds000119_targets_summary.json")
EV_AV = os.path.join(DATA_ROOT, "top5_tasks/ds000119/bids_events_all/sub-01_task-visualguidedsaccade_run-01_events.tsv")
EV_VA = os.path.join(DATA_ROOT, "top5_tasks/ds000119/bids_events_all/sub-01_task-visualguidedsaccade_run-02_events.tsv")

# 6 normalized horizontal target eccentricities outside 24x24 fovea (+-0.375) and inside clip +-0.75
_ECCENTRICITIES = onp.array([-0.74, -0.58, -0.44, 0.44, 0.58, 0.74], dtype=onp.float32)


def _draw_cross(img: onp.ndarray, color: Tuple[float, float, float]) -> None:
    """Draw 7x7 fixation/rule cross at screen center."""
    c = IMAGE_SIZE // 2
    img[c - 3 : c + 4, c - 1 : c + 2, :] = color
    img[c - 1 : c + 2, c - 3 : c + 4, :] = color


def _draw_dot(img: onp.ndarray, x_norm: float, color: Tuple[float, float, float] = (1.0, 0.92, 0.05)) -> None:
    """Draw 9x9 peripheral target dot at horizontal position x_norm, y=0."""
    px = int(round((x_norm + 1.0) * 0.5 * IMAGE_SIZE))
    py = IMAGE_SIZE // 2
    px = max(4, min(IMAGE_SIZE - 5, px))
    img[py - 4 : py + 5, px - 4 : px + 5, :] = color


def make_ds000119_batch(
    rng: onp.random.Generator,
    batch_size: int,
    trial_mode: str = "mixed",
    cue_only: bool = False,
) -> Tuple[TrialBatch, onp.ndarray]:
    """Generate Pro-Saccade (VGS) & Anti-Saccade (ANTI) displays."""
    imgs = onp.zeros((batch_size, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=onp.float32)
    tcoords = onp.zeros((batch_size, 2), dtype=onp.float32)
    labels = onp.zeros((batch_size,), dtype=onp.int32)
    tids = onp.zeros((batch_size,), dtype=onp.int32)
    ocoords = onp.zeros((batch_size, 2, 2), dtype=onp.float32)
    x_dots = onp.zeros((batch_size,), dtype=onp.float32)

    if trial_mode == "fix_white":
        for b in range(batch_size):
            _draw_cross(imgs[b], (0.22, 0.22, 0.22))
        return TrialBatch(
            images=jax.device_put(imgs),
            target_coords=jax.device_put(tcoords),
            labels=jax.device_put(labels),
            task_ids=jax.device_put(tids),
            object_coords=jax.device_put(ocoords),
        ), x_dots

    quad_ecc = 0.58
    for b in range(batch_size):
        if trial_mode == "mixed":
            q = b % 4
            if q == 0:
                quad_ecc = float(rng.choice(_ECCENTRICITIES[3:]))
            # Balanced quad: (VGS +ecc, VGS -ecc, ANTI +ecc, ANTI -ecc)
            is_anti = q >= 2
            xd = quad_ecc if (q % 2 == 0) else -quad_ecc
        else:
            if trial_mode.startswith("vgs"):
                is_anti = False
            elif trial_mode.startswith("anti"):
                is_anti = True
            else:
                is_anti = bool(b % 2 == 1)
            if trial_mode.endswith("_left"):
                xd = float(rng.choice(_ECCENTRICITIES[:3]))
            elif trial_mode.endswith("_right"):
                xd = float(rng.choice(_ECCENTRICITIES[3:]))
            else:
                xd = float(rng.choice(_ECCENTRICITIES))

        tids[b] = 1 if is_anti else 0
        cross_col = (0.95, 0.15, 0.15) if is_anti else (0.15, 0.92, 0.25)
        if cue_only:
            _draw_cross(imgs[b], cross_col)
        else:
            _draw_dot(imgs[b], xd)
        x_goal = -xd if is_anti else xd
        x_dots[b] = xd
        tcoords[b] = [x_goal, 0.0]
        labels[b] = 0 if x_goal < 0.0 else 1
        ocoords[b, 0] = [x_goal, 0.0]
        ocoords[b, 1] = [xd, 0.0]

    return TrialBatch(
        images=jax.device_put(imgs),
        target_coords=jax.device_put(tcoords),
        labels=jax.device_put(labels),
        task_ids=jax.device_put(tids),
        object_coords=jax.device_put(ocoords),
    ), x_dots


def build_ds000119_scanner_schedules(
    dt_bold_s: float = 0.05, n_vols: int = 244, tr_s: float = 1.5
) -> Dict[str, Any]:
    """Build exact 366s AV & VA block+event schedules matching sub-01 run-01 & run-02 events.tsv."""
    total_s = n_vols * tr_s
    n_steps = int(round(total_s / dt_bold_s))
    t_steps = onp.arange(n_steps, dtype=onp.float64) * dt_bold_s

    def _from_ev(path: str) -> Tuple[onp.ndarray, onp.ndarray]:
        sched = onp.full((n_steps,), -1, dtype=onp.int32)
        c_anti = onp.zeros((int(round(total_s / 0.25)),), dtype=onp.float32)
        c_vgs = onp.zeros((int(round(total_s / 0.25)),), dtype=onp.float32)
        left_codes = {"7", "108", "214"}
        with open(path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        t_h = onp.arange(len(c_anti)) * 0.25
        for r in rows:
            on = float(r["onset"])
            dur = float(r["duration"])
            tt = r["trial_type"].strip()
            m_b = (t_steps >= on) & (t_steps < on + dur)
            m_h = (t_h >= on) & (t_h < on + dur)
            if tt == "VGSCUE":
                sched[m_b] = 0
                c_vgs[m_h] = 1.0
            elif tt == "ANTICUE":
                sched[m_b] = 3
                c_anti[m_h] = 1.0
            elif tt == "VGSTARG":
                is_l = r.get("cue_position", "").strip() in left_codes
                sched[m_b] = 1 if is_l else 2
                c_vgs[m_h] = 1.0
            elif tt == "ANTITARG":
                is_l = r.get("cue_position", "").strip() in left_codes
                sched[m_b] = 4 if is_l else 5
                c_anti[m_h] = 1.0

        hrf = spm_hrf_np(0.25)
        step = int(round(tr_s / 0.25))
        x_a = onp.convolve(c_anti, hrf)[: len(t_h)][::step]
        x_v = onp.convolve(c_vgs, hrf)[: len(t_h)][::step]
        X = onp.column_stack([0.5 * (x_a + x_v), x_a - x_v]).astype(onp.float32)
        return sched, X

    sched_av, X_av = _from_ev(EV_AV)
    sched_va, X_va = _from_ev(EV_VA)

    rng = onp.random.default_rng(54321)
    raw_n = rng.normal(0.0, 1.0, size=(n_steps, 76)).astype(onp.float32)
    noise = onp.zeros_like(raw_n)
    alpha = float(dt_bold_s / 1.2)
    sigma_innov = onp.sqrt(2.0 * alpha) * 0.075
    for k in range(1, n_steps):
        noise[k] = (1.0 - alpha) * noise[k - 1] + sigma_innov * raw_n[k]

    return {
        "sched_av": jax.device_put(sched_av),
        "sched_va": jax.device_put(sched_va),
        "X_av": jax.device_put(X_av),
        "X_va": jax.device_put(X_va),
        "noise": jax.device_put(noise),
    }


def _vec_cosine(a: jax.Array, b: jax.Array) -> jax.Array:
    return np.sum(a * b) / (np.sqrt(np.sum(a * a) + 1e-8) * np.sqrt(np.sum(b * b) + 1e-8))


def _flat_triu_corr(a: jax.Array, b: jax.Array, tri: Tuple[onp.ndarray, onp.ndarray]) -> jax.Array:
    va = a[tri] - np.mean(a[tri])
    vb = b[tri] - np.mean(b[tri])
    return np.sum(va * vb) / (np.sqrt(np.sum(va * va) + 1e-8) * np.sqrt(np.sum(vb * vb) + 1e-8))


def run_fit_ds000119(out_dir: str, smoke: bool = False) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    emp = onp.load(TARGETS_NPZ)
    emp_json = json.load(open(TARGETS_JSON, "r", encoding="utf-8"))
    roi_labels = list(emp["roi_labels_100"])
    maps = build_schaefer100_mappings(roi_labels)

    P_homol_j = maps["P_homol_jax"]
    P_euclid_j = maps["P_euclid_jax"]
    support_j = maps["homol_support_jax"]
    F_dct_j = jax.device_put(emp["F_dct"].astype(onp.float32))
    F_pre_j = jax.device_put(emp["F_pre"].astype(onp.float32))
    tri = onp.triu_indices(100, k=1)

    train_fc_j = jax.device_put(emp["train_fc_mean"].astype(onp.float32))
    train_tf_q_j = jax.device_put(emp["train_glm_task_minus_fix_quasiraw"].astype(onp.float32))
    train_av_q_j = jax.device_put(emp["train_glm_anti_minus_vgs_quasiraw"].astype(onp.float32))

    test_fc_np = emp["test_fc_mean"].astype(onp.float32)
    test_tf_q_np = emp["test_glm_task_minus_fix_quasiraw"].astype(onp.float32)
    test_av_q_np = emp["test_glm_anti_minus_vgs_quasiraw"].astype(onp.float32)
    test_tf_p_np = emp["test_glm_task_minus_fix_preproc"].astype(onp.float32)
    test_av_p_np = emp["test_glm_anti_minus_vgs_preproc"].astype(onp.float32)

    scheds = build_ds000119_scanner_schedules(dt_bold_s=0.05)
    scheds_train = build_ds000119_scanner_schedules(dt_bold_s=0.15)
    c76_j, l76_j, _ = load_right_connectome(76)

    hp_sym = default_visual_search_hp(
        n_regions=76,
        n_tasks=2,
        n_classes=2,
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
    hp_unsym = hp_sym._replace(symmetric_motor=False)

    n_saccades = 3
    batch_b = 12 if smoke else 24
    warmup_steps = 32 if smoke else 400
    stage2a_steps = 32 if smoke else 400
    stage2b_steps = 32 if smoke else 220
    cold_steps = 32 if smoke else 220
    eval_episodes = 64 if smoke else 256
    fc_w_target = 24.0
    glm_w_target = 14.0

    tr_beh = emp_json["cohorts"]["train"]["behavior"]
    vgs_rt_targ = float(tr_beh["VGS_latency"]["mean"])
    anti_rt_targ = float(tr_beh["ANTI_latency"]["mean"])

    # Single batched continuous-BOLD probe (6 task conds * 2 + 2 FixWhite = 14 items)
    rng_np = onp.random.default_rng(11901)
    bs_p = 2
    n_conds = 6
    b_vgscue, _ = make_ds000119_batch(rng_np, bs_p, "vgs", cue_only=True)
    b_vgsl, _ = make_ds000119_batch(rng_np, bs_p, "vgs_left", cue_only=False)
    b_vgsr, _ = make_ds000119_batch(rng_np, bs_p, "vgs_right", cue_only=False)
    b_anticue, _ = make_ds000119_batch(rng_np, bs_p, "anti", cue_only=True)
    b_antil, _ = make_ds000119_batch(rng_np, bs_p, "anti_left", cue_only=False)
    b_antir, _ = make_ds000119_batch(rng_np, bs_p, "anti_right", cue_only=False)
    b_fix_white, _ = make_ds000119_batch(rng_np, 2, "fix_white")
    probe_list = [b_vgscue, b_vgsl, b_vgsr, b_anticue, b_antil, b_antir, b_fix_white]
    probe_all_imgs = jax.device_put(onp.concatenate([onp.asarray(b.images) for b in probe_list], axis=0))
    probe_all_tids = jax.device_put(onp.concatenate([onp.asarray(b.task_ids) for b in probe_list], axis=0))
    B_probe_tot = int(probe_all_imgs.shape[0])

    _, st_proto, lags = init_visual_search(hp_sym, jax.random.PRNGKey(0), c76_j, l76_j)
    st_probe_all = make_fresh_state(st_proto, B_probe_tot)
    st_beh = make_fresh_state(st_proto, batch_b)
    st_ev = make_fresh_state(st_proto, eval_episodes)

    def _run_bold_from_drives_119(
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
        out_av = simulate_continuous_run_bold(
            cond_drives, sc["sched_av"], rest_drive, sc["noise"],
            dt_bold_s=dt_bold_s, tr_s=1.5, P_100_76=P_mat, F_filter=F_mat, X_glm=sc["X_av"], warmup_steps=w_steps, c_eff_76=c_eff,
        )
        out_va = simulate_continuous_run_bold(
            cond_drives, sc["sched_va"], rest_drive, sc["noise"],
            dt_bold_s=dt_bold_s, tr_s=1.5, P_100_76=P_mat, F_filter=F_mat, X_glm=sc["X_va"], warmup_steps=w_steps, c_eff_76=c_eff,
        )
        fc_avg = 0.5 * (out_av["fc_100"] + out_va["fc_100"])
        betas_avg = 0.5 * (out_av["glm_betas_100"] + out_va["glm_betas_100"])
        eigs = np.maximum(np.linalg.eigvalsh(fc_avg), 0.0)
        esum = np.sum(eigs) + 1e-12
        pe = eigs / esum
        r1 = np.max(eigs) / esum
        effr = np.exp(-np.sum(np.where(pe > 1e-8, pe * np.log(np.maximum(pe, 1e-8)), 0.0)))
        return {
            "fc_100": fc_avg,
            "glm_task_fix": betas_avg[:, 0],
            "glm_anti_vgs": betas_avg[:, 1],
            "ts_av": out_av["bold_100_filt"],
            "ts_va": out_va["bold_100_filt"],
            "r1_frac": r1,
            "eff_rank": effr,
            "mean_abs_y": mean_abs_y,
        }

    def _make_cfg_bundle(hp_cfg: VisualSearchHyperparameters) -> Dict[str, Any]:
        roll_tr = make_rollout(hp_cfg, n_saccades=2, deterministic=True, return_traces=True)

        def extract_drives(params: VisualSearchParams, new_edge_scale: jax.Array):
            r = roll_tr(params, st_probe_all, lags, probe_all_imgs, probe_all_tids, None, new_edge_scale_override=new_edge_scale)
            n_t = r[8].shape[1] * r[8].shape[2]
            x_b = r[8].reshape(B_probe_tot, n_t, 76, 64)
            y_b = r[9].reshape(B_probe_tot, n_t, 76, 64)
            s_b = r[6].reshape(B_probe_tot, n_t, 76, 2)
            d_b = jax.vmap(lambda x, y, s: np.mean(compute_bold_drive(x, y, s, mode="metabolic"), axis=0))(x_b, y_b, s_b)
            cond_drives = np.mean(d_b[: n_conds * bs_p].reshape(n_conds, bs_p, 76), axis=1)
            rest_drive = np.mean(d_b[n_conds * bs_p :], axis=0)
            c_eff_b, _ = sample_connectome(params, hp_cfg, None, 1, deterministic=True, new_edge_scale_override=new_edge_scale)
            return cond_drives, rest_drive, c_eff_b[0], np.mean(np.abs(y_b))

        def fwd_fn(params, P_mat, F_mat, new_edge_scale, zero_fix_baseline=False, dt_bold_s: float = 0.05):
            cond_drives, rest_drive, c_eff, met_y = extract_drives(params, new_edge_scale)
            r_d = np.zeros((76,), dtype=np.float32) if zero_fix_baseline else rest_drive
            c_u = None if zero_fix_baseline else c_eff
            return _run_bold_from_drives_119(cond_drives, r_d, c_u, met_y, P_mat, F_mat, dt_bold_s=dt_bold_s)

        roll_eval_stoch = jax.jit(make_rollout(hp_cfg, n_saccades=n_saccades, deterministic=False, deterministic_conn=True))
        eval_neuro_jit = jax.jit(
            lambda p, P_m, F_m, s_n, zf: fwd_fn(p, P_m, F_m, s_n, zero_fix_baseline=zf, dt_bold_s=0.05),
            static_argnames=("zf",),
        )
        return {
            "hp": hp_cfg,
            "fwd": fwd_fn,
            "extract_drives": jax.jit(extract_drives),
            "roll_eval": roll_eval_stoch,
            "eval_neuro": eval_neuro_jit,
        }

    bundle_sym = _make_cfg_bundle(hp_sym)
    bundle_unsym = _make_cfg_bundle(hp_unsym)

    def _gn(tr):
        return np.sqrt(sum(np.sum(np.square(x)) for x in jax.tree_util.tree_leaves(tr)) + 1e-12)

    def _neuro_losses_119(fwd_fn, prm, s_new_val):
        nf = fwd_fn(prm, P_homol_j, F_dct_j, s_new_val, zero_fix_baseline=False, dt_bold_s=0.15)
        lf = 1.0 - _flat_triu_corr(nf["fc_100"], train_fc_j, tri) + 0.5 * np.mean((nf["fc_100"] - train_fc_j) ** 2)
        g1 = 1.0 - _vec_cosine(nf["glm_task_fix"], train_tf_q_j)
        g2 = 1.0 - _vec_cosine(nf["glm_anti_vgs"], train_av_q_j)
        lg = 0.65 * g1 + 0.65 * g2 + 0.25 * nf["r1_frac"] + 0.02 * nf["mean_abs_y"]
        return lf, lg

    @jax.jit
    def diag_neuro_gnorms_sym(p, s_new_val):
        gf = jax.grad(lambda prm: _neuro_losses_119(bundle_sym["fwd"], prm, s_new_val)[0])(p)
        gg = jax.grad(lambda prm: _neuro_losses_119(bundle_sym["fwd"], prm, s_new_val)[1])(p)
        return _gn(gf), _gn(gg)

    @jax.jit
    def diag_neuro_gnorms_unsym(p, s_new_val):
        gf = jax.grad(lambda prm: _neuro_losses_119(bundle_unsym["fwd"], prm, s_new_val)[0])(p)
        gg = jax.grad(lambda prm: _neuro_losses_119(bundle_unsym["fwd"], prm, s_new_val)[1])(p)
        return _gn(gf), _gn(gg)

    def _run_warmup(hp_cfg: VisualSearchHyperparameters, p_init: VisualSearchParams, balanced_motor_sup: bool, seed: int):
        p_roll = make_passive_rollout(hp_cfg, deterministic_conn=False)
        wu_w = min(40, max(1, warmup_steps // 5))
        opt_w = make_optimizer(
            p_init,
            optax.warmup_cosine_decay_schedule(0.0, 8e-4, wu_w, max(wu_w + 2, warmup_steps), 1e-4),
            hp=hp_cfg,
        )
        ost_w = opt_w.init(p_init)

        @jax.jit
        def step_w(p, ost, imgs, tids, lbls, tc, scans, kc, kl_s):
            def loss_fn(prm):
                logits_all, kl_conn = p_roll(prm, st_beh, lags, imgs, tids, scans, kc)
                oh = jax.nn.one_hot(lbls, 2)
                l_cls = np.mean(-np.sum(oh * jax.nn.log_softmax(logits_all[:, -1, :], axis=-1), axis=-1))
                l_sac = np.array(0.0, dtype=np.float32)
                if balanced_motor_sup:
                    c_b, _ = sample_connectome(prm, hp_cfg, kc, batch_b, deterministic=True)
                    pos0 = np.zeros((batch_b, 2), dtype=np.float32)
                    pat0 = extract_patches(imgs, pos0, hp_cfg.patch_size)
                    _, (_, sac0, _, _) = agent_step(prm, st_beh, imgs, pat0, pos0, tids, c_b, lags, hp_cfg)
                    l_sac = np.mean((sac0 - tc) ** 2)
                acc = np.mean((np.argmax(logits_all[:, -1, :], axis=-1) == lbls).astype(np.float32))
                return l_cls + (2.5 * l_sac if balanced_motor_sup else 0.0) + 1e-4 * kl_s * kl_conn, (acc, l_sac)

            (lw, (acc, ls)), g = jax.value_and_grad(loss_fn, has_aux=True)(p)
            u, ost = opt_w.update(g, ost, p)
            return optax.apply_updates(p, u), ost, lw, acc, ls

        rng_w = onp.random.default_rng(seed)
        k_j = jax.random.PRNGKey(seed)
        p_cur = p_init
        for s in range(warmup_steps):
            b, _ = make_ds000119_batch(rng_w, batch_b, "mixed", cue_only=False)
            k_j, ks, kc = jax.random.split(k_j, 3)
            scans = sample_uniform_babbling_scanpaths(ks, batch_b, n_steps=n_saccades + 1, bound=0.75)
            kl_s = np.array(min(1.0, float(s + 1) / max(1, warmup_steps // 2)), dtype=np.float32)
            p_cur, ost_w, lw, accw, lsw = step_w(
                p_cur, ost_w, b.images, b.task_ids, b.labels, b.target_coords, scans, kc, kl_s
            )
            if s % max(1, warmup_steps // 3) == 0 or s == warmup_steps - 1:
                print(f"  [Warmup bal={balanced_motor_sup} s={s:04d}] loss={float(lw):.4f} acc={float(accw):.3f} sacMSE={float(lsw):.4f}", flush=True)
        return p_cur

    def _eval_eyetracking_and_neuro(
        arm_name: str,
        params: VisualSearchParams,
        bundle: Dict[str, Any],
        P_mat: jax.Array,
        F_mat: jax.Array,
        new_edge_scale: float,
        zero_fix_baseline: bool = False,
        pfc_scale: float = 1.0,
    ) -> Dict[str, Any]:
        prm_e = params._replace(
            saccade_log_std=np.maximum(params.saccade_log_std, np.log(0.24))
        )
        if abs(pfc_scale - 1.0) > 1e-6:
            # Developmental maturation: interpolate executive ANTI rule row 1 toward VGS baseline row 0
            te_1 = pfc_scale * params.task_embed[1] + (1.0 - pfc_scale) * params.task_embed[0]
            prm_e = prm_e._replace(task_embed=params.task_embed.at[1].set(te_1))

        rng_ev = onp.random.default_rng(11999)
        et_stats = {}
        ecc_landings = {"vgs_x_dot": [], "vgs_gaze_s1": [], "anti_x_dot": [], "anti_gaze_s1": []}
        s_new_j = np.array(new_edge_scale, dtype=np.float32)
        for m_idx, mode in enumerate(("vgs", "anti")):
            b, xd = make_ds000119_batch(rng_ev, eval_episodes, mode, cue_only=False)
            k_ev = jax.random.PRNGKey(11977 + m_idx)
            logits_all, _, _, pos_all, _, _, _, _ = bundle["roll_eval"](
                prm_e, st_ev, lags, b.images, b.task_ids, k_ev, new_edge_scale_override=s_new_j
            )
            pos_np = onp.asarray(pos_all)
            x1 = pos_np[:, 1, 0]
            x_fin = pos_np[:, -1, 0]
            xg = onp.asarray(b.target_coords)[:, 0]
            probs = jax.nn.softmax(logits_all, axis=-1)
            rt_all = onp.asarray(predict_differentiable_rt(probs, t0_s=0.28, dt_fix_s=0.15, thresh=0.82))

            corr_mask = onp.abs(x1 - xg) <= 0.30
            if mode == "anti":
                corr_fin = onp.abs(x_fin - xg) <= 0.35
                ec_mask = (~corr_mask) & (x1 * xd > 0.05) & corr_fin
                inc_mask = (~corr_mask) & (~ec_mask)
            else:
                ec_mask = onp.zeros_like(corr_mask, dtype=bool)
                inc_mask = ~corr_mask

            left_m = xd < 0.0
            right_m = xd > 0.0
            et_stats[mode] = {
                "correct": float(onp.mean(corr_mask)),
                "err_corrected": float(onp.mean(ec_mask)),
                "incorrect": float(onp.mean(inc_mask)),
                "left_correct": float(onp.mean(corr_mask[left_m])),
                "right_correct": float(onp.mean(corr_mask[right_m])),
                "mean_gaze_x_s1": float(onp.mean(x1)),
                "latency_s": float(onp.mean(rt_all)),
                "cls_acc": float(onp.mean(onp.argmax(logits_all[:, -1, :], axis=-1) == onp.asarray(b.labels))),
            }
            if mode == "vgs":
                ecc_landings["vgs_x_dot"] = xd.tolist()
                ecc_landings["vgs_gaze_s1"] = x1.tolist()
            else:
                ecc_landings["anti_x_dot"] = xd.tolist()
                ecc_landings["anti_gaze_s1"] = x1.tolist()

        neuro = bundle["eval_neuro"](prm_e, P_mat, F_mat, s_new_j, zero_fix_baseline)
        fc_np = onp.asarray(neuro["fc_100"])
        tf_np = onp.asarray(neuro["glm_task_fix"])
        av_np = onp.asarray(neuro["glm_anti_vgs"])

        def _c(u, v):
            return 0.0 if (onp.std(u) < 1e-8 or onp.std(v) < 1e-8) else float(onp.corrcoef(u, v)[0, 1])

        res = {
            "arm": arm_name,
            "eyetracking": et_stats,
            "ecc_landings": ecc_landings,
            "test_fc_r": _c(fc_np[tri], test_fc_np[tri]),
            "test_task_fix_quasiraw_r": _c(tf_np, test_tf_q_np),
            "test_anti_vgs_quasiraw_r": _c(av_np, test_av_q_np),
            "test_task_fix_preproc_r": _c(tf_np, test_tf_p_np),
            "test_anti_vgs_preproc_r": _c(av_np, test_av_p_np),
            "r1_frac": float(neuro["r1_frac"]),
            "eff_rank": float(neuro["eff_rank"]),
            "viscent_striate_tf": float(onp.mean(tf_np[maps["groups"]["vis_striate"]])),
            "visperi_tf": float(onp.mean(tf_np[[i for i, n in enumerate(roi_labels) if "VisPeri" in n]])),
            "fef_av": float(onp.mean(av_np[maps["groups"]["fef"]])),
            "fc_100": fc_np,
            "glm_task_fix": tf_np,
            "glm_anti_vgs": av_np,
            "ts_av": onp.asarray(neuro["ts_av"]),
        }
        print(
            f"  [Eval {arm_name:<24}] VGS L/R={et_stats['vgs']['left_correct']:.2f}/{et_stats['vgs']['right_correct']:.2f} "
            f"(rt={et_stats['vgs']['latency_s']:.3f}s) | ANTI={et_stats['anti']['correct']:.2f} "
            f"EC={et_stats['anti']['err_corrected']:.2f} (rt={et_stats['anti']['latency_s']:.3f}s) | "
            f"GazeX={et_stats['vgs']['mean_gaze_x_s1']:+.3f} | "
            f"Test FC={res['test_fc_r']:+.3f} T>F={res['test_task_fix_quasiraw_r']:+.3f} "
            f"A>V={res['test_anti_vgs_quasiraw_r']:+.3f} (pre={res['test_anti_vgs_preproc_r']:+.3f})",
            flush=True,
        )
        return res

    def _train_ds000119_arm(
        arm_tag: str,
        bundle: Dict[str, Any],
        diag_fn,
        p_start: VisualSearchParams,
        n_2a: int,
        n_2b: int,
        fc_weight: float,
        glm_weight: float,
        cold_start: bool,
        motor_sup: bool = True,
    ) -> Tuple[VisualSearchParams, List[Dict[str, float]]]:
        hp_cfg = bundle["hp"]
        fwd_fn = bundle["fwd"]
        print(f"\n=== ds000119 Training {arm_tag} (steps={n_2a}+{n_2b}, fc_w={fc_weight}, glm_w={glm_weight}) ===", flush=True)
        tot = max(1, n_2a + n_2b)
        wu = min(40, max(1, tot // 5))
        opt = make_optimizer(
            p_start,
            optax.warmup_cosine_decay_schedule(0.0, 5e-4, wu, max(wu + 2, tot), 5e-5),
            hp=hp_cfg,
        )
        ost = opt.init(p_start)
        roll_rl = make_rollout(hp_cfg, n_saccades=n_saccades, deterministic=False)

        def beh_fn(prm, imgs, tids, lbls, tc, kr, s_new_val, mls):
            logits_all, mu_seq, actions_seq, pos_all, _, values_all, _, kl_conn = roll_rl(
                prm, st_beh, lags, imgs, tids, kr, new_edge_scale_override=s_new_val
            )
            oh = jax.nn.one_hot(lbls, 2)
            ce_fin = -np.sum(oh * jax.nn.log_softmax(logits_all[:, -1, :], axis=-1), axis=-1)
            ce_0 = -np.sum(oh * jax.nn.log_softmax(logits_all[:, 0, :], axis=-1), axis=-1)
            l_cls = np.mean(ce_fin) + 0.30 * np.mean((tids == 0).astype(np.float32) * ce_0)

            dx_goal = tc[:, None, :] - pos_all[:, :-1, :]
            dist_after = np.sum((pos_all[:, 1:, :] - tc[:, None, :]) ** 2, axis=-1)
            rew = -1.2 * dist_after
            rew = rew.at[:, -1].add(1.5 * (np.argmax(logits_all[:, -1, :], axis=-1) == lbls).astype(np.float32))
            rets = []
            acc = jax.lax.stop_gradient(values_all[:, -1]) * 0.0
            for t in reversed(range(n_saccades)):
                acc = rew[:, t] + 0.94 * acc
                rets.append(acc)
            returns = np.stack(list(reversed(rets)), axis=1)
            adv = jax.lax.stop_gradient(returns - values_all[:, :-1])
            clamped_ls = np.maximum(prm.saccade_log_std, mls)
            lp = gaussian_log_prob(jax.lax.stop_gradient(actions_seq), mu_seq, clamped_ls)
            l_pg = -np.mean(lp * adv)
            l_val = 0.5 * np.mean((values_all[:, :-1] - jax.lax.stop_gradient(returns)) ** 2)
            l_sac_sup = np.mean((mu_seq[:, 0, :] - tc) ** 2) + 0.5 * np.mean((mu_seq[:, 1:, :] - jax.lax.stop_gradient(dx_goal[:, 1:, :])) ** 2)

            probs = jax.nn.softmax(logits_all, axis=-1)
            rt_p = predict_differentiable_rt(probs, t0_s=0.28, dt_fix_s=0.15, thresh=0.82)
            rt_targ = np.where(tids == 1, anti_rt_targ, vgs_rt_targ)
            l_rt = np.mean((rt_p - rt_targ) ** 2)
            l_beh = l_cls + l_pg + l_val + (1.2 * l_sac_sup if motor_sup else 0.0) + 25.0 * l_rt
            return l_beh, kl_conn, l_sac_sup, np.mean(rt_p)

        def obj_b(prm, imgs, tids, lbls, tc, kr, s_new_val, mls, kl_w):
            lb, klc, lss, rtp = beh_fn(prm, imgs, tids, lbls, tc, kr, s_new_val, mls)
            return lb + kl_w * klc, (lb, lss, rtp)

        @jax.jit
        def step_beh_only(p, o_st, imgs, tids, lbls, tc, kr, s_new_val, mls, kl_w):
            (_, (lbr, lss, rtp)), gb = jax.value_and_grad(obj_b, has_aux=True)(
                p, imgs, tids, lbls, tc, kr, s_new_val, mls, kl_w
            )
            u, o_st_new = opt.update(gb, o_st, p)
            return optax.apply_updates(p, u), o_st_new, {"l_beh": lbr, "l_sac": lss, "rt_pred": rtp, "g_beh": _gn(gb)}

        @jax.jit
        def step_joint(p, o_st, imgs, tids, lbls, tc, kr, s_new_val, mls, w_fc, w_glm, kl_w):
            def obj_n(prm):
                lf, lg = _neuro_losses_119(fwd_fn, prm, s_new_val)
                return w_fc * lf + w_glm * lg

            (_, (lbr, lss, rtp)), gb = jax.value_and_grad(obj_b, has_aux=True)(
                p, imgs, tids, lbls, tc, kr, s_new_val, mls, kl_w
            )
            gn = jax.grad(obj_n)(p)
            gtot = jax.tree_util.tree_map(lambda a, b: a + b, gb, gn)
            u, o_st_new = opt.update(gtot, o_st, p)
            return optax.apply_updates(p, u), o_st_new, {"l_beh": lbr, "l_sac": lss, "rt_pred": rtp, "g_beh": _gn(gb)}

        p_cur = p_start
        hist = []
        rng_l = onp.random.default_rng(11988 + hash(arm_tag) % 500)
        k_l = jax.random.PRNGKey(11900)
        log_every = max(1, tot // 6)
        for stp in range(tot):
            b, _ = make_ds000119_batch(rng_l, batch_b, "mixed", cue_only=False)
            k_l, kr = jax.random.split(k_l)
            # High exploration std annealing 0.42 -> 0.18 so primary saccades explore capture + secondary correction
            min_std = max(0.18, 0.42 - 0.24 * (stp / max(1, tot - 1)))
            mls = np.array(onp.log(min_std), dtype=np.float32)
            if cold_start:
                s_new_val = np.array(0.20, dtype=np.float32)
                w_fc = np.array(fc_weight, dtype=np.float32)
                w_glm = np.array(glm_weight, dtype=np.float32)
                kl_w = np.array(3e-4, dtype=np.float32)
            elif stp < n_2a:
                f = float(stp) / max(1, n_2a - 1)
                s_new_val = np.array(1.0 - 0.80 * f, dtype=np.float32)
                w_fc = np.array(0.0, dtype=np.float32)
                w_glm = np.array(0.0, dtype=np.float32)
                kl_w = np.array(1e-4 + 2e-4 * f, dtype=np.float32)
            else:
                fb = float(stp - n_2a) / max(1, n_2b - 1)
                s_new_val = np.array(0.20, dtype=np.float32)
                w_fc = np.array(fc_weight * fb, dtype=np.float32)
                w_glm = np.array(glm_weight * fb, dtype=np.float32)
                kl_w = np.array(3e-4, dtype=np.float32)

            if float(w_fc) > 0.0 or float(w_glm) > 0.0:
                p_cur, ost, diag = step_joint(
                    p_cur, ost, b.images, b.task_ids, b.labels, b.target_coords, kr, s_new_val, mls, w_fc, w_glm, kl_w
                )
            else:
                p_cur, ost, diag = step_beh_only(
                    p_cur, ost, b.images, b.task_ids, b.labels, b.target_coords, kr, s_new_val, mls, kl_w
                )
            if stp % log_every == 0 or stp == tot - 1:
                g_fc_v, g_glm_v = diag_fn(p_cur, s_new_val)
                row = {
                    "step": stp,
                    **{k: float(v) for k, v in diag.items()},
                    "g_fc": float(g_fc_v),
                    "g_glm": float(g_glm_v),
                    "s_new": float(s_new_val),
                }
                hist.append(row)
                print(
                    f"  [{arm_tag} s={stp:04d}] l_beh={row['l_beh']:.3f} sac={row['l_sac']:.3f} "
                    f"rt={row['rt_pred']:.3f} |g_b|={row['g_beh']:.2f} |g_fc|={row['g_fc']:.2f} |g_glm|={row['g_glm']:.2f}",
                    flush=True,
                )
        return p_cur, hist

    # Precheck Diagnostic 1: Unbalanced asymmetric init vs Symmetric balanced init
    p_unsym_0, _, _ = init_visual_search(hp_unsym, jax.random.PRNGKey(1191), c76_j, l76_j)
    p_unsym_w = _run_warmup(hp_unsym, p_unsym_0, balanced_motor_sup=False, seed=1192)
    p_unsym_rl, _ = _train_ds000119_arm("diag_unbalanced_asym", bundle_unsym, diag_neuro_gnorms_unsym, p_unsym_w, max(12, stage2a_steps // 2), 0, 0.0, 0.0, False, motor_sup=False)
    res_unsym = _eval_eyetracking_and_neuro("diag_unbalanced_asym", p_unsym_rl, bundle_unsym, P_homol_j, F_dct_j, 0.0)

    # Symmetric Balanced Stage 1 Warmup
    p_sym_0, _, _ = init_visual_search(hp_sym, jax.random.PRNGKey(1195), c76_j, l76_j)
    p_sym_w = _run_warmup(hp_sym, p_sym_0, balanced_motor_sup=True, seed=1196)

    # Arm 0 & Arm 1: Behavior + Eye-Tracking Only
    p_beh_only, hist_beh = _train_ds000119_arm("arm1_eyetracking_only", bundle_sym, diag_neuro_gnorms_sym, p_sym_w, stage2a_steps, stage2b_steps // 2, 0.0, 0.0, False)
    res_arm0_naive = _eval_eyetracking_and_neuro("arm0_naive_euclid_pre", p_beh_only, bundle_sym, P_euclid_j, F_pre_j, 1.0, zero_fix_baseline=True)
    res_arm1 = _eval_eyetracking_and_neuro("arm1_et_quasiraw_matched", p_beh_only, bundle_sym, P_homol_j, F_dct_j, 0.0, zero_fix_baseline=False)

    # Arm 2: True Cold-Start Joint from p_sym_0
    p_cold, hist_cold = _train_ds000119_arm("arm2_cold_start", bundle_sym, diag_neuro_gnorms_sym, p_sym_0, 0, cold_steps, fc_w_target, glm_w_target, True)
    res_arm2 = _eval_eyetracking_and_neuro("arm2_cold_start", p_cold, bundle_sym, P_homol_j, F_dct_j, 0.20)

    # Arm 3: Annealed Empirical Homotopy from p_sym_w
    p_homo, hist_homo = _train_ds000119_arm("arm3_annealed_homo", bundle_sym, diag_neuro_gnorms_sym, p_sym_w, stage2a_steps, stage2b_steps, fc_w_target, glm_w_target, False)
    res_arm3 = _eval_eyetracking_and_neuro("arm3_annealed_homo", p_homo, bundle_sym, P_homol_j, F_dct_j, 0.20)
    res_arm3_strict_cocomac = _eval_eyetracking_and_neuro("diag_arm3_strict_cocomac", p_homo, bundle_sym, P_homol_j, F_dct_j, 0.0)
    save_checkpoint(os.path.join(out_dir, "checkpoint_arm3.pkl"), p_homo, hp_sym, lags)

    # Local P_adapt test on ds000119 (precomputed fixed drives -> fast!)
    cd_fix, rd_fix, ceff_fix, mety_fix = bundle_sym["extract_drives"](p_homo, np.array(0.20, dtype=np.float32))
    p_log = np.log(np.maximum(P_homol_j, 1e-6))
    opt_p = optax.adam(5e-2)
    ost_p = opt_p.init(p_log)

    @jax.jit
    def adapt_p_119(pl, op):
        def lp(x):
            P_soft = jax.nn.softmax(x - 1e6 * (1.0 - support_j), axis=1)
            nf = _run_bold_from_drives_119(cd_fix, rd_fix, ceff_fix, mety_fix, P_soft, F_dct_j, dt_bold_s=0.15)
            return (
                (1.0 - _flat_triu_corr(nf["fc_100"], train_fc_j, tri))
                + 0.7 * (1.0 - _vec_cosine(nf["glm_task_fix"], train_tf_q_j))
                + 0.7 * (1.0 - _vec_cosine(nf["glm_anti_vgs"], train_av_q_j))
                + 0.05 * np.mean((P_soft - P_homol_j) ** 2)
            )
        _, g = jax.value_and_grad(lp)(pl)
        u, op = opt_p.update(g, op, pl)
        return optax.apply_updates(pl, u), op

    for _ in range(40 if smoke else 120):
        p_log, ost_p = adapt_p_119(p_log, ost_p)
    P_adapt_j = jax.nn.softmax(p_log - 1e6 * (1.0 - support_j), axis=1)
    res_arm3_padapt = _eval_eyetracking_and_neuro("arm3_p_adapt_test", p_homo, bundle_sym, P_adapt_j, F_dct_j, 0.20)

    # Diagnostic checks on Arm 3: preproc 0.01 Hz vs quasiraw DCT + zero RestFix vs white cross RestFix
    res_arm3_preproc_diag = _eval_eyetracking_and_neuro("diag_arm3_vs_preproc_hp", p_homo, bundle_sym, P_homol_j, F_pre_j, 0.20, zero_fix_baseline=False)
    res_arm3_zero_fix = _eval_eyetracking_and_neuro("diag_arm3_zero_fix_img", p_homo, bundle_sym, P_homol_j, F_dct_j, 0.20, zero_fix_baseline=True)

    # Arm 4: Developmental Child -> Adolescent -> Adult Sweep (executive ANTI rule row 1 maturation)
    print("\n=== ds000119 Arm 4: Developmental ANTI-Rule Maturation Sweep ===", flush=True)
    dev_sweep = []
    for psc in (0.30, 0.55, 0.80, 1.00):
        rd = _eval_eyetracking_and_neuro(f"dev_pfc_{psc:.2f}", p_homo, bundle_sym, P_homol_j, F_dct_j, 0.20, pfc_scale=psc)
        dev_sweep.append({
            "pfc_scale": psc,
            "vgs_correct": rd["eyetracking"]["vgs"]["correct"],
            "anti_correct": rd["eyetracking"]["anti"]["correct"],
            "anti_ec": rd["eyetracking"]["anti"]["err_corrected"],
            "anti_inc": rd["eyetracking"]["anti"]["incorrect"],
            "fef_av": rd["fef_av"],
        })

    def _clean(r):
        return {k: v for k, v in r.items() if k not in ("fc_100", "glm_task_fix", "glm_anti_vgs", "ts_av", "ecc_landings")}

    post_summary = summarize_connectome_posterior(p_homo, hp_sym, _REGION_NAMES_76, top_k=12)
    out_json = {
        "noise_ceilings": emp_json["noise_ceilings_train_vs_test"],
        "arms": [_clean(x) for x in (res_unsym, res_arm0_naive, res_arm1, res_arm2, res_arm3, res_arm3_strict_cocomac, res_arm3_padapt, res_arm3_preproc_diag, res_arm3_zero_fix)],
        "histories": {"beh": hist_beh, "cold": hist_cold, "homo": hist_homo},
        "posterior_edges": post_summary,
        "dev_sweep": dev_sweep,
    }
    with open(os.path.join(out_dir, "ds000119_results.json"), "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    _plot_ds000119_figures(
        out_dir, emp_json, emp, res_unsym, res_arm0_naive, res_arm1, res_arm2, res_arm3, res_arm3_padapt, res_arm3_preproc_diag, res_arm3_zero_fix, dev_sweep, maps
    )
    return out_json


def _plot_ds000119_figures(
    out_dir, emp_json, emp, res_unsym, res0, res1, res2, res3, res3p, res3_pre, res3_zfix, dev_sweep, maps
) -> None:
    test_beh = emp_json["cohorts"]["test"]["behavior"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    axes[0].scatter(res3["ecc_landings"]["vgs_x_dot"], res3["ecc_landings"]["vgs_gaze_s1"], alpha=0.45, s=16, label="VGS Saccade 1 (goal +x)")
    axes[0].scatter(res3["ecc_landings"]["anti_x_dot"], res3["ecc_landings"]["anti_gaze_s1"], alpha=0.45, s=16, marker="x", label="ANTI Saccade 1 (goal -x)")
    xs = onp.linspace(-0.85, 0.85, 20)
    axes[0].plot(xs, xs, "b--", lw=1.0, alpha=0.6)
    axes[0].plot(xs, -xs, "r--", lw=1.0, alpha=0.6)
    axes[0].set_xlabel("Peripheral Dot X (norm)")
    axes[0].set_ylabel("Primary Saccade Landing X")
    axes[0].set_title(f"Bilateral Oculomotor Landings\nVGS L/R={res3['eyetracking']['vgs']['left_correct']:.2f}/{res3['eyetracking']['vgs']['right_correct']:.2f}")
    axes[0].legend(fontsize=7)

    cats = ["VGS L", "VGS R", "ANTI L", "ANTI R", "ANTI EC"]
    u_vals = [res_unsym["eyetracking"]["vgs"]["left_correct"], res_unsym["eyetracking"]["vgs"]["right_correct"], res_unsym["eyetracking"]["anti"]["left_correct"], res_unsym["eyetracking"]["anti"]["right_correct"], res_unsym["eyetracking"]["anti"]["err_corrected"]]
    s_vals = [res3["eyetracking"]["vgs"]["left_correct"], res3["eyetracking"]["vgs"]["right_correct"], res3["eyetracking"]["anti"]["left_correct"], res3["eyetracking"]["anti"]["right_correct"], res3["eyetracking"]["anti"]["err_corrected"]]
    e_vals = [test_beh["VGS_L_correct"]["mean"], test_beh["VGS_R_correct"]["mean"], test_beh["ANTI_L_correct"]["mean"], test_beh["ANTI_R_correct"]["mean"], test_beh["ANTI_err_corrected"]["mean"]]
    xc = onp.arange(len(cats))
    axes[1].bar(xc - 0.25, e_vals, 0.25, label="Human Test (n=22)")
    axes[1].bar(xc, u_vals, 0.25, label=f"Unbalanced (GazeX={res_unsym['eyetracking']['vgs']['mean_gaze_x_s1']:+.2f})")
    axes[1].bar(xc + 0.25, s_vals, 0.25, label=f"Symmetric Arm 3 (GazeX={res3['eyetracking']['vgs']['mean_gaze_x_s1']:+.2f})")
    axes[1].set_xticks(xc, cats, fontsize=8)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_ylabel("Proportion of Trials")
    axes[1].set_title("Unbalanced vs Symmetric Bilateral Eye-Tracking")
    axes[1].legend(fontsize=7)

    axes[2].bar([0, 1, 2, 3], [
        test_beh["VGS_latency"]["mean"], res3["eyetracking"]["vgs"]["latency_s"],
        test_beh["ANTI_latency"]["mean"], res3["eyetracking"]["anti"]["latency_s"],
    ], color=["#2b7bba", "#44a044", "#d95f02", "#e7298a"])
    axes[2].set_xticks([0, 1, 2, 3], ["Human VGS", "Model VGS", "Human ANTI", "Model ANTI"], fontsize=8)
    axes[2].set_ylabel("Mean Latency (s)")
    axes[2].set_title("Pro- vs Anti-Saccade Latency Cost")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ds000119_eyetracking_symmetry.png"), dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    grp = maps["groups"]
    t_ax = onp.arange(244) * 1.5
    ts_q = onp.mean(emp["test_ts_quasiraw_av"][grp["fef"] + grp["dacc_frmed"]], axis=0)
    ts_p = onp.mean(emp["test_ts_preproc_av"][grp["fef"] + grp["dacc_frmed"]], axis=0)
    ts_m = onp.mean(res3["ts_av"][grp["fef"] + grp["dacc_frmed"]], axis=0)
    axes[0].plot(t_ax, ts_q, label="Human Quasiraw+DCT (0.0039 Hz)", lw=1.6)
    axes[0].plot(t_ax, ts_p, label="Human Preproc (0.01 Hz attenuated)", lw=1.2, alpha=0.65)
    axes[0].plot(t_ax, ts_m, label="Model Arm 3 FEF+dACC", lw=1.4, alpha=0.85)
    axes[0].set_xlabel("Scanner Time (s) [04AV run]")
    axes[0].set_ylabel("Normalized BOLD (z)")
    axes[0].set_title("0.01 Hz High-Pass Block Destruction vs DCT Rescue")
    axes[0].legend(fontsize=7)

    c_names = ["T>F\nPreproc", "T>F\nQuasiraw", "A>V\nPreproc", "A>V\nQuasiraw"]
    ceil = emp_json["noise_ceilings_train_vs_test"]
    c_ceil = [ceil["task_minus_fix_preproc_r"], ceil["task_minus_fix_quasiraw_r"], ceil["anti_minus_vgs_preproc_r"], ceil["anti_minus_vgs_quasiraw_r"]]
    c_mod = [res3_pre["test_task_fix_preproc_r"], res3["test_task_fix_quasiraw_r"], res3_pre["test_anti_vgs_preproc_r"], res3["test_anti_vgs_quasiraw_r"]]
    xb = onp.arange(4)
    axes[1].bar(xb - 0.18, c_ceil, 0.35, label="Empirical Train-Test Ceiling")
    axes[1].bar(xb + 0.18, c_mod, 0.35, label="Arm 3 vs Held-Out Test")
    axes[1].set_xticks(xb, c_names, fontsize=8)
    axes[1].set_ylabel("Spatial ROI Correlation (r)")
    axes[1].set_title("Empirical Ceiling & Model Fit: Preproc vs Quasiraw")
    axes[1].legend(fontsize=7)

    axes[2].bar([0, 1, 2, 3], [
        res3_zfix["viscent_striate_tf"], res3["viscent_striate_tf"],
        res3_zfix["visperi_tf"], res3["visperi_tf"],
    ], color=["gray", "tab:blue", "gray", "tab:orange"])
    axes[2].axhline(0, color="k", lw=0.6)
    axes[2].set_xticks([0, 1, 2, 3], ["VisCent\nZeroFix", "VisCent\nCrossFix", "VisPeri\nZeroFix", "VisPeri\nCrossFix"], fontsize=8)
    axes[2].set_ylabel("Simulated Task > Fix GLM Beta")
    axes[2].set_title("Foveal Cross Fixation vs Visual Peripheral Contrasts")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ds000119_bold_preproc_vs_quasiraw.png"), dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    comb = onp.tril(res3["fc_100"], -1) + onp.triu(emp["test_fc_mean"], 1) + onp.eye(100)
    im = axes[0].imshow(comb, cmap="RdBu_r", vmin=-0.8, vmax=0.8)
    axes[0].set_title(f"ds000119 Schaefer-100 FC\n(Upper=Test, Lower=Arm 3, r={res3['test_fc_r']:+.3f})")
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    arms = [res0, res1, res2, res3, res3p]
    albls = ["Arm0\nNaive", "Arm1\nET-Only", "Arm2\nColdStart", "Arm3\nHomotopy", "Arm3+\nP_adapt"]
    xa = onp.arange(len(arms))
    axes[1].bar(xa - 0.25, [r["test_fc_r"] for r in arms], 0.25, label="Test FC r")
    axes[1].bar(xa, [r["test_task_fix_quasiraw_r"] for r in arms], 0.25, label="Task>Fix r")
    axes[1].bar(xa + 0.25, [r["test_anti_vgs_quasiraw_r"] for r in arms], 0.25, label="ANTI>VGS r")
    axes[1].set_xticks(xa, albls, fontsize=8)
    axes[1].set_ylabel("Held-Out Test r")
    axes[1].set_title("ds000119 Controlled Ablation Progression")
    axes[1].legend(fontsize=7)

    ch_b = emp_json["cohorts"]["child"]["behavior"]
    ad_b = emp_json["cohorts"]["adolescent"]["behavior"]
    au_b = emp_json["cohorts"]["adult"]["behavior"]
    axes[2].plot([0, 1, 2], [ch_b["ANTI_correct"]["mean"], ad_b["ANTI_correct"]["mean"], au_b["ANTI_correct"]["mean"]], "o--", label="Human ANTI Correct")
    axes[2].plot([0, 1, 2], [ch_b["ANTI_err_corrected"]["mean"], ad_b["ANTI_err_corrected"]["mean"], au_b["ANTI_err_corrected"]["mean"]], "s--", label="Human Err-Corrected")
    ps = [d["pfc_scale"] for d in dev_sweep]
    px = onp.linspace(0, 2, len(ps))
    axes[2].plot(px, [d["anti_correct"] for d in dev_sweep], "o-", label="Model ANTI (0.30->1.0)")
    axes[2].plot(px, [d["anti_ec"] for d in dev_sweep], "s-", label="Model Err-Corrected")
    axes[2].set_xticks([0, 1, 2], ["Child\n(<13y)", "Adolescent\n(13-17y)", "Adult\n(>=18y)"], fontsize=8)
    axes[2].set_ylabel("Trial Proportion")
    axes[2].set_title("Developmental Prefrontal Maturation Match")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ds000119_homotopy_and_development.png"), dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/fit_ds000119")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    run_fit_ds000119(args.out, smoke=args.smoke)
    print(f"\nfit_ds000119 finished in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
