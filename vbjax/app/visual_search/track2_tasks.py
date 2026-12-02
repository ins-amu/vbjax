"""Track 2: Harder Cognitive Task Regimes for CT-MHSA Active Visual Search.

Exp 2A: Multi-Hop Conjunction Search Upgrade (Magnocellular Radial Dispersion Periphery
        + Prefrontal Top-Down Gain, verified 0.0 bit-identical H-vs-V orientation leak).
Exp 2B: Target-Absent Trials (3-class Horiz/Vert/Absent, 50% prevalence) testing
        Treisman parallel Feature pop-out vs ~2:1 Conjunction Absent/Present RT slopes.
Exp 2C: Transient Pre-Cue Working-Memory Search (cue_mode="transient_precue", task_feat=0
        during t=0..T) comparing Uniform Fast/Standard vs Cortical Timescale Hierarchy.
"""

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import jax
import jax.numpy as np
import numpy as onp
import optax

from vbjax.app.visual_search.assessment_probes import (
    probe_a_belief_update,
    probe_b_cue_vector_field,
)
from vbjax.app.visual_search.data import CELL_SIZE, IMAGE_SIZE, _render_cell_tile, make_batch_generator
from vbjax.app.visual_search.model import (
    IDX_R_PFC,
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
    periph_forward,
    sample_connectome,
    save_checkpoint,
)
from vbjax.app.visual_search.train import (
    TrainConfig,
    make_loss_fn,
    make_passive_loss_fn,
    make_passive_rollout,
    make_rollout,
    sample_uniform_babbling_scanpaths,
)


def _train_two_stage(
    name: str,
    hp: VisualSearchHyperparameters,
    search_mode: str,
    curriculum: List[int],
    n_saccades: int,
    warmup_steps: int,
    rl_steps: int,
    target_present_prob: float,
    out_dir: str,
    batch_size: int = 48,
    seed: int = 42,
) -> Tuple[VisualSearchParams, VisualSearchHyperparameters, Optional[jax.Array]]:
    """Standard zero-oracle 2-stage trainer for Track 2 experiments."""
    run_dir = os.path.join(out_dir, name)
    os.makedirs(run_dir, exist_ok=True)
    t0 = time.time()

    c_anat, lengths, _ = load_right_connectome(hp.mhsa.n_regions)
    key = jax.random.PRNGKey(seed)
    key, k_init = jax.random.split(key)
    params, state_proto, lags = init_visual_search(hp, k_init, c_anat, lengths)
    init_state = make_fresh_state(state_proto, batch_size)

    generators = {
        n: make_batch_generator(
            n_objects=n, search_mode=search_mode, target_present_prob=target_present_prob
        )
        for n in set(curriculum) | {4}
    }

    if warmup_steps > 0:
        p_batch = 64
        p_init_state = make_fresh_state(state_proto, p_batch)
        p_roll = make_passive_rollout(hp, deterministic_conn=False)
        p_loss = make_passive_loss_fn(p_roll, hp, kl_beta=1e-4)
        p_sched = optax.warmup_cosine_decay_schedule(
            0.0,
            8e-4,
            warmup_steps=min(150, max(1, warmup_steps // 10)),
            decay_steps=max(warmup_steps, 2),
            end_value=8e-5,
        )
        p_opt = make_optimizer(params, p_sched, hp=hp)
        p_ost = p_opt.init(params)
        p_gen = generators[4]

        @jax.jit
        def p_step(p, ost, imgs, tids, lbls, scans, kc, kl_s):
            (l, aux), g = jax.value_and_grad(p_loss, has_aux=True)(
                p, p_init_state, lags, imgs, tids, lbls, scans, kc, kl_s
            )
            u, ost = p_opt.update(g, ost, p)
            return optax.apply_updates(p, u), ost, l, aux

        for s in range(warmup_steps):
            key, kd, ks, kc = jax.random.split(key, 4)
            b = p_gen(kd, p_batch)
            scans = sample_uniform_babbling_scanpaths(ks, p_batch, n_steps=max(8, n_saccades), bound=0.68)
            kl_s = np.array(min(1.0, float(s + 1) / 300.0), dtype=np.float32)
            params, p_ost, _, p_aux = p_step(params, p_ost, b.images, b.task_ids, b.labels, scans, kc, kl_s)
            if s % 500 == 0 or s == warmup_steps - 1:
                print(
                    f"  [{name} Warmup {s:04d}] Cls={float(p_aux['cls_loss']):.4f} "
                    f"Acc0={float(p_aux['acc_0']):.3f} AccT={float(p_aux['acc_T']):.3f}"
                )

    cfg = TrainConfig(
        info_reward=2.0, foveate_reward=0.0, term_reward=1.5, step_cost=0.02, ent_coef=0.005, kl_beta=1e-4
    )
    rl_sched = optax.warmup_cosine_decay_schedule(
        0.0,
        6e-4,
        warmup_steps=min(200, max(1, rl_steps // 10)),
        decay_steps=max(rl_steps, 2),
        end_value=6e-5,
    )
    opt = make_optimizer(params, rl_sched, hp=hp)
    ost = opt.init(params)
    rollout_fn = make_rollout(hp, n_saccades=n_saccades, deterministic=False)
    loss_fn = make_loss_fn(rollout_fn, hp, cfg)

    @jax.jit
    def rl_step(p, o_st, imgs, tids, lbls, rk, kl_s, mls):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(
            p, init_state, lags, imgs, tids, lbls, rk, kl_s, mls
        )
        u, o_st = opt.update(g, o_st, p)
        return optax.apply_updates(p, u), o_st, l, aux

    stage_len = max(1, rl_steps // len(curriculum))
    for s in range(rl_steps):
        n_obj = curriculum[min(s // stage_len, len(curriculum) - 1)]
        key, kd, kr = jax.random.split(key, 3)
        b = generators[n_obj](kd, batch_size)
        kl_s = np.array(min(1.0, float(s + 1) / 300.0), dtype=np.float32)
        prog = float(s) / max(1, rl_steps - 1)
        min_std = max(0.14, 0.38 * (1.0 - 0.63 * prog))
        params, ost, _, aux = rl_step(
            params, ost, b.images, b.task_ids, b.labels, kr, kl_s, np.array(onp.log(min_std), dtype=np.float32)
        )
        if s % 500 == 0 or s == rl_steps - 1:
            print(
                f"  [{name} RL {s:04d} N={n_obj}] Cls={float(aux['cls_loss']):.4f} "
                f"Acc0={float(aux['acc_0']):.3f} AccT={float(aux['acc_T']):.3f} Seen={float(aux['seen_rate']):.3f}"
            )

    save_checkpoint(os.path.join(run_dir, "checkpoint.pkl"), params, hp, lags, extra={"elapsed_s": time.time() - t0})
    return params, hp, lags


def _eval_general(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    lags: Optional[jax.Array],
    n_objects: int,
    search_mode: str,
    n_saccades: int,
    target_present_prob: float = 1.0,
    num_episodes: int = 512,
    conf_thresh: float = 0.78,
    seed: int = 800,
) -> Dict[str, Any]:
    c_anat, lengths, _ = load_right_connectome(hp.mhsa.n_regions)
    _, state_proto, _ = init_visual_search(hp, jax.random.PRNGKey(0), c_anat, lengths)
    gen = make_batch_generator(
        n_objects=n_objects, search_mode=search_mode, target_present_prob=target_present_prob
    )
    batch = gen(jax.random.PRNGKey(seed + 41 * n_objects), num_episodes)
    init_state = make_fresh_state(state_proto, num_episodes)
    rollout = jax.jit(make_rollout(hp, n_saccades=n_saccades, deterministic=True))
    logits_all, _mu, _act, pos_all, _lp, _val, _surp, _kl = rollout(
        params, init_state, lags, batch.images, batch.task_ids, None
    )
    probs_all = onp.asarray(jax.nn.softmax(logits_all, axis=-1))
    max_probs = onp.max(probs_all, axis=-1)  # (B, T+1)
    preds_0 = onp.argmax(logits_all[:, 0, :], axis=-1)
    preds_T = onp.argmax(logits_all[:, -1, :], axis=-1)
    lbls = onp.asarray(batch.labels)
    corr = preds_T == lbls

    present = lbls < 2
    absent = lbls == 2

    pos_np = onp.asarray(pos_all)
    targ_np = onp.asarray(batch.target_coords)
    linf_t = onp.max(onp.abs(pos_np - targ_np[:, None, :]), axis=-1)
    hit_seq = (linf_t <= (12.0 / 64.0)) & present[:, None]
    ever_hit_present = onp.any(hit_seq[present], axis=1) if onp.any(present) else onp.array([False])

    first_hit_present = []
    stop_steps_present = []
    stop_steps_absent = []
    for b in range(num_episodes):
        post_c = max_probs[b, 1:]
        hit_c = onp.where(post_c >= conf_thresh)[0]
        stop_t = float(hit_c[0] + 1) if len(hit_c) > 0 else float(n_saccades)
        if present[b]:
            stop_steps_present.append(stop_t)
            ht = onp.where(hit_seq[b])[0]
            first_hit_present.append(float(ht[0]) if len(ht) > 0 else float(n_saccades))
        else:
            stop_steps_absent.append(stop_t)

    # Check zero-ulp H vs V peripheral invariance for this model
    tile_h = _render_cell_tile(np.int32(0), np.int32(0), np.int32(0), np.int32(1), np.int32(-1))
    tile_v = _render_cell_tile(np.int32(0), np.int32(0), np.int32(1), np.int32(1), np.int32(-1))
    grid_h = np.zeros((8, 8, CELL_SIZE, CELL_SIZE, 3), dtype=np.float32).at[1, 2].set(tile_h)
    grid_v = np.zeros((8, 8, CELL_SIZE, CELL_SIZE, 3), dtype=np.float32).at[1, 2].set(tile_v)
    img_h = grid_h.transpose(0, 2, 1, 3, 4).reshape(1, IMAGE_SIZE, IMAGE_SIZE, 3)
    img_v = grid_v.transpose(0, 2, 1, 3, 4).reshape(1, IMAGE_SIZE, IMAGE_SIZE, 3)
    pos0 = np.zeros((1, 2), dtype=np.float32)
    tf = params.task_embed[:1]
    ph = periph_forward(
        params,
        img_h,
        pos0,
        task_feat=tf,
        use_topdown_gain=hp.use_topdown_gain,
        use_periph_radial=hp.use_periph_radial,
    )
    pv = periph_forward(
        params,
        img_v,
        pos0,
        task_feat=tf,
        use_topdown_gain=hp.use_topdown_gain,
        use_periph_radial=hp.use_periph_radial,
    )
    max_periph_leak = float(np.max(np.abs(ph - pv)))
    assert max_periph_leak == 0.0, f"Peripheral leakage in model evaluation: {max_periph_leak}"

    return {
        "n_objects": int(n_objects),
        "acc_0": float(onp.mean(preds_0 == lbls)),
        "acc_T": float(onp.mean(corr)),
        "acc_present": float(onp.mean(corr[present])) if onp.any(present) else 0.0,
        "acc_absent": float(onp.mean(corr[absent])) if onp.any(absent) else 0.0,
        "hit12_present": float(onp.mean(ever_hit_present)) if onp.any(present) else 0.0,
        "step1_present": float(onp.mean(first_hit_present)) if first_hit_present else 0.0,
        "stop_step_present": float(onp.mean(stop_steps_present)) if stop_steps_present else 0.0,
        "stop_step_absent": float(onp.mean(stop_steps_absent)) if stop_steps_absent else 0.0,
        "acc_on_hit_present": float(onp.mean(corr[present][ever_hit_present])) if onp.any(ever_hit_present) else 0.0,
        "max_periph_leak": max_periph_leak,
    }


def _ols_slope(xs: List[int], ys: List[float]) -> float:
    x_arr = onp.asarray(xs, dtype=onp.float64)
    y_arr = onp.asarray(ys, dtype=onp.float64)
    return float(onp.polyfit(x_arr, y_arr, 1)[0])


def run_exp2a_conjunction_upgrade(out_dir: str) -> Dict[str, Any]:
    print("\n=== Exp 2A: Conjunction Search Upgrade (Magnocellular Radial + Top-Down Gain, T=8) ===")
    res = {}

    conj_v2_path = "runs/ablation_suite/vsearch_conjunction_v2/checkpoint.pkl"
    if os.path.exists(conj_v2_path):
        p_base, hp_base, l_base, _ = load_checkpoint(conj_v2_path)
        res["baseline_meanpool_T6"] = [
            _eval_general(p_base, hp_base, l_base, n, "conjunction", 6, 1.0, 512) for n in (1, 2, 4, 8)
        ]
        res["baseline_meanpool_T8"] = [
            _eval_general(p_base, hp_base, l_base, n, "conjunction", 8, 1.0, 512) for n in (1, 2, 4, 8)
        ]

    for tag, use_td in (("conj_radial_base", False), ("conj_radial_topdown", True)):
        hp = default_visual_search_hp(
            steps_per_token=10, use_periph_radial=True, use_topdown_gain=use_td
        )
        prm, hp_e, lgs = _train_two_stage(
            tag,
            hp,
            search_mode="conjunction",
            curriculum=[2, 4, 4, 6],
            n_saccades=8,
            warmup_steps=1500,
            rl_steps=2800,
            target_present_prob=1.0,
            out_dir=out_dir,
            batch_size=48,
            seed=101 if not use_td else 102,
        )
        sets = [_eval_general(prm, hp_e, lgs, n, "conjunction", 8, 1.0, 512) for n in (1, 2, 4, 8)]
        pa = probe_a_belief_update(prm, hp_e, lgs, "conjunction", n_trials=128)
        pb = probe_b_cue_vector_field(prm, hp_e, lgs)
        res[tag] = {
            "sets": sets,
            "probe_a_target_acc": float(pa["acc_trace"][2]),
            "probe_a_mem_acc": float(pa["acc_trace"][3]),
            "probe_b_cos": float(pb["mean_cos_sim"]),
        }
        print(
            f"  => [{tag}] N=4: AccT={sets[2]['acc_T']:.3f} Hit12={sets[2]['hit12_present']:.3f} Step1={sets[2]['step1_present']:.2f} | "
            f"N=8: AccT={sets[3]['acc_T']:.3f} Hit12={sets[3]['hit12_present']:.3f} | ProbeB={pb['mean_cos_sim']:+.3f}"
        )
    return res


def run_exp2b_target_absent_treisman(out_dir: str) -> Dict[str, Any]:
    print("\n=== Exp 2B: Target-Absent 3-Class (Horiz/Vert/Absent, 50% prevalence, T=8) ===")
    configs = [
        ("feat_3class", "feature", False, False, 201),
        ("conj_3class_serial", "conjunction", False, False, 202),
        ("conj_3class_guided", "conjunction", True, True, 203),
    ]
    res = {}
    for tag, mode, use_rad, use_td, sd in configs:
        hp = default_visual_search_hp(
            n_classes=3, steps_per_token=10, use_periph_radial=use_rad, use_topdown_gain=use_td
        )
        prm, hp_e, lgs = _train_two_stage(
            tag,
            hp,
            search_mode=mode,
            curriculum=[2, 4, 4, 6],
            n_saccades=8,
            warmup_steps=1500,
            rl_steps=2600,
            target_present_prob=0.5,
            out_dir=out_dir,
            batch_size=48,
            seed=sd,
        )
        sets = [_eval_general(prm, hp_e, lgs, n, mode, 8, 0.5, 512) for n in (1, 2, 4, 8)]
        ns = [1, 2, 4, 8]
        sl_p = _ols_slope(ns, [r["stop_step_present"] for r in sets])
        sl_a = _ols_slope(ns, [r["stop_step_absent"] for r in sets])
        res[tag] = {
            "sets": sets,
            "slope_stop_present": sl_p,
            "slope_stop_absent": sl_a,
            "absent_to_present_slope_ratio": float(sl_a / max(abs(sl_p), 1e-4)),
            "slope_step1_present": _ols_slope(ns, [r["step1_present"] for r in sets]),
        }
        print(
            f"  => [{tag}] N=4: Acc={sets[2]['acc_T']:.3f} (Pres={sets[2]['acc_present']:.3f}, Abs={sets[2]['acc_absent']:.3f}) | "
            f"N=8: Acc={sets[3]['acc_T']:.3f} | Slopes(stop): Pres={sl_p:+.3f}, Abs={sl_a:+.3f} steps/item"
        )
    return res


def _measure_precue_memory_retention(
    params: VisualSearchParams, hp: VisualSearchHyperparameters, lags: Optional[jax.Array]
) -> Dict[str, Any]:
    """Measure rPFCDL memory matrix norm ||M_rPFCDL||_F retention across t = 0..6 after cue offset."""
    B = 64
    c_anat, lengths, _ = load_right_connectome(hp.mhsa.n_regions)
    _, state_proto, _ = init_visual_search(hp, jax.random.PRNGKey(0), c_anat, lengths)
    gen = make_batch_generator(n_objects=4, search_mode="feature")
    batch = gen(jax.random.PRNGKey(606), B)
    state = make_fresh_state(state_proto, B)
    c_batch, _ = sample_connectome(params, hp, None, B, deterministic=True)

    blank_imgs = np.zeros_like(batch.images)
    blank_patches = np.zeros((B, hp.patch_size, hp.patch_size, 3), dtype=np.float32)
    pos0 = np.zeros((B, 2), dtype=np.float32)

    state, _ = agent_step(
        params, state, blank_imgs, blank_patches, pos0, batch.task_ids, c_batch, lags, hp, cue_scale=1.0
    )
    m_cue = float(np.mean(np.linalg.norm(state.M[:, IDX_R_PFC], axis=(-2, -1))))
    norms_rel = [1.0]
    for _t in range(6):
        patches = extract_patches(batch.images, pos0, hp.patch_size)
        state, _ = agent_step(
            params, state, batch.images, patches, pos0, batch.task_ids, c_batch, lags, hp, cue_scale=0.0
        )
        m_t = float(np.mean(np.linalg.norm(state.M[:, IDX_R_PFC], axis=(-2, -1))))
        norms_rel.append(m_t / (m_cue + 1e-8))
    return {"pfc_m_norm_rel": norms_rel}


def run_exp2c_precue_working_memory(out_dir: str) -> Dict[str, Any]:
    print("\n=== Exp 2C: Transient Pre-Cue Working-Memory Search (task_feat=0 during search) ===")
    arms = [
        ("precue_uniform_fast", dict(lam=0.50, leak=0.22, timescale_mode="uniform"), 301),
        ("precue_uniform_std", dict(lam=0.40, leak=0.05, timescale_mode="uniform"), 302),
        ("precue_hierarchical_wm", dict(timescale_mode="hierarchical"), 303),
    ]
    res = {}
    for tag, overrides, sd in arms:
        hp = default_visual_search_hp(steps_per_token=10, cue_mode="transient_precue", **overrides)
        prm, hp_e, lgs = _train_two_stage(
            tag,
            hp,
            search_mode="feature",
            curriculum=[2, 4, 4],
            n_saccades=6,
            warmup_steps=1400,
            rl_steps=2200,
            target_present_prob=1.0,
            out_dir=out_dir,
            batch_size=48,
            seed=sd,
        )
        sets = [_eval_general(prm, hp_e, lgs, n, "feature", 6, 1.0, 256) for n in (1, 2, 4, 8)]
        mem_ret = _measure_precue_memory_retention(prm, hp_e, lgs)
        res[tag] = {"sets": sets, **mem_ret}
        print(
            f"  => [{tag}] N=4: AccT={sets[2]['acc_T']:.3f} Hit12={sets[2]['hit12_present']:.3f} | "
            f"N=8: AccT={sets[3]['acc_T']:.3f} Hit12={sets[3]['hit12_present']:.3f} | "
            f"rPFCDL ||M||_t6/||M||_cue={mem_ret['pfc_m_norm_rel'][-1]:.3f}"
        )
    return res


def main():
    out_dir = "runs/track2_tasks"
    os.makedirs(out_dir, exist_ok=True)
    print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")

    res2a = run_exp2a_conjunction_upgrade(out_dir)
    res2b = run_exp2b_target_absent_treisman(out_dir)
    res2c = run_exp2c_precue_working_memory(out_dir)

    try:
        import matplotlib.pyplot as plt

        # Plot 2A: Conjunction upgrade
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        ns = [1, 2, 4, 8]
        if "baseline_meanpool_T6" in res2a:
            axes[0].plot(ns, [r["acc_T"] for r in res2a["baseline_meanpool_T6"]], "o--", color="gray", label="MeanPool T=6 (Old)")
            axes[1].plot(ns, [r["hit12_present"] for r in res2a["baseline_meanpool_T6"]], "o--", color="gray", label="MeanPool T=6 (Old)")
        for tag, lbl, col in (
            ("conj_radial_base", "Radial Periph T=8", "#1f77b4"),
            ("conj_radial_topdown", "Radial + TopDown Gain T=8", "#2ca02c"),
        ):
            sets = res2a[tag]["sets"]
            axes[0].plot(ns, [r["acc_0"] for r in sets], ":", color=col, alpha=0.6)
            axes[0].plot(ns, [r["acc_T"] for r in sets], "s-", color=col, linewidth=2, label=lbl)
            axes[1].plot(ns, [r["hit12_present"] for r in sets], "s-", color=col, linewidth=2, label=lbl)
        axes[0].axhline(0.5, color="black", linestyle=":", alpha=0.5)
        axes[0].set_ylim(0.4, 1.05)
        axes[0].set_xlabel("Set Size N")
        axes[0].set_ylabel("Accuracy")
        axes[0].set_title("Conjunction Accuracy (dotted = Acc0 = 0.5)")
        axes[0].legend(fontsize=8)
        axes[1].set_ylim(0.0, 1.05)
        axes[1].set_xlabel("Set Size N")
        axes[1].set_ylabel("Target Foveation Hit12 Rate")
        axes[1].set_title("Conjunction Target Guidance (Zero Ori Leak)")
        axes[1].legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "track2_conjunction_upgrade.png"), dpi=150)
        plt.close(fig)

        # Plot 2B: Target-Absent Treisman Slopes
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        for tag, lbl, col in (
            ("feat_3class", "Feature 3-Class", "#2ca02c"),
            ("conj_3class_serial", "Conj Serial (MeanPool)", "#d62728"),
            ("conj_3class_guided", "Conj Guided (Radial+TD)", "#1f77b4"),
        ):
            sets = res2b[tag]["sets"]
            axes[0].plot(ns, [r["stop_step_present"] for r in sets], "o-", color=col, label=f"{lbl} (Present)")
            axes[0].plot(ns, [r["stop_step_absent"] for r in sets], "s--", color=col, label=f"{lbl} (Absent)")
            axes[1].plot(ns, [r["acc_T"] for r in sets], "o-", color=col, label=f"{lbl} (All)")
        axes[1].axhline(1.0 / 3.0, color="gray", linestyle=":")
        axes[0].set_xlabel("Set Size N")
        axes[0].set_ylabel("Mean Stopping Latency (steps)")
        axes[0].set_title("Treisman Present vs Absent Latency Slopes")
        axes[0].legend(fontsize=7)
        axes[1].set_ylim(0.25, 1.05)
        axes[1].set_xlabel("Set Size N")
        axes[1].set_ylabel("3-Class Accuracy")
        axes[1].set_title("3-Class Accuracy (Horiz / Vert / Absent)")
        axes[1].legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "track2_target_absent_treisman.png"), dpi=150)
        plt.close(fig)

        # Plot 2C: Transient Pre-Cue Working Memory
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        ts = list(range(7))
        for tag, lbl, col in (
            ("precue_uniform_fast", "Uniform Fast Leak (0.22)", "#d62728"),
            ("precue_uniform_std", "Uniform Std (0.05)", "#ff7f0e"),
            ("precue_hierarchical_wm", "Cortical Timescale Hierarchy", "#2ca02c"),
        ):
            sets = res2c[tag]["sets"]
            axes[0].plot(ns, [r["acc_T"] for r in sets], "o-", color=col, linewidth=2, label=f"{lbl} AccT")
            axes[0].plot(ns, [r["hit12_present"] for r in sets], "s--", color=col, alpha=0.8, label=f"{lbl} Hit12")
            axes[1].plot(ts, res2c[tag]["pfc_m_norm_rel"], "o-", color=col, linewidth=2, label=lbl)
        axes[0].axhline(0.5, color="gray", linestyle=":")
        axes[0].set_ylim(0.0, 1.05)
        axes[0].set_xlabel("Set Size N")
        axes[0].set_ylabel("Rate")
        axes[0].set_title("Transient Pre-Cue Search (Zero Cue During t=0..T)")
        axes[0].legend(fontsize=7)
        axes[1].set_xlabel("Fixation Step After Cue Offset")
        axes[1].set_ylabel("Normalized rPFCDL ||M(t)||_F / ||M(cue)||_F")
        axes[1].set_title("Reverberant Working-Memory Persistence")
        axes[1].legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "track2_precue_working_memory.png"), dpi=150)
        plt.close(fig)
    except Exception as exc:
        print(f"Plot warning in Track 2: {exc}")

    results = {"exp2a_conjunction": res2a, "exp2b_target_absent": res2b, "exp2c_precue_wm": res2c}
    with open(os.path.join(out_dir, "track2_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Track 2 results and plots to {out_dir}")


if __name__ == "__main__":
    main()
