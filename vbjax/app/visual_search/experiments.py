"""Controlled ablation experiments diagnosing passive-vs-active CT-MHSA visual search.

Experiments implemented:
- Phase 1:
  * Exp 1: Passive forced-scanpath reproduction & retroactive distractor interference
           (target index t* = 0..3 in N=4 permutation + random T=8 outer-cell eval).
  * Exp 3: Supervised 1-step Probe B cue-binding capacity (H=2 vs H=4 vs learned KV vs
           top-down task->sensory multiplicative gain).
  * Exp 2: Passive -> Active transfer (cold start vs frozen fovea/head vs joint RL).
- Phase 2:
  * Exp 4: Action geometry & clip-wall trap (delta vs tanh_abs vs discrete grid64+IOR).
  * Exp 5: Pure epistemic reward ablation (foveate bonus vs annealed 0) + full N=1->2->4
           Feature and Conjunction curricula evaluated on N=1,2,4,8 (512 episodes).
"""

import argparse
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple
import jax
import jax.numpy as np
import numpy as onp
import optax

from vbjax.app.visual_search.assessment_probes import (
    probe_0_zero_leakage,
    probe_a_belief_update,
    probe_b_cue_vector_field,
)
from vbjax.app.visual_search.data import OUTER_CELLS, make_batch_generator
from vbjax.app.visual_search.evaluate_agent import evaluate_set_size
from vbjax.app.visual_search.model import (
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
    make_trainable_mask,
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


OUTER_COORDS = (
    ((OUTER_CELLS.astype(onp.float32) * 16.0 + 8.0 + 0.5) / 128.0) * 2.0 - 1.0
)


def _sample_passive_scanpaths(
    rng_key: jax.Array, object_coords: jax.Array, batch_size: int
) -> jax.Array:
    """Create (B, 6, 2) passive scanpaths: 50% N=4 permutations + 50% random outer cells."""
    n_perm = batch_size // 2
    n_rand = batch_size - n_perm
    k_perm, k_rand = jax.random.split(rng_key, 2)

    # First half: shuffled permutation of all 4 objects followed by blank center (0,0)
    k_p = jax.random.split(k_perm, n_perm)
    perms = jax.vmap(lambda kk: jax.random.permutation(kk, object_coords.shape[1]))(k_p)
    perm_coords = np.take_along_axis(
        object_coords[:n_perm], perms[:, :, None], axis=1
    )  # (n_perm, 4, 2)
    zero_step = np.zeros((n_perm, 1, 2), dtype=np.float32)
    path_perm = np.concatenate([zero_step, perm_coords, zero_step], axis=1)  # (n_perm, 6, 2)

    # Second half: (0,0) followed by 5 random distinct outer cells
    k_r = jax.random.split(k_rand, n_rand)
    outer_j = np.array(OUTER_COORDS, dtype=np.float32)
    rand_idx = jax.vmap(
        lambda kk: jax.random.choice(kk, outer_j.shape[0], shape=(5,), replace=False)
    )(k_r)
    path_rand = np.concatenate(
        [np.zeros((n_rand, 1, 2), dtype=np.float32), outer_j[rand_idx]], axis=1
    )
    return np.concatenate([path_perm, path_rand], axis=0)


def _eval_passive_diagnostics(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    lags: Optional[jax.Array],
    state_proto,
    search_mode: str,
    num_episodes: int = 512,
) -> Dict[str, Any]:
    """Evaluate passive N=4 order-interference curve (t*=0..3) & random T=8 scanpaths."""
    gen = make_batch_generator(n_objects=4, search_mode=search_mode)
    batch = gen(jax.random.PRNGKey(7001), num_episodes)
    init_state = make_fresh_state(state_proto, num_episodes)
    passive_fn = jax.jit(make_passive_rollout(hp, deterministic_conn=True))

    zeros = np.zeros((num_episodes, 1, 2), dtype=np.float32)
    order_acc_end: Dict[str, float] = {}
    order_acc_at_target: Dict[str, float] = {}

    for t_star in range(4):
        idx_order = [1, 2, 3]
        idx_order.insert(t_star, 0)
        ordered = batch.object_coords[:, idx_order, :]  # (B, 4, 2)
        scan_ord = np.concatenate([zeros, ordered, zeros], axis=1)  # (B, 6, 2)
        logits_all, _ = passive_fn(
            params, init_state, lags, batch.images, batch.task_ids, scan_ord, None
        )
        acc_end = float(np.mean(np.argmax(logits_all[:, -1, :], axis=-1) == batch.labels))
        acc_imm = float(
            np.mean(np.argmax(logits_all[:, t_star + 1, :], axis=-1) == batch.labels)
        )
        order_acc_end[f"t_star_{t_star}"] = acc_end
        order_acc_at_target[f"t_star_{t_star}"] = acc_imm

    # Random T=8 outer-cell scanpath (pos0=(0,0) + 8 random cells out of 32)
    outer_j = np.array(OUTER_COORDS, dtype=np.float32)
    keys_r = jax.random.split(jax.random.PRNGKey(7002), num_episodes)
    rand8_idx = jax.vmap(
        lambda kk: jax.random.choice(kk, outer_j.shape[0], shape=(8,), replace=False)
    )(keys_r)
    scan_r8 = np.concatenate([zeros, outer_j[rand8_idx]], axis=1)  # (B, 9, 2)
    logits_r8, _ = passive_fn(
        params, init_state, lags, batch.images, batch.task_ids, scan_r8, None
    )
    acc0_r8 = float(np.mean(np.argmax(logits_r8[:, 0, :], axis=-1) == batch.labels))
    correct_r8 = onp.asarray(np.argmax(logits_r8[:, -1, :], axis=-1) == batch.labels)

    pos_r8 = onp.asarray(scan_r8[:, 1:, :])
    targ_np = onp.asarray(batch.target_coords)
    visited_target = onp.any(
        onp.max(onp.abs(pos_r8 - targ_np[:, None, :]), axis=-1) <= (12.0 / 64.0), axis=1
    )
    acc_r8_visited = float(onp.mean(correct_r8[visited_target])) if onp.any(visited_target) else 0.0
    acc_r8_unvisited = (
        float(onp.mean(correct_r8[~visited_target])) if onp.any(~visited_target) else 0.0
    )

    probe_a = probe_a_belief_update(params, hp, lags, search_mode=search_mode, n_trials=256)
    return {
        "order_acc_end": order_acc_end,
        "order_acc_at_target": order_acc_at_target,
        "perm_mean_acc_end": float(onp.mean(list(order_acc_end.values()))),
        "random8_acc0": acc0_r8,
        "random8_accT": float(onp.mean(correct_r8)),
        "random8_visit_rate": float(onp.mean(visited_target)),
        "random8_acc_on_visited": acc_r8_visited,
        "random8_acc_on_unvisited": acc_r8_unvisited,
        "probe_a_acc": probe_a["acc_trace"].tolist(),
        "probe_a_p_true": probe_a["p_true_trace"].tolist(),
    }


def _run_passive_arm(
    name: str,
    mode: str,
    freeze_kv: bool,
    use_td: bool,
    out_dir: str,
    scanpath_kind: str = "mixed",
    n_steps: int = 1500,
    batch_size: int = 64,
    save_ckpt: bool = False,
) -> Dict[str, Any]:
    """Train and evaluate one passive forced-scanpath arm ('mixed' or 'uniform')."""
    print(
        f"\n--- Running {name} (mode={mode}, freeze_kv={freeze_kv}, "
        f"topdown={use_td}, scanpaths={scanpath_kind}) ---"
    )
    c_anat, lengths, _ = load_right_connectome(38)
    hp = default_visual_search_hp(freeze_kv=freeze_kv, use_topdown_gain=use_td)
    key = jax.random.PRNGKey(101)
    params, state_proto, lags = init_visual_search(hp, key, c_anat, lengths)
    init_state = make_fresh_state(state_proto, batch_size)

    passive_rollout = make_passive_rollout(hp, deterministic_conn=False)
    passive_loss_fn = make_passive_loss_fn(passive_rollout, hp, kl_beta=1e-4)
    gen = make_batch_generator(n_objects=4, search_mode=mode)

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=8e-4,
        warmup_steps=150,
        decay_steps=n_steps,
        end_value=8e-5,
    )
    optimizer = make_optimizer(params, schedule, hp=hp)
    opt_state = optimizer.init(params)

    @jax.jit
    def tstep(p, ost, imgs, tids, lbls, scans, k_c, kl_s):
        (l, aux), g = jax.value_and_grad(passive_loss_fn, has_aux=True)(
            p, init_state, lags, imgs, tids, lbls, scans, k_c, kl_s
        )
        u, ost = optimizer.update(g, ost, p)
        return optax.apply_updates(p, u), ost, aux["cls_loss"], aux["acc_T"]

    for step in range(n_steps):
        key, k_b, k_p, k_c = jax.random.split(key, 4)
        batch = gen(k_b, batch_size)
        if scanpath_kind == "uniform":
            scans = sample_uniform_babbling_scanpaths(k_p, batch_size, n_steps=8, bound=0.68)
        else:
            scans = _sample_passive_scanpaths(k_p, batch.object_coords, batch_size)
        kl_scale = np.array(min(1.0, float(step + 1) / 300.0), dtype=np.float32)
        params, opt_state, cl, at = tstep(
            params, opt_state, batch.images, batch.task_ids, batch.labels, scans, k_c, kl_scale
        )
        if step % 300 == 0 or step == n_steps - 1:
            print(f"  Step {step:04d} | Cls={float(cl):.4f} AccT={float(at):.3f}")

    if save_ckpt:
        save_checkpoint(os.path.join(out_dir, f"{name}_ckpt.pkl"), params, hp, lags)

    diag = _eval_passive_diagnostics(params, hp, lags, state_proto, mode, num_episodes=512)
    print(
        f"  [Eval {name}] PermOrderAcc(t*=0..3)="
        f"{[round(diag['order_acc_end'][f't_star_{k}'], 3) for k in range(4)]} | "
        f"Rand8 Acc0={diag['random8_acc0']:.3f} AccT={diag['random8_accT']:.3f} "
        f"VisitedAcc={diag['random8_acc_on_visited']:.3f}"
    )
    return diag


def run_exp1_passive(out_dir: str) -> Dict[str, Any]:
    """Experiment 1: Passive forced-scanpath reproduction & retroactive interference."""
    print("\n" + "=" * 80)
    print("EXPERIMENT 1: Passive Forced-Scanpath Reproduction & Retroactive Interference")
    print("=" * 80)

    arms = [
        ("exp1a_passive_frozen_kv", "conjunction", True, False, True),
        ("exp1b_passive_learned_kv", "conjunction", False, False, False),
        ("exp1c_passive_topdown_frozen_kv", "conjunction", True, True, True),
        ("exp1d_passive_feature_frozen_kv", "feature", True, False, True),
    ]
    results: Dict[str, Any] = {}
    for name, mode, freeze_kv, use_td, save_flag in arms:
        results[name] = _run_passive_arm(
            name, mode, freeze_kv, use_td, out_dir, scanpath_kind="mixed", save_ckpt=save_flag
        )
    return results


def run_exp1_zero_oracle_babbling(out_dir: str) -> Dict[str, Any]:
    """Experiment 1E/1F: 100% Zero-oracle uniform random babbling warmup validation."""
    print("\n" + "=" * 80)
    print("EXPERIMENT 1E/1F: Zero-Oracle Uniform Random Babbling (Freeze KV, Pure H=2)")
    print("=" * 80)
    results = {
        "exp1e_zero_oracle_conj": _run_passive_arm(
            "exp1e_zero_oracle_conj",
            "conjunction",
            True,
            False,
            out_dir,
            scanpath_kind="uniform",
            n_steps=1500,
            save_ckpt=True,
        ),
        "exp1f_zero_oracle_feat": _run_passive_arm(
            "exp1f_zero_oracle_feat",
            "feature",
            True,
            False,
            out_dir,
            scanpath_kind="uniform",
            n_steps=1500,
            save_ckpt=True,
        ),
    }
    return results


def run_exp3_supervised_probe_b(out_dir: str) -> Dict[str, Any]:
    """Experiment 3: Supervised 1-step Probe B cue-binding capacity (Zero RL variance)."""
    print("\n" + "=" * 80)
    print("EXPERIMENT 3: Supervised 1-Step Probe B Cue-Binding Capacity")
    print("=" * 80)

    c_anat, lengths, _ = load_right_connectome(38)
    arms = [
        ("exp3a_base_h2_frozen_kv", 2, True, False),
        ("exp3b_multihead_h4_frozen_kv", 4, True, False),
        ("exp3c_learned_kv_h2", 2, False, False),
        ("exp3d_topdown_gain_h2_frozen_kv", 2, True, True),
    ]
    n_steps = 500
    batch_size = 64
    gen = make_batch_generator(n_objects=4, search_mode="feature")
    eval_batch = gen(jax.random.PRNGKey(8123), 512)
    results: Dict[str, Any] = {}

    for name, n_heads, freeze_kv, use_td in arms:
        print(f"\n--- Running {name} (n_heads={n_heads}, freeze_kv={freeze_kv}, topdown={use_td}) ---")
        hp = default_visual_search_hp(
            n_heads=n_heads, freeze_kv=freeze_kv, use_topdown_gain=use_td, action_mode="delta"
        )
        key = jax.random.PRNGKey(303)
        params, state_proto, lags = init_visual_search(hp, key, c_anat, lengths)
        init_state = make_fresh_state(state_proto, batch_size)
        optimizer = make_optimizer(params, 1e-3, hp=hp)
        opt_state = optimizer.init(params)

        def step1_loss(p, imgs, tids, tcoords, k_c):
            cb, kl_conn = sample_connectome(p, hp, k_c, batch_size, deterministic=False)
            pos0 = np.zeros((batch_size, 2), dtype=np.float32)
            patches0 = np.zeros((batch_size, hp.patch_size, hp.patch_size, 3), dtype=np.float32)
            _, (_, disp, _, _) = agent_step(
                p, init_state, imgs, patches0, pos0, tids, cb, lags, hp
            )
            mse = np.mean(np.sum((disp - tcoords) ** 2, axis=-1))
            cos = np.mean(
                np.sum(disp * tcoords, axis=-1)
                / (np.linalg.norm(disp, axis=-1) * np.linalg.norm(tcoords, axis=-1) + 1e-8)
            )
            hit12 = np.mean(np.max(np.abs(np.clip(disp, -0.75, 0.75) - tcoords), axis=-1) <= (12.0 / 64.0))
            return mse + 1e-4 * kl_conn, (mse, cos, hit12)

        @jax.jit
        def tstep(p, ost, imgs, tids, tcoords, k_c):
            (l, (m, c, h)), g = jax.value_and_grad(step1_loss, has_aux=True)(
                p, imgs, tids, tcoords, k_c
            )
            u, ost = optimizer.update(g, ost, p)
            return optax.apply_updates(p, u), ost, m, c, h

        for step in range(n_steps):
            key, k_b, k_c = jax.random.split(key, 3)
            b = gen(k_b, batch_size)
            params, opt_state, m, c, h = tstep(
                params, opt_state, b.images, b.task_ids, b.target_coords, k_c
            )
            if step % 125 == 0 or step == n_steps - 1:
                print(f"  Step {step:04d} | MSE={float(m):.4f} cos={float(c):.3f} Hit12={float(h):.3f}")

        # Evaluate 1-step on 512 N=4 trials + Probe B
        eval_st = make_fresh_state(state_proto, 512)
        cb_e, _ = sample_connectome(params, hp, None, 512, deterministic=True)
        _, (_, disp_e, _, _) = agent_step(
            params,
            eval_st,
            eval_batch.images,
            np.zeros((512, hp.patch_size, hp.patch_size, 3), dtype=np.float32),
            np.zeros((512, 2), dtype=np.float32),
            eval_batch.task_ids,
            cb_e,
            lags,
            hp,
        )
        n4_hit12 = float(
            np.mean(
                np.max(np.abs(np.clip(disp_e, -0.75, 0.75) - eval_batch.target_coords), axis=-1)
                <= (12.0 / 64.0)
            )
        )
        n4_cos = float(
            np.mean(
                np.sum(disp_e * eval_batch.target_coords, axis=-1)
                / (
                    np.linalg.norm(disp_e, axis=-1) * np.linalg.norm(eval_batch.target_coords, axis=-1)
                    + 1e-8
                )
            )
        )
        pb = probe_b_cue_vector_field(params, hp, lags)
        results[name] = {
            "n4_step1_hit12": n4_hit12,
            "n4_step1_cos": n4_cos,
            "probe_b_cos": pb["mean_cos_sim"],
            "probe_b_norm": pb["mean_saccade_norm"],
        }
    return results


def _run_active_rl_arm(
    name: str,
    hp: VisualSearchHyperparameters,
    train_steps: int = 2000,
    n_objects: int = 4,
    search_mode: str = "feature",
    n_saccades: int = 6,
    batch_size: int = 64,
    lr: float = 6e-4,
    ent_coef: float = 0.005,
    foveate_reward: float = 0.25,
    anneal_foveate_steps: int = 0,
    init_ckpt: Optional[str] = None,
    freeze_what: bool = False,
    seed: int = 42,
    curriculum: Optional[List[int]] = None,
    out_ckpt: Optional[str] = None,
) -> Dict[str, Any]:
    """Unified active-RL trainer & evaluator used by Experiments 2, 4, and 5."""
    print(
        f"\n--- Running Active RL [{name}] mode={search_mode} action={hp.action_mode} "
        f"topdown={hp.use_topdown_gain} freeze_kv={hp.freeze_kv} freeze_what={freeze_what} "
        f"fov_rew={foveate_reward} (anneal={anneal_foveate_steps}) steps={train_steps} ---"
    )
    c_anat, lengths, _ = load_right_connectome(38)
    key = jax.random.PRNGKey(seed)
    key, k_init = jax.random.split(key)

    if init_ckpt is not None:
        params, _, lags, _ = load_checkpoint(init_ckpt)
        _, state_proto, _ = init_visual_search(hp, k_init, c_anat, lengths)
    else:
        params, state_proto, lags = init_visual_search(hp, k_init, c_anat, lengths)

    init_state = make_fresh_state(state_proto, batch_size)
    cfg = TrainConfig(ent_coef=ent_coef, foveate_reward=foveate_reward)
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=lr,
        warmup_steps=min(200, max(1, train_steps // 10)),
        decay_steps=max(train_steps, 2),
        end_value=lr * 0.1,
    )
    base_opt = make_optimizer(params, schedule, hp=hp)
    if freeze_what:
        what_false = jax.tree_util.tree_map(lambda _: False, params)
        what_false = what_false._replace(
            fovea_conv1_w=True,
            fovea_conv1_b=True,
            fovea_conv2_w=True,
            fovea_conv2_b=True,
            fovea_out_w=True,
            fovea_out_b=True,
            fovea_ln_gamma=True,
            fovea_ln_beta=True,
            head_answer_w=True,
            head_answer_b=True,
        )
        optimizer = optax.chain(optax.masked(optax.set_to_zero(), what_false), base_opt)
    else:
        optimizer = base_opt
    opt_state = optimizer.init(params)

    rollout_fn = make_rollout(hp, n_saccades=n_saccades, deterministic=False)
    # Build loss supporting dynamic foveate scale when annealing is requested
    loss_base = make_loss_fn(rollout_fn, hp, cfg)
    loss_epistemic = (
        make_loss_fn(rollout_fn, hp, cfg._replace(foveate_reward=0.0))
        if anneal_foveate_steps > 0
        else None
    )

    def combined_loss(p, imgs, tids, lbls, k_rl, kl_s, min_ls, fov_w):
        l1, aux = loss_base(p, init_state, lags, imgs, tids, lbls, k_rl, kl_s, min_ls)
        if loss_epistemic is None:
            return l1, aux
        l0, _ = loss_epistemic(p, init_state, lags, imgs, tids, lbls, k_rl, kl_s, min_ls)
        return fov_w * l1 + (1.0 - fov_w) * l0, aux

    @jax.jit
    def tstep(p, ost, imgs, tids, lbls, k_rl, kl_s, min_ls, fov_w):
        (l, aux), g = jax.value_and_grad(combined_loss, has_aux=True)(
            p, imgs, tids, lbls, k_rl, kl_s, min_ls, fov_w
        )
        u, ost = optimizer.update(g, ost, p)
        return optax.apply_updates(p, u), ost, l, aux

    stages = curriculum if curriculum is not None else [n_objects]
    gens = {n: make_batch_generator(n_objects=n, search_mode=search_mode) for n in set(stages)}
    steps_per_stage = max(1, train_steps // len(stages))

    curve = []
    for step in range(train_steps):
        st_idx = min(step // steps_per_stage, len(stages) - 1)
        curr_n = stages[st_idx]
        key, k_d, k_rl = jax.random.split(key, 3)
        batch = gens[curr_n](k_d, batch_size)
        kl_scale = np.array(min(1.0, float(step + 1) / 300.0), dtype=np.float32)
        progress = float(step) / max(1, train_steps - 1)
        min_std_val = max(0.14, 0.40 * (1.0 - 0.65 * progress))
        min_log_std = np.array(onp.log(min_std_val), dtype=np.float32)
        fov_w_val = (
            max(0.0, 1.0 - float(step) / float(anneal_foveate_steps))
            if anneal_foveate_steps > 0
            else 1.0
        )
        fov_w = np.array(fov_w_val, dtype=np.float32)

        params, opt_state, l, aux = tstep(
            params, opt_state, batch.images, batch.task_ids, batch.labels, k_rl, kl_scale, min_log_std, fov_w
        )
        if step % 400 == 0 or step == train_steps - 1:
            rec = {
                "step": step,
                "n_objects": curr_n,
                "acc_T": float(aux["acc_T"]),
                "seen_rate": float(aux["seen_rate"]),
                "cls_loss": float(aux["cls_loss"]),
            }
            curve.append(rec)
            print(
                f"  Step {step:04d} [N={curr_n}] | Cls={rec['cls_loss']:.4f} "
                f"Acc0={float(aux['acc_0']):.3f} AccT={rec['acc_T']:.3f} Seen={rec['seen_rate']:.3f}"
            )

    if out_ckpt is not None:
        save_checkpoint(out_ckpt, params, hp, lags, extra={"curve": curve})

    res = evaluate_set_size(
        params,
        hp,
        lags,
        state_proto,
        n_objects=4,
        n_saccades=n_saccades,
        search_mode=search_mode,
        num_episodes=512,
        k_ens=4,
    )
    pos_post = onp.asarray(res["sample_pos"][:, 1:, :])  # (512, T, 2)
    boundary_dwell = float(onp.mean(onp.max(onp.abs(pos_post), axis=-1) >= 0.74))
    cell_x = onp.clip(((pos_post[:, :, 0] + 1.0) * 0.5 * 8.0).astype(onp.int32), 0, 7)
    cell_y = onp.clip(((pos_post[:, :, 1] + 1.0) * 0.5 * 8.0).astype(onp.int32), 0, 7)
    cell_ids = cell_y * 8 + cell_x
    unique_cells = float(onp.mean([len(onp.unique(cell_ids[b])) for b in range(cell_ids.shape[0])]))

    pa = probe_a_belief_update(params, hp, lags, search_mode=search_mode, n_trials=256)
    pb = probe_b_cue_vector_field(params, hp, lags)

    summary = {
        "n4_acc0": res["acc_0"],
        "n4_accT": res["acc_T"],
        "n4_hit12": res["patch_hit_rate"],
        "n4_strict_hit9": res["strict_hit_rate"],
        "n4_step1": res["mean_first_hit_step"],
        "n4_dist_visits": res["mean_distractor_visits"],
        "n4_acc_on_hit": res["acc_on_hit"],
        "n4_acc_on_miss": res["acc_on_miss"],
        "n4_boundary_dwell": boundary_dwell,
        "n4_unique_cells": unique_cells,
        "probe_a_acc": pa["acc_trace"].tolist(),
        "probe_b_cos": pb["mean_cos_sim"],
        "probe_b_norm": pb["mean_saccade_norm"],
        "curve": curve,
    }
    print(
        f"  [Eval {name}] N=4 Acc0={summary['n4_acc0']:.3f} AccT={summary['n4_accT']:.3f} "
        f"Hit12={summary['n4_hit12']:.3f} AccHit={summary['n4_acc_on_hit']:.3f} "
        f"Bnd={boundary_dwell:.3f} UniqCells={unique_cells:.2f} ProbeB_cos={pb['mean_cos_sim']:.3f}"
    )
    return summary


def run_exp2_passive_to_active(out_dir: str) -> Dict[str, Any]:
    """Experiment 2: Passive -> Active transfer isolating perception-policy co-adaptation."""
    print("\n" + "=" * 80)
    print("EXPERIMENT 2: Passive -> Active Transfer (Co-Adaptation Ablation on N=4 Feature)")
    print("=" * 80)
    hp = default_visual_search_hp(freeze_kv=True, use_topdown_gain=False, action_mode="delta")
    ckpt_feat = os.path.join(out_dir, "exp1d_passive_feature_frozen_kv_ckpt.pkl")
    results = {}
    results["exp2a_active_cold_start"] = _run_active_rl_arm(
        "exp2a_active_cold_start", hp, train_steps=2000, n_objects=4, search_mode="feature"
    )
    results["exp2b_passive_to_active_frozen_what"] = _run_active_rl_arm(
        "exp2b_passive_to_active_frozen_what",
        hp,
        train_steps=2000,
        n_objects=4,
        search_mode="feature",
        init_ckpt=ckpt_feat,
        freeze_what=True,
    )
    results["exp2c_passive_to_active_joint"] = _run_active_rl_arm(
        "exp2c_passive_to_active_joint",
        hp,
        train_steps=2000,
        n_objects=4,
        search_mode="feature",
        init_ckpt=ckpt_feat,
        freeze_what=False,
    )
    return results


def _select_phase1_winner(phase1_path: str) -> Tuple[bool, bool, int]:
    """Select best (freeze_kv, use_topdown_gain, n_heads) while keeping paper frozen KV if competitive."""
    if not os.path.exists(phase1_path):
        return True, True, 2
    with open(phase1_path, "r") as f:
        p1 = json.load(f)
    exp1 = p1.get("exp1", {})
    exp3 = p1.get("exp3", {})
    # Keep paper-faithful frozen (W_K, W_V) unless learned KV massively beats both frozen & topdown
    perm_a = exp1.get("exp1a_passive_frozen_kv", {}).get("perm_mean_acc_end", 0.0)
    perm_b = exp1.get("exp1b_passive_learned_kv", {}).get("perm_mean_acc_end", 0.0)
    perm_c = exp1.get("exp1c_passive_topdown_frozen_kv", {}).get("perm_mean_acc_end", 0.0)
    freeze_kv = True
    if perm_b > max(perm_a, perm_c) + 0.12:
        freeze_kv = False

    cos_a = exp3.get("exp3a_base_h2_frozen_kv", {}).get("probe_b_cos", 0.0)
    cos_b = exp3.get("exp3b_multihead_h4_frozen_kv", {}).get("probe_b_cos", 0.0)
    cos_d = exp3.get("exp3d_topdown_gain_h2_frozen_kv", {}).get("probe_b_cos", 0.0)
    use_td = cos_d >= max(cos_a, cos_b) - 0.05
    n_heads = 4 if (not use_td and cos_b > cos_a + 0.15) else 2
    return freeze_kv, use_td, n_heads


def run_phase2(out_dir: str, eval_only_full: bool = False) -> Dict[str, Any]:
    """Phase 2: Zero-oracle babbling (Exp 1E/1F), Exp 4 (action geometry), Exp 5 (epistemic reward) & synthesis."""
    p1_path = os.path.join(out_dir, "phase1_results.json")
    # Keep pure 2026-paper microcircuit verified in Phase 1 (Exp 1 & Exp 3)
    freeze_kv, use_td, n_heads = True, False, 2
    print(
        f"\nPhase-2 pure paper architecture: freeze_kv={freeze_kv}, "
        f"use_topdown_gain={use_td}, n_heads={n_heads}"
    )

    exp1_babbling = run_exp1_zero_oracle_babbling(out_dir)
    conj_ckpt = os.path.join(out_dir, "exp1e_zero_oracle_conj_ckpt.pkl")
    exp1e_perm = exp1_babbling["exp1e_zero_oracle_conj"]["perm_mean_acc_end"]
    if exp1e_perm < 0.85:
        p2_early = {"exp1_babbling": exp1_babbling, "aborted_early_below_085": True}
        with open(os.path.join(out_dir, "phase2_results.json"), "w") as f:
            json.dump(p2_early, f, indent=2)
        raise RuntimeError(
            f"exp1e_zero_oracle_conj perm_mean_acc_end={exp1e_perm:.3f} < 0.85; trigger re-plan."
        )

    # Experiment 4: Action Geometry & Boundary Trap on N=4 Conjunction Search (warm-started from exp1e)
    print("\n" + "=" * 80)
    print("EXPERIMENT 4: Action Parameterization & Boundary Trap (N=4 Conjunction, Zero-Oracle Warmup)")
    print("=" * 80)
    exp4 = {}
    exp4_cfgs = [
        ("exp4a_action_delta", "delta", 0.005),
        ("exp4b_action_tanh_abs", "tanh_abs", 0.005),
        ("exp4c_action_grid64", "grid64", 0.03),
    ]
    for arm_name, mode, ec in exp4_cfgs:
        hp = default_visual_search_hp(
            n_heads=n_heads, freeze_kv=freeze_kv, use_topdown_gain=use_td, action_mode=mode
        )
        exp4[arm_name] = _run_active_rl_arm(
            arm_name,
            hp,
            train_steps=2200,
            n_objects=4,
            search_mode="conjunction",
            ent_coef=ec,
            init_ckpt=conj_ckpt,
        )

    best_mode = "delta"
    best_score = -1.0
    for arm_name, mode, _ in exp4_cfgs:
        score = exp4[arm_name]["n4_accT"] + 0.5 * exp4[arm_name]["n4_hit12"]
        if score > best_score:
            best_score = score
            best_mode = mode
    best_ec = 0.03 if best_mode == "grid64" else 0.005
    print(f"\nExperiment 4 winner: action_mode={best_mode!r} (score={best_score:.3f})")

    # Experiment 5: Pure Epistemic Reward Ablation on N=4 Conjunction Search
    print("\n" + "=" * 80)
    print(f"EXPERIMENT 5: Pure Epistemic Reward Ablation (N=4 Conjunction, action_mode={best_mode})")
    print("=" * 80)
    hp_win = default_visual_search_hp(
        n_heads=n_heads, freeze_kv=freeze_kv, use_topdown_gain=use_td, action_mode=best_mode
    )
    exp5 = {
        "exp5a_with_foveate_bonus": _run_active_rl_arm(
            "exp5a_with_foveate_bonus",
            hp_win,
            train_steps=2200,
            n_objects=4,
            search_mode="conjunction",
            ent_coef=best_ec,
            foveate_reward=0.25,
            init_ckpt=conj_ckpt,
        ),
        "exp5b_pure_epistemic": _run_active_rl_arm(
            "exp5b_pure_epistemic",
            hp_win,
            train_steps=2200,
            n_objects=4,
            search_mode="conjunction",
            ent_coef=best_ec,
            foveate_reward=0.0,
            init_ckpt=conj_ckpt,
        ),
    }

    use_epistemic_only = (
        exp5["exp5b_pure_epistemic"]["n4_accT"] >= exp5["exp5a_with_foveate_bonus"]["n4_accT"] - 0.01
    )
    best_fov = 0.0 if use_epistemic_only else 0.25

    # End-to-End Two-Stage Zero-Oracle Synthesis (Passive Babbling -> Active RL) via train.py CLI
    print("\n" + "=" * 80)
    print(
        f"SYNTHESIS: Two-Stage Zero-Oracle Feature & Conjunction (action_mode={best_mode}, "
        f"fov_rew={best_fov}, ent_coef={best_ec})"
    )
    print("=" * 80)
    synth_results: Dict[str, Any] = {}
    if not eval_only_full:
        for mode_name, run_sub in [("feature", "vsearch_feature_v2"), ("conjunction", "vsearch_conjunction_v2")]:
            run_path = os.path.join(out_dir, run_sub)
            ckpt_path = os.path.join(run_path, "checkpoint.pkl")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "vbjax.app.visual_search.train",
                    "--passive-warmup-steps",
                    "1500",
                    "--train-steps",
                    "3000",
                    "--batch-size",
                    "64",
                    "--n-saccades",
                    "6",
                    "--curriculum",
                    "2,4,4",
                    "--search-mode",
                    mode_name,
                    "--lr",
                    "6e-4",
                    "--action-mode",
                    best_mode,
                    "--ent-coef",
                    str(best_ec),
                    "--foveate-reward",
                    str(best_fov),
                    "--use-topdown-gain",
                    "0",
                    "--freeze-kv",
                    "1",
                    "--log-every",
                    "200",
                    "--out",
                    run_path,
                ],
                check=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "vbjax.app.visual_search.evaluate_agent",
                    "--checkpoint",
                    ckpt_path,
                    "--set-sizes",
                    "1,2,4,8",
                    "--num-episodes",
                    "512",
                    "--search-mode",
                    mode_name,
                    "--out",
                    run_path,
                ],
                check=True,
            )
            with open(os.path.join(run_path, "eval_summary.json"), "r") as f:
                synth_results[mode_name] = json.load(f)

    phase2 = {
        "selected_config": {
            "freeze_kv": freeze_kv,
            "use_topdown_gain": use_td,
            "n_heads": n_heads,
            "action_mode": best_mode,
            "ent_coef": best_ec,
            "foveate_reward": best_fov,
        },
        "exp1_babbling": exp1_babbling,
        "exp4": exp4,
        "exp5": exp5,
        "synthesis": synth_results,
    }
    p2_path = os.path.join(out_dir, "phase2_results.json")
    with open(p2_path, "w") as f:
        json.dump(phase2, f, indent=2)
    _save_ablation_plot(p1_path, phase2, out_dir)
    return phase2


def _save_ablation_plot(p1_path: str, p2: Dict[str, Any], out_dir: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    p1 = {}
    if os.path.exists(p1_path):
        with open(p1_path, "r") as f:
            p1 = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (a) Exp 1: Retroactive Interference Curve
    exp1 = p1.get("exp1", {})
    exp1_bab = p2.get("exp1_babbling", {})
    if exp1 or exp1_bab:
        xs = [0, 1, 2, 3]
        for lbl, src, key_name in [
            ("Conj Frozen KV", exp1, "exp1a_passive_frozen_kv"),
            ("Conj Learned KV", exp1, "exp1b_passive_learned_kv"),
            ("Conj TopDown+Frozen KV", exp1, "exp1c_passive_topdown_frozen_kv"),
            ("Feat Frozen KV", exp1, "exp1d_passive_feature_frozen_kv"),
            ("Zero-Oracle Unif Conj", exp1_bab, "exp1e_zero_oracle_conj"),
        ]:
            if key_name in src:
                ys = [src[key_name]["order_acc_end"][f"t_star_{k}"] for k in xs]
                axes[0, 0].plot(xs, ys, "o-", label=lbl)
        axes[0, 0].axhline(0.5, color="gray", linestyle=":")
        axes[0, 0].set_xticks(xs)
        axes[0, 0].set_xticklabels(["t*=0\n(3 dist after)", "t*=1", "t*=2", "t*=3\n(0 dist after)"])
        axes[0, 0].set_ylim(0.4, 1.05)
        axes[0, 0].set_title("Exp 1: Passive Retroactive Interference")
        axes[0, 0].legend(fontsize=8)

    # (b) Exp 3: Supervised 1-Step Probe B Capacity
    exp3 = p1.get("exp3", {})
    if exp3:
        names = list(exp3.keys())
        short = ["Base H=2", "H=4", "Learned KV", "TopDown"]
        pb_vals = [exp3[k]["probe_b_cos"] for k in names]
        hit_vals = [exp3[k]["n4_step1_hit12"] for k in names]
        idx = onp.arange(len(names))
        axes[0, 1].bar(idx - 0.18, pb_vals, 0.35, label="Probe B cos")
        axes[0, 1].bar(idx + 0.18, hit_vals, 0.35, label="N=4 Step1 Hit12")
        axes[0, 1].set_xticks(idx)
        axes[0, 1].set_xticklabels(short)
        axes[0, 1].set_ylim(-0.2, 1.05)
        axes[0, 1].set_title("Exp 3: Supervised 1-Step Cue Binding")
        axes[0, 1].legend(fontsize=8)

    # (c) Exp 2 & Exp 4 Active RL N=4 Comparison
    comp_labels, comp_acc, comp_hit, comp_bnd = [], [], [], []
    for lbl, src, k in [
        ("Exp2 Cold\n(Feat)", p1.get("exp2", {}), "exp2a_active_cold_start"),
        ("Exp2 FrzWhat\n(Feat)", p1.get("exp2", {}), "exp2b_passive_to_active_frozen_what"),
        ("Exp2 Joint\n(Feat)", p1.get("exp2", {}), "exp2c_passive_to_active_joint"),
        ("Exp4 Delta\n(Conj)", p2.get("exp4", {}), "exp4a_action_delta"),
        ("Exp4 TanhAbs\n(Conj)", p2.get("exp4", {}), "exp4b_action_tanh_abs"),
        ("Exp4 Grid64\n(Conj)", p2.get("exp4", {}), "exp4c_action_grid64"),
    ]:
        if k in src:
            comp_labels.append(lbl)
            comp_acc.append(src[k]["n4_accT"])
            comp_hit.append(src[k]["n4_hit12"])
            comp_bnd.append(src[k]["n4_boundary_dwell"])
    if comp_labels:
        ix = onp.arange(len(comp_labels))
        axes[1, 0].bar(ix - 0.25, comp_acc, 0.25, label="AccT")
        axes[1, 0].bar(ix, comp_hit, 0.25, label="Hit12")
        axes[1, 0].bar(ix + 0.25, comp_bnd, 0.25, label="Boundary Dwell")
        axes[1, 0].axhline(0.5, color="gray", linestyle=":")
        axes[1, 0].set_xticks(ix)
        axes[1, 0].set_xticklabels(comp_labels, rotation=15, fontsize=8)
        axes[1, 0].set_ylim(0.0, 1.05)
        axes[1, 0].set_title("Exp 2 & Exp 4: N=4 Active RL Comparison")
        axes[1, 0].legend(fontsize=8)

    # (d) Synthesis Set-Size Curves vs Chance
    synth = p2.get("synthesis", {})
    if synth:
        for mode_k, style in [("feature", "s-"), ("conjunction", "o--")]:
            if mode_k in synth:
                rows = synth[mode_k]["set_sizes"]
                ns = [r["n_objects"] for r in rows]
                accs = [r["acc_T"] for r in rows]
                hits = [r["patch_hit_rate"] for r in rows]
                axes[1, 1].plot(ns, accs, style, label=f"{mode_k} AccT")
                axes[1, 1].plot(ns, hits, style, alpha=0.6, label=f"{mode_k} Hit12")
        axes[1, 1].axhline(0.5, color="gray", linestyle=":")
        axes[1, 1].set_ylim(0.0, 1.05)
        axes[1, 1].set_xlabel("Set Size N")
        axes[1, 1].set_title("Synthesis Generalization (N=1,2,4,8)")
        axes[1, 1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "ablation_summary.png"), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="5-Experiment Diagnostic Ablation Suite")
    parser.add_argument("--phase", type=str, default="1", choices=["1", "2", "all"])
    parser.add_argument("--out", type=str, default="runs/ablation_suite")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    probe_0_zero_leakage()

    if args.phase in ("1", "all"):
        exp1 = run_exp1_passive(args.out)
        exp3 = run_exp3_supervised_probe_b(args.out)
        exp2 = run_exp2_passive_to_active(args.out)
        p1_res = {"exp1": exp1, "exp3": exp3, "exp2": exp2}
        with open(os.path.join(args.out, "phase1_results.json"), "w") as f:
            json.dump(p1_res, f, indent=2)
        print(f"\nSaved Phase 1 results to {os.path.join(args.out, 'phase1_results.json')}")

    if args.phase in ("2", "all"):
        p2_res = run_phase2(args.out)
        print(f"\nSaved Phase 2 results to {os.path.join(args.out, 'phase2_results.json')}")


if __name__ == "__main__":
    main()
