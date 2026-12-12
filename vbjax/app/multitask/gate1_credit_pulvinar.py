"""Stage 4A Gate 1: Multi-hop credit assignment, subthreshold floor, and pulvinar hub.

Implements Part 1A (joint 3-task behavioral training across `ds000116`, `ds000148`,
and shortcut-free `ds003500` using native Stage 4 switches in `multitask_ct_mhsa.py`
and `trainer.py`) and Part 1B (matched `2x2` counterfactual volatility benchmark
comparing `static_gain` + `nr_eps_lin=0.12` + `thal_rank=16` with/without
`use_subspace_routing` against Stage 2D baselines).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as onp
from scipy import stats

from vbjax.app.multitask.tasks_counterfactual import (
    CELL_NAMES,
    CounterfactualBatch,
    CounterfactualTaskSpec,
    WIN_RESP_CF,
    _probe_logits_from_diag,
    evaluate_circuit_on_counterfactual_batch,
    fit_bayes_changepoint_baseline,
    fit_causal_fir_baseline,
    fit_probe_only_linear,
    rollout_counterfactual,
    sample_counterfactual_2x2_tuples,
    sample_history_flip_pairs,
    score_counterfactual_predictions,
    train_counterfactual_arm,
)
from vbjax.app.multitask.trainer import (
    M1_NODES,
    N_TRIALS,
    T_CUE,
    T_TRIAL,
    LowRankRegionParams,
    MultiTaskTrainerConfig,
    UnifiedParams,
    _adamw_init,
    _adamw_step,
    _compute_auroc_np,
    _materialize_core_params,
    count_trainable_params,
    init_unified_params,
    load_multitask_checkpoint,
    load_schaefer100_anatomy,
    sample_ds000116_batch,
    sample_ds000148_batch,
    sample_ds003500_batch,
    save_multitask_checkpoint,
)
from vbjax.app.multitask.vsearch_binding_diag import verify_pooled_v1_shortcut_invariance
from vbjax.multitask_ct_mhsa import (
    MultiTaskCTMHSAHyperparameters,
    MultiTaskParams,
    MultiTaskStatic,
    make_zero_state,
    rollout_multitask,
)

DEFAULT_SCHAEFER_NPZ = os.path.join(
    os.path.dirname(__file__), "..", "visual_search", "schaefer100_hcp.npz"
)
DEFAULT_STAGE2E_JSON = "docs/multitask/results/stage2e_vsearch_binding_diagnosis.json"
DEFAULT_STAGE2D_JSON = "docs/multitask/results/stage2d_orion_counterfactual_volatility.json"
DEFAULT_OUT_JSON = "docs/multitask/results/stage4a_gate1_credit_and_pulvinar.json"

PART1A_SEEDS: Tuple[int, ...] = (42, 43, 44)
PART1B_SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
N_BOOT: int = 2000
BOOT_SEED: int = 20261211

PART1A_ARMS: Dict[str, Dict[str, Any]] = {
    "jt3_fixa_base_r10": {
        "nr_eps_lin": 0.0,
        "thal_rank": 0,
        "tie_regions": False,
        "region_rank": 10,
        "region_basis_mode": "harmonic",
    },
    "jt3_fixa_nrfloor_r10": {
        "nr_eps_lin": 0.12,
        "thal_rank": 0,
        "tie_regions": False,
        "region_rank": 10,
        "region_basis_mode": "harmonic",
    },
    "jt3_fixa_pulv16_r10": {
        "nr_eps_lin": 0.0,
        "thal_rank": 16,
        "tie_regions": False,
        "region_rank": 10,
        "region_basis_mode": "harmonic",
    },
    "jt3_fixa_nrfloor_pulv16_r10": {
        "nr_eps_lin": 0.12,
        "thal_rank": 16,
        "tie_regions": False,
        "region_rank": 10,
        "region_basis_mode": "harmonic",
    },
    "jt3_fixa_nrfloor_pulv16_r0": {
        "nr_eps_lin": 0.12,
        "thal_rank": 16,
        "tie_regions": True,
        "region_rank": 0,
        "region_basis_mode": "harmonic",
    },
}

PART1B_ARMS: Dict[str, Dict[str, Any]] = {
    "cf_static_nrfloor_pulv16": {
        "nr_eps_lin": 0.12,
        "thal_rank": 16,
        "use_subspace_routing": False,
    },
    "cf_static_nrfloor_pulv16_subspace": {
        "nr_eps_lin": 0.12,
        "thal_rank": 16,
        "use_subspace_routing": True,
    },
}

PRIVACY_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("subject_id", r"sub-[A-Za-z0-9]+"),
    ("home_path", r"/home/"),
    ("mnt_path", r"/mnt/"),
    ("ucla_persub", r"ucla_persub"),
    ("patient_id", r"patient[_ -]?id"),
    ("lnn_domain", r"@lnn\."),
)


def assert_rule1_invariants(cfg: MultiTaskTrainerConfig) -> None:
    """Enforce Gate 1 calibration lock: static_gain + resting bias -0.35 + frozen/tied controls."""
    if cfg.precision_mode != "static_gain":
        raise ValueError(f"Rule 1 requires precision_mode='static_gain', got {cfg.precision_mode!r}")
    if abs(float(cfg.b_node_init) - (-0.35)) > 1e-6:
        raise ValueError(f"Rule 1 requires b_node_init=-0.35, got {cfg.b_node_init}")
    if not cfg.freeze_conn_mult:
        raise ValueError("Rule 1 requires freeze_conn_mult=True")
    if not cfg.tie_node_bias:
        raise ValueError("Rule 1 requires tie_node_bias=True")
    if not cfg.tie_prec_beta:
        raise ValueError("Rule 1 requires tie_prec_beta=True")


def make_part1a_config(
    arm_name: str,
    n_steps: int = 600,
    lr_max: float = 2.5e-3,
    batch_size: int = 16,
    d_model: int = 64,
    n_heads: int = 8,
    d_k: int = 16,
    seed: int = 42,
    matmul_precision: Optional[str] = None,
) -> MultiTaskTrainerConfig:
    """Build `MultiTaskTrainerConfig` for one Part 1A joint 3-task arm."""
    if arm_name not in PART1A_ARMS:
        raise ValueError(f"Unknown Part 1A arm {arm_name!r}; expected one of {tuple(PART1A_ARMS)}")
    spec = PART1A_ARMS[arm_name]
    mp = matmul_precision or ("tensorfloat32" if jax.default_backend() == "gpu" else "float32")
    cfg = MultiTaskTrainerConfig(
        d_model=d_model,
        n_heads=n_heads,
        d_k=d_k,
        tie_regions=bool(spec["tie_regions"]),
        region_rank=int(spec["region_rank"]),
        region_basis_mode=str(spec["region_basis_mode"]),
        connectome_mode="real",
        precision_mode="static_gain",
        supervise_openneuro_brain=False,
        freeze_conn_mult=True,
        tie_node_bias=True,
        tie_prec_beta=True,
        use_conj_coincidence=True,
        b_node_init=-0.35,
        nr_eps_lin=float(spec["nr_eps_lin"]),
        thal_rank=int(spec["thal_rank"]),
        n_steps=int(n_steps),
        lr_max=float(lr_max),
        lr_min=float(lr_max) * 0.1,
        warmup_steps=min(25, max(5, int(n_steps) // 10)),
        weight_decay=1e-4,
        clip_norm=1.5,
        basis_l2=1e-3,
        batch_openneuro=int(batch_size),
        matmul_precision=mp,
        seed=int(seed),
    )
    assert_rule1_invariants(cfg)
    return cfg


def make_part1b_config(
    arm_name: str,
    n_steps: int = 1100,
    lr_max: float = 3.5e-4,
    warmup_steps: int = 60,
    d_model: int = 64,
    n_heads: int = 8,
    d_k: int = 16,
    region_rank: int = 10,
    seed: int = 42,
    matmul_precision: Optional[str] = None,
) -> MultiTaskTrainerConfig:
    """Build `MultiTaskTrainerConfig` for one Part 1B counterfactual arm (matching Stage 2D + Rule 1)."""
    if arm_name not in PART1B_ARMS:
        raise ValueError(f"Unknown Part 1B arm {arm_name!r}; expected one of {tuple(PART1B_ARMS)}")
    spec = PART1B_ARMS[arm_name]
    mp = matmul_precision or ("tensorfloat32" if jax.default_backend() == "gpu" else "float32")
    cfg = MultiTaskTrainerConfig(
        d_model=d_model,
        n_heads=n_heads,
        d_k=d_k,
        region_rank=int(region_rank),
        region_basis_mode="harmonic",
        connectome_mode="real",
        precision_mode="static_gain",
        freeze_conn_mult=True,
        tie_node_bias=True,
        tie_prec_beta=True,
        b_node_init=-0.35,
        nr_eps_lin=float(spec["nr_eps_lin"]),
        thal_rank=int(spec["thal_rank"]),
        use_subspace_routing=bool(spec["use_subspace_routing"]),
        n_steps=int(n_steps),
        warmup_steps=int(warmup_steps),
        lr_max=float(lr_max),
        lr_min=float(lr_max) * 0.1,
        weight_decay=1e-4,
        clip_norm=1.5,
        basis_l2=1e-3,
        eval_every=max(100, int(n_steps) // 10),
        matmul_precision=mp,
        seed=int(seed),
    )
    assert_rule1_invariants(cfg)
    return cfg


def compute_circuit_param_counts(
    up: UnifiedParams, static: MultiTaskStatic, cfg: MultiTaskTrainerConfig
) -> Dict[str, int]:
    """Compute trainable parameter counts including `circuit_active_total`."""
    freeze_embed = cfg.region_basis_mode == "harmonic"
    counts = count_trainable_params(
        up,
        freeze_region_embed=freeze_embed,
        c_anat=static.C_anat,
        precision_mode=cfg.precision_mode,
        freeze_conn_mult=cfg.freeze_conn_mult,
        tie_node_bias=cfg.tie_node_bias,
        tie_prec_beta=cfg.tie_prec_beta,
        seeg_readout_mode=cfg.seeg_readout_mode,
    )
    counts["circuit_active_total"] = int(counts["active_total"] - counts["seeg_monitor"])
    return counts


def _basis_reg(up: UnifiedParams, basis_l2: float) -> jax.Array:
    """Mean-square L2 regularization across trainable low-rank regional basis deltas."""
    if up.lowrank is None or basis_l2 <= 0.0:
        return jnp.float32(0.0)
    leaves = [
        val
        for k in LowRankRegionParams._fields
        if k != "region_embed"
        for val in (getattr(up.lowrank, k),)
        if val is not None
    ]
    ms = sum(jnp.mean(x * x) for x in leaves) / float(max(len(leaves), 1))
    return jnp.float32(basis_l2) * ms


def eval_ds003500_native(
    core_mat: MultiTaskParams,
    static: MultiTaskStatic,
    hp: MultiTaskCTMHSAHyperparameters,
    max_lag: int,
    ext_b: jax.Array,
    lbl_b: jax.Array,
    arr_b: jax.Array,
    conj_b: jax.Array,
) -> Dict[str, Any]:
    """Evaluate `ds003500` overall, 4 subconditions, and `j=2..8` via native `rollout_multitask`."""
    n_regions = hp.n_regions
    m1_idx = jnp.asarray([i for i in M1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    win_idx = jnp.asarray(
        [onp.arange(T_CUE + j * T_TRIAL + 2, T_CUE + j * T_TRIAL + 7) for j in range(N_TRIALS)]
    )
    st0 = make_zero_state(ext_b.shape[1], hp, max_lag)
    _, diag = rollout_multitask(core_mat, static, st0, ext_b, hp, use_checkpoint=False)
    m1 = jnp.mean(diag.y[:, :, m1_idx, 0], axis=-1)
    resp = jnp.mean(m1[win_idx, :], axis=1).T
    probs = onp.asarray(jax.nn.sigmoid(core_mat.readout_scale * resp + core_mat.readout_bias))

    p_v = probs[:, 2:]
    t_v = onp.asarray(lbl_b)[:, 2:]
    a_v = onp.asarray(arr_b)[:, 2:]
    c_v = onp.asarray(conj_b)[:, 2:]

    sub_masks = {
        "Single-Feature": (a_v < 0.5) & (c_v < 0.5),
        "Single-Conjunction": (a_v < 0.5) & (c_v > 0.5),
        "Array-Feature": (a_v > 0.5) & (c_v < 0.5),
        "Array-Conjunction": (a_v > 0.5) & (c_v > 0.5),
    }
    sub_aurocs = {
        name: round(_compute_auroc_np(p_v[msk], t_v[msk]), 4) if msk.any() else 0.5
        for name, msk in sub_masks.items()
    }
    lbl_np = onp.asarray(lbl_b)
    arr_np = onp.asarray(arr_b)
    conj_np = onp.asarray(conj_b)
    per_trial = {}
    for j in range(2, N_TRIALS):
        m_ac = (arr_np[:, j] > 0.5) & (conj_np[:, j] > 0.5)
        per_trial[f"j{j}"] = {
            "overall_auroc": round(_compute_auroc_np(probs[:, j], lbl_np[:, j]), 4),
            "array_conj_auroc": (
                round(_compute_auroc_np(probs[m_ac, j], lbl_np[m_ac, j]), 4) if m_ac.any() else 0.5
            ),
            "n_array_conj": int(m_ac.sum()),
        }
    return {
        "overall_auroc": round(_compute_auroc_np(p_v.ravel(), t_v.ravel()), 4),
        "subconditions": sub_aurocs,
        "per_trial_j2_to_j8": per_trial,
    }


def eval_joint3_tasks(
    core_mat: MultiTaskParams,
    static: MultiTaskStatic,
    hp: MultiTaskCTMHSAHyperparameters,
    max_lag: int,
    eval_batch_size: int = 256,
    eval_seed: int = 777,
) -> Dict[str, Any]:
    """Evaluate a materialized circuit on held-out `ds003500`, `ds000116`, and `ds000148` batches."""
    n_regions = hp.n_regions
    d_model = hp.d_model
    m1_idx = jnp.asarray([i for i in M1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    win_idx = jnp.asarray(
        [onp.arange(T_CUE + j * T_TRIAL + 2, T_CUE + j * T_TRIAL + 7) for j in range(N_TRIALS)]
    )

    rng_ev = onp.random.default_rng(eval_seed)
    ev_ext3, ev_lbl3, ev_arr3, ev_conj3 = sample_ds003500_batch(
        rng_ev, eval_batch_size, d_model, n_regions
    )
    ev_116 = sample_ds000116_batch(rng_ev, eval_batch_size, d_model, n_regions)
    ev_148 = sample_ds000148_batch(rng_ev, eval_batch_size, d_model, n_regions)

    ds3500_eval = eval_ds003500_native(
        core_mat, static, hp, max_lag, ev_ext3, ev_lbl3, ev_arr3, ev_conj3
    )
    shortcut_chk = verify_pooled_v1_shortcut_invariance(
        ev_ext3, ev_lbl3, ev_arr3, ev_conj3, n_regions
    )

    def _task_probs(ext_b: jax.Array) -> onp.ndarray:
        st0 = make_zero_state(ext_b.shape[1], hp, max_lag)
        _, diag = rollout_multitask(core_mat, static, st0, ext_b, hp, use_checkpoint=False)
        m1 = jnp.mean(diag.y[:, :, m1_idx, 0], axis=-1)
        resp = jnp.mean(m1[win_idx, :], axis=1).T
        return onp.asarray(jax.nn.sigmoid(core_mat.readout_scale * resp + core_mat.readout_bias))[:, 2:]

    p_116 = _task_probs(ev_116[0])
    t_116 = onp.asarray(ev_116[1])[:, 2:]
    auroc_116 = round(_compute_auroc_np(p_116.ravel(), t_116.ravel()), 4)

    p_148 = _task_probs(ev_148[0])
    t_148 = onp.asarray(ev_148[1])[:, 2:]
    lu_148 = onp.asarray(ev_148[2])[:, 2:]
    auroc_148 = round(_compute_auroc_np(p_148.ravel(), t_148.ravel()), 4)
    auroc_tl = round(
        _compute_auroc_np(
            onp.concatenate([p_148[t_148 > 0.5], p_148[lu_148 > 0.5]]),
            onp.concatenate(
                [onp.ones(int((t_148 > 0.5).sum())), onp.zeros(int((lu_148 > 0.5).sum()))]
            ),
        ),
        4,
    )

    return {
        "ds003500_eval": ds3500_eval,
        "shortcut_invariance": shortcut_chk,
        "ds000116_beh_auroc": auroc_116,
        "ds000148_beh_auroc": auroc_148,
        "ds000148_tgt_vs_lure_auroc": auroc_tl,
    }


def _zero_and_restore_frozen_grads(
    p: UnifiedParams,
    grads: UnifiedParams,
    freeze_embed: bool,
    freeze_conn_mult: bool,
) -> UnifiedParams:
    """Zero unused sEEG monitor and frozen parameter gradients prior to normalization."""
    grads = grads._replace(seeg=jax.tree_util.tree_map(jnp.zeros_like, grads.seeg))
    if freeze_conn_mult:
        grads = grads._replace(
            core=grads.core._replace(conn_log_mult=jnp.zeros_like(grads.core.conn_log_mult))
        )
    if freeze_embed and grads.lowrank is not None:
        grads = grads._replace(
            lowrank=grads.lowrank._replace(region_embed=jnp.zeros_like(grads.lowrank.region_embed))
        )
    return grads


def _restore_frozen_params(
    p_orig: UnifiedParams,
    p_new: UnifiedParams,
    freeze_embed: bool,
    freeze_conn_mult: bool,
) -> UnifiedParams:
    """Restore unused/frozen parameters so AdamW weight decay leaves them bitwise invariant."""
    p_new = p_new._replace(seeg=p_orig.seeg)
    if freeze_embed and p_new.lowrank is not None and p_orig.lowrank is not None:
        p_new = p_new._replace(
            lowrank=p_new.lowrank._replace(region_embed=p_orig.lowrank.region_embed)
        )
    if freeze_conn_mult:
        p_new = p_new._replace(core=p_new.core._replace(conn_log_mult=p_orig.core.conn_log_mult))
    return p_new


def train_joint3_arm_seed(
    cfg: MultiTaskTrainerConfig,
    anatomy: Dict[str, Any],
    arm_name: str = "custom",
    eval_batch_size: int = 256,
    verbose: bool = True,
) -> Tuple[UnifiedParams, MultiTaskStatic, MultiTaskCTMHSAHyperparameters, int, Dict[str, Any]]:
    """Train one joint 3-task behavioral circuit (`ds000116` + `ds000148` + `ds003500`) using native Stage 4 ops."""
    assert_rule1_invariants(cfg)
    t_start = time.perf_counter()

    up, static, hp, max_lag = init_unified_params(
        cfg, jax.random.PRNGKey(cfg.seed), anatomy["c_anat"], anatomy["lengths"], anatomy["h_lvl"]
    )
    p_counts = compute_circuit_param_counts(up, static, cfg)
    n_regions = hp.n_regions
    freeze_embed = cfg.region_basis_mode == "harmonic"
    m1_idx = jnp.asarray([i for i in M1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    win_idx = jnp.asarray(
        [onp.arange(T_CUE + j * T_TRIAL + 2, T_CUE + j * T_TRIAL + 7) for j in range(N_TRIALS)]
    )

    def _mat_core(p: UnifiedParams) -> MultiTaskParams:
        return _materialize_core_params(
            p,
            n_regions,
            freeze_region_embed=freeze_embed,
            freeze_conn_mult=cfg.freeze_conn_mult,
            tie_node_bias=cfg.tie_node_bias,
            tie_prec_beta=cfg.tie_prec_beta,
        )

    def _beh_loss(p: UnifiedParams, ext_b: jax.Array, lbl_b: jax.Array, pos_w: float) -> jax.Array:
        p_core = _mat_core(p)
        st0 = make_zero_state(ext_b.shape[1], hp, max_lag)
        _, diag = rollout_multitask(p_core, static, st0, ext_b, hp, use_checkpoint=True)
        m1 = jnp.mean(diag.y[:, :, m1_idx, 0], axis=-1)
        resp = jnp.mean(m1[win_idx, :], axis=1).T
        lg = (p_core.readout_scale * resp + p_core.readout_bias)[:, 2:]
        tgt = lbl_b[:, 2:]
        bce = jnp.maximum(lg, 0.0) - lg * tgt + jnp.logaddexp(0.0, -jnp.abs(lg))
        return jnp.mean(bce * jnp.where(tgt > 0.5, pos_w, 1.0)) + _basis_reg(p, cfg.basis_l2)

    def _norm_tree(g: UnifiedParams) -> UnifiedParams:
        nrm = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g)) + 1e-12)
        return jax.tree_util.tree_map(lambda x: x / nrm, g)

    with jax.default_matmul_precision(cfg.matmul_precision):
        @jax.jit
        def train_step_joint3(p, opt_st, b116, b148, b3500, lr):
            l1, g1 = jax.value_and_grad(lambda pr: _beh_loss(pr, b116[0], b116[1], 2.5))(p)
            l2, g2 = jax.value_and_grad(lambda pr: _beh_loss(pr, b148[0], b148[1], 2.0))(p)
            l3, g3 = jax.value_and_grad(lambda pr: _beh_loss(pr, b3500[0], b3500[1], 1.5))(p)
            g1n, g2n, g3n = _norm_tree(g1), _norm_tree(g2), _norm_tree(g3)
            grads = jax.tree_util.tree_map(lambda a, b, c: (a + b + c) / 3.0, g1n, g2n, g3n)
            grads = _zero_and_restore_frozen_grads(p, grads, freeze_embed, cfg.freeze_conn_mult)
            raw_gn = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(grads)) + 1e-12)
            grads = _norm_tree(grads)
            p_n, opt_n, _ = _adamw_step(
                p, grads, opt_st, lr=lr, clip_norm=cfg.clip_norm, wd=cfg.weight_decay
            )
            p_n = _restore_frozen_params(p, p_n, freeze_embed, cfg.freeze_conn_mult)
            return p_n, opt_n, (l1, l2, l3), raw_gn

        opt_st = _adamw_init(up)
        rng_tr = onp.random.default_rng(cfg.seed + 100)
        loss_trace: List[Dict[str, Any]] = []
        step_ms: List[float] = []
        log_every = max(cfg.n_steps // 4, 1)

        for s in range(cfg.n_steps):
            if s < cfg.warmup_steps:
                lr_v = cfg.lr_max * (s + 1) / max(cfg.warmup_steps, 1)
            else:
                cos_d = 0.5 * (
                    1.0
                    + onp.cos(onp.pi * (s - cfg.warmup_steps) / max(cfg.n_steps - cfg.warmup_steps, 1))
                )
                lr_v = cfg.lr_min + (cfg.lr_max - cfg.lr_min) * cos_d

            t0 = time.perf_counter()
            b116 = sample_ds000116_batch(rng_tr, cfg.batch_openneuro, cfg.d_model, n_regions)
            b148 = sample_ds000148_batch(rng_tr, cfg.batch_openneuro, cfg.d_model, n_regions)
            b3500 = sample_ds003500_batch(rng_tr, cfg.batch_openneuro, cfg.d_model, n_regions)
            up, opt_st, (l1, l2, l3), gn = train_step_joint3(
                up, opt_st, b116, (b148[0], b148[1]), (b3500[0], b3500[1]), jnp.float32(lr_v)
            )
            if s in (0, 1, 5, 10) or (s + 1) % log_every == 0 or s == cfg.n_steps - 1:
                jax.block_until_ready(l3)
                if s >= 2:
                    step_ms.append((time.perf_counter() - t0) * 1000.0)
            if s == 0 or (s + 1) % log_every == 0 or s == cfg.n_steps - 1:
                row = {
                    "step": int(s),
                    "loss_116": round(float(l1), 4),
                    "loss_148": round(float(l2), 4),
                    "loss_3500": round(float(l3), 4),
                    "raw_gnorm": round(float(gn), 4),
                    "lr": round(float(lr_v), 6),
                }
                loss_trace.append(row)
                if verbose:
                    print(
                        f"  [{arm_name}|s{cfg.seed}] step {s+1:4d}/{cfg.n_steps} | "
                        f"l116={float(l1):.4f} l148={float(l2):.4f} l3500={float(l3):.4f}",
                        flush=True,
                    )

        core_mat = _mat_core(up)
        eval_res = eval_joint3_tasks(
            core_mat, static, hp, max_lag, eval_batch_size=eval_batch_size, eval_seed=777
        )

    finite_ok = all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(up))
    mem = jax.devices()[0].memory_stats() or {}
    peak_vram_mb = round(mem.get("peak_bytes_in_use", 0) / (1024 ** 2), 1)
    report: Dict[str, Any] = {
        "arm_name": arm_name,
        "config": cfg._asdict(),
        "param_counts": p_counts,
        "device": str(jax.devices()[0]),
        "jax_version": jax.__version__,
        "max_lag": int(max_lag),
        "finite_parameters": finite_ok,
        "wall_s": round(time.perf_counter() - t_start, 2),
        "step_median_ms": round(float(onp.median(step_ms)), 2) if step_ms else 0.0,
        "peak_vram_mb": peak_vram_mb,
        "loss_trace": loss_trace,
        **eval_res,
    }
    return up, static, hp, max_lag, report


def mean_sd_summary(vals: Sequence[float]) -> Dict[str, Any]:
    """Compute mean, sample SD (`ddof=1`), min, max, and raw `per_seed` list."""
    a = onp.asarray(vals, dtype=onp.float64)
    return {
        "mean": float(onp.mean(a)),
        "sd": float(onp.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "min": float(onp.min(a)),
        "max": float(onp.max(a)),
        "per_seed": [float(x) for x in a],
    }


def seed_paired_t_ci95(
    diffs: Sequence[float], lower_is_better: bool = False
) -> Dict[str, Any]:
    """Compute exact two-sided 95% Student-t CI (`df = n - 1`) across paired seed differences."""
    arr = onp.asarray(diffs, dtype=onp.float64)
    n = int(len(arr))
    if n < 2:
        raise ValueError(f"seed_paired_t_ci95 requires >= 2 paired differences, got {n}")
    df = n - 1
    t_crit = float(stats.t.ppf(0.975, df=df))
    mean_d = float(onp.mean(arr))
    sd_d = float(onp.std(arr, ddof=1))
    se_d = sd_d / float(onp.sqrt(float(n)))
    half = t_crit * se_d
    improved = int(onp.sum(arr < 0.0 if lower_is_better else arr > 0.0))
    return {
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "se_diff": se_d,
        "df": df,
        "t_crit": t_crit,
        "per_seed_diff": [float(v) for v in arr],
        "n_seeds_improved": improved,
        "n_seeds": n,
        "seed_paired_t_ci95": [float(mean_d - half), float(mean_d + half)],
    }


def extract_part1a_metrics(run: Dict[str, Any]) -> Dict[str, float]:
    """Extract flat metric dictionary from a Part 1A per-seed run report."""
    ev3 = run["ds003500_eval"]
    subs = ev3["subconditions"]
    return {
        "ds003500_overall_auroc": float(ev3["overall_auroc"]),
        "ds003500_single_feature_auroc": float(subs["Single-Feature"]),
        "ds003500_single_conjunction_auroc": float(subs["Single-Conjunction"]),
        "ds003500_array_feature_auroc": float(subs["Array-Feature"]),
        "ds003500_array_conjunction_auroc": float(subs["Array-Conjunction"]),
        "ds000116_beh_auroc": float(run["ds000116_beh_auroc"]),
        "ds000148_beh_auroc": float(run["ds000148_beh_auroc"]),
        "ds000148_tgt_vs_lure_auroc": float(run.get("ds000148_tgt_vs_lure_auroc", float("nan"))),
        "pooled_v1_linear_ac_auroc": float(run["shortcut_invariance"]["pooled_v1_linear_ac_auroc"]),
        "wall_s": float(run["wall_s"]),
        "step_median_ms": float(run["step_median_ms"]),
        "peak_vram_mb": float(run.get("peak_vram_mb", 0.0)),
    }


def aggregate_part1a_runs(arm_name: str, runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize Part 1A per-seed runs with mean, sample SD (`ddof=1`), and saddle escape rate."""
    vecs = [extract_part1a_metrics(r) for r in runs]
    ac_vals = [v["ds003500_array_conjunction_auroc"] for v in vecs]
    escaped = [bool(x > 0.85) for x in ac_vals]
    return {
        "arm_name": arm_name,
        "n_seeds": len(runs),
        "seeds": [int(r["config"]["seed"]) for r in runs],
        "param_counts": runs[0]["param_counts"],
        "saddle_escape_threshold_ac_auroc": 0.85,
        "saddle_escape_count": int(sum(escaped)),
        "saddle_escape_rate": float(sum(escaped) / float(max(len(runs), 1))),
        "all_finite_parameters": all(bool(r["finite_parameters"]) for r in runs),
        "all_shortcut_chance_exact_050": all(
            abs(v["pooled_v1_linear_ac_auroc"] - 0.5) < 1e-6 for v in vecs
        ),
        "overall_auroc": mean_sd_summary([v["ds003500_overall_auroc"] for v in vecs]),
        "subconditions": {
            "Single-Feature": mean_sd_summary([v["ds003500_single_feature_auroc"] for v in vecs]),
            "Single-Conjunction": mean_sd_summary(
                [v["ds003500_single_conjunction_auroc"] for v in vecs]
            ),
            "Array-Feature": mean_sd_summary([v["ds003500_array_feature_auroc"] for v in vecs]),
            "Array-Conjunction": mean_sd_summary(ac_vals),
        },
        "ds000116_beh_auroc": mean_sd_summary([v["ds000116_beh_auroc"] for v in vecs]),
        "ds000148_beh_auroc": mean_sd_summary([v["ds000148_beh_auroc"] for v in vecs]),
        "ds000148_tgt_vs_lure_auroc": mean_sd_summary(
            [v["ds000148_tgt_vs_lure_auroc"] for v in vecs]
        ),
        "wall_s": mean_sd_summary([v["wall_s"] for v in vecs]),
        "step_median_ms": mean_sd_summary([v["step_median_ms"] for v in vecs]),
        "peak_vram_mb": mean_sd_summary([v["peak_vram_mb"] for v in vecs]),
        "per_seed": list(runs),
    }


def compute_part1a_paired_comparisons(
    runs_by_arm: Dict[str, List[Dict[str, Any]]],
    ref_arm: str = "jt3_fixa_base_r10",
) -> Dict[str, Dict[str, Any]]:
    """Compute paired `df=2` t-CI95 comparisons against `ref_arm` across all Part 1A metrics."""
    metric_keys = (
        "ds003500_overall_auroc",
        "ds003500_single_feature_auroc",
        "ds003500_single_conjunction_auroc",
        "ds003500_array_feature_auroc",
        "ds003500_array_conjunction_auroc",
        "ds000116_beh_auroc",
        "ds000148_beh_auroc",
        "ds000148_tgt_vs_lure_auroc",
    )
    ref_vecs = [extract_part1a_metrics(r) for r in runs_by_arm[ref_arm]]
    out: Dict[str, Dict[str, Any]] = {}
    for arm_name, runs in runs_by_arm.items():
        if arm_name == ref_arm:
            continue
        arm_vecs = [extract_part1a_metrics(r) for r in runs]
        comp: Dict[str, Any] = {}
        for mk in metric_keys:
            diffs = [av[mk] - rv[mk] for av, rv in zip(arm_vecs, ref_vecs)]
            if any(onp.isnan(d) for d in diffs):
                continue
            comp[mk] = seed_paired_t_ci95(diffs, lower_is_better=False)
        out[f"{arm_name}_minus_{ref_arm}"] = comp
    return out


def compute_part1a_vs_stage2e_comparisons(
    runs_by_arm: Dict[str, List[Dict[str, Any]]],
    s2e_ref: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare each Part 1A arm against Stage 2E `baseline_r10_joint3` and `fix_a_r10_joint3` (`df=2`)."""
    if not s2e_ref:
        return {}
    metric_Extractors = (
        ("ds003500_overall_auroc", lambda r: float(r["overall_auroc"])),
        ("ds003500_single_feature_auroc", lambda r: float(r["subconditions"]["Single-Feature"])),
        ("ds003500_single_conjunction_auroc", lambda r: float(r["subconditions"]["Single-Conjunction"])),
        ("ds003500_array_feature_auroc", lambda r: float(r["subconditions"]["Array-Feature"])),
        ("ds003500_array_conjunction_auroc", lambda r: float(r["subconditions"]["Array-Conjunction"])),
        ("ds000116_beh_auroc", lambda r: float(r["ds000116_beh_auroc"])),
        ("ds000148_beh_auroc", lambda r: float(r["ds000148_beh_auroc"])),
    )
    out: Dict[str, Any] = {}
    for ref_name in ("baseline_r10_joint3", "fix_a_r10_joint3"):
        if ref_name not in s2e_ref:
            continue
        ref_rows = s2e_ref[ref_name]["per_seed_summary"]
        for arm_name, runs in runs_by_arm.items():
            arm_vecs = [extract_part1a_metrics(r) for r in runs]
            if len(arm_vecs) != len(ref_rows):
                continue
            comp: Dict[str, Any] = {}
            for mk, ref_fn in metric_Extractors:
                diffs = [av[mk] - ref_fn(rr) for av, rr in zip(arm_vecs, ref_rows)]
                comp[mk] = seed_paired_t_ci95(diffs, lower_is_better=False)
            out[f"{arm_name}_minus_stage2e_{ref_name}"] = comp
    return out


def summarize_stage2e_joint3_reference(stage2e_json_path: str) -> Dict[str, Any]:
    """Load `baseline_r10_joint3` and `fix_a_r10_joint3` from Stage 2E results."""
    path = Path(stage2e_json_path)
    if not path.exists():
        return {}
    doc = json.loads(path.read_text())
    j3 = doc.get("part2_joint_3task_nonregression", {})
    out: Dict[str, Any] = {}
    for arm in ("baseline_r10_joint3", "fix_a_r10_joint3"):
        if arm not in j3:
            continue
        entry = j3[arm]
        per_seed = entry.get("per_seed", [])
        ac_vals = [float(r["ds003500_eval"]["subconditions"]["Array-Conjunction"]) for r in per_seed]
        ov_vals = [float(r["ds003500_eval"]["overall_auroc"]) for r in per_seed]
        sf_vals = [float(r["ds003500_eval"]["subconditions"]["Single-Feature"]) for r in per_seed]
        sc_vals = [float(r["ds003500_eval"]["subconditions"]["Single-Conjunction"]) for r in per_seed]
        af_vals = [float(r["ds003500_eval"]["subconditions"]["Array-Feature"]) for r in per_seed]
        b116_vals = [float(r["ds000116_beh_auroc"]) for r in per_seed]
        b148_vals = [float(r["ds000148_beh_auroc"]) for r in per_seed]
        esc = [bool(x > 0.85) for x in ac_vals]
        out[arm] = {
            "n_seeds": len(per_seed),
            "seeds": [int(r["config"]["seed"]) for r in per_seed],
            "saddle_escape_count": int(sum(esc)),
            "saddle_escape_rate": float(sum(esc) / float(max(len(per_seed), 1))),
            "overall_auroc": mean_sd_summary(ov_vals),
            "subconditions": {
                "Single-Feature": mean_sd_summary(sf_vals),
                "Single-Conjunction": mean_sd_summary(sc_vals),
                "Array-Feature": mean_sd_summary(af_vals),
                "Array-Conjunction": mean_sd_summary(ac_vals),
            },
            "ds000116_beh_auroc": mean_sd_summary(b116_vals),
            "ds000148_beh_auroc": mean_sd_summary(b148_vals),
            "all_shortcut_chance": bool(entry.get("all_shortcut_chance", False)),
            "per_seed_summary": [
                {
                    "seed": int(r["config"]["seed"]),
                    "overall_auroc": float(r["ds003500_eval"]["overall_auroc"]),
                    "subconditions": r["ds003500_eval"]["subconditions"],
                    "ds000116_beh_auroc": float(r["ds000116_beh_auroc"]),
                    "ds000148_beh_auroc": float(r["ds000148_beh_auroc"]),
                    "pooled_v1_linear_ac_auroc": float(
                        r["shortcut_invariance"]["pooled_v1_linear_ac_auroc"]
                    ),
                }
                for r in per_seed
            ],
        }
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_part1b_arm_seed(
    cfg: MultiTaskTrainerConfig,
    anatomy: Dict[str, Any],
    arm_name: str,
    out_dir: Path,
    n_tuples_per_step: int = 10,
    eval_tuples: int = 512,
    n_flip_pairs: int = 1024,
    normalize_grad: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train one Part 1B `(arm_name, seed)` and save checkpoint, eval predictions, and manifest."""
    assert_rule1_invariants(cfg)
    spec = CounterfactualTaskSpec()
    up, static, hp, max_lag, rep = train_counterfactual_arm(
        cfg,
        anatomy,
        n_tuples_per_step=n_tuples_per_step,
        spec=spec,
        eval_tuples=eval_tuples,
        normalize_grad=normalize_grad,
        verbose=verbose,
    )
    freeze_embed = cfg.region_basis_mode == "harmonic"
    core_mat = _materialize_core_params(
        up,
        hp.n_regions,
        freeze_region_embed=freeze_embed,
        freeze_conn_mult=cfg.freeze_conn_mult,
        tie_node_bias=cfg.tie_node_bias,
        tie_prec_beta=cfg.tie_prec_beta,
    )
    ev_batch = sample_counterfactual_2x2_tuples(
        onp.random.default_rng(77777),
        n_tuples=eval_tuples,
        dm=cfg.d_model,
        n_regions=hp.n_regions,
        spec=spec,
    )
    flip_batch = sample_history_flip_pairs(
        onp.random.default_rng(88888),
        n_pairs=n_flip_pairs,
        dm=cfg.d_model,
        n_regions=hp.n_regions,
        spec=spec,
    )
    ev_res = evaluate_circuit_on_counterfactual_batch(
        core_mat, static, hp, max_lag, ev_batch, batch_size=64, matmul_precision=cfg.matmul_precision
    )
    fl_res = evaluate_circuit_on_counterfactual_batch(
        core_mat, static, hp, max_lag, flip_batch, batch_size=64, matmul_precision=cfg.matmul_precision
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{arm_name}_s{cfg.seed}"
    ckpt_path = out_dir / f"{tag}_ckpt.npz"
    preds_path = out_dir / f"{tag}_preds.npz"
    man_path = out_dir / f"{tag}_manifest.json"

    save_multitask_checkpoint(str(ckpt_path), up, cfg, rep, static=static)
    onp.savez_compressed(
        str(preds_path),
        ev_probs=ev_res["probs"],
        ev_logits=ev_res["logits"],
        flip_probs=fl_res["probs"],
        flip_logits=fl_res["logits"],
    )
    ck = onp.load(ckpt_path, allow_pickle=False)
    nonfinite = [k for k in ck.files if ck[k].dtype.kind in "biufc" and not onp.isfinite(ck[k]).all()]
    if nonfinite:
        raise RuntimeError(f"Non-finite arrays in {tag}: {nonfinite}")

    gpu_info = str(jax.devices()[0])
    try:
        gpu_info = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
        ).strip()
    except Exception:
        pass

    manifest = {
        "tag": tag,
        "arm_name": arm_name,
        "seed": int(cfg.seed),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "preds_sha256": sha256_file(preds_path),
        "remote_jax_version": jax.__version__,
        "gpu": gpu_info,
        "all_ckpt_arrays_finite": True,
        "wall_s": rep["wall_s"],
        "step_median_ms": rep["step_median_ms"],
        "peak_vram_mb": rep["peak_vram_mb"],
        "param_counts": rep["param_counts"],
    }
    man_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def score_flip_pairs(
    probs: onp.ndarray,
    flip_batch: CounterfactualBatch,
    probe_probs: onp.ndarray,
) -> Dict[str, float]:
    """Score history-flip counterfactual pairs (matching Stage 2D `score_flip_pairs`)."""
    p = onp.asarray(probs, dtype=onp.float64)
    y = onp.asarray(flip_batch.lbl, dtype=onp.float64)
    pp = onp.asarray(probe_probs, dtype=onp.float64)
    corr_b = (p >= 0.5) == (y > 0.5)
    p_corr_b = (pp >= 0.5) == (y > 0.5)
    corr = corr_b.astype(onp.float64)
    p_corr = p_corr_b.astype(onp.float64)
    nll = -(
        y * onp.log(onp.clip(p, 1e-6, 1.0 - 1e-6))
        + (1.0 - y) * onp.log(onp.clip(1.0 - p, 1e-6, 1.0 - 1e-6))
    )
    p_nll = -(
        y * onp.log(onp.clip(pp, 1e-6, 1.0 - 1e-6))
        + (1.0 - y) * onp.log(onp.clip(1.0 - pp, 1e-6, 1.0 - 1e-6))
    )
    pair_corr = corr_b.reshape(-1, 2)
    return {
        "flip_acc": float(onp.mean(corr)),
        "flip_nll": float(onp.mean(nll)),
        "flip_auroc": float(_compute_auroc_np(p, y)),
        "flip_both_correct_rate": float(onp.mean(pair_corr[:, 0] & pair_corr[:, 1])),
        "flip_acc_delta_vs_probe_only": float(onp.mean(corr - p_corr)),
        "flip_neg_nll_delta_vs_probe_only": float(onp.mean((-nll) - (-p_nll))),
    }


def extract_part1b_metric_vector(entry: Dict[str, Any]) -> Dict[str, float]:
    """Flatten one Part 1B seed score dict into scalar metrics matching Stage 2D."""
    out = {
        "mean_nll": float(entry["mean_nll"]),
        "mean_neg_nll": float(entry["mean_neg_nll"]),
        "mean_acc": float(entry["mean_acc"]),
        "mean_auroc": float(entry["mean_auroc"]),
        "mean_beta_sens": float(entry["mean_beta_sens"]),
        "cf_acc_delta_vs_probe": float(entry["counterfactual_acc_delta_vs_probe_only"]),
        "cf_neg_nll_delta_vs_probe": float(entry["counterfactual_neg_nll_delta_vs_probe_only"]),
        "cf_acc_delta_vs_fir": float(entry["counterfactual_acc_delta_vs_fir"]),
        "cf_neg_nll_delta_vs_fir": float(entry["counterfactual_neg_nll_delta_vs_fir"]),
        "int_neg_nll": float(entry["reliability_x_volatility_interaction"]["neg_nll"]),
        "int_acc": float(entry["reliability_x_volatility_interaction"]["acc"]),
        "int_auroc": float(entry["reliability_x_volatility_interaction"]["auroc"]),
        "int_beta_sens": float(entry["reliability_x_volatility_interaction"]["beta_sens"]),
    }
    if "flip" in entry:
        out["flip_acc"] = float(entry["flip"]["flip_acc"])
        out["flip_both_correct"] = float(entry["flip"]["flip_both_correct_rate"])
        out["flip_acc_delta_vs_probe"] = float(entry["flip"]["flip_acc_delta_vs_probe_only"])
    for cname in CELL_NAMES:
        c = entry["cells"][cname]
        for m in ("nll", "neg_nll", "acc", "auroc", "beta_ctx", "beta_sens"):
            out[f"{cname}.{m}"] = float(c[m])
    return out


def summarize_part1b_arm(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize 5-seed Part 1B arm including saddle collapse count (`NLL >= 0.68` or `Acc <= 0.55`)."""
    vecs = [extract_part1b_metric_vector(e) for e in entries]
    collapses = [
        bool(float(e["mean_nll"]) >= 0.68 or float(e["mean_acc"]) <= 0.55) for e in entries
    ]
    out: Dict[str, Any] = {
        "n_seeds": len(entries),
        "saddle_collapse_rule": "mean_nll >= 0.68 or mean_acc <= 0.55",
        "saddle_collapse_count": int(sum(collapses)),
        "saddle_collapse_rate": float(sum(collapses) / float(max(len(entries), 1))),
        "per_seed_collapsed": collapses,
    }
    for k in vecs[0]:
        out[k] = mean_sd_summary([v[k] for v in vecs])
    return out


def _fast_cell_stats_from_arrays(
    probs: onp.ndarray,
    logits: onp.ndarray,
    lbl: onp.ndarray,
    z_prior: onp.ndarray,
    r_ctx: onp.ndarray,
    s_probe: onp.ndarray,
    probe_probs: onp.ndarray,
    fir_probs: onp.ndarray,
) -> Dict[str, float]:
    """Compute scalar metrics on an arbitrary tuple-resampled `(n_tuples, 4)` slice."""
    p = onp.clip(probs, 1e-6, 1.0 - 1e-6)
    nll = -(lbl * onp.log(p) + (1.0 - lbl) * onp.log(1.0 - p))
    acc = ((probs >= 0.5) == (lbl > 0.5)).astype(onp.float64)

    pp = onp.clip(probe_probs, 1e-6, 1.0 - 1e-6)
    p_nll = -(lbl * onp.log(pp) + (1.0 - lbl) * onp.log(1.0 - pp))
    p_acc = ((probe_probs >= 0.5) == (lbl > 0.5)).astype(onp.float64)

    fp = onp.clip(fir_probs, 1e-6, 1.0 - 1e-6)
    f_nll = -(lbl * onp.log(fp) + (1.0 - lbl) * onp.log(1.0 - fp))
    f_acc = ((fir_probs >= 0.5) == (lbl > 0.5)).astype(onp.float64)

    e_ctx = 2.0 * z_prior - 1.0
    e_sens = (-r_ctx) * (2.0 * s_probe - 1.0)
    b_sens = onp.zeros((4,), dtype=onp.float64)
    aurocs = onp.zeros((4,), dtype=onp.float64)
    for c in range(4):
        X = onp.column_stack([onp.ones(probs.shape[0]), e_ctx[:, c], e_sens[:, c]])
        coef, _, _, _ = onp.linalg.lstsq(X, logits[:, c], rcond=None)
        b_sens[c] = coef[2]
        aurocs[c] = _compute_auroc_np(probs[:, c], lbl[:, c])

    cell_neg_nll = -nll.mean(axis=0)
    cell_nll = nll.mean(axis=0)
    cell_acc = acc.mean(axis=0)
    out = {
        "mean_nll": float(nll.mean()),
        "mean_neg_nll": float(-nll.mean()),
        "mean_acc": float(acc.mean()),
        "mean_auroc": float(aurocs.mean()),
        "mean_beta_sens": float(b_sens.mean()),
        "cf_acc_delta_vs_probe": float((acc - p_acc).mean()),
        "cf_neg_nll_delta_vs_probe": float(((-nll) - (-p_nll)).mean()),
        "cf_acc_delta_vs_fir": float((acc - f_acc).mean()),
        "cf_neg_nll_delta_vs_fir": float(((-nll) - (-f_nll)).mean()),
        "int_neg_nll": float((cell_neg_nll[0] - cell_neg_nll[1]) - (cell_neg_nll[2] - cell_neg_nll[3])),
        "int_acc": float((cell_acc[0] - cell_acc[1]) - (cell_acc[2] - cell_acc[3])),
        "int_auroc": float((aurocs[0] - aurocs[1]) - (aurocs[2] - aurocs[3])),
        "int_beta_sens": float((b_sens[0] - b_sens[1]) - (b_sens[2] - b_sens[3])),
    }
    for c, cname in enumerate(CELL_NAMES):
        out[f"{cname}.nll"] = float(cell_nll[c])
        out[f"{cname}.neg_nll"] = float(cell_neg_nll[c])
        out[f"{cname}.acc"] = float(cell_acc[c])
        out[f"{cname}.auroc"] = float(aurocs[c])
        out[f"{cname}.beta_sens"] = float(b_sens[c])
    return out


def paired_seed_mean_tuple_bootstrap(
    preds_b: List[Tuple[onp.ndarray, onp.ndarray]],
    preds_a: List[Tuple[onp.ndarray, onp.ndarray]],
    ev_batch: CounterfactualBatch,
    probe_probs: onp.ndarray,
    fir_probs: onp.ndarray,
    entries_b: List[Dict[str, Any]],
    entries_a: List[Dict[str, Any]],
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> Dict[str, Any]:
    """Paired 512-tuple bootstrap + `seed_paired_t_ci95` (`df=4`) for `Score(B) - Score(A)`."""
    n_tuples = int(ev_batch.ext.shape[1]) // 4
    lbl = onp.asarray(ev_batch.lbl, dtype=onp.float64).reshape(n_tuples, 4)
    zp = onp.asarray(ev_batch.z_prior, dtype=onp.float64).reshape(n_tuples, 4)
    rc = onp.asarray(ev_batch.r_ctx, dtype=onp.float64).reshape(n_tuples, 4)
    sp = onp.asarray(ev_batch.s_probe, dtype=onp.float64).reshape(n_tuples, 4)
    pp = onp.asarray(probe_probs, dtype=onp.float64).reshape(n_tuples, 4)
    fp = onp.asarray(fir_probs, dtype=onp.float64).reshape(n_tuples, 4)

    pb_t = [onp.asarray(x[0], dtype=onp.float64).reshape(n_tuples, 4) for x in preds_b]
    lb_t = [onp.asarray(x[1], dtype=onp.float64).reshape(n_tuples, 4) for x in preds_b]
    pa_t = [onp.asarray(x[0], dtype=onp.float64).reshape(n_tuples, 4) for x in preds_a]
    la_t = [onp.asarray(x[1], dtype=onp.float64).reshape(n_tuples, 4) for x in preds_a]

    vecs_b = [extract_part1b_metric_vector(e) for e in entries_b]
    vecs_a = [extract_part1b_metric_vector(e) for e in entries_a]

    rng = onp.random.default_rng(seed)
    boot_ids = rng.integers(0, n_tuples, size=(n_boot, n_tuples), dtype=onp.int32)
    sample_keys = list(_fast_cell_stats_from_arrays(pb_t[0], lb_t[0], lbl, zp, rc, sp, pp, fp).keys())
    boot_diffs = {k: onp.zeros((n_boot,), dtype=onp.float64) for k in sample_keys}

    for r_idx in range(n_boot):
        ix = boot_ids[r_idx]
        lbl_r, zp_r, rc_r, sp_r, pp_r, fp_r = lbl[ix], zp[ix], rc[ix], sp[ix], pp[ix], fp[ix]
        acc_diff = {k: 0.0 for k in sample_keys}
        for s_idx in range(len(preds_b)):
            sb = _fast_cell_stats_from_arrays(
                pb_t[s_idx][ix], lb_t[s_idx][ix], lbl_r, zp_r, rc_r, sp_r, pp_r, fp_r
            )
            sa = _fast_cell_stats_from_arrays(
                pa_t[s_idx][ix], la_t[s_idx][ix], lbl_r, zp_r, rc_r, sp_r, pp_r, fp_r
            )
            for k in sample_keys:
                acc_diff[k] += sb[k] - sa[k]
        inv_s = 1.0 / float(len(preds_b))
        for k in sample_keys:
            boot_diffs[k][r_idx] = acc_diff[k] * inv_s

    out: Dict[str, Any] = {}
    for k in vecs_b[0].keys():
        diffs_k = [vb[k] - va[k] for vb, va in zip(vecs_b, vecs_a)]
        lower_better = k.endswith("nll") and not k.endswith("neg_nll")
        entry_k = seed_paired_t_ci95(diffs_k, lower_is_better=lower_better)
        if k in boot_diffs:
            lo, hi = onp.quantile(boot_diffs[k], [0.025, 0.975])
            entry_k["tuple_boot_ci95"] = [float(lo), float(hi)]
        out[k] = entry_k
    return out


def scan_privacy_violations(text: str) -> List[Dict[str, str]]:
    """Scan serialized JSON/report text against strict privacy regexes."""
    hits: List[Dict[str, str]] = []
    for name, pat in PRIVACY_PATTERNS:
        m = re.search(pat, text)
        if m:
            hits.append({"pattern": name, "match": m.group(0)})
    return hits


def write_json_strict(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON atomically with `allow_nan=False` after checking zero privacy violations."""
    rendered = json.dumps(payload, indent=2, allow_nan=False)
    hits = scan_privacy_violations(rendered)
    if hits:
        raise RuntimeError(f"Privacy violation(s) detected in output JSON: {hits}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(rendered)
    os.replace(tmp, path)


def _spot_verify_part1b_cpu(
    ckpt_path: Path,
    preds_npz: Dict[str, onp.ndarray],
    anat: Dict[str, Any],
    ev_batch: CounterfactualBatch,
    n_verify_seqs: int = 256,
) -> Tuple[float, float]:
    """Verify GPU-TF32 checkpoint predictions against CPU-float32 rollout and frozen weight invariance."""
    up, cfg, _, saved_static = load_multitask_checkpoint(str(ckpt_path))
    assert_rule1_invariants(cfg)
    up_init, st_init, hp, max_lag = init_unified_params(
        cfg, jax.random.PRNGKey(cfg.seed), anat["c_anat"], anat["lengths"], anat["h_lvl"]
    )
    if up.lowrank is not None and up_init.lowrank is not None:
        onp.testing.assert_allclose(
            onp.asarray(up.lowrank.region_embed),
            onp.asarray(up_init.lowrank.region_embed),
            atol=1e-5,
            rtol=1e-5,
        )
    onp.testing.assert_array_equal(
        onp.asarray(up.core.conn_log_mult), onp.asarray(up_init.core.conn_log_mult)
    )
    for k in up.seeg._fields:
        v_a = getattr(up.seeg, k)
        v_b = getattr(up_init.seeg, k)
        if v_a is not None and v_b is not None:
            onp.testing.assert_allclose(onp.asarray(v_a), onp.asarray(v_b), atol=1e-5, rtol=1e-5)

    st_use = st_init._replace(
        W_K=saved_static["W_K"],
        W_V=saved_static["W_V"],
        thal_basis=saved_static.get("thal_basis", st_init.thal_basis),
        strf_alphas=saved_static.get("strf_alphas", st_init.strf_alphas),
    )
    core_mat = _materialize_core_params(
        up,
        hp.n_regions,
        freeze_region_embed=(cfg.region_basis_mode == "harmonic"),
        freeze_conn_mult=cfg.freeze_conn_mult,
        tie_node_bias=cfg.tie_node_bias,
        tie_prec_beta=cfg.tie_prec_beta,
    )
    m1_idx = jnp.asarray([i for i in M1_NODES if i < hp.n_regions] or [0], dtype=jnp.int32)
    win_resp = jnp.asarray(WIN_RESP_CF, dtype=jnp.int32)
    ext_v = onp.asarray(ev_batch.ext[:, :n_verify_seqs], dtype=onp.float32)

    @jax.jit
    def _eval_fn(cm, st, eb):
        with jax.default_matmul_precision("float32"):
            st0 = make_zero_state(eb.shape[1], hp, max_lag)
            _, diag, _, _ = rollout_counterfactual(
                cm, st, st0, eb, hp, return_precision_traces=False
            )
            lg = _probe_logits_from_diag(diag, cm, m1_idx, win_resp)
            return jax.nn.sigmoid(lg)

    p_chunks = []
    for start in range(0, n_verify_seqs, 128):
        p_chunks.append(onp.asarray(_eval_fn(core_mat, st_use, jnp.asarray(ext_v[:, start : start + 128]))))
    v_probs = onp.concatenate(p_chunks, axis=0)
    diff = onp.abs(v_probs - preds_npz["ev_probs"][:n_verify_seqs])
    mean_d, max_d = float(onp.mean(diff)), float(onp.max(diff))
    if mean_d >= 1e-2 or max_d >= 0.15:
        raise RuntimeError(f"CPU-f32 vs GPU-TF32 drift too large for {ckpt_path.name}: {mean_d}/{max_d}")
    return mean_d, max_d


def assemble_stage4a_report(
    part1a_dir: Path,
    part1b_dir: Path,
    out_json: Path,
    stage2e_json: Path = Path(DEFAULT_STAGE2E_JSON),
    stage2d_json: Path = Path(DEFAULT_STAGE2D_JSON),
    stage2d_runs_dir: Optional[Path] = None,
    schaefer_npz: Path = Path(DEFAULT_SCHAEFER_NPZ),
    cpu_verify: bool = True,
) -> Dict[str, Any]:
    """Assemble and validate complete Stage 4A Gate 1 JSON report from Part 1A & Part 1B outputs."""
    t0 = time.perf_counter()
    git_head = "unknown"
    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        pass

    # --- Part 1A Assembly ---
    p1a_runs_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    p1a_summaries: Dict[str, Any] = {}
    for arm_name in PART1A_ARMS:
        runs = []
        for sd in PART1A_SEEDS:
            r_path = part1a_dir / f"{arm_name}_s{sd}_report.json"
            runs.append(json.loads(r_path.read_text()))
        p1a_runs_by_arm[arm_name] = runs
        p1a_summaries[arm_name] = aggregate_part1a_runs(arm_name, runs)

    p1a_paired = compute_part1a_paired_comparisons(p1a_runs_by_arm, ref_arm="jt3_fixa_base_r10")
    s2e_ref = summarize_stage2e_joint3_reference(str(stage2e_json))
    p1a_vs_s2e = compute_part1a_vs_stage2e_comparisons(p1a_runs_by_arm, s2e_ref)

    # --- Part 1B Assembly ---
    anat = load_schaefer100_anatomy(str(schaefer_npz))
    spec = CounterfactualTaskSpec()
    tr_fit = [
        sample_counterfactual_2x2_tuples(
            onp.random.default_rng(10042), n_tuples=1024, dm=64, n_regions=100, spec=spec
        )
    ]
    ev_batch = sample_counterfactual_2x2_tuples(
        onp.random.default_rng(77777), n_tuples=512, dm=64, n_regions=100, spec=spec
    )
    flip_batch = sample_history_flip_pairs(
        onp.random.default_rng(88888), n_pairs=1024, dm=64, n_regions=100, spec=spec
    )
    pp_ev, pl_ev = fit_probe_only_linear(tr_fit, n_regions=100)(ev_batch.ext)
    pp_fl, _ = fit_probe_only_linear(tr_fit, n_regions=100)(flip_batch.ext)
    fp_ev, fl_ev = fit_causal_fir_baseline(tr_fit, n_regions=100)(ev_batch.ext)
    fp_fl, _ = fit_causal_fir_baseline(tr_fit, n_regions=100)(flip_batch.ext)
    bp_ev, bl_ev = fit_bayes_changepoint_baseline(tr_fit, n_regions=100)(ev_batch.ext)
    bp_fl, _ = fit_bayes_changepoint_baseline(tr_fit, n_regions=100)(flip_batch.ext)

    op_ev = onp.asarray(ev_batch.bayes_prob, dtype=onp.float32)
    ol_ev = onp.log(onp.clip(op_ev, 1e-6, 1.0 - 1e-6) / (1.0 - onp.clip(op_ev, 1e-6, 1.0 - 1e-6)))
    op_fl = onp.asarray(flip_batch.bayes_prob, dtype=onp.float32)

    p1b_baselines: Dict[str, Any] = {}
    for bname, (pev, lev, pfl) in (
        ("probe_only_linear", (pp_ev, pl_ev, pp_fl)),
        ("causal_fir", (fp_ev, fl_ev, fp_fl)),
        ("bayes_changepoint_fit", (bp_ev, bl_ev, bp_fl)),
        ("bayes_oracle", (op_ev, ol_ev, op_fl)),
    ):
        sc = score_counterfactual_predictions(pev, lev, ev_batch, probe_probs=pp_ev, fir_probs=fp_ev)
        sc["flip"] = score_flip_pairs(pfl, flip_batch, pp_fl)
        p1b_baselines[bname] = sc

    p1b_prov: Dict[str, Any] = {}
    p1b_scores: Dict[str, List[Dict[str, Any]]] = {}
    p1b_preds: Dict[str, List[Tuple[onp.ndarray, onp.ndarray]]] = {}
    p1b_summaries: Dict[str, Any] = {}

    for arm_name in PART1B_ARMS:
        p1b_scores[arm_name] = []
        p1b_preds[arm_name] = []
        for sd in PART1B_SEEDS:
            tag = f"{arm_name}_s{sd}"
            ckpt_p = part1b_dir / f"{tag}_ckpt.npz"
            preds_p = part1b_dir / f"{tag}_preds.npz"
            man_p = part1b_dir / f"{tag}_manifest.json"
            man = json.loads(man_p.read_text())
            ck_sha = sha256_file(ckpt_p)
            if ck_sha != man["checkpoint_sha256"]:
                raise RuntimeError(f"Checkpoint SHA mismatch for {tag}")
            gpu_npz = dict(onp.load(preds_p, allow_pickle=False))
            mean_d, max_d = (
                _spot_verify_part1b_cpu(ckpt_p, gpu_npz, anat, ev_batch, n_verify_seqs=256)
                if cpu_verify
                else (0.0, 0.0)
            )
            ev_p = onp.asarray(gpu_npz["ev_probs"], dtype=onp.float32)
            ev_l = onp.asarray(gpu_npz["ev_logits"], dtype=onp.float32)
            fl_p = onp.asarray(gpu_npz["flip_probs"], dtype=onp.float32)

            sc = score_counterfactual_predictions(ev_p, ev_l, ev_batch, probe_probs=pp_ev, fir_probs=fp_ev)
            sc["seed"] = int(sd)
            sc["flip"] = score_flip_pairs(fl_p, flip_batch, pp_fl)
            sc["cpu_vs_gpu_mean_prob_diff"] = mean_d
            sc["cpu_vs_gpu_max_prob_diff"] = max_d
            p1b_scores[arm_name].append(sc)
            p1b_preds[arm_name].append((ev_p, ev_l))

            _, _, rep, _ = load_multitask_checkpoint(str(ckpt_p))
            p1b_prov[tag] = {
                "checkpoint_sha256": ck_sha,
                "param_counts": rep["param_counts"],
                "wall_s": rep["wall_s"],
                "step_median_ms": rep["step_median_ms"],
                "peak_vram_mb": rep["peak_vram_mb"],
                "gpu": man["gpu"],
                "remote_jax_version": man["remote_jax_version"],
                "final_train_loss": rep["loss_trace"][-1],
                "cpu_vs_gpu_mean_prob_diff": mean_d,
                "cpu_vs_gpu_max_prob_diff": max_d,
            }
        p1b_summaries[arm_name] = summarize_part1b_arm(p1b_scores[arm_name])

    # Load Stage 2D reference summaries & per-tuple predictions (if runs_dir provided)
    s2d_ref: Dict[str, Any] = {}
    s2d_scores: Dict[str, List[Dict[str, Any]]] = {}
    s2d_preds: Dict[str, List[Tuple[onp.ndarray, onp.ndarray]]] = {}
    if stage2d_json.exists():
        d2 = json.loads(stage2d_json.read_text())
        for ref_arm in ("static_gain", "dual", "none", "static_clamp"):
            if ref_arm in d2.get("arm_summaries", {}):
                rows = d2["per_seed_scores"][ref_arm]
                s2d_scores[ref_arm] = rows
                s2d_ref[ref_arm] = summarize_part1b_arm(rows)
                if f"{ref_arm}_s42" in d2.get("arms_provenance", {}):
                    s2d_ref[ref_arm]["param_counts"] = d2["arms_provenance"][f"{ref_arm}_s42"]["param_counts"]

    if stage2d_runs_dir is not None and stage2d_runs_dir.is_dir():
        for ref_arm in ("static_gain", "dual"):
            s2d_preds[ref_arm] = []
            for sd in PART1B_SEEDS:
                npz_p = stage2d_runs_dir / f"{ref_arm}_s{sd}_preds.npz"
                d_npz = onp.load(npz_p, allow_pickle=False)
                s2d_preds[ref_arm].append(
                    (onp.asarray(d_npz["ev_probs"], dtype=onp.float32), onp.asarray(d_npz["ev_logits"], dtype=onp.float32))
                )

    p1b_paired: Dict[str, Any] = {}
    p1b_paired["cf_static_nrfloor_pulv16_subspace_minus_cf_static_nrfloor_pulv16"] = (
        paired_seed_mean_tuple_bootstrap(
            p1b_preds["cf_static_nrfloor_pulv16_subspace"],
            p1b_preds["cf_static_nrfloor_pulv16"],
            ev_batch,
            pp_ev,
            fp_ev,
            p1b_scores["cf_static_nrfloor_pulv16_subspace"],
            p1b_scores["cf_static_nrfloor_pulv16"],
        )
    )
    for arm_name in PART1B_ARMS:
        for ref_arm in ("static_gain", "dual"):
            cname = f"{arm_name}_minus_stage2d_{ref_arm}"
            if ref_arm in s2d_preds:
                p1b_paired[cname] = paired_seed_mean_tuple_bootstrap(
                    p1b_preds[arm_name],
                    s2d_preds[ref_arm],
                    ev_batch,
                    pp_ev,
                    fp_ev,
                    p1b_scores[arm_name],
                    s2d_scores[ref_arm],
                )
            elif ref_arm in s2d_scores:
                vecs_b = [extract_part1b_metric_vector(e) for e in p1b_scores[arm_name]]
                vecs_a = [extract_part1b_metric_vector(e) for e in s2d_scores[ref_arm]]
                p1b_paired[cname] = {
                    k: seed_paired_t_ci95(
                        [vb[k] - va[k] for vb, va in zip(vecs_b, vecs_a)],
                        lower_is_better=(k.endswith("nll") and not k.endswith("neg_nll")),
                    )
                    for k in vecs_b[0]
                }

    report: Dict[str, Any] = {
        "schema_version": "stage4a_gate1_credit_and_pulvinar_v1",
        "experiment": "stage4a_gate1_credit_assignment_and_pulvinar",
        "provenance": {
            "git_head": git_head,
            "eval_device": "gpu_tf32_spot_verified_cpu_float32" if cpu_verify else "gpu_tf32",
            "numpy_version": onp.__version__,
            "jax_version": jax.__version__,
            "rule1_lock": {
                "precision_mode": "static_gain",
                "b_node_init": -0.35,
                "freeze_conn_mult": True,
                "tie_node_bias": True,
                "tie_prec_beta": True,
            },
            "wall_assembly_s": round(time.perf_counter() - t0, 2),
        },
        "part1a_joint3": {
            "protocol": {
                "tasks": ["ds000116", "ds000148", "ds003500"],
                "n_steps": 600,
                "lr_max": 2.5e-3,
                "batch_size": 16,
                "eval_batch_size": 256,
                "d_model": 64,
                "n_heads": 8,
                "d_k": 16,
                "use_conj_coincidence": True,
                "connectome_mode": "real",
                "seeds": list(PART1A_SEEDS),
                "saddle_escape_rule": "Array-Conjunction AUROC > 0.85",
            },
            "arm_summaries": p1a_summaries,
            "paired_vs_jt3_fixa_base_r10": p1a_paired,
            "paired_vs_stage2e": p1a_vs_s2e,
            "stage2e_reference": s2e_ref,
        },
        "part1b_counterfactual": {
            "protocol": {
                "n_steps": 1100,
                "warmup_steps": 60,
                "lr_max": 3.5e-4,
                "lr_min": 3.5e-5,
                "n_tuples_per_step": 10,
                "eval_tuples": 512,
                "n_flip_pairs": 1024,
                "normalize_grad": False,
                "region_rank": 10,
                "region_basis_mode": "harmonic",
                "seeds": list(PART1B_SEEDS),
                "bootstrap": {
                    "unit": "matched_4cell_tuple_5seed_mean",
                    "n_tuples": 512,
                    "replicates": N_BOOT,
                    "seed": BOOT_SEED,
                    "ci": "paired percentile 95%",
                },
            },
            "spec": spec._asdict(),
            "baselines": p1b_baselines,
            "arms_provenance": p1b_prov,
            "per_seed_scores": p1b_scores,
            "arm_summaries": p1b_summaries,
            "stage2d_reference": s2d_ref,
            "paired_comparisons": p1b_paired,
        },
    }
    write_json_strict(out_json, report)
    return report


def create_clean_source_tar(repo_root: Path, tar_path: Path) -> Path:
    """Create strict whitelist tarball of vbjax Python source + Schaefer-100 connectome only."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    files: List[Path] = []
    for p in sorted((repo_root / "vbjax").glob("*.py")):
        files.append(p)
    app_init = repo_root / "vbjax" / "app" / "__init__.py"
    if app_init.exists():
        files.append(app_init)
    for p in sorted((repo_root / "vbjax" / "app" / "multitask").glob("*.py")):
        files.append(p)
    for rel in (
        "vbjax/app/visual_search/__init__.py",
        "vbjax/app/visual_search/model.py",
        "vbjax/app/visual_search/centres.txt",
        "vbjax/app/visual_search/empirical_bridge.py",
        "vbjax/app/visual_search/schaefer100_connectome.py",
        "vbjax/app/visual_search/schaefer100_hcp.npz",
    ):
        cand = repo_root / rel
        if cand.exists():
            files.append(cand)

    forbidden = (".json", "handoff.md", "ucla_persub", "__pycache__", ".pyc")
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in files:
            arcname = p.relative_to(repo_root).as_posix()
            if any(bad in arcname for bad in forbidden):
                raise RuntimeError(f"Refusing forbidden tar entry: {arcname}")
            tf.add(p, arcname=arcname)
    return tar_path


def _colab_stop_session(colab_bin: str, session_name: str) -> None:
    try:
        subprocess.run(
            [colab_bin, "stop", "-s", session_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pass


def _colab_allocate_and_upload(
    colab_bin: str, session_name: str, tar_path: Path, max_attempts: int = 6
) -> str:
    """Allocate `session_name` trying A100 high-mem -> A100 -> L4 -> T4, and upload source tar."""
    gpu_prefs = (
        ["--gpu", "A100", "--high-mem"],
        ["--gpu", "A100"],
        ["--gpu", "L4"],
        ["--gpu", "T4"],
    )
    _colab_stop_session(colab_bin, session_name)
    chosen_gpu: Optional[str] = None
    for attempt in range(1, max_attempts + 1):
        for gpu_flags in gpu_prefs:
            print(f"[colab] Attempt {attempt}: trying {' '.join(gpu_flags)} for {session_name}...", flush=True)
            try:
                res = subprocess.run(
                    [colab_bin, "new", "-s", session_name, *gpu_flags],
                    timeout=240,
                    check=False,
                )
                rc = res.returncode
            except subprocess.TimeoutExpired:
                print(f"[colab] Timed out waiting for {' '.join(gpu_flags)}; cleaning up...", flush=True)
                rc = 124
            if rc == 0:
                chosen_gpu = " ".join(gpu_flags)
                break
            _colab_stop_session(colab_bin, session_name)
        if chosen_gpu is not None:
            break
        print(f"[colab] Quota busy on attempt {attempt}; sleeping 60s...", flush=True)
        time.sleep(60)
    if chosen_gpu is None:
        raise RuntimeError(f"Could not allocate GPU for {session_name} after {max_attempts} attempts")
    subprocess.run(
        [colab_bin, "upload", "-s", session_name, str(tar_path), "/content/gate1_code.tar.gz"],
        check=True,
        timeout=120,
    )
    return chosen_gpu


def _build_remote_driver_script() -> str:
    return '''import os, shutil, subprocess, sys, tarfile
from pathlib import Path

WORK = Path("/content/gate1_code")
if not (WORK / "vbjax" / "app" / "multitask" / "gate1_credit_pulvinar.py").exists():
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/content/gate1_code.tar.gz") as tf:
        tf.extractall(WORK)

os.chdir(WORK)
sys.path[:0] = [str(WORK)]
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["PYTHONUNBUFFERED"] = "1"

part = os.environ["G1_PART"]
arm = os.environ["G1_ARM"]
seed = os.environ["G1_SEED"]
out_dir = os.environ["G1_REMOTE_OUT"]
cmd = [sys.executable, "-m", "vbjax.app.multitask.gate1_credit_pulvinar"]
if part == "1a":
    cmd.extend([
        "run-part1a-seed",
        "--arm", arm,
        "--seed", seed,
        "--n-steps", os.environ.get("G1_N_STEPS", "600"),
        "--lr-max", os.environ.get("G1_LR_MAX", "2.5e-3"),
        "--batch-size", os.environ.get("G1_BATCH_SIZE", "16"),
        "--eval-batch-size", os.environ.get("G1_EVAL_BATCH_SIZE", "256"),
        "--out-dir", out_dir,
    ])
elif part == "1b":
    cmd.extend([
        "run-part1b-seed",
        "--arm", arm,
        "--seed", seed,
        "--n-steps", os.environ.get("G1_N_STEPS", "1100"),
        "--lr-max", os.environ.get("G1_LR_MAX", "3.5e-4"),
        "--warmup-steps", os.environ.get("G1_WARMUP", "60"),
        "--tuples-per-step", os.environ.get("G1_TUPLES", "10"),
        "--eval-tuples", os.environ.get("G1_EVAL_TUPLES", "512"),
        "--out-dir", out_dir,
    ])
else:
    raise ValueError(f"Unknown G1_PART={part!r}")

proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise subprocess.CalledProcessError(rc, cmd)
'''


def _run_colab_exec_monitored(
    cmd: List[str], log_path: Path, wall_timeout_s: int = 900
) -> int:
    """Run `colab exec` and immediately abort if colab-cli prints a lost connection and hangs."""
    t0 = time.monotonic()
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        while True:
            rc = proc.poll()
            if rc is not None:
                return int(rc)
            if time.monotonic() - t0 > wall_timeout_s:
                proc.kill()
                proc.wait(timeout=10)
                return 124
            try:
                txt = log_path.read_text(errors="ignore")
                if "Connection was lost." in txt:
                    time.sleep(2.0)
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=10)
                    return 125
            except OSError:
                pass
            time.sleep(5.0)


def run_colab_suite(
    repo_root: Path,
    work_dir: Path,
    session_name: str = "c1-credit",
    colab_bin: str = os.path.expanduser("~/.local/bin/colab"),
    parts: Sequence[str] = ("1a", "1b"),
    exec_timeout_s: int = 600,
) -> Tuple[Path, Path]:
    """Execute Part 1A & Part 1B on Colab GPU session `c1-credit`, downloading outputs incrementally."""
    if session_name != "c1-credit":
        raise ValueError(f"Rule 2 restricts session_name to 'c1-credit', got {session_name!r}")
    p1a_dir = work_dir / "part1a"
    p1b_dir = work_dir / "part1b"
    logs_dir = work_dir / "logs"
    for d in (p1a_dir, p1b_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    tar_path = create_clean_source_tar(repo_root, work_dir / "gate1_code.tar.gz")
    driver_path = work_dir / "remote_gate1_driver.py"
    driver_path.write_text(_build_remote_driver_script())

    jobs: List[Tuple[str, str, int, Dict[str, str], Path, Tuple[str, ...]]] = []
    if "1a" in parts:
        for arm in PART1A_ARMS:
            for sd in PART1A_SEEDS:
                tag = f"{arm}_s{sd}"
                jobs.append((
                    "1a", arm, sd,
                    {"G1_PART": "1a", "G1_ARM": arm, "G1_SEED": str(sd), "G1_REMOTE_OUT": "/content/g1_out/1a"},
                    p1a_dir,
                    (f"{tag}_report.json", f"{tag}_ckpt.npz"),
                ))
    if "1b" in parts:
        for arm in PART1B_ARMS:
            for sd in PART1B_SEEDS:
                tag = f"{arm}_s{sd}"
                jobs.append((
                    "1b", arm, sd,
                    {"G1_PART": "1b", "G1_ARM": arm, "G1_SEED": str(sd), "G1_REMOTE_OUT": "/content/g1_out/1b"},
                    p1b_dir,
                    (f"{tag}_ckpt.npz", f"{tag}_preds.npz", f"{tag}_manifest.json"),
                ))

    pending = [j for j in jobs if not all((j[4] / fn).exists() for fn in j[5])]
    if not pending:
        print("[colab] All requested Part 1A/1B artifacts already exist locally; skipping remote runs.", flush=True)
        return p1a_dir, p1b_dir

    try:
        _colab_allocate_and_upload(colab_bin, session_name, tar_path)
        for part, arm, sd, env_map, local_dir, filenames in pending:
            tag = f"{arm}_s{sd}"
            ok = False
            for r_try in range(1, 4):
                print(f"[colab] Running Part {part} {tag} (try {r_try}/3)...", flush=True)
                cmd = [colab_bin, "exec", "-s", session_name, "--timeout", str(exec_timeout_s)]
                for ek, ev in env_map.items():
                    cmd.extend(["--env", f"{ek}={ev}"])
                cmd.extend(["-f", str(driver_path)])
                log_path = logs_dir / f"part{part}_{tag}.log"
                exec_rc = _run_colab_exec_monitored(cmd, log_path, wall_timeout_s=max(1200, exec_timeout_s + 600))
                if exec_rc == 0:
                    dl_ok = True
                    remote_base = env_map["G1_REMOTE_OUT"]
                    for fn in filenames:
                        try:
                            dl = subprocess.run(
                                [colab_bin, "download", "-s", session_name, f"{remote_base}/{fn}", str(local_dir / fn)],
                                timeout=180,
                                check=False,
                            )
                            dl_rc = dl.returncode
                        except subprocess.TimeoutExpired:
                            dl_rc = 124
                        if dl_rc != 0 or not (local_dir / fn).exists():
                            dl_ok = False
                            break
                    if dl_ok:
                        ok = True
                        print(f"[colab] Completed & downloaded Part {part} {tag}", flush=True)
                        break
                print(f"[colab] WARN: Part {part} {tag} failed/disconnected (rc={exec_rc}); reallocating {session_name}...", flush=True)
                for fn in filenames:
                    (local_dir / fn).unlink(missing_ok=True)
                _colab_allocate_and_upload(colab_bin, session_name, tar_path)
            if not ok:
                raise RuntimeError(f"Failed to complete Part {part} {tag} after 3 attempts")
    finally:
        _colab_stop_session(colab_bin, session_name)
    return p1a_dir, p1b_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 4A Gate 1: Credit assignment & Pulvinar hub.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1a = sub.add_parser("run-part1a-seed", help="Run one Part 1A (arm, seed) joint-3 task job.")
    p1a.add_argument("--arm", required=True, choices=tuple(PART1A_ARMS))
    p1a.add_argument("--seed", type=int, required=True)
    p1a.add_argument("--n-steps", type=int, default=600)
    p1a.add_argument("--lr-max", type=float, default=2.5e-3)
    p1a.add_argument("--batch-size", type=int, default=16)
    p1a.add_argument("--eval-batch-size", type=int, default=256)
    p1a.add_argument("--schaefer-npz", default=DEFAULT_SCHAEFER_NPZ)
    p1a.add_argument("--out-dir", required=True)

    p1b = sub.add_parser("run-part1b-seed", help="Run one Part 1B (arm, seed) counterfactual job.")
    p1b.add_argument("--arm", required=True, choices=tuple(PART1B_ARMS))
    p1b.add_argument("--seed", type=int, required=True)
    p1b.add_argument("--n-steps", type=int, default=1100)
    p1b.add_argument("--lr-max", type=float, default=3.5e-4)
    p1b.add_argument("--warmup-steps", type=int, default=60)
    p1b.add_argument("--tuples-per-step", type=int, default=10)
    p1b.add_argument("--eval-tuples", type=int, default=512)
    p1b.add_argument("--schaefer-npz", default=DEFAULT_SCHAEFER_NPZ)
    p1b.add_argument("--out-dir", required=True)

    asm = sub.add_parser("assemble", help="Verify and assemble final Stage 4A JSON report.")
    asm.add_argument("--part1a-dir", required=True)
    asm.add_argument("--part1b-dir", required=True)
    asm.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    asm.add_argument("--stage2e-json", default=DEFAULT_STAGE2E_JSON)
    asm.add_argument("--stage2d-json", default=DEFAULT_STAGE2D_JSON)
    asm.add_argument("--stage2d-runs-dir", default=None)
    asm.add_argument("--schaefer-npz", default=DEFAULT_SCHAEFER_NPZ)
    asm.add_argument("--skip-cpu-verify", action="store_true")

    clb = sub.add_parser("colab-run", help="Run Part 1A/1B on Colab session c1-credit and assemble JSON.")
    clb.add_argument("--work-dir", required=True)
    clb.add_argument("--parts", nargs="+", default=["1a", "1b"], choices=["1a", "1b"])
    clb.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    clb.add_argument("--stage2e-json", default=DEFAULT_STAGE2E_JSON)
    clb.add_argument("--stage2d-json", default=DEFAULT_STAGE2D_JSON)
    clb.add_argument("--stage2d-runs-dir", default=None)
    clb.add_argument("--schaefer-npz", default=DEFAULT_SCHAEFER_NPZ)
    clb.add_argument("--skip-assemble", action="store_true")
    clb.add_argument("--skip-cpu-verify", action="store_true")

    args = ap.parse_args()
    if args.cmd == "run-part1a-seed":
        anat = load_schaefer100_anatomy(args.schaefer_npz)
        cfg = make_part1a_config(
            args.arm,
            n_steps=args.n_steps,
            lr_max=args.lr_max,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        up, static, _, _, rep = train_joint3_arm_seed(
            cfg, anat, arm_name=args.arm, eval_batch_size=args.eval_batch_size, verbose=True
        )
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{args.arm}_s{args.seed}"
        save_multitask_checkpoint(str(out_dir / f"{tag}_ckpt.npz"), up, cfg, rep, static=static)
        (out_dir / f"{tag}_report.json").write_text(json.dumps(rep, indent=2, allow_nan=False))
        print(
            f"PART1A_DONE {tag} | wall={rep['wall_s']}s | "
            f"ov={rep['ds003500_eval']['overall_auroc']:.4f} | "
            f"AC={rep['ds003500_eval']['subconditions']['Array-Conjunction']:.4f} | "
            f"116={rep['ds000116_beh_auroc']:.4f} | "
            f"148={rep['ds000148_beh_auroc']:.4f} (tl={rep['ds000148_tgt_vs_lure_auroc']:.4f})",
            flush=True,
        )
    elif args.cmd == "run-part1b-seed":
        anat = load_schaefer100_anatomy(args.schaefer_npz)
        cfg = make_part1b_config(
            args.arm,
            n_steps=args.n_steps,
            lr_max=args.lr_max,
            warmup_steps=args.warmup_steps,
            seed=args.seed,
        )
        man = run_part1b_arm_seed(
            cfg,
            anat,
            arm_name=args.arm,
            out_dir=Path(args.out_dir),
            n_tuples_per_step=args.tuples_per_step,
            eval_tuples=args.eval_tuples,
            verbose=True,
        )
        print(f"PART1B_DONE {man['tag']} | wall={man['wall_s']}s", flush=True)
    elif args.cmd == "assemble":
        rep = assemble_stage4a_report(
            part1a_dir=Path(args.part1a_dir),
            part1b_dir=Path(args.part1b_dir),
            out_json=Path(args.out_json),
            stage2e_json=Path(args.stage2e_json),
            stage2d_json=Path(args.stage2d_json),
            stage2d_runs_dir=Path(args.stage2d_runs_dir) if args.stage2d_runs_dir else None,
            schaefer_npz=Path(args.schaefer_npz),
            cpu_verify=not args.skip_cpu_verify,
        )
        print(f"ASSEMBLED {args.out_json} cleanly (0 privacy hits, allow_nan=False)", flush=True)
        for arm_name, s in rep["part1a_joint3"]["arm_summaries"].items():
            print(
                f"  1A {arm_name:28s} | AC={s['subconditions']['Array-Conjunction']['mean']:.4f} | "
                f"esc={s['saddle_escape_count']}/{s['n_seeds']} | 148={s['ds000148_beh_auroc']['mean']:.4f}",
                flush=True,
            )
        for arm_name, s in rep["part1b_counterfactual"]["arm_summaries"].items():
            print(
                f"  1B {arm_name:34s} | NLL={s['mean_nll']['mean']:.4f} | "
                f"Acc={s['mean_acc']['mean']:.4f} | col={s['saddle_collapse_count']}/{s['n_seeds']}",
                flush=True,
            )
    elif args.cmd == "colab-run":
        repo_root = Path.cwd()
        p1a_dir, p1b_dir = run_colab_suite(
            repo_root=repo_root,
            work_dir=Path(args.work_dir),
            session_name="c1-credit",
            parts=args.parts,
        )
        if not args.skip_assemble and set(args.parts) == {"1a", "1b"}:
            assemble_stage4a_report(
                part1a_dir=p1a_dir,
                part1b_dir=p1b_dir,
                out_json=Path(args.out_json),
                stage2e_json=Path(args.stage2e_json),
                stage2d_json=Path(args.stage2d_json),
                stage2d_runs_dir=Path(args.stage2d_runs_dir) if args.stage2d_runs_dir else None,
                schaefer_npz=Path(args.schaefer_npz),
                cpu_verify=not args.skip_cpu_verify,
            )


if __name__ == "__main__":
    main()
