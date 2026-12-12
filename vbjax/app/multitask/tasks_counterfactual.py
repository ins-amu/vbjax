"""Matched 2x2 Sensory Dispersion x Associative Rule Volatility counterfactual benchmark.

Constructs shortcut-free counterfactual trial-pair sequences on Schaefer-100
(`d_model=64, n_heads=8, d_k=16`) entering strictly through canonical sensory
and associative cortical nodes (`V1_NODES`, `PFC_NODES`) and read out from
`M1_NODES` channel 0:

- Factor 1 — Sensory Dispersion (`low_disp` vs `high_disp` in V1):
  Context trials present either a single repeated orthogonal V1 item (`low_disp`,
  low synaptic dispersion `m_disp`, high sensory precision) or 6 equiprobable
  orthogonal V1 items of equal L2 energy (`high_disp`, high `m_disp`, low
  sensory precision).
- Factor 2 — Associative Rule Volatility (`stable` vs `volatile` in PFC):
  Context trials hold either a consistent tonic S-R rule mapping across all
  6 trials (`stable`, high slow-head `u_strength`) before an unexpected probe
  reversal/conflict cue (high `rel_surprise`), or switch rules every 1-2 trials
  of equal L2 energy (`volatile`, low `u_strength`) before the identical probe.

Strict Counterfactual Invariance:
  Within every 4-cell matched tuple `(low_disp_stable, low_disp_volatile,
  high_disp_stable, high_disp_volatile)`, the probe-window external drive
  `ext[T_PROBE_CF:]`, target motor label `lbl`, and total context-window L2
  energy `||ext[:T_PROBE_CF]||_2` are identical (probe vectors bitwise equal).
  Zero single-frame probe-only shortcut: `ext[T_PROBE_CF:]` alone yields
  `AUROC == 0.50` (and exact 0.50 accuracy on history-flip twins).
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as onp
from scipy.optimize import minimize

from vbjax.app.multitask.trainer import (
    M1_NODES,
    PFC_NODES,
    V1_NODES,
    LowRankRegionParams,
    MultiTaskTrainerConfig,
    UnifiedParams,
    _adamw_init,
    _adamw_step,
    _compute_auroc_np,
    _materialize_core_params,
    count_trainable_params,
    init_unified_params,
)
from vbjax.multitask_ct_mhsa import (
    MultiTaskCTMHSAHyperparameters,
    MultiTaskParams,
    MultiTaskState,
    MultiTaskStatic,
    StepDiagnostics,
    lateral_inhibit_normalize,
    make_zero_state,
    naka_rushton_n2,
    rollout_multitask,
    soft_rect_tanh,
    synaptic_uncertainty_stats,
)

CELL_NAMES: Tuple[str, ...] = (
    "low_disp_stable",
    "low_disp_volatile",
    "high_disp_stable",
    "high_disp_volatile",
)

# 40 Hz (dt = 25 ms) trial geometry
T_CUE_CF = 8
N_CTX_CF = 6
T_TRIAL_CF = 8
T_ON_CTX_CF = 3
T_PROBE_CF = T_CUE_CF + N_CTX_CF * T_TRIAL_CF  # 56
T_PROBE_TRIAL_CF = 14
T_ON_PROBE_CF = 6
WIN_RESP_CF: Tuple[int, ...] = tuple(range(T_PROBE_CF + 5, T_PROBE_CF + 12))  # 61..67 (125-300 ms)
T_SEQ_CF = T_PROBE_CF + T_PROBE_TRIAL_CF  # 70

_DWELL_PATTERNS: Tuple[Tuple[int, ...], ...] = (
    (1, 1, 1, 1, 1, 1),
    (1, 2, 1, 2),
    (2, 1, 2, 1),
    (1, 1, 2, 1, 1),
    (2, 1, 1, 2),
)


class CounterfactualTaskSpec(NamedTuple):
    p_ctx: float = 0.64
    q_sens_low: float = 0.98
    q_sens_high: float = 0.58
    q_rule_stable: float = 0.98
    q_rule_volatile: float = 0.60
    amp_v_ctx: float = 1.2
    amp_v_probe: float = 2.6
    amp_pfc_rule: float = 1.8
    amp_pfc_prior: float = 0.40
    amp_pfc_probe: float = 0.70


class CounterfactualBatch(NamedTuple):
    ext: onp.ndarray        # (T_SEQ_CF, B, n_regions, dm) float32 on host until batched to GPU
    lbl: onp.ndarray        # (B,) float32 in {0.0, 1.0}
    cell_id: onp.ndarray    # (B,) int32 in {0, 1, 2, 3}
    tuple_id: onp.ndarray   # (B,) int32
    disp_id: onp.ndarray    # (B,) int32 (0=low_disp, 1=high_disp)
    vol_id: onp.ndarray     # (B,) int32 (0=stable, 1=volatile)
    z_prior: onp.ndarray    # (B,) float32 in {0.0, 1.0}
    r_ctx: onp.ndarray      # (B,) float32 in {-1.0, +1.0}
    s_probe: onp.ndarray    # (B,) float32 in {0.0, 1.0}
    bayes_prob: onp.ndarray # (B,) float32


def _make_cf_banks(dm: int, spec: CounterfactualTaskSpec = CounterfactualTaskSpec()) -> Dict[str, onp.ndarray]:
    """Build disjoint channel banks (ch 0 strictly reserved for M1 motor readout)."""
    if dm < 32:
        raise ValueError(f"Counterfactual benchmark requires d_model >= 32, got {dm}")

    v_probe = onp.zeros((2, dm), dtype=onp.float32)
    v_probe[0, [1, 2]] = 1.0 / onp.sqrt(2.0) * spec.amp_v_probe
    v_probe[1, [3, 4]] = 1.0 / onp.sqrt(2.0) * spec.amp_v_probe

    v_ctx = onp.zeros((6, dm), dtype=onp.float32)
    pol_vecs = onp.zeros((2, dm), dtype=onp.float32)  # index 0: R=-1, index 1: R=+1
    sub_vecs = onp.zeros((6, dm), dtype=onp.float32)
    z_vecs = onp.zeros((2, dm), dtype=onp.float32)
    r_probe = onp.zeros((dm,), dtype=onp.float32)

    if dm >= 56:
        for k in range(6):
            v_ctx[k, 5 + 4 * k : 5 + 4 * (k + 1)] = 0.5 * spec.amp_v_ctx
        pol_vecs[0, [31, 32]] = 1.0
        pol_vecs[1, [29, 30]] = 1.0
        for k in range(6):
            sub_vecs[k, 33 + 2 * k : 33 + 2 * (k + 1)] = 1.0
        z_vecs[0, [46, 47]] = 1.0 / onp.sqrt(2.0) * spec.amp_pfc_prior
        z_vecs[1, [48, 49]] = 1.0 / onp.sqrt(2.0) * spec.amp_pfc_prior
        r_probe[52:56] = 0.5 * spec.amp_pfc_probe
    else:
        for k in range(6):
            v_ctx[k, 5 + 2 * k : 5 + 2 * (k + 1)] = 1.0 / onp.sqrt(2.0) * spec.amp_v_ctx
        pol_vecs[0, [19, 20]] = 1.0
        pol_vecs[1, [17, 18]] = 1.0
        for k in range(6):
            sub_vecs[k, 21 + k] = 1.0
        z_vecs[0, 27] = spec.amp_pfc_prior
        z_vecs[1, 28] = spec.amp_pfc_prior
        r_probe[29:31] = 1.0 / onp.sqrt(2.0) * spec.amp_pfc_probe

    rules = onp.zeros((2, 6, dm), dtype=onp.float32)
    for p_idx in range(2):
        for s_idx in range(6):
            vec = pol_vecs[p_idx] + sub_vecs[s_idx]
            rules[p_idx, s_idx] = vec * (spec.amp_pfc_rule / (float(onp.linalg.norm(vec)) + 1e-8))

    return {
        "v_probe": v_probe,
        "v_ctx": v_ctx,
        "rules": rules,
        "z_vecs": z_vecs,
        "r_probe": r_probe,
    }


def _effective_sensory_fidelity(
    disp_id: onp.ndarray | int,
    vol_id: onp.ndarray | int,
    spec: CounterfactualTaskSpec = CounterfactualTaskSpec(),
) -> onp.ndarray:
    qs = onp.where(onp.asarray(disp_id) == 0, spec.q_sens_low, spec.q_sens_high)
    qr = onp.where(onp.asarray(vol_id) == 0, spec.q_rule_stable, spec.q_rule_volatile)
    return qr * qs + (1.0 - qr) * (1.0 - qs)


def bayes_optimal_posterior(
    z_prior: onp.ndarray,
    r_ctx: onp.ndarray,
    s_probe: onp.ndarray,
    disp_id: onp.ndarray,
    vol_id: onp.ndarray,
    spec: CounterfactualTaskSpec = CounterfactualTaskSpec(),
) -> Tuple[onp.ndarray, onp.ndarray]:
    """Exact Bayesian posterior P(y_true = 1 | seq) and log-odds logit."""
    p_eff = _effective_sensory_fidelity(disp_id, vol_id, spec=spec)
    l_ctx = float(onp.log(spec.p_ctx / (1.0 - spec.p_ctx)))
    l_sens = onp.log(p_eff / (1.0 - p_eff))
    e_ctx = 2.0 * onp.asarray(z_prior, dtype=onp.float64) - 1.0
    e_sens = (-onp.asarray(r_ctx, dtype=onp.float64)) * (2.0 * onp.asarray(s_probe, dtype=onp.float64) - 1.0)
    logit = l_ctx * e_ctx + l_sens * e_sens
    prob = 1.0 / (1.0 + onp.exp(-onp.clip(logit, -30.0, 30.0)))
    return prob.astype(onp.float32), logit.astype(onp.float32)


def _build_volatile_schedule(
    rng: onp.random.Generator,
    r_ctx: int,
    dwell: Sequence[int],
) -> List[Tuple[int, int]]:
    """Build 1-2 trial rule switching schedule of total length N_CTX_CF ending on polarity r_ctx."""
    segs: List[Tuple[int, int, int]] = []
    cur_pol = int(r_ctx)
    cur_sub = int(rng.integers(0, 6))
    for d_len in reversed(dwell):
        segs.append((int(d_len), cur_pol, cur_sub))
        cur_pol = -cur_pol
        cur_sub = (cur_sub + int(rng.integers(1, 6))) % 6
    sched: List[Tuple[int, int]] = []
    for d_len, pol, sub in reversed(segs):
        sched.extend([(pol, sub)] * d_len)
    if len(sched) != N_CTX_CF:
        raise AssertionError(f"Schedule length {len(sched)} != {N_CTX_CF}")
    return sched


def _populate_sequence(
    ext: onp.ndarray,
    seq_idx: int,
    banks: Dict[str, onp.ndarray],
    v1_nodes: Sequence[int],
    pfc_nodes: Sequence[int],
    disp_id: int,
    v_perm: onp.ndarray,
    v_k0: int,
    sched: Sequence[Tuple[int, int]],
    z_prior: int,
    s_probe: int,
) -> None:
    v_ctx = banks["v_ctx"]
    rules = banks["rules"]
    z_vec = banks["z_vecs"][z_prior]
    v_probe = banks["v_probe"][s_probe]
    r_probe = banks["r_probe"]

    for j in range(N_CTX_CF):
        t0 = T_CUE_CF + j * T_TRIAL_CF
        v_j = v_ctx[int(v_perm[j])] if disp_id == 1 else v_ctx[v_k0]
        pol_j, sub_j = sched[j]
        p_idx = 1 if pol_j > 0 else 0
        r_j = rules[p_idx, sub_j]
        for vn in v1_nodes:
            ext[t0 : t0 + T_ON_CTX_CF, seq_idx, vn, :] += v_j
        for pn in pfc_nodes:
            ext[t0 : t0 + T_TRIAL_CF, seq_idx, pn, :] += r_j
            ext[t0 : t0 + T_ON_CTX_CF, seq_idx, pn, :] += z_vec

    for vn in v1_nodes:
        ext[T_PROBE_CF : T_PROBE_CF + T_ON_PROBE_CF, seq_idx, vn, :] += v_probe
    for pn in pfc_nodes:
        # Probe reversal/conflict cue over first 4 steps so PFC surprise triggers as V1 arrives
        ext[T_PROBE_CF : T_PROBE_CF + 4, seq_idx, pn, :] += r_probe


def sample_counterfactual_2x2_tuples(
    rng: onp.random.Generator,
    n_tuples: int,
    dm: int = 64,
    n_regions: int = 100,
    spec: CounterfactualTaskSpec = CounterfactualTaskSpec(),
) -> CounterfactualBatch:
    """Sample `n_tuples` matched 4-cell counterfactual tuples (batch size `4 * n_tuples`).

    Across all 4 cells (`low_disp_stable`, `low_disp_volatile`, `high_disp_stable`,
    `high_disp_volatile`) within every tuple `t`:
    - `ext[T_PROBE_CF:]` is bitwise identical
    - `lbl` is identical
    - Context-window L2 energy `||ext[:T_PROBE_CF]||_2` is identical
    """
    banks = _make_cf_banks(dm, spec=spec)
    v1_nodes = [i for i in V1_NODES if i < n_regions] or [0]
    pfc_nodes = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]

    B = 4 * int(n_tuples)
    ext = onp.zeros((T_SEQ_CF, B, n_regions, dm), dtype=onp.float32)
    lbl = onp.zeros((B,), dtype=onp.float32)
    cell_id = onp.zeros((B,), dtype=onp.int32)
    tuple_id = onp.zeros((B,), dtype=onp.int32)
    disp_id = onp.zeros((B,), dtype=onp.int32)
    vol_id = onp.zeros((B,), dtype=onp.int32)
    z_prior_arr = onp.zeros((B,), dtype=onp.float32)
    r_ctx_arr = onp.zeros((B,), dtype=onp.float32)
    s_probe_arr = onp.zeros((B,), dtype=onp.float32)

    for t_idx in range(n_tuples):
        y_true = int(rng.integers(0, 2))
        s_probe = int(rng.integers(0, 2))
        s_match = 1 if s_probe == y_true else -1
        v_k0 = int(rng.integers(0, 6))
        v_perm = rng.permutation(6)
        dwell = _DWELL_PATTERNS[int(rng.integers(0, len(_DWELL_PATTERNS)))]

        for c_id in range(4):
            b = 4 * t_idx + c_id
            d_id = c_id // 2
            v_id = c_id % 2
            p_eff = float(_effective_sensory_fidelity(d_id, v_id, spec=spec))
            z_p = y_true if (rng.random() < spec.p_ctx) else (1 - y_true)
            r_ctx = -s_match if (rng.random() < p_eff) else s_match
            if v_id == 0:
                sub0 = int(rng.integers(0, 6))
                sched = [(r_ctx, sub0)] * N_CTX_CF
            else:
                sched = _build_volatile_schedule(rng, r_ctx, dwell)

            _populate_sequence(
                ext, b, banks, v1_nodes, pfc_nodes, d_id, v_perm, v_k0, sched, z_p, s_probe
            )
            lbl[b] = float(y_true)
            cell_id[b] = c_id
            tuple_id[b] = t_idx
            disp_id[b] = d_id
            vol_id[b] = v_id
            z_prior_arr[b] = float(z_p)
            r_ctx_arr[b] = float(r_ctx)
            s_probe_arr[b] = float(s_probe)

    bayes_p, _ = bayes_optimal_posterior(
        z_prior_arr, r_ctx_arr, s_probe_arr, disp_id, vol_id, spec=spec
    )
    return CounterfactualBatch(
        ext=ext,
        lbl=lbl,
        cell_id=cell_id,
        tuple_id=tuple_id,
        disp_id=disp_id,
        vol_id=vol_id,
        z_prior=z_prior_arr,
        r_ctx=r_ctx_arr,
        s_probe=s_probe_arr,
        bayes_prob=bayes_p,
    )


def sample_history_flip_pairs(
    rng: onp.random.Generator,
    n_pairs: int,
    dm: int = 64,
    n_regions: int = 100,
    spec: CounterfactualTaskSpec = CounterfactualTaskSpec(),
) -> CounterfactualBatch:
    """Sample paired counterfactuals `(2*p, 2*p+1)` where optimal label flips purely with history.

    Within each pair `(seq_0, seq_1)`:
    - Same `(disp_id, vol_id)` cell, same `s_probe`, bitwise-identical `ext[T_PROBE_CF:]`
    - Equal context L2 energy `||ext[:T_PROBE_CF]||_2`
    - `z_prior` and `r_ctx` both flip polarity between `seq_0` and `seq_1`, so the
      Bayes-optimal label flips (`lbl_0 = 0`, `lbl_1 = 1` or vice versa).
    """
    banks = _make_cf_banks(dm, spec=spec)
    v1_nodes = [i for i in V1_NODES if i < n_regions] or [0]
    pfc_nodes = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]

    B = 2 * int(n_pairs)
    ext = onp.zeros((T_SEQ_CF, B, n_regions, dm), dtype=onp.float32)
    lbl = onp.zeros((B,), dtype=onp.float32)
    cell_id = onp.zeros((B,), dtype=onp.int32)
    tuple_id = onp.zeros((B,), dtype=onp.int32)
    disp_id = onp.zeros((B,), dtype=onp.int32)
    vol_id = onp.zeros((B,), dtype=onp.int32)
    z_prior_arr = onp.zeros((B,), dtype=onp.float32)
    r_ctx_arr = onp.zeros((B,), dtype=onp.float32)
    s_probe_arr = onp.zeros((B,), dtype=onp.float32)

    for p_idx in range(n_pairs):
        c_id = p_idx % 4
        d_id = c_id // 2
        v_id = c_id % 2
        s_probe = int(rng.integers(0, 2))
        y0 = int(rng.integers(0, 2))
        y1 = 1 - y0
        p_eff = float(_effective_sensory_fidelity(d_id, v_id, spec=spec))
        s_match0 = 1 if s_probe == y0 else -1
        z0 = y0 if (rng.random() < spec.p_ctx) else (1 - y0)
        r0 = -s_match0 if (rng.random() < p_eff) else s_match0
        # Counterfactual twin flips both prior and rule polarity -> exact flipped Bayes posterior!
        z1 = 1 - z0
        r1 = -r0

        v_k0 = int(rng.integers(0, 6))
        v_perm = rng.permutation(6)
        dwell = _DWELL_PATTERNS[int(rng.integers(0, len(_DWELL_PATTERNS)))]
        sub0 = int(rng.integers(0, 6))
        if v_id == 0:
            sched0 = [(r0, sub0)] * N_CTX_CF
            sched1 = [(r1, sub0)] * N_CTX_CF
        else:
            sched0 = _build_volatile_schedule(rng, r0, dwell)
            sched1 = [(-pol, sub) for (pol, sub) in sched0]

        for twin, (y_val, z_val, r_val, sch) in enumerate(
            ((y0, z0, r0, sched0), (y1, z1, r1, sched1))
        ):
            b = 2 * p_idx + twin
            _populate_sequence(
                ext, b, banks, v1_nodes, pfc_nodes, d_id, v_perm, v_k0, sch, z_val, s_probe
            )
            lbl[b] = float(y_val)
            cell_id[b] = c_id
            tuple_id[b] = p_idx
            disp_id[b] = d_id
            vol_id[b] = v_id
            z_prior_arr[b] = float(z_val)
            r_ctx_arr[b] = float(r_val)
            s_probe_arr[b] = float(s_probe)

    bayes_p, _ = bayes_optimal_posterior(
        z_prior_arr, r_ctx_arr, s_probe_arr, disp_id, vol_id, spec=spec
    )
    return CounterfactualBatch(
        ext=ext,
        lbl=lbl,
        cell_id=cell_id,
        tuple_id=tuple_id,
        disp_id=disp_id,
        vol_id=vol_id,
        z_prior=z_prior_arr,
        r_ctx=r_ctx_arr,
        s_probe=s_probe_arr,
        bayes_prob=bayes_p,
    )


def _fit_logistic_l2(x: onp.ndarray, y: onp.ndarray, reg: float = 1e-2) -> Tuple[onp.ndarray, float]:
    """Fit L2-regularized binary logistic regression `(w, b)` via L-BFGS-B."""
    x64 = onp.asarray(x, dtype=onp.float64)
    y64 = onp.asarray(y, dtype=onp.float64)
    n, d = x64.shape
    theta0 = onp.zeros((d + 1,), dtype=onp.float64)

    def obj(th: onp.ndarray) -> Tuple[float, onp.ndarray]:
        w, b = th[:-1], th[-1]
        z = x64 @ w + b
        # Stable BCE
        loss = float(onp.mean(onp.maximum(z, 0.0) - z * y64 + onp.logaddexp(0.0, -onp.abs(z))))
        loss += 0.5 * reg * float(onp.sum(w * w))
        p = 1.0 / (1.0 + onp.exp(-onp.clip(z, -30.0, 30.0)))
        diff = (p - y64) / float(n)
        gw = x64.T @ diff + reg * w
        gb = float(onp.sum(diff))
        return loss, onp.concatenate([gw, [gb]])

    res = minimize(obj, theta0, jac=True, method="L-BFGS-B")
    return res.x[:-1].astype(onp.float32), float(res.x[-1])


def _predict_logistic(x: onp.ndarray, w: onp.ndarray, b: float) -> Tuple[onp.ndarray, onp.ndarray]:
    logits = onp.asarray(x, dtype=onp.float64) @ onp.asarray(w, dtype=onp.float64) + float(b)
    probs = 1.0 / (1.0 + onp.exp(-onp.clip(logits, -30.0, 30.0)))
    return probs.astype(onp.float32), logits.astype(onp.float32)


def _extract_probe_features(ext: jax.Array | onp.ndarray, n_regions: int = 100) -> onp.ndarray:
    ext_np = onp.asarray(ext, dtype=onp.float32)
    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    pfc = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]
    pr_v1 = ext_np[T_PROBE_CF : T_PROBE_CF + T_ON_PROBE_CF, :, v1, :].mean(axis=2)  # (T_on, B, dm)
    pr_pfc = ext_np[T_PROBE_CF : T_PROBE_CF + T_ON_PROBE_CF, :, pfc, :].mean(axis=2)
    feat = onp.concatenate([onp.swapaxes(pr_v1, 0, 1), onp.swapaxes(pr_pfc, 0, 1)], axis=-1)
    return feat.reshape(feat.shape[0], -1)


def _extract_causal_fir_features(ext: jax.Array | onp.ndarray, n_regions: int = 100) -> onp.ndarray:
    ext_np = onp.asarray(ext, dtype=onp.float32)
    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    pfc = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]
    t_end = T_PROBE_CF + T_ON_PROBE_CF
    v1_seq = onp.swapaxes(ext_np[:t_end, :, v1, :].mean(axis=2), 0, 1)   # (B, T, dm)
    pfc_seq = onp.swapaxes(ext_np[:t_end, :, pfc, :].mean(axis=2), 0, 1) # (B, T, dm)
    return onp.concatenate([v1_seq, pfc_seq], axis=-1).reshape(v1_seq.shape[0], -1)


def fit_probe_only_linear(
    train_batches: Sequence[CounterfactualBatch],
    n_regions: int = 100,
    reg: float = 1e-2,
) -> Callable[[jax.Array | onp.ndarray], Tuple[onp.ndarray, onp.ndarray]]:
    """Fit linear logistic classifier on probe-window `ext[T_PROBE_CF:]` alone."""
    xs = onp.concatenate([_extract_probe_features(b.ext, n_regions) for b in train_batches], axis=0)
    ys = onp.concatenate([onp.asarray(b.lbl) for b in train_batches], axis=0)
    w, bias = _fit_logistic_l2(xs, ys, reg=reg)
    return lambda ext: _predict_logistic(_extract_probe_features(ext, n_regions), w, bias)


def fit_causal_fir_baseline(
    train_batches: Sequence[CounterfactualBatch],
    n_regions: int = 100,
    reg: float = 1e-2,
) -> Callable[[jax.Array | onp.ndarray], Tuple[onp.ndarray, onp.ndarray]]:
    """Fit linear causal FIR logistic baseline across V1+PFC external drive history."""
    xs = onp.concatenate([_extract_causal_fir_features(b.ext, n_regions) for b in train_batches], axis=0)
    ys = onp.concatenate([onp.asarray(b.lbl) for b in train_batches], axis=0)
    w, bias = _fit_logistic_l2(xs, ys, reg=reg)
    return lambda ext: _predict_logistic(_extract_causal_fir_features(ext, n_regions), w, bias)


def _extract_observable_regime_features(
    ext: jax.Array | onp.ndarray,
    n_regions: int = 100,
) -> Dict[str, onp.ndarray]:
    """Infer sensory dispersion, rule volatility, prior, rule, and probe solely from raw `ext`."""
    ext_np = onp.asarray(ext, dtype=onp.float32)
    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    pfc = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]
    B = ext_np.shape[1]
    dm = ext_np.shape[3]

    v1_ctx = onp.zeros((B, N_CTX_CF, dm), dtype=onp.float32)
    pfc_rule_ctx = onp.zeros((B, N_CTX_CF, dm), dtype=onp.float32)
    pfc_prior_pulse = onp.zeros((B, N_CTX_CF, dm), dtype=onp.float32)
    for j in range(N_CTX_CF):
        t0 = T_CUE_CF + j * T_TRIAL_CF
        v1_ctx[:, j] = ext_np[t0 : t0 + T_ON_CTX_CF, :, v1, :].mean(axis=(0, 2))
        # Second half of each trial isolates tonic rule from transient z_prior pulse
        rule_late = ext_np[t0 + T_ON_CTX_CF : t0 + T_TRIAL_CF, :, pfc, :].mean(axis=(0, 2))
        pfc_rule_ctx[:, j] = rule_late
        pfc_prior_pulse[:, j] = ext_np[t0 : t0 + T_ON_CTX_CF, :, pfc, :].mean(axis=(0, 2)) - rule_late

    # 1. Observable V1 dispersion: 1 - mean off-diagonal cosine similarity across context trials
    v_n = v1_ctx / (onp.linalg.norm(v1_ctx, axis=-1, keepdims=True) + 1e-8)
    gram_v = onp.einsum("bjd,bkd->bjk", v_n, v_n)
    off_mask = ~onp.eye(N_CTX_CF, dtype=bool)
    disp_score = 1.0 - gram_v[:, off_mask].mean(axis=1)  # ~0.0 for low_disp, ~1.0 for high_disp

    # 2. Observable PFC volatility: empirical switch count across consecutive trials
    r_n = pfc_rule_ctx / (onp.linalg.norm(pfc_rule_ctx, axis=-1, keepdims=True) + 1e-8)
    adj_cos = onp.sum(r_n[:, :-1] * r_n[:, 1:], axis=-1)
    n_switches = onp.sum(adj_cos < 0.85, axis=1).astype(onp.float32)
    vol_score = n_switches / float(N_CTX_CF - 1)  # 0.0 for stable, >= 0.6 for volatile

    # 3. Observable context prior vector (mean over 6 trials), final rule vector, and V1 probe vector
    z_vec_obs = pfc_prior_pulse.mean(axis=1)
    r_last_obs = pfc_rule_ctx[:, -1]
    s_probe_obs = ext_np[T_PROBE_CF : T_PROBE_CF + T_ON_PROBE_CF, :, v1, :].mean(axis=(0, 2))
    return {
        "disp_hat": (disp_score > 0.5).astype(onp.int32),
        "vol_hat": (vol_score > 0.25).astype(onp.int32),
        "z_vec_obs": z_vec_obs,
        "r_last_obs": r_last_obs,
        "s_probe_obs": s_probe_obs,
        "disp_score": disp_score,
        "vol_score": vol_score,
    }


def fit_bayes_changepoint_baseline(
    train_batches: Sequence[CounterfactualBatch],
    n_regions: int = 100,
    reg: float = 1e-3,
) -> Callable[[jax.Array | onp.ndarray], Tuple[onp.ndarray, onp.ndarray]]:
    """Fit non-neural Bayesian change-point + dispersion observer purely on raw `ext` training batches."""
    feats = [_extract_observable_regime_features(b.ext, n_regions) for b in train_batches]
    disp_h = onp.concatenate([f["disp_hat"] for f in feats], axis=0)
    vol_h = onp.concatenate([f["vol_hat"] for f in feats], axis=0)
    z_obs = onp.concatenate([f["z_vec_obs"] for f in feats], axis=0)
    r_obs = onp.concatenate([f["r_last_obs"] for f in feats], axis=0)
    s_obs = onp.concatenate([f["s_probe_obs"] for f in feats], axis=0)
    ys = onp.concatenate([onp.asarray(b.lbl) for b in train_batches], axis=0)

    # Bilinear sensory-rule product (r_last_obs outer s_probe_obs) restricted to active dims via SVD on train
    dm = z_obs.shape[1]
    bilin = onp.einsum("bi,bj->bij", r_obs, s_obs).reshape(-1, dm * dm)
    # Use small-sample-safe truncated projection learned purely on training inputs
    cov_z = z_obs[:, onp.any(onp.abs(z_obs) > 1e-5, axis=0)]
    active_b = onp.any(onp.abs(bilin) > 1e-5, axis=0)
    bilin_act = bilin[:, active_b]

    cell_models: Dict[int, Tuple[onp.ndarray, float]] = {}
    z_mask_cols = onp.any(onp.abs(z_obs) > 1e-5, axis=0)
    for c_id in range(4):
        m = (2 * disp_h + vol_h) == c_id
        x_c = onp.concatenate([cov_z[m], bilin_act[m]], axis=1)
        cell_models[c_id] = _fit_logistic_l2(x_c, ys[m], reg=reg)

    def predict(ext: jax.Array | onp.ndarray) -> Tuple[onp.ndarray, onp.ndarray]:
        f = _extract_observable_regime_features(ext, n_regions)
        B_ev = f["disp_hat"].shape[0]
        probs = onp.zeros((B_ev,), dtype=onp.float32)
        logits = onp.zeros((B_ev,), dtype=onp.float32)
        z_sub = f["z_vec_obs"][:, z_mask_cols]
        b_full = onp.einsum("bi,bj->bij", f["r_last_obs"], f["s_probe_obs"]).reshape(B_ev, dm * dm)
        b_sub = b_full[:, active_b]
        c_hat = 2 * f["disp_hat"] + f["vol_hat"]
        for c_id in range(4):
            m = c_hat == c_id
            if onp.any(m):
                w_c, b_c = cell_models[c_id]
                p_c, l_c = _predict_logistic(onp.concatenate([z_sub[m], b_sub[m]], axis=1), w_c, b_c)
                probs[m] = p_c
                logits[m] = l_c
        return probs, logits

    return predict


def _binary_nll(probs: onp.ndarray, labels: onp.ndarray) -> onp.ndarray:
    p = onp.clip(onp.asarray(probs, dtype=onp.float64), 1e-6, 1.0 - 1e-6)
    y = onp.asarray(labels, dtype=onp.float64)
    return -(y * onp.log(p) + (1.0 - y) * onp.log(1.0 - p))


def _ols_sensitivities(
    logits: onp.ndarray, z_prior: onp.ndarray, r_ctx: onp.ndarray, s_probe: onp.ndarray
) -> Tuple[float, float]:
    """Regress predicted log-odds on `(1, e_ctx, e_sens)` to extract context and probe sensitivity."""
    e_ctx = 2.0 * onp.asarray(z_prior, dtype=onp.float64) - 1.0
    e_sens = (-onp.asarray(r_ctx, dtype=onp.float64)) * (2.0 * onp.asarray(s_probe, dtype=onp.float64) - 1.0)
    X = onp.column_stack([onp.ones_like(e_ctx), e_ctx, e_sens])
    coef, _, _, _ = onp.linalg.lstsq(X, onp.asarray(logits, dtype=onp.float64), rcond=None)
    return float(coef[1]), float(coef[2])


def score_counterfactual_predictions(
    probs: onp.ndarray,
    logits: onp.ndarray,
    batch: CounterfactualBatch,
    probe_probs: Optional[onp.ndarray] = None,
    fir_probs: Optional[onp.ndarray] = None,
) -> Dict[str, Any]:
    """Compute per-cell metrics, paired counterfactual deltas, and 2x2 interaction endpoints."""
    p_np = onp.asarray(probs, dtype=onp.float64)
    l_np = onp.asarray(logits, dtype=onp.float64)
    y_np = onp.asarray(batch.lbl, dtype=onp.float64)
    c_np = onp.asarray(batch.cell_id, dtype=onp.int32)
    z_np = onp.asarray(batch.z_prior, dtype=onp.float64)
    r_np = onp.asarray(batch.r_ctx, dtype=onp.float64)
    s_np = onp.asarray(batch.s_probe, dtype=onp.float64)
    nll_vec = _binary_nll(p_np, y_np)
    acc_vec = ((p_np >= 0.5).astype(onp.float64) == y_np).astype(onp.float64)

    cells_out: Dict[str, Dict[str, float]] = {}
    for cid, cname in enumerate(CELL_NAMES):
        m = c_np == cid
        b_ctx, b_sens = _ols_sensitivities(l_np[m], z_np[m], r_np[m], s_np[m])
        nll_c = float(onp.mean(nll_vec[m]))
        cells_out[cname] = {
            "n_samples": int(onp.sum(m)),
            "nll": nll_c,
            "neg_nll": -nll_c,
            "acc": float(onp.mean(acc_vec[m])),
            "auroc": float(_compute_auroc_np(p_np[m], y_np[m])),
            "beta_ctx": b_ctx,
            "beta_sens": b_sens,
        }

    def _interaction(metric: str) -> float:
        return float(
            (cells_out["low_disp_stable"][metric] - cells_out["low_disp_volatile"][metric])
            - (cells_out["high_disp_stable"][metric] - cells_out["high_disp_volatile"][metric])
        )

    out: Dict[str, Any] = {
        "cells": cells_out,
        "mean_nll": float(onp.mean([cells_out[c]["nll"] for c in CELL_NAMES])),
        "mean_neg_nll": float(onp.mean([cells_out[c]["neg_nll"] for c in CELL_NAMES])),
        "mean_acc": float(onp.mean([cells_out[c]["acc"] for c in CELL_NAMES])),
        "mean_auroc": float(onp.mean([cells_out[c]["auroc"] for c in CELL_NAMES])),
        "mean_beta_sens": float(onp.mean([cells_out[c]["beta_sens"] for c in CELL_NAMES])),
        "reliability_x_volatility_interaction": {
            "neg_nll": _interaction("neg_nll"),
            "acc": _interaction("acc"),
            "auroc": _interaction("auroc"),
            "beta_sens": _interaction("beta_sens"),
        },
    }

    if probe_probs is not None:
        pp_np = onp.asarray(probe_probs, dtype=onp.float64)
        p_nll = _binary_nll(pp_np, y_np)
        p_acc = ((pp_np >= 0.5).astype(onp.float64) == y_np).astype(onp.float64)
        out["counterfactual_acc_delta_vs_probe_only"] = float(onp.mean(acc_vec - p_acc))
        out["counterfactual_neg_nll_delta_vs_probe_only"] = float(onp.mean((-nll_vec) - (-p_nll)))

    if fir_probs is not None:
        fp_np = onp.asarray(fir_probs, dtype=onp.float64)
        f_nll = _binary_nll(fp_np, y_np)
        f_acc = ((fp_np >= 0.5).astype(onp.float64) == y_np).astype(onp.float64)
        out["counterfactual_acc_delta_vs_fir"] = float(onp.mean(acc_vec - f_acc))
        out["counterfactual_neg_nll_delta_vs_fir"] = float(onp.mean((-nll_vec) - (-f_nll)))

    return out


def step_with_precision_trace_or_clamp(
    params: MultiTaskParams,
    static: MultiTaskStatic,
    state: MultiTaskState,
    ext_in: jax.Array,
    hp: MultiTaskCTMHSAHyperparameters,
    gate_clamp: Optional[jax.Array] = None,
    tonic_clamp: Optional[jax.Array] = None,
) -> Tuple[MultiTaskState, StepDiagnostics, jax.Array, jax.Array]:
    """Exact legacy replica of `vbjax.multitask_ct_mhsa.multitask_step` exposing `(gate, tonic)` and clamp."""
    if (
        hp.nr_eps_lin != 0.0
        or hp.thal_rank > 0
        or hp.use_conj_coincidence
        or hp.trainable_kv
        or hp.temporal_basis_k > 0
        or hp.use_subspace_routing
        or hp.sustained_kv_mix != 0.0
        or params.U_thal_send is not None
        or params.W_K is not None
        or params.W_strf is not None
        or params.W_sub_send_a is not None
    ):
        raise ValueError(
            "step_with_precision_trace_or_clamp does not implement Stage 4 extensions "
            "(nr_eps_lin, thal_rank, use_conj_coincidence, trainable_kv, temporal_basis_k, "
            "use_subspace_routing, sustained_kv_mix). Use rollout_multitask instead."
        )
    L_max = state.history.shape[0]
    hist_curr = (
        jnp.concatenate([state.y_prev[None], state.history[:-1]], axis=0)
        if L_max > 1
        else state.y_prev[None]
    )

    C_eff = static.C_anat * jnp.exp(jnp.clip(params.conn_log_mult, -1.5, 1.5))
    net_in = jnp.zeros_like(state.y_prev)
    for lag_val in range(L_max):
        mask_l = jnp.where(static.lags == lag_val, C_eff, 0.0)
        net_in = net_in + jnp.einsum("ts,bsd->btd", mask_l, hist_curr[lag_val])

    dend_in = jnp.einsum("ndm,bnm->bnd", params.W_loc, hp.coupling_g * net_in)
    x = hp.self_recurrence * state.y_prev + dend_in + ext_in

    alpha_base = float(min(max(hp.dt_ms / hp.tau_adapt_ms, 1e-4), 1.0))
    x_ac_raw = jax.nn.relu(x - state.x_bar)
    x_bar_new = (1.0 - alpha_base) * state.x_bar + alpha_base * x
    x_ac = naka_rushton_n2(x_ac_raw, sigma=hp.nr_sigma_ac, gain=hp.nr_gain_ac)

    x_rule = naka_rushton_n2(state.x_bar, sigma=hp.nr_sigma_rule, gain=1.0)
    gate_ret = jnp.tanh(
        jnp.einsum("bnd,nhd->bnh", x_rule, params.W_gate_ret) + params.b_gate_ret[None, :, :]
    )[:, :, :, None]
    gate_err = jnp.tanh(
        jnp.einsum("bnd,nhd->bnh", x_rule, params.W_gate_err) + params.b_gate_err[None, :, :]
    )[:, :, :, None]

    q_pre = jnp.einsum("bnd,nhdk->bnhk", x_ac, params.W_Q)
    k_pre = jnp.einsum("bnd,nhdk->bnhk", x_ac, static.W_K)
    q = lateral_inhibit_normalize(q_pre, inhib=hp.lateral_inhib)
    k = lateral_inhibit_normalize(k_pre, inhib=hp.lateral_inhib)
    v = jax.nn.relu(jnp.einsum("bnd,nhdv->bnhv", x_ac, static.W_V))

    o_ret = gate_ret * jnp.einsum("bnhvk,bnhk->bnhv", state.M, q)
    v_pred = jnp.einsum("bnhvk,bnhk->bnhv", state.M, k)
    err = jax.nn.relu(v - v_pred)

    gamma = static.gamma_nh[None, :, :, None, None]
    eta = static.eta_h[None, :, :, None, None]
    delta_write = eta * jnp.einsum("bnhv,bnhk->bnhvk", v - v_pred, k)
    M_new = jnp.clip((1.0 - gamma) * state.M + delta_write, 0.0, hp.m_clip)

    y_ret = jnp.einsum("bnhv,nhvd->bnd", o_ret, params.W_Y)
    if hp.use_error_port:
        y_err = jnp.einsum("bnhv,nhvd->bnd", gate_err * err, params.W_E)
    else:
        y_err = jnp.zeros_like(x)

    m_disp, u_strength = synaptic_uncertainty_stats(state.M, disp_eps=hp.disp_eps)
    disp_col = m_disp[:, :, None]
    u_str_col = u_strength[:, :, None]
    err_mag = jnp.sqrt(jnp.mean(err * err, axis=(-2, -1)) + 1e-12)[:, :, None]
    v_norm = jnp.sqrt(jnp.mean(v * v, axis=(-2, -1)) + 1e-12)[:, :, None]
    rel_surp = jnp.where(v_norm > 1e-4, jnp.minimum(err_mag / (v_norm + 1e-5), 1.0), 0.0)

    if gate_clamp is not None and tonic_clamp is not None:
        gate = jnp.broadcast_to(gate_clamp[None, :, None], disp_col.shape)
        tonic_mod = jnp.broadcast_to(tonic_clamp[None, :, None], disp_col.shape)
    elif hp.precision_mode == "dual":
        beta = jax.nn.softplus(jnp.clip(params.prec_log_beta, -3.0, 2.5))[None, :, None]
        h_l = static.h_lvl[None, :, None]
        sens_tonic = 0.10 * (1.0 - h_l) * disp_col
        sens_gate = 1.0 / (1.0 + 8.0 * beta * disp_col)
        assoc_tonic = 0.10 * h_l * u_str_col
        assoc_gate = 0.5 + 1.5 * jax.nn.sigmoid(6.0 * (rel_surp - 0.55)) * jnp.tanh(
            0.25 + 0.8 * beta * u_str_col
        )
        gate = (1.0 - h_l) * sens_gate + h_l * assoc_gate
        tonic_mod = sens_tonic + assoc_tonic
    elif hp.precision_mode == "static_gain":
        gate = (2.0 * jax.nn.sigmoid(jnp.clip(params.prec_log_beta, -3.0, 3.0) - 1.11904))[None, :, None]
        tonic_mod = jnp.broadcast_to(jnp.full_like(gate, 0.054), disp_col.shape)
    elif hp.precision_mode == "none":
        gate = jnp.ones_like(disp_col)
        tonic_mod = jnp.zeros_like(disp_col)
    else:
        raise ValueError(f"Unknown precision_mode={hp.precision_mode!r}")

    gate = jnp.broadcast_to(gate, disp_col.shape)
    tonic_mod = jnp.broadcast_to(tonic_mod, disp_col.shape)
    y_err_mod = gate * y_err
    y_new = soft_rect_tanh(x + y_ret + y_err_mod + tonic_mod + params.b_node[None, :, :])
    hga_dendritic = jnp.mean(
        0.25 * jnp.abs(y_ret) + jnp.abs(y_err_mod) + jnp.abs(tonic_mod), axis=-1
    )
    surprise = jnp.sqrt(jnp.sum(delta_write * delta_write, axis=(-2, -1)) + 1e-12)

    state_new = MultiTaskState(
        M=M_new,
        history=hist_curr,
        y_prev=y_new,
        x_bar=x_bar_new,
        step=state.step + 1,
    )
    diag = StepDiagnostics(
        y=y_new,
        hga_dendritic=hga_dendritic,
        surprise=surprise,
        m_dispersion=m_disp,
        u_strength=u_strength,
        rel_surprise=rel_surp[..., 0],
    )
    return state_new, diag, gate[..., 0], tonic_mod[..., 0]


def rollout_counterfactual(
    params: MultiTaskParams,
    static: MultiTaskStatic,
    init_state: MultiTaskState,
    ext_seq: jax.Array,
    hp: MultiTaskCTMHSAHyperparameters,
    gate_clamp: Optional[jax.Array] = None,
    tonic_clamp: Optional[jax.Array] = None,
    return_precision_traces: bool = False,
) -> Tuple[MultiTaskState, StepDiagnostics, Optional[jax.Array], Optional[jax.Array]]:
    """Roll out sequence, using canonical `rollout_multitask` when clamp/traces are not requested."""
    if gate_clamp is None and tonic_clamp is None and not return_precision_traces:
        st_end, diag = rollout_multitask(params, static, init_state, ext_seq, hp, use_checkpoint=False)
        return st_end, diag, None, None

    def body(st, u_t):
        st_n, diag, g_t, t_t = step_with_precision_trace_or_clamp(
            params, static, st, u_t, hp, gate_clamp=gate_clamp, tonic_clamp=tonic_clamp
        )
        return st_n, (diag, g_t, t_t)

    st_end, (diag, gate_seq, tonic_seq) = jax.lax.scan(body, init_state, ext_seq)
    return st_end, diag, gate_seq, tonic_seq


def _probe_logits_from_diag(
    diag: StepDiagnostics,
    core_mat: MultiTaskParams,
    m1_idx: jax.Array,
    win_resp: jax.Array,
) -> jax.Array:
    # Differential M1 readout (ch 0 vs ch -1, matching trainer.py DTS) so logits start unbiased at 0
    m1_pos = jnp.mean(diag.y[:, :, m1_idx, 0], axis=-1)   # (T, B)
    m1_neg = jnp.mean(diag.y[:, :, m1_idx, -1], axis=-1)  # (T, B)
    resp = jnp.mean(m1_pos[win_resp, :] - m1_neg[win_resp, :], axis=0)  # (B,)
    return core_mat.readout_scale * resp


def evaluate_circuit_on_counterfactual_batch(
    core_mat: MultiTaskParams,
    static: MultiTaskStatic,
    hp: MultiTaskCTMHSAHyperparameters,
    max_lag: int,
    batch: CounterfactualBatch,
    batch_size: int = 64,
    gate_clamp: Optional[jax.Array] = None,
    tonic_clamp: Optional[jax.Array] = None,
    matmul_precision: str = "float32",
    return_uncertainty_stats: bool = False,
) -> Dict[str, Any]:
    """Evaluate a materialized CT-MHSA circuit over an arbitrary-sized counterfactual batch."""
    n_regions = hp.n_regions
    m1_idx = jnp.asarray([i for i in M1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    v1_idx = onp.asarray([i for i in V1_NODES if i < n_regions] or [0], dtype=onp.int32)
    pfc_idx = onp.asarray([i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)], dtype=onp.int32)
    win_resp = jnp.asarray(WIN_RESP_CF, dtype=jnp.int32)
    ext_np = onp.asarray(batch.ext, dtype=onp.float32)
    B_tot = ext_np.shape[1]

    @jax.jit
    def _eval_chunk(ext_b):
        with jax.default_matmul_precision(matmul_precision):
            st0 = make_zero_state(ext_b.shape[1], hp, max_lag)
            _, diag, g_seq, t_seq = rollout_counterfactual(
                core_mat,
                static,
                st0,
                ext_b,
                hp,
                gate_clamp=gate_clamp,
                tonic_clamp=tonic_clamp,
                return_precision_traces=return_uncertainty_stats,
            )
            logits = _probe_logits_from_diag(diag, core_mat, m1_idx, win_resp)
            probs = jax.nn.sigmoid(logits)
            if return_uncertainty_stats:
                return probs, logits, diag.m_dispersion, diag.u_strength, diag.rel_surprise, g_seq, t_seq
            return probs, logits

    probs_all, logits_all = [], []
    md_all, us_all, rs_all, g_all, t_all = [], [], [], [], []
    for start in range(0, B_tot, batch_size):
        chunk = ext_np[:, start : start + batch_size]
        actual = chunk.shape[1]
        if actual < batch_size and B_tot >= batch_size:
            pad = onp.repeat(chunk[:, -1:], batch_size - actual, axis=1)
            chunk = onp.concatenate([chunk, pad], axis=1)
        res = _eval_chunk(jnp.asarray(chunk))
        probs_all.append(onp.asarray(res[0], dtype=onp.float32)[:actual])
        logits_all.append(onp.asarray(res[1], dtype=onp.float32)[:actual])
        if return_uncertainty_stats:
            md_all.append(onp.asarray(res[2], dtype=onp.float32)[:, :actual])
            us_all.append(onp.asarray(res[3], dtype=onp.float32)[:, :actual])
            rs_all.append(onp.asarray(res[4], dtype=onp.float32)[:, :actual])
            g_all.append(onp.asarray(res[5], dtype=onp.float32)[:, :actual])
            t_all.append(onp.asarray(res[6], dtype=onp.float32)[:, :actual])

    out: Dict[str, Any] = {
        "probs": onp.concatenate(probs_all, axis=0),
        "logits": onp.concatenate(logits_all, axis=0),
    }
    if return_uncertainty_stats:
        md = onp.concatenate(md_all, axis=1)
        us = onp.concatenate(us_all, axis=1)
        rs = onp.concatenate(rs_all, axis=1)
        gs = onp.concatenate(g_all, axis=1)
        ts = onp.concatenate(t_all, axis=1)
        out["uncertainty"] = {
            "v1_m_disp_at_probe": md[T_PROBE_CF][:, v1_idx].mean(axis=1),
            "pfc_u_strength_at_probe": us[T_PROBE_CF][:, pfc_idx].mean(axis=1),
            "pfc_rel_surp_probe_max": rs[T_PROBE_CF : T_PROBE_CF + T_ON_PROBE_CF][:, :, pfc_idx].max(axis=0).mean(axis=1),
            "v1_gate_probe": gs[T_PROBE_CF : T_PROBE_CF + T_ON_PROBE_CF][:, :, v1_idx].mean(axis=(0, 2)),
            "pfc_gate_probe": gs[T_PROBE_CF : T_PROBE_CF + T_ON_PROBE_CF][:, :, pfc_idx].mean(axis=(0, 2)),
            "gate_seq": gs,
            "tonic_seq": ts,
        }
    return out


def calibrate_static_clamp(
    core_mat: MultiTaskParams,
    static: MultiTaskStatic,
    hp: MultiTaskCTMHSAHyperparameters,
    max_lag: int,
    cal_batch: CounterfactualBatch,
    batch_size: int = 64,
    matmul_precision: str = "float32",
) -> Tuple[jax.Array, jax.Array, Dict[str, Any]]:
    """Compute per-parcel train-calibrated `E_train[gate(t,n)]` and `E_train[tonic(t,n)]`."""
    ev = evaluate_circuit_on_counterfactual_batch(
        core_mat,
        static,
        hp,
        max_lag,
        cal_batch,
        batch_size=batch_size,
        matmul_precision=matmul_precision,
        return_uncertainty_stats=True,
    )
    unc = ev["uncertainty"]
    gs = unc["gate_seq"][T_CUE_CF:]     # (T_post_cue, B, N)
    ts = unc["tonic_seq"][T_CUE_CF:]
    gate_const = gs.mean(axis=(0, 1)).astype(onp.float32)
    tonic_const = ts.mean(axis=(0, 1)).astype(onp.float32)
    n_regions = hp.n_regions
    v1_idx = [i for i in V1_NODES if i < n_regions] or [0]
    pfc_idx = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]
    stats = {
        "gate_mean_all": float(gate_const.mean()),
        "tonic_mean_all": float(tonic_const.mean()),
        "gate_mean_v1": float(gate_const[v1_idx].mean()),
        "gate_mean_pfc": float(gate_const[pfc_idx].mean()),
        "tonic_mean_v1": float(tonic_const[v1_idx].mean()),
        "tonic_mean_pfc": float(tonic_const[pfc_idx].mean()),
        "gate_temporal_sd_v1": float(gs[:, :, v1_idx].std(axis=(0, 1)).mean()),
        "gate_temporal_sd_pfc": float(gs[:, :, pfc_idx].std(axis=(0, 1)).mean()),
    }
    return jnp.asarray(gate_const), jnp.asarray(tonic_const), stats


def train_counterfactual_arm(
    cfg: MultiTaskTrainerConfig,
    anatomy: Dict[str, Any],
    n_tuples_per_step: int = 10,
    spec: CounterfactualTaskSpec = CounterfactualTaskSpec(),
    eval_tuples: int = 256,
    normalize_grad: bool = False,
    verbose: bool = True,
) -> Tuple[UnifiedParams, MultiTaskStatic, MultiTaskCTMHSAHyperparameters, int, Dict[str, Any]]:
    """Train one CT-MHSA arm (`dual`, `static_gain`, or `none`) on the 2x2 counterfactual benchmark."""
    if cfg.precision_mode not in ("dual", "static_gain", "none"):
        raise ValueError(f"Unsupported precision_mode={cfg.precision_mode!r}")

    t_start = time.perf_counter()
    c_anat = anatomy["c_anat"]
    lengths = anatomy["lengths"]
    h_lvl = anatomy["h_lvl"]
    n_regions = int(c_anat.shape[0])

    up, static, hp, max_lag = init_unified_params(
        cfg, jax.random.PRNGKey(cfg.seed), c_anat, lengths, h_lvl
    )
    freeze_embed = cfg.region_basis_mode == "harmonic"
    p_counts = count_trainable_params(
        up,
        freeze_region_embed=freeze_embed,
        c_anat=static.C_anat,
        precision_mode=cfg.precision_mode,
        freeze_conn_mult=cfg.freeze_conn_mult,
        tie_node_bias=cfg.tie_node_bias,
        tie_prec_beta=cfg.tie_prec_beta,
        seeg_readout_mode=cfg.seeg_readout_mode,
    )
    p_counts["circuit_active_total"] = int(p_counts["active_total"] - p_counts["seeg_monitor"])

    m1_idx = jnp.asarray([i for i in M1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    win_resp = jnp.asarray(WIN_RESP_CF, dtype=jnp.int32)

    def _mat_core(p: UnifiedParams) -> MultiTaskParams:
        return _materialize_core_params(
            p,
            n_regions,
            freeze_region_embed=freeze_embed,
            freeze_conn_mult=cfg.freeze_conn_mult,
            tie_node_bias=cfg.tie_node_bias,
            tie_prec_beta=cfg.tie_prec_beta,
        )

    def _basis_reg(p: UnifiedParams) -> jax.Array:
        if p.lowrank is None or cfg.basis_l2 <= 0.0:
            return jnp.float32(0.0)
        leaves = [
            val
            for k in LowRankRegionParams._fields
            if k != "region_embed"
            for val in (getattr(p.lowrank, k),)
            if val is not None
        ]
        ms = sum(jnp.mean(x * x) for x in leaves) / float(max(len(leaves), 1))
        return jnp.float32(cfg.basis_l2) * ms

    ckpt_blk = 10 if (T_SEQ_CF % 10 == 0) else 0

    def loss_fn(p: UnifiedParams, ext_b: jax.Array, lbl_b: jax.Array) -> Tuple[jax.Array, jax.Array]:
        core_mat = _mat_core(p)
        st0 = make_zero_state(ext_b.shape[1], hp, max_lag)
        _, diag = rollout_multitask(
            core_mat, static, st0, ext_b, hp, use_checkpoint=True, checkpoint_block=ckpt_blk
        )
        logits = _probe_logits_from_diag(diag, core_mat, m1_idx, win_resp)
        bce = jnp.maximum(logits, 0.0) - logits * lbl_b + jnp.logaddexp(0.0, -jnp.abs(logits))
        nll = jnp.mean(bce)
        acc = jnp.mean(((logits >= 0.0).astype(jnp.float32) == lbl_b).astype(jnp.float32))
        return nll + _basis_reg(p), acc

    with jax.default_matmul_precision(cfg.matmul_precision):
        @jax.jit
        def train_step(p: UnifiedParams, opt_st, ext_b: jax.Array, lbl_b: jax.Array, lr: jax.Array):
            (loss_val, acc_val), grads = jax.value_and_grad(loss_fn, has_aux=True)(p, ext_b, lbl_b)
            # Zero unused sEEG monitor grads and frozen conn_log_mult
            grads = grads._replace(seeg=jax.tree_util.tree_map(jnp.zeros_like, grads.seeg))
            if cfg.freeze_conn_mult:
                grads = grads._replace(
                    core=grads.core._replace(conn_log_mult=jnp.zeros_like(grads.core.conn_log_mult))
                )
            raw_gn = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(grads)) + 1e-12)
            if normalize_grad:
                grads = jax.tree_util.tree_map(lambda x: x / raw_gn, grads)
            p_n, opt_n, _ = _adamw_step(
                p, grads, opt_st, lr=lr, clip_norm=cfg.clip_norm, wd=cfg.weight_decay
            )
            # Keep unused seeg, frozen region_embed, and frozen conn_log_mult immune to weight decay
            p_n = p_n._replace(seeg=p.seeg)
            if freeze_embed and p_n.lowrank is not None:
                p_n = p_n._replace(lowrank=p_n.lowrank._replace(region_embed=p.lowrank.region_embed))
            if cfg.freeze_conn_mult:
                p_n = p_n._replace(core=p_n.core._replace(conn_log_mult=p.core.conn_log_mult))
            return p_n, opt_n, loss_val, acc_val, raw_gn

        opt_st = _adamw_init(up)
        rng_tr = onp.random.default_rng(cfg.seed + 1000)
        rng_ev = onp.random.default_rng(77777)
        ev_batch = sample_counterfactual_2x2_tuples(
            rng_ev, n_tuples=eval_tuples, dm=cfg.d_model, n_regions=n_regions, spec=spec
        )
        probe_fn = fit_probe_only_linear([ev_batch], n_regions=n_regions)
        probe_probs_ev, _ = probe_fn(ev_batch.ext)

        loss_trace: List[Dict[str, Any]] = []
        step_ms: List[float] = []
        for s in range(cfg.n_steps):
            tr_batch = sample_counterfactual_2x2_tuples(
                rng_tr, n_tuples=n_tuples_per_step, dm=cfg.d_model, n_regions=n_regions, spec=spec
            )
            if s < cfg.warmup_steps:
                lr_v = cfg.lr_max * (s + 1) / max(cfg.warmup_steps, 1)
            else:
                cos_d = 0.5 * (1.0 + onp.cos(onp.pi * (s - cfg.warmup_steps) / max(cfg.n_steps - cfg.warmup_steps, 1)))
                lr_v = cfg.lr_min + (cfg.lr_max - cfg.lr_min) * cos_d

            t0 = time.perf_counter()
            up, opt_st, lv, av, gn = train_step(
                up, opt_st, jnp.asarray(tr_batch.ext), jnp.asarray(tr_batch.lbl), jnp.float32(lr_v)
            )
            jax.block_until_ready(lv)
            if s >= 1:
                step_ms.append((time.perf_counter() - t0) * 1000.0)

            if s == 0 or (s + 1) % max(cfg.eval_every, 1) == 0 or s == cfg.n_steps - 1:
                row: Dict[str, Any] = {
                    "step": int(s),
                    "loss": round(float(lv), 5),
                    "train_acc": round(float(av), 4),
                    "gnorm": round(float(gn), 4),
                    "lr": round(float(lr_v), 6),
                }
                loss_trace.append(row)
                if verbose:
                    print(
                        f"[{cfg.precision_mode}|s{cfg.seed}] step {s:4d}/{cfg.n_steps} | "
                        f"loss={float(lv):.4f} acc={float(av):.4f} gn={float(gn):.3f}",
                        flush=True,
                    )

        core_final = _mat_core(up)
        ev_res = evaluate_circuit_on_counterfactual_batch(
            core_final,
            static,
            hp,
            max_lag,
            ev_batch,
            batch_size=max(32, 4 * n_tuples_per_step),
            matmul_precision=cfg.matmul_precision,
        )
        ev_scores = score_counterfactual_predictions(
            ev_res["probs"], ev_res["logits"], ev_batch, probe_probs=probe_probs_ev
        )

    mem = jax.devices()[0].memory_stats() or {}
    report: Dict[str, Any] = {
        "config": cfg._asdict(),
        "spec": spec._asdict(),
        "param_counts": p_counts,
        "device": str(jax.devices()[0]),
        "max_lag": int(max_lag),
        "wall_s": round(time.perf_counter() - t_start, 2),
        "step_median_ms": round(float(onp.median(step_ms)), 1) if step_ms else 0.0,
        "peak_vram_mb": round(mem.get("peak_bytes_in_use", 0) / (1024 ** 2), 1),
        "loss_trace": loss_trace,
        "quick_eval": ev_scores,
    }
    return up, static, hp, max_lag, report
