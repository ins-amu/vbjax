"""Mechanistic diagnosis & minimal biophysical fixes for shortcut-free ds003500 visual search.

Diagnoses why shortcut-free `ds003500` (disjoint retinotopic slots `v1_a = [2, 0]` vs
`v1_b = [53, 50]` with illusory-conjunction Absent pairs `{(tc, os), (oc, ts)}`) failed in
Stage 1B (`Array-Conjunction AUROC 0.34-0.48`), testing:
  - H1: Single-task `ds003500`-only training (multi-task interference vs architectural limit)
  - H2: Linear cross-slot spatial summation collapse (`1.0 + 0.0 == 0.5 + 0.5`) via frozen probes
  - H3: Target cue erasure in `M(t)` across trials `j = 2..8`

Implements candidate binding fixes strictly locally inside this module (never modifying
`vbjax/multitask_ct_mhsa.py` or `vbjax/app/multitask/trainer.py`):
  - `fix_a`: Local within-slot dendritic coincidence sharpening on `m_ret = M @ q`
  - `fix_b`: Metaplastic slow-head synaptic consolidation (`cons_gate` + slow retention)
  - `fix_ab`: Combined Fix A + Fix B
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as onp

from vbjax.app.multitask.trainer import (
    ASSOC_PRED_NODES,
    M1_NODES,
    N_TRIALS,
    PFC_NODES,
    T_CUE,
    T_ON,
    T_SEQ_OPEN,
    T_TRIAL,
    V1_NODES,
    MultiTaskTrainerConfig,
    UnifiedParams,
    _adamw_init,
    _adamw_step,
    _compute_auroc_np,
    _make_task_banks,
    _materialize_core_params,
    init_unified_params,
    load_multitask_checkpoint,
    load_schaefer100_anatomy,
    sample_ds000116_batch,
    sample_ds000148_batch,
    sample_ds003500_batch,
)
from vbjax.multitask_ct_mhsa import (
    MultiTaskCTMHSAHyperparameters,
    MultiTaskParams,
    MultiTaskState,
    MultiTaskStatic,
    StepDiagnostics,
    lateral_inhibit_normalize,
    make_zero_state,
    multitask_step,
    naka_rushton_n2,
    soft_rect_tanh,
    synaptic_uncertainty_stats,
)

DEFAULT_SCHAEFER_NPZ = os.path.join(
    os.path.dirname(__file__), "..", "visual_search", "schaefer100_hcp.npz"
)

VALID_FIX_MODES = ("baseline", "fix_a", "fix_b", "fix_ab")

MINIMAL_DIFF_SNIPPET = """--- a/vbjax/multitask_ct_mhsa.py
+++ b/vbjax/multitask_ct_mhsa.py
@@ -290,13 +290,29 @@ def multitask_step(
     k = lateral_inhibit_normalize(k_pre, inhib=hp.lateral_inhib)
     v = jax.nn.relu(jnp.einsum("bnd,nhdv->bnhv", x_ac, static.W_V))
 
-    o_ret = gate_ret * jnp.einsum("bnhvk,bnhk->bnhv", state.M, q)
+    m_ret = jnp.einsum("bnhvk,bnhk->bnhv", state.M, q)
+    # Fix A: local smooth superlinear within-slot dendritic coincidence sharpening
+    m_norm = jnp.sqrt(jnp.sum(m_ret * m_ret, axis=-1, keepdims=True) + 1e-12)
+    M_norm = jnp.sqrt(jnp.sum(state.M * state.M, axis=(-2, -1)) + 1e-6)[..., None]
+    v_norm_h = jnp.sqrt(jnp.sum(v * v, axis=-1, keepdims=True) + 1e-12)
+    coinc = (m_norm / (M_norm + 1e-3)) * (
+        jnp.sum(m_ret * v, axis=-1, keepdims=True) / (m_norm * v_norm_h + 1e-4)
+    )
+    conj_gain = coinc * coinc
+    o_ret = gate_ret * m_ret * conj_gain
     v_pred = jnp.einsum("bnhvk,bnhk->bnhv", state.M, k)
     err = jax.nn.relu(v - v_pred)
 
     gamma = static.gamma_nh[None, :, :, None, None]
     eta = static.eta_h[None, :, :, None, None]
     delta_write = eta * jnp.einsum("bnhv,bnhk->bnhvk", v - v_pred, k)
-    M_new = jnp.clip((1.0 - gamma) * state.M + delta_write, 0.0, hp.m_clip)
+    # Optional Fix B (single-task / r0 cue-latch ablation; regresses 2-Back seed 44 in joint3):
+    m_pos = jax.nn.relu(state.M)
+    m_occ_h = jnp.mean(m_pos / (m_pos + 0.05), axis=(-2, -1))[:, :, :, None, None]
+    h_slow = (jnp.arange(hp.n_heads) >= max(hp.n_heads - 2, hp.n_heads // 2))[None, None, :, None, None]
+    cons_gate = 1.0 / (1.0 + (m_occ_h / 0.14) ** 2)
+    delta_write = jnp.where(h_slow, cons_gate * delta_write, delta_write)
+    gamma_eff = jnp.where(h_slow, 0.25 * gamma, gamma)
+    M_new = jnp.clip((1.0 - gamma_eff) * state.M + delta_write, 0.0, hp.m_clip)
"""


def multitask_step_vsearch_variant(
    params: MultiTaskParams,
    static: MultiTaskStatic,
    state: MultiTaskState,
    ext_in: jax.Array,
    hp: MultiTaskCTMHSAHyperparameters,
    fix_mode: str = "baseline",
    cons_occ_thresh: float = 0.14,
    cons_power: int = 2,
    slow_gamma_scale: float = 0.25,
) -> Tuple[MultiTaskState, StepDiagnostics]:
    """Advance one step of `multitask_step` with optional local binding fixes (`baseline|fix_a|fix_b|fix_ab`)."""
    if fix_mode not in VALID_FIX_MODES:
        raise ValueError(f"Unknown fix_mode={fix_mode!r}; expected one of {VALID_FIX_MODES}")
    if fix_mode == "baseline":
        return multitask_step(params, static, state, ext_in, hp)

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

    m_ret = jnp.einsum("bnhvk,bnhk->bnhv", state.M, q)
    v_pred = jnp.einsum("bnhvk,bnhk->bnhv", state.M, k)
    err = jax.nn.relu(v - v_pred)

    if fix_mode in ("fix_a", "fix_ab"):
        m_norm = jnp.sqrt(jnp.sum(m_ret * m_ret, axis=-1, keepdims=True) + 1e-12)
        M_norm = jnp.sqrt(jnp.sum(state.M * state.M, axis=(-2, -1)) + 1e-6)[..., None]
        v_norm_h = jnp.sqrt(jnp.sum(v * v, axis=-1, keepdims=True) + 1e-12)
        r_m = m_norm / (M_norm + 1e-3)
        cos_mv = jnp.sum(m_ret * v, axis=-1, keepdims=True) / (m_norm * v_norm_h + 1e-4)
        coinc = jnp.clip(r_m * cos_mv, 0.0, 1.0)
        conj_gain = coinc * coinc
        o_ret = gate_ret * m_ret * conj_gain
    else:
        o_ret = gate_ret * m_ret

    gamma = static.gamma_nh[None, :, :, None, None]
    eta = static.eta_h[None, :, :, None, None]
    delta_write = eta * jnp.einsum("bnhv,bnhk->bnhvk", v - v_pred, k)

    if fix_mode in ("fix_b", "fix_ab"):
        m_pos = jax.nn.relu(state.M)
        m_occ_h = jnp.mean(m_pos / (m_pos + 0.05), axis=(-2, -1))[:, :, :, None, None]
        n_slow = max(1, min(2, hp.n_heads // 2))
        h_slow = (jnp.arange(hp.n_heads) >= (hp.n_heads - n_slow))[None, None, :, None, None]
        cons_gate = 1.0 / (1.0 + (m_occ_h / cons_occ_thresh) ** cons_power)
        delta_write = jnp.where(h_slow, cons_gate * delta_write, delta_write)
        gamma_eff = jnp.where(h_slow, slow_gamma_scale * gamma, gamma)
    else:
        gamma_eff = gamma

    M_new = jnp.clip((1.0 - gamma_eff) * state.M + delta_write, 0.0, hp.m_clip)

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

    if hp.precision_mode == "dual":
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
        tonic_mod = jnp.full_like(gate, 0.054)
    elif hp.precision_mode == "none":
        gate = 1.0
        tonic_mod = 0.0
    else:
        raise ValueError(f"Unknown precision_mode={hp.precision_mode!r}")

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
    return state_new, diag


def rollout_vsearch_variant(
    params: MultiTaskParams,
    static: MultiTaskStatic,
    init_state: MultiTaskState,
    ext_seq: jax.Array,
    hp: MultiTaskCTMHSAHyperparameters,
    fix_mode: str = "baseline",
    use_checkpoint: bool = True,
) -> Tuple[MultiTaskState, StepDiagnostics]:
    """Scan `(T, B, N, d_model)` using `multitask_step_vsearch_variant`."""
    def body(st, u_t):
        return multitask_step_vsearch_variant(params, static, st, u_t, hp, fix_mode=fix_mode)

    step_fn = jax.checkpoint(body) if use_checkpoint else body
    return jax.lax.scan(step_fn, init_state, ext_seq)


def rollout_with_M_trace(
    params: MultiTaskParams,
    static: MultiTaskStatic,
    hp: MultiTaskCTMHSAHyperparameters,
    max_lag: int,
    ext_seq: jax.Array,
    fix_mode: str = "baseline",
    m_node_indices: Optional[Sequence[int]] = None,
) -> Tuple[onp.ndarray, onp.ndarray]:
    """Roll out without checkpointing and return `(y_seq, M_seq)` NumPy arrays."""
    st0 = make_zero_state(ext_seq.shape[1], hp, max_lag)
    idx_j = None if m_node_indices is None else jnp.asarray(list(m_node_indices), dtype=jnp.int32)

    def body(st, u_t):
        st_n, diag = multitask_step_vsearch_variant(params, static, st, u_t, hp, fix_mode=fix_mode)
        m_out = st_n.M if idx_j is None else st_n.M[:, idx_j]
        return st_n, (diag.y, m_out)

    _, (y_seq, M_seq) = jax.lax.scan(body, st0, ext_seq)
    return onp.asarray(y_seq), onp.asarray(M_seq)


def sample_ds003500_jax(
    key: jax.Array, B: int, dm: int, n_regions: int = 100
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pure-JAX GPU-resident equivalent of `trainer.sample_ds003500_batch`."""
    _, colors_np, shapes_np, rules_np = _make_task_banks(dm)
    colors = jnp.asarray(colors_np)
    shapes = jnp.asarray(shapes_np)
    rule2 = jnp.asarray(rules_np[2])
    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    v1_a = jnp.asarray(v1[0::2], dtype=jnp.int32)
    v1_b = jnp.asarray(v1[1::2] if len(v1) > 1 else v1, dtype=jnp.int32)
    pfc = jnp.asarray([i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)], dtype=jnp.int32)

    keys = jax.random.split(key, 11)
    tc = jax.random.randint(keys[0], (B,), 0, 4)
    ts = jax.random.randint(keys[1], (B,), 0, 4)
    arr = jax.random.uniform(keys[2], (B, N_TRIALS)) < 0.5
    conj = jax.random.uniform(keys[3], (B, N_TRIALS)) < 0.5
    present = (jnp.arange(N_TRIALS)[None, :] >= 2) & (jax.random.uniform(keys[4], (B, N_TRIALS)) < 0.5)

    oc = (tc[:, None] + jax.random.randint(keys[5], (B, N_TRIALS), 1, 4)) % 4
    os_ = (ts[:, None] + jax.random.randint(keys[6], (B, N_TRIALS), 1, 4)) % 4
    oc2 = (tc[:, None] + jax.random.randint(keys[7], (B, N_TRIALS), 1, 4)) % 4
    os2 = (ts[:, None] + jax.random.randint(keys[8], (B, N_TRIALS), 1, 4)) % 4
    half_c = jax.random.uniform(keys[9], (B, N_TRIALS)) < 0.5
    swap = jax.random.uniform(keys[10], (B, N_TRIALS)) < 0.5

    tgt_vec = colors[tc] + shapes[ts]
    item_ac_a = colors[tc[:, None]] + shapes[os_]
    item_ac_b = colors[oc] + shapes[ts[:, None]]
    item_a = jnp.where(
        present[..., None],
        tgt_vec[:, None, :],
        jnp.where(
            conj[..., None],
            jnp.where(arr[..., None], item_ac_a, jnp.where(half_c[..., None], item_ac_a, item_ac_b)),
            colors[oc] + shapes[os_],
        ),
    )
    item_b = jnp.where(
        arr[..., None],
        jnp.where(
            present[..., None],
            colors[oc] + shapes[os_],
            jnp.where(conj[..., None], item_ac_b, colors[oc2] + shapes[os2]),
        ),
        0.0,
    )
    slot_a_vec = jnp.where(swap[..., None], item_b, item_a)
    slot_b_vec = jnp.where(swap[..., None], item_a, item_b)

    ext = jnp.zeros((T_SEQ_OPEN, B, n_regions, dm), dtype=jnp.float32)
    ext = ext.at[:, :, pfc, :].add(rule2[None, None, None, :])
    ext = ext.at[2 : T_CUE - 2, :, jnp.asarray(v1, dtype=jnp.int32), :].add(tgt_vec[:, None, :])

    on_mask = (jnp.arange(T_TRIAL) < T_ON).astype(jnp.float32)[None, None, :, None]
    tr_a = (slot_a_vec[:, :, None, :] * on_mask).reshape(B, N_TRIALS * T_TRIAL, dm).swapaxes(0, 1)
    tr_b = (slot_b_vec[:, :, None, :] * on_mask).reshape(B, N_TRIALS * T_TRIAL, dm).swapaxes(0, 1)
    ext = ext.at[T_CUE:, :, v1_a, :].add(tr_a[:, :, None, :])
    ext = ext.at[T_CUE:, :, v1_b, :].add(tr_b[:, :, None, :])
    return ext, present.astype(jnp.float32), arr.astype(jnp.float32), conj.astype(jnp.float32)


def verify_pooled_v1_shortcut_invariance(
    ext_b: jax.Array | onp.ndarray,
    lbl_b: jax.Array | onp.ndarray,
    arr_b: jax.Array | onp.ndarray,
    conj_b: jax.Array | onp.ndarray,
    n_regions: int = 100,
) -> Dict[str, Any]:
    """Exact `test_adversarial_shortcut_regressions` pooled-V1 linear dot-product check."""
    ext_np = onp.asarray(ext_b)
    lbl_np = onp.asarray(lbl_b)
    arr_np = onp.asarray(arr_b)
    conj_np = onp.asarray(conj_b)
    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    scores_lin, labels_ac = [], []
    B = ext_np.shape[1]
    for b in range(B):
        tgt = ext_np[2, b, v1[0], :]
        for j in range(2, N_TRIALS):
            if float(arr_np[b, j]) > 0.5 and float(conj_np[b, j]) > 0.5:
                t0 = T_CUE + j * T_TRIAL
                v1_pool = ext_np[t0, b, v1, :].sum(axis=0)
                scores_lin.append(float(onp.dot(v1_pool, tgt)))
                labels_ac.append(float(lbl_np[b, j]))
    au = _compute_auroc_np(onp.array(scores_lin), onp.array(labels_ac))
    return {
        "pooled_v1_linear_ac_auroc": round(float(au), 6),
        "n_array_conj_trials": int(len(labels_ac)),
        "passes_chance_bound": bool(abs(au - 0.5) < 0.05),
    }


def _fit_ridge_cv_auroc(X: onp.ndarray, y: onp.ndarray, reg: float = 1.0, n_folds: int = 5) -> float:
    """5-fold cross-validated L2-regularized linear probe AUROC (pure NumPy)."""
    n = len(y)
    if n < n_folds or len(onp.unique(y)) < 2:
        return 0.5
    idx = onp.arange(n)
    onp.random.default_rng(0).shuffle(idx)
    folds = onp.array_split(idx, n_folds)
    preds = onp.zeros(n, dtype=onp.float64)
    for f in range(n_folds):
        te = folds[f]
        tr = onp.concatenate([folds[k] for k in range(n_folds) if k != f])
        X_tr, y_tr, X_te = X[tr], y[tr], X[te]
        if len(onp.unique(y_tr)) < 2:
            preds[te] = 0.0
            continue
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True) + 1e-6
        X_tr_b = onp.concatenate([(X_tr - mu) / sd, onp.ones((len(X_tr), 1))], axis=1)
        X_te_b = onp.concatenate([(X_te - mu) / sd, onp.ones((len(X_te), 1))], axis=1)
        d = X_tr_b.shape[1]
        A = X_tr_b.T @ X_tr_b + reg * onp.eye(d)
        A[-1, -1] -= reg
        w = onp.linalg.solve(A, X_tr_b.T @ (2.0 * y_tr - 1.0))
        preds[te] = X_te_b @ w
    return _compute_auroc_np(preds, y)


def _fit_logreg_cv_auroc(X: onp.ndarray, y: onp.ndarray, l2: float = 1.0, n_folds: int = 5) -> float:
    """5-fold cross-validated L2-regularized logistic regression AUROC (SciPy L-BFGS-B)."""
    from scipy.optimize import minimize

    n = len(y)
    if n < n_folds or len(onp.unique(y)) < 2:
        return 0.5
    idx = onp.arange(n)
    onp.random.default_rng(0).shuffle(idx)
    folds = onp.array_split(idx, n_folds)
    preds = onp.zeros(n, dtype=onp.float64)
    for f in range(n_folds):
        te = folds[f]
        tr = onp.concatenate([folds[k] for k in range(n_folds) if k != f])
        X_tr, y_tr, X_te = X[tr], y[tr], X[te]
        if len(onp.unique(y_tr)) < 2:
            preds[te] = 0.0
            continue
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True) + 1e-6
        X_tr_n = (X_tr - mu) / sd
        X_te_n = (X_te - mu) / sd

        def obj(wb):
            w, b = wb[:-1], wb[-1]
            z = X_tr_n @ w + b
            loss = onp.mean(onp.logaddexp(0.0, z) - y_tr * z) + 0.5 * (l2 / len(y_tr)) * onp.sum(w * w)
            p = 1.0 / (1.0 + onp.exp(-onp.clip(z, -30.0, 30.0)))
            gw = (X_tr_n.T @ (p - y_tr)) / len(y_tr) + (l2 / len(y_tr)) * w
            gb = onp.mean(p - y_tr)
            return float(loss), onp.concatenate([gw, [gb]])

        res = minimize(obj, onp.zeros(X_tr_n.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": 150})
        preds[te] = X_te_n @ res.x[:-1] + res.x[-1]
    return _compute_auroc_np(preds, y)


def compute_template_matcher_baselines(
    ext_b: jax.Array | onp.ndarray,
    lbl_b: jax.Array | onp.ndarray,
    arr_b: jax.Array | onp.ndarray,
    conj_b: jax.Array | onp.ndarray,
    n_regions: int = 100,
) -> Dict[str, float]:
    """Evaluate elementary per-slot template matchers vs pooled linear matcher on Array-Conjunction."""
    ext_np = onp.asarray(ext_b)
    lbl_np = onp.asarray(lbl_b)
    arr_np = onp.asarray(arr_b)
    conj_np = onp.asarray(conj_b)
    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    v1_a, v1_b = v1[0::2], (v1[1::2] if len(v1) > 1 else v1)

    sc_pool, sc_max, sc_relu, sc_sig, ys = [], [], [], [], []
    B = ext_np.shape[1]
    for b in range(B):
        # Estimate target template from pre-block cue window t=2..9
        tgt_est = ext_np[2 : T_CUE - 2, b, v1[0], :].mean(axis=0)
        tgt_sq = float(onp.dot(tgt_est, tgt_est)) + 1e-8
        thr = 0.75 * tgt_sq
        for j in range(2, N_TRIALS):
            if float(arr_np[b, j]) > 0.5 and float(conj_np[b, j]) > 0.5:
                t0 = T_CUE + j * T_TRIAL
                xa = ext_np[t0, b, v1_a[0], :]
                xb = ext_np[t0, b, v1_b[0], :]
                da = float(onp.dot(xa, tgt_est))
                db = float(onp.dot(xb, tgt_est))
                sc_pool.append(da + db)
                sc_max.append(max(da, db))
                sc_relu.append(max(da - thr, 0.0) + max(db - thr, 0.0))
                sig_a = 1.0 / (1.0 + onp.exp(-10.0 * (da / tgt_sq - 0.75)))
                sig_b = 1.0 / (1.0 + onp.exp(-10.0 * (db / tgt_sq - 0.75)))
                sc_sig.append(sig_a + sig_b)
                ys.append(float(lbl_np[b, j]))
    ys_np = onp.array(ys)
    return {
        "pooled_linear_auroc": round(_compute_auroc_np(onp.array(sc_pool), ys_np), 4),
        "per_slot_max_auroc": round(_compute_auroc_np(onp.array(sc_max), ys_np), 4),
        "per_slot_relu_thresh_auroc": round(_compute_auroc_np(onp.array(sc_relu), ys_np), 4),
        "per_slot_sigmoid_thresh_auroc": round(_compute_auroc_np(onp.array(sc_sig), ys_np), 4),
    }


def eval_ds003500_detailed(
    core_mat: MultiTaskParams,
    static: MultiTaskStatic,
    hp: MultiTaskCTMHSAHyperparameters,
    max_lag: int,
    ext_b: jax.Array,
    lbl_b: jax.Array,
    arr_b: jax.Array,
    conj_b: jax.Array,
    fix_mode: str = "baseline",
) -> Dict[str, Any]:
    """Evaluate `ds003500` overall, all 4 subconditions, and per-trial AUROC `j=2..8`."""
    n_regions = hp.n_regions
    m1_idx = jnp.asarray([i for i in M1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    win_idx = jnp.asarray(
        [onp.arange(T_CUE + j * T_TRIAL + 2, T_CUE + j * T_TRIAL + 7) for j in range(N_TRIALS)]
    )
    st0 = make_zero_state(ext_b.shape[1], hp, max_lag)
    _, diag = rollout_vsearch_variant(core_mat, static, st0, ext_b, hp, fix_mode=fix_mode, use_checkpoint=False)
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
    per_trial = {}
    lbl_np = onp.asarray(lbl_b)
    arr_np = onp.asarray(arr_b)
    conj_np = onp.asarray(conj_b)
    for j in range(2, N_TRIALS):
        m_ac = (arr_np[:, j] > 0.5) & (conj_np[:, j] > 0.5)
        per_trial[f"j{j}"] = {
            "overall_auroc": round(_compute_auroc_np(probs[:, j], lbl_np[:, j]), 4),
            "array_conj_auroc": round(_compute_auroc_np(probs[m_ac, j], lbl_np[m_ac, j]), 4) if m_ac.any() else 0.5,
            "n_array_conj": int(m_ac.sum()),
        }

    return {
        "overall_auroc": round(_compute_auroc_np(p_v.ravel(), t_v.ravel()), 4),
        "subconditions": sub_aurocs,
        "per_trial_j2_to_j8": per_trial,
    }


def analyze_h2_and_h3_probes(
    core_mat: MultiTaskParams,
    static: MultiTaskStatic,
    hp: MultiTaskCTMHSAHyperparameters,
    max_lag: int,
    ext_b: jax.Array,
    lbl_b: jax.Array,
    arr_b: jax.Array,
    conj_b: jax.Array,
    fix_mode: str = "baseline",
) -> Dict[str, Any]:
    """Run H2 frozen probes (V1_cat, V1_pool, M1, ASSOC, M@q) and H3 cue alignment."""
    n_regions = hp.n_regions
    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    v1_a, v1_b = v1[0::2], (v1[1::2] if len(v1) > 1 else v1)
    m1_idx = [i for i in M1_NODES if i < n_regions] or [0]
    assoc_idx = [i for i in ASSOC_PRED_NODES if i < n_regions] or [min(2, n_regions - 1)]
    pfc_idx = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]

    probe_nodes = [v1[0], pfc_idx[0], m1_idx[0], assoc_idx[0]]
    node_pos = {nid: pos for pos, nid in enumerate(probe_nodes)}
    y_np, M_sub = rollout_with_M_trace(
        core_mat, static, hp, max_lag, ext_b, fix_mode=fix_mode, m_node_indices=probe_nodes
    )
    ext_np = onp.asarray(ext_b)
    lbl_np = onp.asarray(lbl_b)
    arr_np = onp.asarray(arr_b)
    conj_np = onp.asarray(conj_b)

    B = ext_np.shape[1]
    X_v1_cat, X_v1_pool, X_m1_y, X_assoc_y = [], [], [], []
    X_m1_mq, X_assoc_mq, y_ac = [], [], []

    w_q_m1 = core_mat.W_Q[m1_idx[0]]
    w_q_as = core_mat.W_Q[assoc_idx[0]]
    pos_m1 = node_pos[m1_idx[0]]
    pos_as = node_pos[assoc_idx[0]]

    for b in range(B):
        for j in range(2, N_TRIALS):
            if arr_np[b, j] > 0.5 and conj_np[b, j] > 0.5:
                t0 = T_CUE + j * T_TRIAL
                ya = y_np[t0 + 1 : t0 + 6, b][:, v1_a, :].mean(axis=(0, 1))
                yb = y_np[t0 + 1 : t0 + 6, b][:, v1_b, :].mean(axis=(0, 1))
                X_v1_cat.append(y_np[t0 + 1 : t0 + 6, b][:, v1, :].mean(axis=0).ravel())
                X_v1_pool.append(ya + yb)
                X_m1_y.append(y_np[t0 + 2 : t0 + 7, b][:, m1_idx, :].mean(axis=(0, 1)))
                X_assoc_y.append(y_np[t0 + 2 : t0 + 7, b][:, assoc_idx, :].mean(axis=(0, 1)))

                # M @ q at t0+2 for first M1 and ASSOC nodes
                y_m1_in = jnp.asarray(y_np[t0 + 1, b, m1_idx[0]])
                q_m1 = onp.asarray(
                    lateral_inhibit_normalize(
                        jnp.einsum("d,hdk->hk", naka_rushton_n2(jax.nn.relu(y_m1_in), hp.nr_sigma_ac, hp.nr_gain_ac), w_q_m1),
                        inhib=hp.lateral_inhib,
                    )
                )
                X_m1_mq.append(onp.einsum("hvk,hk->hv", M_sub[t0 + 2, b, pos_m1], q_m1).ravel())

                y_as_in = jnp.asarray(y_np[t0 + 1, b, assoc_idx[0]])
                q_as = onp.asarray(
                    lateral_inhibit_normalize(
                        jnp.einsum("d,hdk->hk", naka_rushton_n2(jax.nn.relu(y_as_in), hp.nr_sigma_ac, hp.nr_gain_ac), w_q_as),
                        inhib=hp.lateral_inhib,
                    )
                )
                X_assoc_mq.append(onp.einsum("hvk,hk->hv", M_sub[t0 + 2, b, pos_as], q_as).ravel())
                y_ac.append(lbl_np[b, j])

    y_ac_np = onp.asarray(y_ac, dtype=onp.float64)
    h2_probes = {}
    for pname, X_arr in [
        ("v1_concat", onp.asarray(X_v1_cat)),
        ("v1_pooled", onp.asarray(X_v1_pool)),
        ("m1_y", onp.asarray(X_m1_y)),
        ("m1_Mq", onp.asarray(X_m1_mq)),
        ("assoc_y", onp.asarray(X_assoc_y)),
        ("assoc_Mq", onp.asarray(X_assoc_mq)),
    ]:
        h2_probes[pname] = {
            "ridge_cv_auroc": round(_fit_ridge_cv_auroc(X_arr, y_ac_np), 4),
            "logreg_cv_auroc": round(_fit_logreg_cv_auroc(X_arr, y_ac_np), 4),
        }
    h2_probes["n_array_conj_samples"] = int(len(y_ac_np))
    h2_probes["template_matchers"] = compute_template_matcher_baselines(ext_b, lbl_b, arr_b, conj_b, n_regions)

    # H3: Cue alignment inside V1 M(t) and PFC M(t) across time
    _, colors, shapes, _ = _make_task_banks(hp.d_model)
    all_items = onp.stack([colors[c] + shapes[s] for c in range(4) for s in range(4)], axis=0)
    all_ac = naka_rushton_n2(jax.nn.relu(jnp.asarray(all_items)), sigma=hp.nr_sigma_ac, gain=hp.nr_gain_ac)
    cue_ext = ext_b[2, :, v1[0], :]
    cue_ac = naka_rushton_n2(jax.nn.relu(cue_ext), sigma=hp.nr_sigma_ac, gain=hp.nr_gain_ac)

    h3_regions: Dict[str, Any] = {}
    t_checkpoints = [9, 11, 12, 20, 28, 44, 60, 76]
    n_h = hp.n_heads
    fast_slice = slice(0, max(1, n_h // 2))
    slow_slice = slice(max(1, n_h // 2), n_h)

    for reg_name, node_id in [("v1_0", v1[0]), ("pfc_0", pfc_idx[0])]:
        k_cue = onp.asarray(lateral_inhibit_normalize(jnp.einsum("bd,hdk->bhk", cue_ac, static.W_K[node_id]), inhib=hp.lateral_inhib))
        v_cue = onp.asarray(jax.nn.relu(jnp.einsum("bd,hdv->bhv", cue_ac, static.W_V[node_id])))
        k_all = onp.asarray(lateral_inhibit_normalize(jnp.einsum("id,hdk->ihk", all_ac, static.W_K[node_id]), inhib=hp.lateral_inhib))
        v_unit = v_cue / (onp.linalg.norm(v_cue, axis=-1, keepdims=True) + 1e-8)

        pos_n = node_pos[node_id]
        series = {}
        for t_chk in t_checkpoints:
            pred_c = onp.einsum("bhvk,bhk->bhv", M_sub[t_chk, :, pos_n], k_cue)
            pred_all = onp.einsum("bhvk,ihk->bihv", M_sub[t_chk, :, pos_n], k_all)
            cos_h = (
                (pred_c * v_cue).sum(axis=-1)
                / (onp.linalg.norm(pred_c, axis=-1) * onp.linalg.norm(v_cue, axis=-1) + 1e-8)
            ).mean(axis=0)
            proj_c = (pred_c * v_unit).sum(axis=-1).mean(axis=0)
            proj_all = (pred_all * v_unit[:, None, :, :]).sum(axis=-1).mean(axis=(0, 1))
            margin_h = proj_c - proj_all
            series[f"t{t_chk}"] = {
                "cos_fast_mean": round(float(cos_h[fast_slice].mean()), 4),
                "cos_slow_mean": round(float(cos_h[slow_slice].mean()), 4),
                "cos_slowest": round(float(cos_h[-1]), 4),
                "margin_fast_mean": round(float(margin_h[fast_slice].mean()), 4),
                "margin_slow_mean": round(float(margin_h[slow_slice].mean()), 4),
                "margin_slowest": round(float(margin_h[-1]), 4),
                "pred_norm_slowest": round(float(onp.linalg.norm(pred_c, axis=-1)[:, -1].mean()), 4),
            }
        h3_regions[reg_name] = series

    return {"h2_probes": h2_probes, "h3_cue_alignment": h3_regions}


def verify_slot_swap_invariance(
    core_mat: MultiTaskParams,
    static: MultiTaskStatic,
    hp: MultiTaskCTMHSAHyperparameters,
    max_lag: int,
    ext_b: jax.Array,
    lbl_b: jax.Array,
    arr_b: jax.Array,
    conj_b: jax.Array,
    fix_mode: str = "baseline",
) -> Dict[str, Any]:
    """Verify slot-swap invariance by swapping `v1_a` and `v1_b` channels on eval batches."""
    n_regions = hp.n_regions
    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    v1_a, v1_b = v1[0::2], (v1[1::2] if len(v1) > 1 else v1)
    ext_np = onp.asarray(ext_b).copy()
    if len(v1_a) == len(v1_b) and v1_a != v1_b:
        buf_a = ext_np[:, :, v1_a, :].copy()
        ext_np[:, :, v1_a, :] = ext_np[:, :, v1_b, :]
        ext_np[:, :, v1_b, :] = buf_a
    ext_swapped = jnp.asarray(ext_np)

    m1_idx = jnp.asarray([i for i in M1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    win_idx = jnp.asarray(
        [onp.arange(T_CUE + j * T_TRIAL + 2, T_CUE + j * T_TRIAL + 7) for j in range(N_TRIALS)]
    )

    def _probs(eb):
        _, diag = rollout_vsearch_variant(
            core_mat, static, make_zero_state(eb.shape[1], hp, max_lag), eb, hp,
            fix_mode=fix_mode, use_checkpoint=False,
        )
        m1 = jnp.mean(diag.y[:, :, m1_idx, 0], axis=-1)
        resp = jnp.mean(m1[win_idx, :], axis=1).T
        return onp.asarray(jax.nn.sigmoid(core_mat.readout_scale * resp + core_mat.readout_bias))[:, 2:]

    p_orig = _probs(ext_b)
    p_swap = _probs(ext_swapped)
    t_v = onp.asarray(lbl_b)[:, 2:]
    m_ac = (onp.asarray(arr_b)[:, 2:] > 0.5) & (onp.asarray(conj_b)[:, 2:] > 0.5)
    return {
        "orig_overall_auroc": round(_compute_auroc_np(p_orig.ravel(), t_v.ravel()), 4),
        "swapped_overall_auroc": round(_compute_auroc_np(p_swap.ravel(), t_v.ravel()), 4),
        "orig_ac_auroc": round(_compute_auroc_np(p_orig[m_ac], t_v[m_ac]), 4),
        "swapped_ac_auroc": round(_compute_auroc_np(p_swap[m_ac], t_v[m_ac]), 4),
        "max_prob_abs_diff": round(float(onp.max(onp.abs(p_orig - p_swap))), 6),
        "mean_prob_abs_diff": round(float(onp.mean(onp.abs(p_orig - p_swap))), 6),
    }


def train_single_task_ds003500(
    anatomy: Dict[str, Any],
    n_steps: int = 400,
    lr_max: float = 3.5e-3,
    region_rank: int = 0,
    seed: int = 42,
    fix_mode: str = "baseline",
    batch_size: int = 16,
    eval_batch_size: int = 256,
    d_model: int = 64,
    n_heads: int = 8,
    d_k: int = 16,
    joint_3task_check: bool = False,
    init_checkpoint: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[UnifiedParams, MultiTaskStatic, MultiTaskCTMHSAHyperparameters, int, Dict[str, Any]]:
    """Train `CT-MHSA` on single-task `ds003500` (behavior-only) and return detailed metrics."""
    t_start = time.perf_counter()
    if init_checkpoint is not None:
        up, cfg_loaded, _, saved = load_multitask_checkpoint(init_checkpoint)
        cfg = cfg_loaded._replace(
            n_steps=n_steps,
            lr_max=lr_max,
            lr_min=lr_max * 0.1,
            warmup_steps=min(25, max(5, n_steps // 10)),
            batch_openneuro=batch_size,
            supervise_openneuro_brain=False,
            matmul_precision="tensorfloat32" if jax.default_backend() == "gpu" else "float32",
            seed=seed,
        )
        _, static, hp, max_lag = init_unified_params(
            cfg, jax.random.PRNGKey(cfg_loaded.seed), anatomy["c_anat"], anatomy["lengths"], anatomy["h_lvl"],
            n_audio_feats=int(up.seeg.W_audio_in.shape[0]),
        )
        static = static._replace(**saved)
        region_rank = cfg.region_rank
        d_model = cfg.d_model
        n_heads = cfg.n_heads
        d_k = cfg.d_k
    else:
        cfg = MultiTaskTrainerConfig(
            d_model=d_model,
            n_heads=n_heads,
            d_k=d_k,
            tie_regions=True,
            region_rank=region_rank,
            region_basis_mode="harmonic",
            connectome_mode="real",
            precision_mode="dual",
            supervise_openneuro_brain=False,
            freeze_conn_mult=True,
            tie_node_bias=True,
            tie_prec_beta=True,
            n_steps=n_steps,
            lr_max=lr_max,
            lr_min=lr_max * 0.1,
            warmup_steps=min(25, max(5, n_steps // 10)),
            batch_openneuro=batch_size,
            matmul_precision="tensorfloat32" if jax.default_backend() == "gpu" else "float32",
            seed=seed,
        )
        up, static, hp, max_lag = init_unified_params(
            cfg, jax.random.PRNGKey(seed), anatomy["c_anat"], anatomy["lengths"], anatomy["h_lvl"]
        )
    n_regions = hp.n_regions
    freeze_embed = cfg.region_basis_mode == "harmonic"
    m1_idx = jnp.asarray([i for i in M1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    win_idx = jnp.asarray(
        [onp.arange(T_CUE + j * T_TRIAL + 2, T_CUE + j * T_TRIAL + 7) for j in range(N_TRIALS)]
    )

    def _mat_core(p: UnifiedParams) -> MultiTaskParams:
        return _materialize_core_params(
            p, n_regions,
            freeze_region_embed=freeze_embed,
            freeze_conn_mult=cfg.freeze_conn_mult,
            tie_node_bias=cfg.tie_node_bias,
            tie_prec_beta=cfg.tie_prec_beta,
        )

    def _basis_reg(p: UnifiedParams) -> jax.Array:
        if p.lowrank is None or cfg.basis_l2 <= 0.0:
            return jnp.float32(0.0)
        leaves = [getattr(p.lowrank, k) for k in ("dW_Q", "dW_Y", "dW_E", "dW_gate_ret", "db_gate_ret", "dW_gate_err", "db_gate_err", "dW_loc")]
        ms = sum(jnp.mean(x * x) for x in leaves) / float(len(leaves))
        return jnp.float32(cfg.basis_l2) * ms

    def _beh_loss(p: UnifiedParams, ext_b, lbl_b, pos_w: float):
        p_core = _mat_core(p)
        st0 = make_zero_state(ext_b.shape[1], hp, max_lag)
        _, diag = rollout_vsearch_variant(p_core, static, st0, ext_b, hp, fix_mode=fix_mode, use_checkpoint=True)
        m1 = jnp.mean(diag.y[:, :, m1_idx, 0], axis=-1)
        resp = jnp.mean(m1[win_idx, :], axis=1).T
        lg = (p_core.readout_scale * resp + p_core.readout_bias)[:, 2:]
        tgt = lbl_b[:, 2:]
        bce = jnp.maximum(lg, 0.0) - lg * tgt + jnp.logaddexp(0.0, -jnp.abs(lg))
        return jnp.mean(bce * jnp.where(tgt > 0.5, pos_w, 1.0)) + _basis_reg(p)

    with jax.default_matmul_precision(cfg.matmul_precision):
        @jax.jit
        def train_step_single(p, opt_st, step_key, lr):
            ext3, lbl3, _, _ = sample_ds003500_jax(step_key, batch_size, d_model, n_regions)
            loss, grads = jax.value_and_grad(lambda pr: _beh_loss(pr, ext3, lbl3, 1.5))(p)
            grads = grads._replace(core=grads.core._replace(conn_log_mult=jnp.zeros_like(grads.core.conn_log_mult)))
            p_n, opt_n, gn = _adamw_step(p, grads, opt_st, lr=lr, clip_norm=cfg.clip_norm, wd=cfg.weight_decay)
            if freeze_embed and p_n.lowrank is not None:
                p_n = p_n._replace(lowrank=p_n.lowrank._replace(region_embed=p.lowrank.region_embed))
            p_n = p_n._replace(core=p_n.core._replace(conn_log_mult=p.core.conn_log_mult))
            return p_n, opt_n, loss, gn

        @jax.jit
        def train_chunk_single(p, opt_st, keys_chunk, lrs_chunk):
            def body(carry, kl):
                pr, ost = carry
                k_s, lr_s = kl
                pr_n, ost_n, l_s, gn_s = train_step_single(pr, ost, k_s, lr_s)
                return (pr_n, ost_n), (l_s, gn_s)
            (p_end, opt_end), (losses_c, gns_c) = jax.lax.scan(body, (p, opt_st), (keys_chunk, lrs_chunk))
            return p_end, opt_end, losses_c[0], losses_c[-1], gns_c[-1]

        @jax.jit
        def train_step_joint3(p, opt_st, b116, b148, b3500, lr):
            def _norm_tree(g):
                nrm = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(g)) + 1e-12)
                return jax.tree_util.tree_map(lambda x: x / nrm, g)

            l1, g1 = jax.value_and_grad(lambda pr: _beh_loss(pr, b116[0], b116[1], 2.5))(p)
            l2, g2 = jax.value_and_grad(lambda pr: _beh_loss(pr, b148[0], b148[1], 2.0))(p)
            l3, g3 = jax.value_and_grad(lambda pr: _beh_loss(pr, b3500[0], b3500[1], 1.5))(p)
            g1n, g2n, g3n = _norm_tree(g1), _norm_tree(g2), _norm_tree(g3)
            grads = jax.tree_util.tree_map(lambda a, b, c: (a + b + c) / 3.0, g1n, g2n, g3n)
            grads = grads._replace(core=grads.core._replace(conn_log_mult=jnp.zeros_like(grads.core.conn_log_mult)))
            grads = _norm_tree(grads)
            p_n, opt_n, gn = _adamw_step(p, grads, opt_st, lr=lr, clip_norm=cfg.clip_norm, wd=cfg.weight_decay)
            if freeze_embed and p_n.lowrank is not None:
                p_n = p_n._replace(lowrank=p_n.lowrank._replace(region_embed=p.lowrank.region_embed))
            p_n = p_n._replace(core=p_n.core._replace(conn_log_mult=p.core.conn_log_mult))
            return p_n, opt_n, (l1, l2, l3), gn

        opt_st = _adamw_init(up)
        rng_tr = onp.random.default_rng(seed + 100)
        loss_trace = []
        step_ms = []

        # Deterministic held-out evaluation batch (generated once so optional milestone logging is exact)
        rng_ev = onp.random.default_rng(777)
        ev_ext3, ev_lbl3, ev_arr3, ev_conj3 = sample_ds003500_batch(rng_ev, eval_batch_size, d_model, n_regions)

        if not joint_3task_check:
            lrs_all = onp.array([
                cfg.lr_max * (s + 1) / max(cfg.warmup_steps, 1)
                if s < cfg.warmup_steps
                else cfg.lr_min + (cfg.lr_max - cfg.lr_min) * 0.5 * (1.0 + onp.cos(onp.pi * (s - cfg.warmup_steps) / max(n_steps - cfg.warmup_steps, 1)))
                for s in range(n_steps)
            ], dtype=onp.float32)
            all_keys = jax.random.split(jax.random.PRNGKey(seed + 1000), n_steps)
            chunk_sz = 100 if n_steps >= 200 and n_steps % 100 == 0 else n_steps
            for c0 in range(0, n_steps, chunk_sz):
                c1 = min(c0 + chunk_sz, n_steps)
                t0 = time.perf_counter()
                up, opt_st, l_first, l_val, gn = train_chunk_single(
                    up, opt_st, all_keys[c0:c1], jnp.asarray(lrs_all[c0:c1])
                )
                jax.block_until_ready(l_val)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if c0 > 0 or (c1 - c0) >= 50:
                    step_ms.append(dt_ms / float(c1 - c0))
                if c0 == 0:
                    loss_trace.append({"step": 0, "loss_3500": round(float(l_first), 4), "gnorm": round(float(gn), 4)})
                loss_trace.append({"step": int(c1 - 1), "loss_3500": round(float(l_val), 4), "gnorm": round(float(gn), 4)})
                if verbose:
                    print(f"  [{fix_mode}|r{region_rank}|lr={lr_max}|s{seed}] step {c1:4d}/{n_steps} loss={float(l_val):.4f} ({dt_ms/1000:.1f}s)", flush=True)
        else:
            for s in range(n_steps):
                if s < cfg.warmup_steps:
                    lr_v = cfg.lr_max * (s + 1) / max(cfg.warmup_steps, 1)
                else:
                    cos_d = 0.5 * (1.0 + onp.cos(onp.pi * (s - cfg.warmup_steps) / max(n_steps - cfg.warmup_steps, 1)))
                    lr_v = cfg.lr_min + (cfg.lr_max - cfg.lr_min) * cos_d

                t0 = time.perf_counter()
                b116 = sample_ds000116_batch(rng_tr, batch_size, d_model, n_regions)
                b148 = sample_ds000148_batch(rng_tr, batch_size, d_model, n_regions)
                b3500 = sample_ds003500_batch(rng_tr, batch_size, d_model, n_regions)
                up, opt_st, (l1, l2, l3), gn = train_step_joint3(up, opt_st, b116, b148, b3500, jnp.float32(lr_v))
                l_val = l3
                if s in (0, 1, 5, 10) or (s + 1) % max(n_steps // 4, 1) == 0 or s == n_steps - 1:
                    jax.block_until_ready(l_val)
                    if s >= 2:
                        step_ms.append((time.perf_counter() - t0) * 1000.0)
                if s == 0 or (s + 1) % max(n_steps // 4, 1) == 0 or s == n_steps - 1:
                    loss_trace.append({"step": int(s), "loss_3500": round(float(l_val), 4), "gnorm": round(float(gn), 4)})
                    if verbose:
                        print(f"  [{fix_mode}|r{region_rank}|lr={lr_max}|s{seed}] step {s+1:4d}/{n_steps} loss={float(l_val):.4f}", flush=True)

        core_mat = _mat_core(up)
        ds3500_eval = eval_ds003500_detailed(
            core_mat, static, hp, max_lag, ev_ext3, ev_lbl3, ev_arr3, ev_conj3, fix_mode=fix_mode
        )
        shortcut_chk = verify_pooled_v1_shortcut_invariance(ev_ext3, ev_lbl3, ev_arr3, ev_conj3, n_regions)

        extra = {}
        if joint_3task_check:
            ev_116 = sample_ds000116_batch(rng_ev, eval_batch_size, d_model, n_regions)
            ev_148 = sample_ds000148_batch(rng_ev, eval_batch_size, d_model, n_regions)
            for tname, eb, lb in [("ds000116", ev_116[0], ev_116[1]), ("ds000148", ev_148[0], ev_148[1])]:
                _, d_t = rollout_vsearch_variant(core_mat, static, make_zero_state(eb.shape[1], hp, max_lag), eb, hp, fix_mode=fix_mode, use_checkpoint=False)
                m1 = jnp.mean(d_t.y[:, :, m1_idx, 0], axis=-1)
                pr = onp.asarray(jax.nn.sigmoid(core_mat.readout_scale * jnp.mean(m1[win_idx, :], axis=1).T + core_mat.readout_bias))[:, 2:]
                extra[f"{tname}_beh_auroc"] = round(_compute_auroc_np(pr.ravel(), onp.asarray(lb)[:, 2:].ravel()), 4)

    finite_ok = all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(up))
    result = {
        "config": {
            "n_steps": int(n_steps),
            "lr_max": float(lr_max),
            "region_rank": int(region_rank),
            "seed": int(seed),
            "fix_mode": fix_mode,
            "batch_size": int(batch_size),
            "eval_batch_size": int(eval_batch_size),
            "joint_3task_check": bool(joint_3task_check),
        },
        "finite_parameters": finite_ok,
        "wall_s": round(time.perf_counter() - t_start, 2),
        "step_median_ms": round(float(onp.median(step_ms)), 2) if step_ms else 0.0,
        "loss_trace": loss_trace,
        "ds003500_eval": ds3500_eval,
        "shortcut_invariance": shortcut_chk,
        **extra,
    }
    return up, static, hp, max_lag, result


def inspect_stage1b_checkpoints(
    ckpt_dir: str,
    schaefer_npz: str = DEFAULT_SCHAEFER_NPZ,
    eval_batch_size: int = 128,
) -> Dict[str, Any]:
    """Run H2 & H3 diagnostics on the two Stage 1B checkpoints."""
    anat = load_schaefer100_anatomy(schaefer_npz)
    out: Dict[str, Any] = {}
    for arm_name, fname in [
        ("r10_real", "hrf_locked_holdout_r10_real_ckpt.npz"),
        ("r0_tied", "hrf_locked_holdout_r0_tied_ckpt.npz"),
    ]:
        path = os.path.join(ckpt_dir, fname)
        up, cfg, _, saved = load_multitask_checkpoint(path)
        _, static, hp, max_lag = init_unified_params(
            cfg, jax.random.PRNGKey(cfg.seed), anat["c_anat"], anat["lengths"], anat["h_lvl"],
            n_audio_feats=int(up.seeg.W_audio_in.shape[0]),
        )
        static = static._replace(**saved)
        core_mat = _materialize_core_params(
            up, hp.n_regions,
            freeze_conn_mult=cfg.freeze_conn_mult,
            tie_node_bias=cfg.tie_node_bias,
            tie_prec_beta=cfg.tie_prec_beta,
        )
        rng = onp.random.default_rng(777)
        ext, lbl, arr, conj = sample_ds003500_batch(rng, eval_batch_size, cfg.d_model, hp.n_regions)
        eval_d = eval_ds003500_detailed(core_mat, static, hp, max_lag, ext, lbl, arr, conj, fix_mode="baseline")
        probes = analyze_h2_and_h3_probes(core_mat, static, hp, max_lag, ext, lbl, arr, conj, fix_mode="baseline")
        shortcut = verify_pooled_v1_shortcut_invariance(ext, lbl, arr, conj, hp.n_regions)
        swap = verify_slot_swap_invariance(core_mat, static, hp, max_lag, ext, lbl, arr, conj, fix_mode="baseline")
        out[arm_name] = {
            "ds003500_eval": eval_d,
            "shortcut_invariance": shortcut,
            "slot_swap_invariance": swap,
            **probes,
        }
    return out


def _aggregate_seed_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize mean +/- std across seeds for a group of runs."""
    def _ms(vals):
        a = onp.asarray(vals, dtype=onp.float64)
        return {"mean": round(float(a.mean()), 4), "std": round(float(a.std(ddof=0)), 4)}

    ov = [r["ds003500_eval"]["overall_auroc"] for r in runs]
    subs = {}
    for sub in ("Single-Feature", "Single-Conjunction", "Array-Feature", "Array-Conjunction"):
        subs[sub] = _ms([r["ds003500_eval"]["subconditions"][sub] for r in runs])
    return {
        "n_seeds": len(runs),
        "overall_auroc": _ms(ov),
        "subconditions": subs,
        "all_shortcut_chance": all(r["shortcut_invariance"]["passes_chance_bound"] for r in runs),
        "per_seed": runs,
    }


def _write_json_atomic(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def run_full_experiment(
    schaefer_npz: str = DEFAULT_SCHAEFER_NPZ,
    stage1b_ckpt_dir: Optional[str] = None,
    out_json: str = "docs/multitask/results/stage2e_vsearch_binding_diagnosis.json",
    seeds: Sequence[int] = (42, 43, 44),
    fix_n_steps: int = 1000,
    batch_size: int = 16,
    eval_batch_size: int = 256,
    phases: Sequence[str] = ("stage1b", "h1", "part2", "joint3"),
) -> Dict[str, Any]:
    """Run Part 1 (Stage 1B probes + H1 sweep) and Part 2 (candidate fixes A/B/AB/C) pipeline."""
    anat = load_schaefer100_anatomy(schaefer_npz)
    if os.path.exists(out_json):
        with open(out_json) as f:
            report = json.load(f)
    else:
        report = {}
    report.update({
        "schema_version": "stage2e_vsearch_binding_diagnosis_v1",
        "device": str(jax.devices()[0]),
        "jax_version": jax.__version__,
        "minimal_diff_snippet": MINIMAL_DIFF_SNIPPET,
    })

    if "stage1b" in phases and stage1b_ckpt_dir and os.path.isdir(stage1b_ckpt_dir):
        print("=== Part 1A: Inspecting Stage 1B Checkpoints (H2 & H3) ===", flush=True)
        report["stage1b_checkpoint_probes"] = inspect_stage1b_checkpoints(
            stage1b_ckpt_dir, schaefer_npz=schaefer_npz, eval_batch_size=128
        )
        _write_json_atomic(out_json, report)

    # Part 1B: H1 single-task ds003500 sweep
    if any(p in phases for p in ("h1", "h1_r0_400", "h1_r0_1000", "h1_r10_400", "h1_r10_1000")):
        print("=== Part 1B: H1 Single-Task ds003500 Sweep ===", flush=True)
        h1_results: Dict[str, Any] = report.get("h1_single_task_sweep", {})
        h1_probe_runs: Dict[str, Any] = report.get("h1_mechanistic_probes", {})
        h1_grid = []
        for region_rank in (0, 10):
            for n_steps in (400, 1000):
                tag = f"h1_r{region_rank}_{n_steps}"
                if "h1" in phases or tag in phases:
                    for lr_max in (1e-3, 3.5e-3):
                        h1_grid.append((region_rank, lr_max, n_steps))

        for region_rank, lr_max, n_steps in h1_grid:
            jax.clear_caches()
            key = f"r{region_rank}_lr{lr_max:.0e}_steps{n_steps}"
            runs = []
            for sd in seeds:
                up, st, hp, ml, res = train_single_task_ds003500(
                    anat, n_steps=n_steps, lr_max=lr_max, region_rank=region_rank,
                    seed=sd, fix_mode="baseline", batch_size=batch_size, eval_batch_size=eval_batch_size,
                )
                runs.append(res)
                if sd == seeds[0] and lr_max == 3.5e-3 and n_steps == 1000:
                    rng_p = onp.random.default_rng(777)
                    eb, lb, ab, cb = sample_ds003500_batch(rng_p, 128, hp.d_model, hp.n_regions)
                    cm = _materialize_core_params(
                        up, hp.n_regions, freeze_region_embed=True, freeze_conn_mult=True,
                        tie_node_bias=True, tie_prec_beta=True,
                    )
                    h1_probe_runs[key] = analyze_h2_and_h3_probes(cm, st, hp, ml, eb, lb, ab, cb, fix_mode="baseline")
            h1_results[key] = _aggregate_seed_runs(runs)
            report["h1_single_task_sweep"] = h1_results
            report["h1_mechanistic_probes"] = h1_probe_runs
            _write_json_atomic(out_json, report)
            print(
                f"  H1 {key}: ov={h1_results[key]['overall_auroc']['mean']:.4f}, "
                f"AC={h1_results[key]['subconditions']['Array-Conjunction']['mean']:.4f}",
                flush=True,
            )

    # Part 2: Candidate Fixes A, B, AB, and Slot-Asymmetry / Rank-10 comparison (C)
    arm_groups = {
        "part2_base_r0": [("baseline_r0", "baseline", 0, 2e-3)],
        "part2_base_r10": [("baseline_r10", "baseline", 10, 2e-3)],
        "part2_fix_a_r10": [("fix_a_r10", "fix_a", 10, 2e-3)],
        "part2_fix_b_r10": [("fix_b_r10", "fix_b", 10, 2e-3)],
        "part2_fix_ab_r0": [("fix_ab_r0", "fix_ab", 0, 3.5e-3)],
        "part2_fix_ab_r10": [("fix_ab_r10", "fix_ab", 10, 2e-3)],
    }
    if "part2" in phases or any(p in phases for p in arm_groups):
        print(f"=== Part 2: Candidate Biophysical Binding Fixes ({fix_n_steps} steps, N={len(seeds)} seeds) ===", flush=True)
        fix_arms = []
        if "part2" in phases:
            for grp in arm_groups.values():
                fix_arms.extend(grp)
        else:
            for p_tag, grp in arm_groups.items():
                if p_tag in phases:
                    fix_arms.extend(grp)

        part2_results: Dict[str, Any] = report.get("part2_binding_fixes", {})
        part2_probes: Dict[str, Any] = report.get("part2_mechanistic_probes_and_swap", {})
        for arm_name, fm, rnk, arm_lr in fix_arms:
            jax.clear_caches()
            runs = []
            for sd in seeds:
                up, st, hp, ml, res = train_single_task_ds003500(
                    anat, n_steps=fix_n_steps, lr_max=arm_lr, region_rank=rnk,
                    seed=sd, fix_mode=fm, batch_size=batch_size, eval_batch_size=eval_batch_size,
                )
                runs.append(res)
                if sd == seeds[0]:
                    rng_p = onp.random.default_rng(777)
                    eb, lb, ab, cb = sample_ds003500_batch(rng_p, 128, hp.d_model, hp.n_regions)
                    cm = _materialize_core_params(
                        up, hp.n_regions, freeze_region_embed=True, freeze_conn_mult=True,
                        tie_node_bias=True, tie_prec_beta=True,
                    )
                    part2_probes[arm_name] = {
                        **analyze_h2_and_h3_probes(cm, st, hp, ml, eb, lb, ab, cb, fix_mode=fm),
                        "slot_swap_invariance": verify_slot_swap_invariance(cm, st, hp, ml, eb, lb, ab, cb, fix_mode=fm),
                    }
            part2_results[arm_name] = _aggregate_seed_runs(runs)
            report["part2_binding_fixes"] = part2_results
            report["part2_mechanistic_probes_and_swap"] = part2_probes
            _write_json_atomic(out_json, report)
            print(
                f"  Part2 {arm_name}: ov={part2_results[arm_name]['overall_auroc']['mean']:.4f}, "
                f"AC={part2_results[arm_name]['subconditions']['Array-Conjunction']['mean']:.4f}",
                flush=True,
            )

    # Joint 3-task non-regression check (Oddball + 2-Back + Visual Search) on fix_a / fix_ab vs baseline
    joint_arms = []
    if "joint3" in phases or "joint3_base" in phases:
        joint_arms.append(("baseline_r10_joint3", "baseline"))
    if "joint3_fix_a" in phases:
        joint_arms.append(("fix_a_r10_joint3", "fix_a"))
    if "joint3" in phases or "joint3_fix_ab" in phases:
        joint_arms.append(("fix_ab_r10_joint3", "fix_ab"))
    if joint_arms:
        j_steps = min(fix_n_steps, 800)
        print(f"=== Part 2B: Joint 3-Task Non-Regression ({j_steps} steps, N={len(seeds)} seeds) ===", flush=True)
        joint3: Dict[str, Any] = report.get("part2_joint_3task_nonregression", {})
        for jname, fm in joint_arms:
            jax.clear_caches()
            jruns = []
            for sd in seeds:
                _, _, _, _, res = train_single_task_ds003500(
                    anat, n_steps=j_steps, lr_max=2e-3, region_rank=10,
                    seed=sd, fix_mode=fm, batch_size=batch_size, eval_batch_size=eval_batch_size,
                    joint_3task_check=True,
                )
                jruns.append(res)
            agg = _aggregate_seed_runs(jruns)
            agg["ds000116_beh_auroc"] = {
                "mean": round(float(onp.mean([r["ds000116_beh_auroc"] for r in jruns])), 4),
                "std": round(float(onp.std([r["ds000116_beh_auroc"] for r in jruns])), 4),
            }
            agg["ds000148_beh_auroc"] = {
                "mean": round(float(onp.mean([r["ds000148_beh_auroc"] for r in jruns])), 4),
                "std": round(float(onp.std([r["ds000148_beh_auroc"] for r in jruns])), 4),
            }
            joint3[jname] = agg
            report["part2_joint_3task_nonregression"] = joint3
            _write_json_atomic(out_json, report)

    print(f"Saved diagnostic report to {out_json}", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser(description="Track B3 visual search retinotopic binding diagnosis.")
    ap.add_argument("--schaefer-npz", default=DEFAULT_SCHAEFER_NPZ)
    ap.add_argument("--stage1b-ckpt-dir", default=None)
    ap.add_argument("--out-json", default="docs/multitask/results/stage2e_vsearch_binding_diagnosis.json")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--fix-n-steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=256)
    ap.add_argument(
        "--phases",
        nargs="+",
        default=["stage1b", "h1", "part2", "joint3"],
        choices=[
            "stage1b", "h1", "h1_r0_400", "h1_r0_1000", "h1_r10_400", "h1_r10_1000",
            "part2", "part2_base_r0", "part2_base_r10", "part2_fix_a_r10",
            "part2_fix_b_r10", "part2_fix_ab_r0", "part2_fix_ab_r10",
            "joint3", "joint3_base", "joint3_fix_a", "joint3_fix_ab",
        ],
    )
    args = ap.parse_args()
    run_full_experiment(
        schaefer_npz=args.schaefer_npz,
        stage1b_ckpt_dir=args.stage1b_ckpt_dir,
        out_json=args.out_json,
        seeds=args.seeds,
        fix_n_steps=args.fix_n_steps,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        phases=args.phases,
    )


if __name__ == "__main__":
    main()
