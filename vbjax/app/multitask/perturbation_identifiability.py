"""Perturbation Jacobian SVD identifiability & Moran null audit for multi-task CT-MHSA.

Implements Stage 3 Track B4:
1. Standardized parameterization of 20 intrinsic biophysical/circuit perturbation axes
   (`coupling_g`, `self_recurrence`, `dt_gamma_fast/slow`, `gamma_sens/assoc`,
   `write_eta_fast/slow`, `nr_sigma_ac`, `lateral_inhib`, `prec_log_beta_sens/assoc`,
   `c_eff_td_a2s`, `c_eff_bu_s2a`, `W_loc_scale`, `W_E_scale`, `W_Y_scale`, and top-3
   `harm10` regional loading directions) with zero algebraic leakage into readouts.
2. Exact forward-mode `jax.jvp` of HRF-BOLD GLM contrasts and within-run FC across
   `P3 Task-Switch`, `P5 BART`, and `P2 AVH Speech` under both `hga + 0.5*rms(y)` and
   gate-independent `rms(y)` (`y`-only) readouts.
3. Leak-free independent-control empirical target construction (`ctrl_train` vs
   `ctrl_test`), nuisance orthogonalization (`| -sim_BOLD_base, -CTRL_indep, -h_lvl`),
   SVD effective-rank & collinearity spectrum analysis, and 1,000-surrogate Moran
   Spectral Randomization (MSR) tests with Benjamini-Hochberg FDR control.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as onp

from vbjax.app.multitask.bold_operator import simulate_trial_sequence_bold
from vbjax.app.multitask.tasks_ext import (
    A1_NODES,
    N_TRIALS,
    N_TRIALS_SW,
    PFC_NODES,
    T_CUE,
    T_CUE_SW,
    T_TRIAL,
    T_TRIAL_SW,
    make_ds004302_speech_hierarchy_batch,
    sample_ds000030_bart_batch,
    sample_ds000030_taskswitch_batch,
)
from vbjax.app.multitask.trainer import (
    MultiTaskTrainerConfig,
    UnifiedParams,
    _build_audio_ext_seq,
    _make_task_banks,
    _materialize_core_params,
    init_unified_params,
    load_multitask_checkpoint,
    load_schaefer100_anatomy,
)
from vbjax.multitask_ct_mhsa import (
    MultiTaskCTMHSAHyperparameters,
    MultiTaskParams,
    MultiTaskStatic,
    make_zero_state,
    rollout_multitask,
)

# Natural unit delta = 0.1 (10% relative multiplicative change or 0.1 log-unit shift).
PERTURBATION_STEP_UNIT: float = 0.1

SHARED_17_AXES: Tuple[str, ...] = (
    "coupling_g",
    "self_recurrence",
    "dt_gamma_fast",
    "dt_gamma_slow",
    "gamma_sens",
    "gamma_assoc",
    "write_eta_fast",
    "write_eta_slow",
    "nr_sigma_ac",
    "lateral_inhib",
    "prec_log_beta_sens",
    "prec_log_beta_assoc",
    "c_eff_td_a2s",
    "c_eff_bu_s2a",
    "W_loc_scale",
    "W_E_scale",
    "W_Y_scale",
)

HARM10_3_AXES: Tuple[str, ...] = (
    "harm10_load_0",
    "harm10_load_1",
    "harm10_load_2",
)

ALL_20_AXES: Tuple[str, ...] = SHARED_17_AXES + HARM10_3_AXES

AXIS_DESCRIPTIONS: Dict[str, str] = {
    "coupling_g": "Global long-range SC gain exp(0.1 * theta) * coupling_g",
    "self_recurrence": "Global local self-recurrence exp(0.1 * theta) * self_recurrence",
    "dt_gamma_fast": "Fast-head (0..H/2-1) memory decay rate exp(0.1 * theta) * gamma_nh",
    "dt_gamma_slow": "Slow-head (H/2..H-1) memory decay rate exp(0.1 * theta) * gamma_nh",
    "gamma_sens": "Sensory (h_lvl < 0.2) memory decay rate exp(0.1 * theta) * gamma_nh",
    "gamma_assoc": "Associative (h_lvl > 0.5) memory decay rate exp(0.1 * theta) * gamma_nh",
    "write_eta_fast": "Fast-head (0..H/2-1) memory write rate exp(0.1 * theta) * eta_h",
    "write_eta_slow": "Slow-head (H/2..H-1) memory write rate exp(0.1 * theta) * eta_h",
    "nr_sigma_ac": "Naka-Rushton half-saturation exp(0.1 * theta) * nr_sigma_ac",
    "lateral_inhib": "Lateral key inhibition exp(0.1 * theta) * lateral_inhib",
    "prec_log_beta_sens": "Sensory precision sensitivity prec_log_beta + 0.1 * theta * (1 - h_lvl)",
    "prec_log_beta_assoc": "Associative precision sensitivity prec_log_beta + 0.1 * theta * h_lvl",
    "c_eff_td_a2s": "Top-down SC (h_src > 0.5 -> h_dst < 0.2) conn_log_mult + 0.1 * theta",
    "c_eff_bu_s2a": "Bottom-up SC (h_src < 0.2 -> h_dst > 0.5) conn_log_mult + 0.1 * theta",
    "W_loc_scale": "Local dendritic coupling matrix scale exp(0.1 * theta) * W_loc",
    "W_E_scale": "Error-port output gain exp(0.1 * theta) * W_E",
    "W_Y_scale": "Retrieval-port output gain exp(0.1 * theta) * W_Y",
    "harm10_load_0": "Connectome harmonic mode-0 regional loading exp(0.1 * theta) * embed[:,0]",
    "harm10_load_1": "Connectome harmonic mode-1 regional loading exp(0.1 * theta) * embed[:,1]",
    "harm10_load_2": "Connectome harmonic mode-2 regional loading exp(0.1 * theta) * embed[:,2]",
}

# The 8 clinical patient-minus-control contrasts passing Stage 0B (sh50 mean r > 0.30).
PASSING_CLINICAL_CONTRASTS: Tuple[Dict[str, str], ...] = (
    {
        "id": "p3_schz_glm_sw_ns",
        "pilot": "p3_ds000030_taskswitch",
        "comparison": "SCHZ_minus_CTRL",
        "contrast": "glm_sw_ns",
        "kind": "glm",
        "sim_key": "p3_glm_sw_ns",
        "sh50_mean_r": 0.4799,
    },
    {
        "id": "p3_bip_glm_incong_cong",
        "pilot": "p3_ds000030_taskswitch",
        "comparison": "BIPOLAR_minus_CTRL",
        "contrast": "glm_incong_cong",
        "kind": "glm",
        "sim_key": "p3_glm_incong_cong",
        "sh50_mean_r": 0.3274,
    },
    {
        "id": "p5_bip_glm_risk_param",
        "pilot": "p5_ds000030_bart",
        "comparison": "BIPOLAR_minus_CTRL",
        "contrast": "glm_risk_param",
        "kind": "glm",
        "sim_key": "p5_glm_risk_param",
        "sh50_mean_r": 0.3132,
    },
    {
        "id": "p3_schz_glm_incong_cong",
        "pilot": "p3_ds000030_taskswitch",
        "comparison": "SCHZ_minus_CTRL",
        "contrast": "glm_incong_cong",
        "kind": "glm",
        "sim_key": "p3_glm_incong_cong",
        "sh50_mean_r": 0.3117,
    },
    {
        "id": "p2_avhp_glm_sent_gt_rev",
        "pilot": "p2_ds004302_avh_speech",
        "comparison": "AVHp_minus_HC",
        "contrast": "sent_gt_rev",
        "kind": "glm",
        "sim_key": "p2_glm_sent_gt_rev",
        "sh50_mean_r": 0.3076,
    },
    {
        "id": "p3_schz_fc",
        "pilot": "p3_ds000030_taskswitch",
        "comparison": "SCHZ_minus_CTRL",
        "contrast": "fc",
        "kind": "fc",
        "sim_key": "p3_fc_total_triu",
        "sh50_mean_r": 0.3868,
    },
    {
        "id": "p5_schz_fc",
        "pilot": "p5_ds000030_bart",
        "comparison": "SCHZ_minus_CTRL",
        "contrast": "fc",
        "kind": "fc",
        "sim_key": "p5_fc_total_triu",
        "sh50_mean_r": 0.3861,
    },
    {
        "id": "p2_avhm_fc",
        "pilot": "p2_ds004302_avh_speech",
        "comparison": "AVHm_minus_HC",
        "contrast": "fc",
        "kind": "fc",
        "sim_key": "p2_fc_total_triu",
        "sh50_mean_r": 0.3538,
    },
)


def apply_intrinsic_perturbation(
    up: UnifiedParams,
    static: MultiTaskStatic,
    hp: MultiTaskCTMHSAHyperparameters,
    cfg: MultiTaskTrainerConfig,
    theta: jax.Array,
    step_unit: float = PERTURBATION_STEP_UNIT,
) -> Tuple[MultiTaskParams, MultiTaskStatic, MultiTaskCTMHSAHyperparameters]:
    """Apply standardized 20-axis intrinsic circuit perturbation at tangent point `theta`.

    Zero modifications to readout proxies (`hga_dendritic` or `rms(y)`): perturbations
    enter exclusively through biophysical/circuit parameters and hyperparameters.
    """
    n_regions = int(hp.n_regions)
    n_heads = int(hp.n_heads)
    if theta.shape != (len(ALL_20_AXES),):
        raise ValueError(f"Expected theta shape ({len(ALL_20_AXES)},), got {theta.shape}")

    dtype = theta.dtype
    u = jnp.asarray(step_unit, dtype=dtype)

    # 1. Perturb lowrank harmonic regional loadings (modes 0, 1, 2) before materializing.
    up_pert = up
    if up.lowrank is not None:
        r_avail = int(up.lowrank.region_embed.shape[1])
        r_scale = jnp.ones((r_avail,), dtype=dtype)
        n_harm = min(3, r_avail)
        r_scale = r_scale.at[:n_harm].set(jnp.exp(u * theta[17 : 17 + n_harm]))
        embed_pert = up.lowrank.region_embed * r_scale[None, :]
        up_pert = up._replace(lowrank=up.lowrank._replace(region_embed=embed_pert))

    # Materialize (N, ...) parameters with gradients unblocked on conn_log_mult & region_embed.
    core_mat = _materialize_core_params(
        up_pert,
        n_regions,
        freeze_region_embed=False,
        freeze_conn_mult=False,
        tie_node_bias=cfg.tie_node_bias,
        tie_prec_beta=cfg.tie_prec_beta,
    )

    h_lvl = static.h_lvl
    sens_mask = (h_lvl < 0.2).astype(dtype)
    assoc_mask = (h_lvl > 0.5).astype(dtype)

    half_h = n_heads // 2
    head_idx = jnp.arange(n_heads, dtype=jnp.int32)
    fast_mask = (head_idx < half_h).astype(dtype)
    slow_mask = (head_idx >= half_h).astype(dtype)

    # Top-down (h_src > 0.5 -> h_dst < 0.2) and bottom-up (h_src < 0.2 -> h_dst > 0.5).
    # Note multitask_step computes net_in via einsum("ts,bsd->btd", mask_l, hist),
    # so row index 0 is dst (t) and column index 1 is src (s).
    td_mask = (sens_mask[:, None] * assoc_mask[None, :]).astype(dtype)
    bu_mask = (assoc_mask[:, None] * sens_mask[None, :]).astype(dtype)

    core_pert = core_mat._replace(
        prec_log_beta=core_mat.prec_log_beta
        + u * theta[10] * (1.0 - h_lvl)
        + u * theta[11] * h_lvl,
        conn_log_mult=core_mat.conn_log_mult
        + u * theta[12] * td_mask
        + u * theta[13] * bu_mask,
        W_loc=core_mat.W_loc * jnp.exp(u * theta[14]),
        W_E=core_mat.W_E * jnp.exp(u * theta[15]),
        W_Y=core_mat.W_Y * jnp.exp(u * theta[16]),
    )

    gamma_scale = jnp.exp(
        u * theta[2] * fast_mask[None, :]
        + u * theta[3] * slow_mask[None, :]
        + u * theta[4] * sens_mask[:, None]
        + u * theta[5] * assoc_mask[:, None]
    )
    eta_scale = jnp.exp(
        u * theta[6] * fast_mask[None, :]
        + u * theta[7] * slow_mask[None, :]
    )
    static_pert = static._replace(
        gamma_nh=static.gamma_nh * gamma_scale,
        eta_h=static.eta_h * eta_scale,
    )

    hp_pert = hp._replace(
        coupling_g=jnp.asarray(hp.coupling_g, dtype=dtype) * jnp.exp(u * theta[0]),
        self_recurrence=jnp.asarray(hp.self_recurrence, dtype=dtype) * jnp.exp(u * theta[1]),
        nr_sigma_ac=jnp.asarray(hp.nr_sigma_ac, dtype=dtype) * jnp.exp(u * theta[8]),
        lateral_inhib=jnp.asarray(hp.lateral_inhib, dtype=dtype) * jnp.exp(u * theta[9]),
    )
    return core_pert, static_pert, hp_pert


def build_identifiability_batches(
    d_model: int,
    n_regions: int,
    speech_stim_val: onp.ndarray,
    batch_openneuro: int = 64,
    seed: int = 202604,
) -> Dict[str, Any]:
    """Generate deterministic large evaluation batches for P3 Task-Switch, P5 BART, and P2 AVH."""
    rng_p3 = onp.random.default_rng(seed + 303)
    rng_p5 = onp.random.default_rng(seed + 305)
    rng_p2 = onp.random.default_rng(2026)  # Matches trainer.evaluate_multitask P2 seed

    b_sw = sample_ds000030_taskswitch_batch(rng_p3, batch_openneuro, d_model, n_regions)
    b_ba = sample_ds000030_bart_batch(rng_p5, batch_openneuro, d_model, n_regions)
    sp_np = onp.asarray(speech_stim_val, dtype=onp.float32)
    stim_4c = make_ds004302_speech_hierarchy_batch(sp_np, rng_p2, B=None, t_steps=None)
    return {
        "p3": b_sw,
        "p5": b_ba,
        "p2_stim_4c": stim_4c,
        "p2_n_epochs": int(sp_np.shape[0]),
    }


def _extract_bold_drives(diag: Any) -> Tuple[jax.Array, jax.Array]:
    """Return `(hga + 0.5*rms(y), rms(y))` neural BOLD drives with identical rollout."""
    rms_y = jnp.sqrt(jnp.mean(diag.y ** 2, axis=-1) + 1e-8)
    drive_hga_y = diag.hga_dendritic + 0.5 * rms_y
    return drive_hga_y, rms_y


def make_task_hrf_forward_fn(
    task_name: str,
    up: UnifiedParams,
    static: MultiTaskStatic,
    hp: MultiTaskCTMHSAHyperparameters,
    max_lag: int,
    cfg: MultiTaskTrainerConfig,
    batches: Dict[str, Any],
    n_runs_override: Optional[int] = None,
    step_unit: float = PERTURBATION_STEP_UNIT,
) -> Callable[[jax.Array], Dict[str, Dict[str, jax.Array]]]:
    """Build pure `theta -> {'hga_y': {...}, 'y_only': {...}}` forward function for `jax.jvp`."""
    n_regions = int(hp.n_regions)
    triu_i, triu_j = onp.triu_indices(n_regions, k=1)
    triu_i_j = jnp.asarray(triu_i, dtype=jnp.int32)
    triu_j_j = jnp.asarray(triu_j, dtype=jnp.int32)

    def _run_bold(trial_bjn: jax.Array, des_bjk: jax.Array, rest_n: Optional[jax.Array], n_runs: int, seed: int):
        return simulate_trial_sequence_bold(
            trial_neural_bjn=trial_bjn,
            trial_design_bjk=des_bjk,
            rest_drive_n=rest_n,
            dt_s=0.125,
            tr_s=2.0,
            mode="hrf",
            dct_hp_hz=0.0039,
            n_runs=n_runs,
            run_duration_s=140.0,
            event_dur_s=0.5,
            iti_range_s=(1.5, 4.0),
            seed=seed,
        )

    if task_name == "p3":
        b_sw = batches["p3"]
        ext_seq = b_sw[0]
        m_sw, m_in, m_lo = b_sw[2][:, 1:], b_sw[3][:, 1:], b_sw[4][:, 1:]
        sw_des = jnp.stack([jnp.ones_like(m_sw), m_sw - 0.5, m_in - 0.5, m_lo - 0.5], axis=-1)
        wf_sw = jnp.asarray(
            [onp.arange(T_CUE_SW + j * T_TRIAL_SW + 1, T_CUE_SW + j * T_TRIAL_SW + 12) for j in range(N_TRIALS_SW)]
        )
        n_trials_pool = int(ext_seq.shape[1]) * (N_TRIALS_SW - 1)
        n_runs = n_runs_override if n_runs_override is not None else max(4, int(onp.ceil(n_trials_pool / 40.0)))
        st0 = make_zero_state(int(ext_seq.shape[1]), hp, max_lag)

        def forward_fn(theta: jax.Array) -> Dict[str, Dict[str, jax.Array]]:
            core_p, static_p, hp_p = apply_intrinsic_perturbation(up, static, hp, cfg, theta, step_unit=step_unit)
            _, diag = rollout_multitask(core_p, static_p, st0, ext_seq, hp_p, use_checkpoint=False)
            d_hga_y, d_y_only = _extract_bold_drives(diag)
            out: Dict[str, Dict[str, jax.Array]] = {}
            for r_name, bd in (("hga_y", d_hga_y), ("y_only", d_y_only)):
                bf = jnp.swapaxes(jnp.mean(bd[wf_sw, :, :], axis=1), 0, 1)[:, 1:]
                rest = jnp.mean(bd[2:T_CUE_SW], axis=(0, 1))
                bo = _run_bold(bf, sw_des, rest, n_runs=n_runs, seed=303)
                out[r_name] = {
                    "p3_glm_sw_ns": bo["glm_betas"][1],
                    "p3_glm_incong_cong": bo["glm_betas"][2],
                    "p3_fc_total_triu": bo["fc_total"][triu_i_j, triu_j_j],
                    "p3_fc_resid_triu": bo["fc_residual"][triu_i_j, triu_j_j],
                }
            return out

        return forward_fn

    if task_name == "p5":
        b_ba = batches["p5"]
        ext_seq = b_ba[0]
        acc_b, exp_b, cash_b, pv_b = b_ba[3], b_ba[4], b_ba[5], b_ba[6]
        p_m = jnp.sum(pv_b * acc_b) / (jnp.sum(acc_b) + 1e-6)
        w_r = (pv_b - p_m) * acc_b
        ba_des = jnp.stack([acc_b, w_r, exp_b, cash_b], axis=-1)
        win_idx = jnp.asarray([onp.arange(T_CUE + j * T_TRIAL + 2, T_CUE + j * T_TRIAL + 7) for j in range(N_TRIALS)])
        n_trials_pool = int(ext_seq.shape[1]) * N_TRIALS
        n_runs = n_runs_override if n_runs_override is not None else max(4, int(onp.ceil(n_trials_pool / 40.0)))
        st0 = make_zero_state(int(ext_seq.shape[1]), hp, max_lag)

        def forward_fn(theta: jax.Array) -> Dict[str, Dict[str, jax.Array]]:
            core_p, static_p, hp_p = apply_intrinsic_perturbation(up, static, hp, cfg, theta, step_unit=step_unit)
            _, diag = rollout_multitask(core_p, static_p, st0, ext_seq, hp_p, use_checkpoint=False)
            d_hga_y, d_y_only = _extract_bold_drives(diag)
            out: Dict[str, Dict[str, jax.Array]] = {}
            for r_name, bd in (("hga_y", d_hga_y), ("y_only", d_y_only)):
                bt = jnp.swapaxes(jnp.mean(bd[win_idx, :, :], axis=1), 0, 1)
                rest = jnp.mean(bd[2:T_CUE], axis=(0, 1))
                bo = _run_bold(bt, ba_des, rest, n_runs=n_runs, seed=305)
                out[r_name] = {
                    "p5_glm_risk_param": bo["glm_betas"][1],
                    "p5_fc_total_triu": bo["fc_total"][triu_i_j, triu_j_j],
                    "p5_fc_resid_triu": bo["fc_residual"][triu_i_j, triu_j_j],
                }
            return out

        return forward_fn

    if task_name == "p2":
        stim_4c = batches["p2_stim_4c"]
        b_ev = int(batches["p2_n_epochs"])
        a1_idx = jnp.asarray([i for i in A1_NODES if i < n_regions] or [0], dtype=jnp.int32)
        pfc_idx = jnp.asarray([i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)], dtype=jnp.int32)
        _, _, _, rules = _make_task_banks(hp.d_model)
        rule_sp = jnp.asarray(rules[3], dtype=jnp.float32)
        ext_seq = _build_audio_ext_seq(up.seeg, stim_4c, n_regions, a1_idx, pfc_idx, rule_sp)
        w0 = min(int(cfg.seeg_warmup_steps), max(0, int(ext_seq.shape[0]) - 2))
        des_4c = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None, :, :], (b_ev, 4, 4))
        n_runs = n_runs_override if n_runs_override is not None else max(4, int(onp.ceil((b_ev * 4) / 40.0)))
        st0 = make_zero_state(int(ext_seq.shape[1]), hp, max_lag)

        def forward_fn(theta: jax.Array) -> Dict[str, Dict[str, jax.Array]]:
            core_p, static_p, hp_p = apply_intrinsic_perturbation(up, static, hp, cfg, theta, step_unit=step_unit)
            _, diag = rollout_multitask(core_p, static_p, st0, ext_seq, hp_p, use_checkpoint=False)
            d_hga_y, d_y_only = _extract_bold_drives(diag)
            out: Dict[str, Dict[str, jax.Array]] = {}
            for r_name, bd_full in (("hga_y", d_hga_y), ("y_only", d_y_only)):
                bd = bd_full[w0:]
                ep_b4n = jnp.swapaxes(jnp.mean(bd.reshape(bd.shape[0], 4, b_ev, n_regions), axis=0), 0, 1)
                bo = _run_bold(ep_b4n, des_4c, None, n_runs=n_runs, seed=4302)
                out[r_name] = {
                    "p2_glm_sent_gt_rev": bo["glm_betas"][0] - bo["glm_betas"][2],
                    "p2_fc_total_triu": bo["fc_total"][triu_i_j, triu_j_j],
                    "p2_fc_resid_triu": bo["fc_residual"][triu_i_j, triu_j_j],
                }
            return out

        return forward_fn

    raise ValueError(f"Unknown task_name={task_name!r}; expected 'p3', 'p5', or 'p2'")


def compute_task_jacobians_jvp(
    forward_fn: Callable[[jax.Array], Dict[str, Dict[str, jax.Array]]],
    n_axes: int = len(ALL_20_AXES),
    matmul_precision: str = "float32",
) -> Tuple[Dict[str, Dict[str, onp.ndarray]], Dict[str, Dict[str, onp.ndarray]]]:
    """Compute exact baseline outputs and `(n_axes, ...)` Jacobian matrices via `jax.jvp`."""
    theta0 = jnp.zeros((n_axes,), dtype=jnp.float32)
    eye = jnp.eye(n_axes, dtype=jnp.float32)

    with jax.default_matmul_precision(matmul_precision):
        @jax.jit
        def _eval_jvp_single(tangent: jax.Array):
            return jax.jvp(forward_fn, (theta0,), (tangent,))

        primals = None
        tangent_list = []
        for k in range(n_axes):
            p_k, t_k = _eval_jvp_single(eye[k])
            if primals is None:
                primals = jax.tree_util.tree_map(onp.asarray, p_k)
            tangent_list.append(jax.tree_util.tree_map(onp.asarray, t_k))

    assert primals is not None
    jacs: Dict[str, Dict[str, onp.ndarray]] = {}
    for r_name in primals:
        jacs[r_name] = {}
        for key in primals[r_name]:
            jacs[r_name][key] = onp.stack([t[r_name][key] for t in tangent_list], axis=0).astype(onp.float32)
    return primals, jacs


def compute_checkpoint_jacobians(
    ckpt_npz: str,
    schaefer_npz: str,
    speech_stim_val: onp.ndarray,
    batch_openneuro: int = 64,
    n_runs_override: Optional[int] = None,
    seed: int = 202604,
    matmul_precision: str = "tensorfloat32",
) -> Dict[str, onp.ndarray]:
    """Load checkpoint, run exact `jax.jvp` across P3, P5, P2, and pack flat NumPy arrays."""
    up, cfg, _, static_saved = load_multitask_checkpoint(ckpt_npz)
    anatomy = load_schaefer100_anatomy(schaefer_npz)
    _, static, hp, max_lag = init_unified_params(
        cfg,
        jax.random.PRNGKey(cfg.seed),
        anatomy["c_anat"],
        anatomy["lengths"],
        anatomy["h_lvl"],
        n_audio_feats=int(up.seeg.W_audio_in.shape[0]),
    )
    static = static._replace(**static_saved)
    batches = build_identifiability_batches(
        d_model=int(cfg.d_model),
        n_regions=int(hp.n_regions),
        speech_stim_val=speech_stim_val,
        batch_openneuro=batch_openneuro,
        seed=seed,
    )

    packed: Dict[str, onp.ndarray] = {
        "axis_names": onp.asarray(ALL_20_AXES),
        "h_lvl": onp.asarray(anatomy["h_lvl"], dtype=onp.float32),
        "has_lowrank": onp.asarray(up.lowrank is not None, dtype=onp.bool_),
    }
    for task in ("p3", "p5", "p2"):
        fn = make_task_hrf_forward_fn(
            task_name=task,
            up=up,
            static=static,
            hp=hp,
            max_lag=max_lag,
            cfg=cfg,
            batches=batches,
            n_runs_override=n_runs_override,
        )
        base, jac = compute_task_jacobians_jvp(fn, n_axes=len(ALL_20_AXES), matmul_precision=matmul_precision)
        for r_name in ("hga_y", "y_only"):
            for key, arr in base[r_name].items():
                packed[f"base__{r_name}__{key}"] = onp.asarray(arr, dtype=onp.float32)
            for key, arr in jac[r_name].items():
                packed[f"jac__{r_name}__{key}"] = onp.asarray(arr, dtype=onp.float32)
    return packed


def load_leak_free_clinical_targets(
    ucla_persub_npz: str,
    p2_pilot_npz: str,
) -> Dict[str, Dict[str, Any]]:
    """Construct independent-control clinical contrast targets locally (NEVER export subject IDs).

    Splits controls into strictly disjoint `ctrl_train` (for `-CTRL_indep` nuisance template)
    and `ctrl_test` (for `Patient - CTRL_test` empirical clinical contrast).
    """
    ucla = onp.load(ucla_persub_npz, allow_pickle=False)
    p2 = onp.load(p2_pilot_npz, allow_pickle=False)
    tri = onp.triu_indices(100, k=1)

    # Assert strict disjointness of ctrl_train and ctrl_test masks
    for prefix in ("p3_glm", "p3_fc", "p5_glm", "p5_fc"):
        tr_m = onp.asarray(ucla[f"{prefix}_is_ctrl_train"], dtype=bool)
        te_m = onp.asarray(ucla[f"{prefix}_is_ctrl_test"], dtype=bool)
        if onp.any(tr_m & te_m):
            raise ValueError(f"Control train/test overlap detected in {prefix}")

    p2_groups = p2["groups"]
    p2_is_tr = onp.asarray(p2["is_train"], dtype=bool)
    p2_hc_tr = (p2_groups == "HC") & p2_is_tr
    p2_hc_te = (p2_groups == "HC") & (~p2_is_tr)
    if onp.any(p2_hc_tr & p2_hc_te) or not onp.any(p2_hc_tr) or not onp.any(p2_hc_te):
        raise ValueError("Invalid P2 HC train/test split")

    targets: Dict[str, Dict[str, Any]] = {}

    def _ucla_glm(cid: str, tag: str, gk: str, clin: str, sim_key: str) -> Dict[str, Any]:
        diags = ucla[f"{tag}_glm_diags"]
        arr = onp.asarray(ucla[f"{tag}_{gk}"], dtype=onp.float64)
        tr_m = onp.asarray(ucla[f"{tag}_glm_is_ctrl_train"], dtype=bool)
        te_m = onp.asarray(ucla[f"{tag}_glm_is_ctrl_test"], dtype=bool)
        cl_m = diags == clin
        ctrl_indep = arr[tr_m].mean(axis=0)
        ctrl_test = arr[te_m].mean(axis=0)
        pat_mean = arr[cl_m].mean(axis=0)
        return {
            "id": cid,
            "kind": "glm",
            "sim_key": sim_key,
            "clin_diff_indep": pat_mean - ctrl_test,
            "ctrl_indep": ctrl_indep,
            "ctrl_test": ctrl_test,
            "patient_subs": arr[cl_m],
            "ctrl_test_subs": arr[te_m],
            "n_patient": int(cl_m.sum()),
            "n_ctrl_train": int(tr_m.sum()),
            "n_ctrl_test": int(te_m.sum()),
        }

    def _ucla_fc(cid: str, tag: str, clin: str, sim_key: str) -> Dict[str, Any]:
        diags = ucla[f"{tag}_fc_diags"]
        fc = onp.asarray(ucla[f"{tag}_fc"], dtype=onp.float64)
        tr_m = onp.asarray(ucla[f"{tag}_fc_is_ctrl_train"], dtype=bool)
        te_m = onp.asarray(ucla[f"{tag}_fc_is_ctrl_test"], dtype=bool)
        cl_m = diags == clin
        ctrl_indep_m = fc[tr_m].mean(axis=0)
        ctrl_test_m = fc[te_m].mean(axis=0)
        pat_m = fc[cl_m].mean(axis=0)
        return {
            "id": cid,
            "kind": "fc",
            "sim_key": sim_key,
            "clin_diff_indep": (pat_m - ctrl_test_m)[tri],
            "clin_diff_indep_mat": (pat_m - ctrl_test_m),
            "ctrl_indep": ctrl_indep_m[tri],
            "ctrl_test": ctrl_test_m[tri],
            "patient_subs": onp.stack([m[tri] for m in fc[cl_m]], axis=0),
            "ctrl_test_subs": onp.stack([m[tri] for m in fc[te_m]], axis=0),
            "n_patient": int(cl_m.sum()),
            "n_ctrl_train": int(tr_m.sum()),
            "n_ctrl_test": int(te_m.sum()),
        }

    targets["p3_schz_glm_sw_ns"] = _ucla_glm("p3_schz_glm_sw_ns", "p3", "glm_sw_ns", "SCHZ", "p3_glm_sw_ns")
    targets["p3_bip_glm_incong_cong"] = _ucla_glm("p3_bip_glm_incong_cong", "p3", "glm_incong_cong", "BIPOLAR", "p3_glm_incong_cong")
    targets["p5_bip_glm_risk_param"] = _ucla_glm("p5_bip_glm_risk_param", "p5", "glm_risk_param", "BIPOLAR", "p5_glm_risk_param")
    targets["p3_schz_glm_incong_cong"] = _ucla_glm("p3_schz_glm_incong_cong", "p3", "glm_incong_cong", "SCHZ", "p3_glm_incong_cong")

    # P2 AVH+ sent_gt_rev
    sub_sr = onp.asarray(p2["sub_c_sent_gt_rev"], dtype=onp.float64)
    avhp_m = p2_groups == "AVH+"
    targets["p2_avhp_glm_sent_gt_rev"] = {
        "id": "p2_avhp_glm_sent_gt_rev",
        "kind": "glm",
        "sim_key": "p2_glm_sent_gt_rev",
        "clin_diff_indep": sub_sr[avhp_m].mean(axis=0) - sub_sr[p2_hc_te].mean(axis=0),
        "ctrl_indep": sub_sr[p2_hc_tr].mean(axis=0),
        "ctrl_test": sub_sr[p2_hc_te].mean(axis=0),
        "patient_subs": sub_sr[avhp_m],
        "ctrl_test_subs": sub_sr[p2_hc_te],
        "n_patient": int(avhp_m.sum()),
        "n_ctrl_train": int(p2_hc_tr.sum()),
        "n_ctrl_test": int(p2_hc_te.sum()),
    }

    targets["p3_schz_fc"] = _ucla_fc("p3_schz_fc", "p3", "SCHZ", "p3_fc_total_triu")
    targets["p5_schz_fc"] = _ucla_fc("p5_schz_fc", "p5", "SCHZ", "p5_fc_total_triu")

    # P2 AVH- FC
    sub_fc = onp.asarray(p2["sub_fc"], dtype=onp.float64)
    avhm_m = p2_groups == "AVH-"
    avhm_mat = sub_fc[avhm_m].mean(axis=0)
    hc_tr_mat = sub_fc[p2_hc_tr].mean(axis=0)
    hc_te_mat = sub_fc[p2_hc_te].mean(axis=0)
    targets["p2_avhm_fc"] = {
        "id": "p2_avhm_fc",
        "kind": "fc",
        "sim_key": "p2_fc_total_triu",
        "clin_diff_indep": (avhm_mat - hc_te_mat)[tri],
        "clin_diff_indep_mat": (avhm_mat - hc_te_mat),
        "ctrl_indep": hc_tr_mat[tri],
        "ctrl_test": hc_te_mat[tri],
        "patient_subs": onp.stack([m[tri] for m in sub_fc[avhm_m]], axis=0),
        "ctrl_test_subs": onp.stack([m[tri] for m in sub_fc[p2_hc_te]], axis=0),
        "n_patient": int(avhm_m.sum()),
        "n_ctrl_train": int(p2_hc_tr.sum()),
        "n_ctrl_test": int(p2_hc_te.sum()),
    }
    return targets


def build_fc_hierarchy_edge_nuisances(h_lvl: onp.ndarray) -> Tuple[onp.ndarray, onp.ndarray]:
    """Lift nodal `h_lvl` `(N,)` to symmetric upper-triangle edge gradients `(h_mean, h_prod)`."""
    h = onp.asarray(h_lvl, dtype=onp.float64).ravel()
    tri = onp.triu_indices(len(h), k=1)
    h_mean = (0.5 * (h[:, None] + h[None, :]))[tri]
    h_prod = (h[:, None] * h[None, :])[tri]
    return h_mean, h_prod


def orthonormal_nuisance_basis(nuisance_cols: Sequence[onp.ndarray], include_intercept: bool = True) -> onp.ndarray:
    """Return thin orthonormal basis `Q_Z` `(D, r)` spanning the nuisance vectors (and optional intercept)."""
    cols = [onp.asarray(c, dtype=onp.float64).ravel() for c in nuisance_cols]
    d = len(cols[0])
    if include_intercept:
        cols = [onp.ones((d,), dtype=onp.float64)] + cols
    Z = onp.stack(cols, axis=1)
    # Scale each nonzero column before SVD so disparate magnitudes don't distort rank cutoff.
    norms = onp.linalg.norm(Z, axis=0)
    keep_cols = norms > 1e-12
    if not onp.any(keep_cols):
        return onp.zeros((d, 0), dtype=onp.float64)
    Z_n = Z[:, keep_cols] / norms[keep_cols][None, :]
    u, s, _ = onp.linalg.svd(Z_n, full_matrices=False)
    rank = int(onp.sum(s > 1e-10 * float(onp.max(s))))
    return u[:, :rank]


def project_out_nuisances(arr: onp.ndarray, q_z: onp.ndarray) -> onp.ndarray:
    """Orthogonally project vector `(D,)` or matrix `(D, ...)` onto `Z^perp`."""
    x = onp.asarray(arr, dtype=onp.float64)
    if q_z.shape[1] == 0:
        return x.copy()
    return x - q_z @ (q_z.T @ x)


def compute_svd_spectrum(
    J_dxp: onp.ndarray,
    axis_names: Sequence[str],
    normalize_columns: bool = False,
    zero_tol: float = 1e-10,
) -> Dict[str, Any]:
    """Compute SVD spectrum, participation-ratio effective ranks, and collinearity summary."""
    J = onp.asarray(J_dxp, dtype=onp.float64)
    col_norms = onp.linalg.norm(J, axis=0)
    max_norm = float(onp.max(col_norms)) if col_norms.size else 0.0
    active_mask = col_norms > max(zero_tol, 1e-8 * max_norm)
    active_names = [axis_names[i] for i in range(len(axis_names)) if active_mask[i]]
    J_act = J[:, active_mask]
    if J_act.shape[1] == 0 or max_norm <= zero_tol:
        return {
            "n_active_axes": 0,
            "active_axes": [],
            "column_norms": {axis_names[i]: float(col_norms[i]) for i in range(len(axis_names))},
            "singular_values": [],
            "variance_ratios": [],
            "cumulative_variance_ratios": [],
            "r_eff": 0.0,
            "r_eff_var": 0.0,
            "shannon_eff_rank": 0.0,
            "condition_number": float("inf"),
            "top1_axis_loadings": {},
            "top2_axis_loadings": {},
            "max_abs_offdiag_cos": 0.0,
            "pairwise_cosines": [],
        }

    if normalize_columns:
        J_use = J_act / onp.linalg.norm(J_act, axis=0, keepdims=True)
    else:
        J_use = J_act

    _, s, vt = onp.linalg.svd(J_use, full_matrices=False)
    s_pos = s[s > 1e-12 * float(s[0])] if s[0] > 0 else s[:0]
    s_sum = float(onp.sum(s))
    s_sq = s * s
    s_sq_sum = float(onp.sum(s_sq))
    var_ratios = (s_sq / s_sq_sum) if s_sq_sum > 0 else onp.zeros_like(s_sq)
    cum_var = onp.cumsum(var_ratios)

    # Exact prompt formula: r_eff = (sum sigma_k)^2 / sum sigma_k^2
    r_eff = float((s_sum * s_sum) / s_sq_sum) if s_sq_sum > 0 else 0.0
    # Variance participation ratio (sum sigma^2)^2 / sum sigma^4 and Shannon spectral rank
    s_q_sum = float(onp.sum(s_sq * s_sq))
    r_eff_var = float((s_sq_sum * s_sq_sum) / s_q_sum) if s_q_sum > 0 else 0.0
    p_nz = var_ratios[var_ratios > 1e-15]
    shannon_rank = float(onp.exp(-onp.sum(p_nz * onp.log(p_nz)))) if p_nz.size else 0.0
    cond = float(s[0] / s_pos[-1]) if len(s_pos) > 0 and s_pos[-1] > 0 else float("inf")

    J_unit = J_act / onp.linalg.norm(J_act, axis=0, keepdims=True)
    cos_mat = J_unit.T @ J_unit
    off_mask = ~onp.eye(len(active_names), dtype=bool)
    max_off = float(onp.max(onp.abs(cos_mat[off_mask]))) if len(active_names) > 1 else 0.0

    # Top collinear pairs
    pairs: List[Dict[str, Any]] = []
    for i in range(len(active_names)):
        for j in range(i + 1, len(active_names)):
            pairs.append({
                "axis_a": active_names[i],
                "axis_b": active_names[j],
                "cosine": round(float(cos_mat[i, j]), 6),
                "abs_cosine": round(float(abs(cos_mat[i, j])), 6),
            })
    pairs.sort(key=lambda x: x["abs_cosine"], reverse=True)

    return {
        "n_active_axes": int(len(active_names)),
        "active_axes": active_names,
        "column_norms": {axis_names[i]: float(col_norms[i]) for i in range(len(axis_names))},
        "singular_values": [float(x) for x in s],
        "variance_ratios": [float(x) for x in var_ratios],
        "cumulative_variance_ratios": [float(x) for x in cum_var],
        "r_eff": r_eff,
        "r_eff_var": r_eff_var,
        "shannon_eff_rank": shannon_rank,
        "condition_number": cond,
        "top1_axis_loadings": {active_names[i]: float(vt[0, i]) for i in range(len(active_names))},
        "top2_axis_loadings": (
            {active_names[i]: float(vt[1, i]) for i in range(len(active_names))}
            if vt.shape[0] > 1
            else {}
        ),
        "max_abs_offdiag_cos": max_off,
        "top_collinear_pairs": pairs[:12],
        "pairwise_cos_matrix": cos_mat.tolist(),
    }


def build_moran_basis(ras_xyz: onp.ndarray) -> Dict[str, Any]:
    """Build exact orthonormal Moran's Eigenvector Maps (MEM) from Euclidean coordinates."""
    coords = onp.asarray(ras_xyz, dtype=onp.float64)
    n = int(coords.shape[0])
    if coords.ndim != 2 or coords.shape[1] != 3 or n < 3:
        raise ValueError(f"Expected (N>=3, 3) coordinates, got {coords.shape}")

    diff = coords[:, None, :] - coords[None, :, :]
    dist = onp.sqrt(onp.sum(diff * diff, axis=-1))
    dist_safe = onp.where(dist > 1e-6, dist, 1e-6)
    W = 1.0 / dist_safe
    onp.fill_diagonal(W, 0.0)
    W = 0.5 * (W + W.T)
    w_sum = float(onp.sum(W))

    # Build orthonormal basis Q = [q0, Q_perp] where q0 = 1 / sqrt(N).
    e0 = onp.ones((n, 1), dtype=onp.float64) / onp.sqrt(float(n))
    eye = onp.eye(n, dtype=onp.float64)
    q_full, _ = onp.linalg.qr(onp.concatenate([e0, eye[:, 1:]], axis=1))
    if float(onp.dot(q_full[:, 0], e0[:, 0])) < 0:
        q_full[:, 0] = -q_full[:, 0]
    Q_perp = q_full[:, 1:]  # (N, N-1), strictly orthogonal to 1

    # Diagonalize centered spatial operator Q_perp^T W Q_perp.
    M_c = 0.5 * (Q_perp.T @ W @ Q_perp + (Q_perp.T @ W @ Q_perp).T)
    evals, evecs = onp.linalg.eigh(M_c)
    order = onp.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    U = Q_perp @ evecs  # (N, N-1), U^T U = I_{N-1}, 1^T U = 0
    Q_all = onp.concatenate([e0, U], axis=1)  # (N, N) orthonormal spatial basis

    return {
        "n": n,
        "dist": dist,
        "W": W,
        "w_sum": w_sum,
        "evals": evals,
        "U": U,
        "Q": Q_all,
    }


def moran_i(x: onp.ndarray, moran_basis: Dict[str, Any]) -> float:
    """Compute Moran's I spatial autocorrelation statistic for a parcel vector `x`."""
    v = onp.asarray(x, dtype=onp.float64).ravel()
    vc = v - onp.mean(v)
    denom = float(onp.sum(vc * vc))
    if denom <= 1e-18:
        return 0.0
    n = moran_basis["n"]
    W = moran_basis["W"]
    w_sum = moran_basis["w_sum"]
    num = float(vc @ W @ vc)
    return float((n / w_sum) * (num / denom))


def compute_spatial_variogram(
    x: onp.ndarray,
    dist_mat: onp.ndarray,
    n_bins: int = 10,
) -> Tuple[onp.ndarray, onp.ndarray]:
    """Compute empirical spatial semivariogram `(bin_centers, gamma)` over pairwise parcel distances."""
    v = onp.asarray(x, dtype=onp.float64).ravel()
    n = len(v)
    iu, ju = onp.triu_indices(n, k=1)
    d = dist_mat[iu, ju]
    sq_diff = 0.5 * (v[iu] - v[ju]) ** 2
    edges = onp.quantile(d, onp.linspace(0.0, 1.0, n_bins + 1))
    centers = 0.5 * (edges[:-1] + edges[1:])
    gamma = onp.zeros((n_bins,), dtype=onp.float64)
    for b in range(n_bins):
        mask = (d >= edges[b]) & (d <= edges[b + 1] if b == n_bins - 1 else d < edges[b + 1])
        gamma[b] = float(onp.mean(sq_diff[mask])) if onp.any(mask) else 0.0
    return centers, gamma


def generate_msr_surrogates_1d(
    x: onp.ndarray,
    moran_basis: Dict[str, Any],
    n_surrogates: int = 1000,
    seed: int = 2026,
) -> onp.ndarray:
    """Generate `n_surrogates` singleton Moran Spectral Randomization surrogates `(M, N)`.

    Preserves mean, variance, Moran's I, and spatial variogram across Moran eigenmodes.
    """
    v = onp.asarray(x, dtype=onp.float64).ravel()
    mu = float(onp.mean(v))
    vc = v - mu
    U = moran_basis["U"]
    coeffs = U.T @ vc  # (N-1,)
    rng = onp.random.default_rng(seed)
    signs = rng.choice(onp.array([-1.0, 1.0], dtype=onp.float64), size=(n_surrogates, U.shape[1]))
    surr_c = signs * coeffs[None, :]
    return mu + surr_c @ U.T


def generate_msr_surrogates_fc(
    fc_diff_mat: onp.ndarray,
    moran_basis: Dict[str, Any],
    n_surrogates: int = 1000,
    seed: int = 2026,
) -> onp.ndarray:
    """Generate `n_surrogates` 2D Moran Spectral Randomization FC upper-triangle surrogates `(M, E)`.

    Transforms symmetric FC difference matrix into 2D Moran eigenbasis `F_hat = Q^T F Q`,
    sign-flips symmetric 2D Moran modes (preserving 2D spatial power spectrum and symmetry),
    transforms back, extracts upper triangle, and rescales to exact empirical triu std/mean.
    """
    F = onp.asarray(fc_diff_mat, dtype=onp.float64)
    F = 0.5 * (F + F.T)
    Q = moran_basis["Q"]  # (N, N)
    n = F.shape[0]
    tri = onp.triu_indices(n, k=1)
    orig_triu = F[tri]
    orig_mean = float(onp.mean(orig_triu))
    orig_std = float(onp.std(orig_triu))

    F_hat = Q.T @ F @ Q
    rng = onp.random.default_rng(seed)
    iu_full, ju_full = onp.triu_indices(n, k=0)
    out = onp.empty((n_surrogates, len(tri[0])), dtype=onp.float64)

    for m in range(n_surrogates):
        s_vec = rng.choice(onp.array([-1.0, 1.0], dtype=onp.float64), size=(len(iu_full),))
        S = onp.empty((n, n), dtype=onp.float64)
        S[iu_full, ju_full] = s_vec
        S[ju_full, iu_full] = s_vec
        S[0, 0] = 1.0
        F_surr = Q @ (S * F_hat) @ Q.T
        v_triu = F_surr[tri]
        v_std = float(onp.std(v_triu))
        if v_std > 1e-14 and orig_std > 1e-14:
            v_triu = orig_mean + (v_triu - float(onp.mean(v_triu))) * (orig_std / v_std)
        out[m] = v_triu
    return out


def _corr_vec(a: onp.ndarray, b: onp.ndarray) -> float:
    ac = a - onp.mean(a)
    bc = b - onp.mean(b)
    den = float(onp.linalg.norm(ac) * onp.linalg.norm(bc))
    return float(onp.dot(ac, bc) / den) if den > 1e-14 else 0.0


def _corr_many_to_many(A: onp.ndarray, B: onp.ndarray) -> onp.ndarray:
    """Vectorized Pearson r between corresponding rows of A `(M, D)` and B `(M, D)`."""
    Ac = A - onp.mean(A, axis=1, keepdims=True)
    Bc = B - onp.mean(B, axis=1, keepdims=True)
    num = onp.sum(Ac * Bc, axis=1)
    den = onp.sqrt(onp.sum(Ac * Ac, axis=1) * onp.sum(Bc * Bc, axis=1))
    return onp.where(den > 1e-14, num / onp.maximum(den, 1e-14), 0.0)


def _score_targets_ridge_cv_factored(
    Y_md: onp.ndarray,
    J_dxp: onp.ndarray,
    n_folds: int = 5,
    alphas: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
    seed: int = 101,
) -> Tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    """Memory-light factored 5-fold Ridge-CV (per-fold intercept + leak-free inner LOO alpha) & subspace cosine."""
    Y = onp.asarray(Y_md, dtype=onp.float64)
    J = onp.asarray(J_dxp, dtype=onp.float64)
    M, D = Y.shape
    col_norms = onp.linalg.norm(J, axis=0)
    keep = col_norms > max(1e-10, 1e-8 * float(onp.max(col_norms)) if col_norms.size else 0.0)
    J_use = J[:, keep]
    if J_use.shape[1] == 0:
        z = onp.zeros((M,), dtype=onp.float64)
        return z, z, z

    # Unit-normalize columns so ridge penalty is scale-invariant across axes
    J_use = J_use / onp.linalg.norm(J_use, axis=0, keepdims=True)
    p_eff = J_use.shape[1]
    eye_p = onp.eye(p_eff, dtype=onp.float64)

    # Orthonormal basis for in-sample subspace cosine (centered)
    Yc = Y - onp.mean(Y, axis=1, keepdims=True)
    Jc = J_use - onp.mean(J_use, axis=0, keepdims=True)
    u, s, _ = onp.linalg.svd(Jc, full_matrices=False)
    r = int(onp.sum(s > 1e-10 * float(s[0]))) if s.size and s[0] > 0 else 0
    Q_J = u[:, :r]
    y_norm = onp.linalg.norm(Yc, axis=1)
    if r > 0:
        proj = (Yc @ Q_J) @ Q_J.T
        subspace_cos = onp.where(y_norm > 1e-14, onp.linalg.norm(proj, axis=1) / onp.maximum(y_norm, 1e-14), 0.0)
    else:
        subspace_cos = onp.zeros((M,), dtype=onp.float64)

    rng = onp.random.default_rng(seed)
    perm = rng.permutation(D)
    folds = onp.array_split(perm, n_folds)
    idx_1 = list(alphas).index(1.0) if 1.0 in alphas else len(alphas) // 2

    oof_best = onp.empty((M, D), dtype=onp.float64)
    oof_a1 = onp.empty((M, D), dtype=onp.float64)

    for k in range(n_folds):
        te_idx = folds[k]
        tr_idx = onp.concatenate([folds[j] for j in range(n_folds) if j != k])
        n_tr = len(tr_idx)

        J_tr = J_use[tr_idx]
        J_te = J_use[te_idx]
        j_tr_mean = onp.mean(J_tr, axis=0, keepdims=True)
        J_tr_c = J_tr - j_tr_mean
        J_te_c = J_te - j_tr_mean
        gram_tr = J_tr_c.T @ J_tr_c

        Y_tr = Y[:, tr_idx]  # (M, n_tr)
        y_tr_mean = onp.mean(Y_tr, axis=1, keepdims=True)
        Y_tr_c = Y_tr - y_tr_mean  # (M, n_tr)
        JY_tr = Y_tr_c @ J_tr_c    # (M, p_eff)

        loo_mse = onp.empty((len(alphas), M), dtype=onp.float64)
        te_preds = onp.empty((len(alphas), M, len(te_idx)), dtype=onp.float64)

        for a_i, alpha in enumerate(alphas):
            reg_inv = onp.linalg.inv(gram_tr + float(alpha) * eye_p)  # (p_eff, p_eff)
            # Ridge coefficients: (M, p_eff)
            W_m = JY_tr @ reg_inv
            # Exact analytical LOO-CV MSE inside training fold (with intercept):
            # H_tr = 1/n_tr + J_tr_c @ reg_inv @ J_tr_c.T
            H_diag = (1.0 / float(n_tr)) + onp.sum((J_tr_c @ reg_inv) * J_tr_c, axis=1)
            denom = onp.maximum(1.0 - H_diag, 1e-6)
            y_hat_tr = y_tr_mean + W_m @ J_tr_c.T
            loo_err = (Y_tr - y_hat_tr) / denom[None, :]
            loo_mse[a_i] = onp.mean(loo_err * loo_err, axis=1)
            te_preds[a_i] = y_tr_mean + W_m @ J_te_c.T

        best_a = onp.argmin(loo_mse, axis=0)  # (M,)
        for m in range(M):
            oof_best[m, te_idx] = te_preds[best_a[m], m]
        oof_a1[:, te_idx] = te_preds[idx_1]

    r_cv = _corr_many_to_many(oof_best, Y)
    r_cv_a1 = _corr_many_to_many(oof_a1, Y)
    return r_cv, r_cv_a1, subspace_cos


def _fit_ridge_weights(
    y_d: onp.ndarray,
    J_dxp: onp.ndarray,
    alpha: float = 1.0,
) -> onp.ndarray:
    """Fit centered ridge weights `w` `(P,)` mapping normalized columns of `J` to `y`."""
    y = onp.asarray(y_d, dtype=onp.float64).ravel()
    J = onp.asarray(J_dxp, dtype=onp.float64)
    col_norms = onp.linalg.norm(J, axis=0)
    keep = col_norms > max(1e-10, 1e-8 * float(onp.max(col_norms)) if col_norms.size else 0.0)
    w_full = onp.zeros((J.shape[1],), dtype=onp.float64)
    if not onp.any(keep):
        return w_full
    Jn = J[:, keep] / col_norms[keep][None, :]
    Jc = Jn - onp.mean(Jn, axis=0, keepdims=True)
    yc = y - onp.mean(y)
    eye_p = onp.eye(Jc.shape[1], dtype=onp.float64)
    w_sub = onp.linalg.solve(Jc.T @ Jc + float(alpha) * eye_p, Jc.T @ yc)
    w_full[keep] = w_sub / col_norms[keep]
    return w_full


def benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    p = onp.asarray(p_values, dtype=onp.float64)
    m = len(p)
    if m == 0:
        return []
    order = onp.argsort(p)
    ranked = p[order]
    q_ranked = ranked * float(m) / onp.arange(1, m + 1, dtype=onp.float64)
    # Enforce monotonicity from largest to smallest rank
    for i in range(m - 2, -1, -1):
        q_ranked[i] = min(q_ranked[i], q_ranked[i + 1])
    q_ranked = onp.clip(q_ranked, 0.0, 1.0)
    q = onp.empty((m,), dtype=onp.float64)
    q[order] = q_ranked
    return [float(x) for x in q]


def _evaluate_patient_split_oos(
    patient_subs: onp.ndarray,
    ctrl_test_subs: onp.ndarray,
    J_use: onp.ndarray,
    q_z: Optional[onp.ndarray],
    n_splits: int = 20,
    alpha: float = 1.0,
    seed: int = 77,
) -> float:
    """Mean out-of-sample correlation from fitting Jacobian weights on half of subjects -> other half."""
    n_p = patient_subs.shape[0]
    n_c = ctrl_test_subs.shape[0]
    if n_p < 4 or n_c < 4 or J_use.shape[1] == 0:
        return 0.0
    col_norms = onp.linalg.norm(J_use, axis=0)
    keep = col_norms > max(1e-10, 1e-8 * float(onp.max(col_norms)))
    if not onp.any(keep):
        return 0.0
    Jn = J_use[:, keep] / col_norms[keep][None, :]
    if q_z is not None and q_z.shape[1] > 0:
        Jn = project_out_nuisances(Jn, q_z)
        c2 = onp.linalg.norm(Jn, axis=0)
        k2 = c2 > 1e-10
        if not onp.any(k2):
            return 0.0
        Jn = Jn[:, k2] / c2[k2][None, :]

    eye_p = onp.eye(Jn.shape[1], dtype=onp.float64)
    proj_mat = Jn @ onp.linalg.solve(Jn.T @ Jn + alpha * eye_p, Jn.T)

    rng = onp.random.default_rng(seed)
    rs = []
    for _ in range(n_splits):
        pp = rng.permutation(n_p)
        pc = rng.permutation(n_c)
        hp, hc = n_p // 2, n_c // 2
        d_a = patient_subs[pp[:hp]].mean(0) - ctrl_test_subs[pc[:hc]].mean(0)
        d_b = patient_subs[pp[hp : 2 * hp]].mean(0) - ctrl_test_subs[pc[hc : 2 * hc]].mean(0)
        if q_z is not None and q_z.shape[1] > 0:
            d_a = project_out_nuisances(d_a, q_z)
            d_b = project_out_nuisances(d_b, q_z)
        pred_a = proj_mat @ (d_a - d_a.mean())
        rs.append(_corr_vec(pred_a, d_b))
    return float(onp.mean(rs))


def run_identifiability_audit(
    jacobians_by_arm: Dict[str, Dict[str, onp.ndarray]],
    ucla_persub_npz: str,
    p2_pilot_npz: str,
    schaefer_npz: str,
    primary_arm: str = "hrf_locked_holdout_r10_real",
    n_moran_nulls: int = 1000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run full SVD collinearity, nuisance orthogonalization, 1,000-null MSR, and Decision Gate audit."""
    anat = load_schaefer100_anatomy(schaefer_npz)
    h_lvl = onp.asarray(anat["h_lvl"], dtype=onp.float64)
    h_mean_edge, h_prod_edge = build_fc_hierarchy_edge_nuisances(h_lvl)
    moran = build_moran_basis(onp.asarray(anat["ras_17"], dtype=onp.float64))
    targets = load_leak_free_clinical_targets(ucla_persub_npz, p2_pilot_npz)

    # Pre-generate 1,000 MSR surrogates per empirical contrast once (reused identically across arms/readouts)
    surrogates_by_cid: Dict[str, onp.ndarray] = {}
    msr_qc: Dict[str, Any] = {}
    for idx_c, spec in enumerate(PASSING_CLINICAL_CONTRASTS):
        cid = spec["id"]
        t = targets[cid]
        if t["kind"] == "glm":
            surr = generate_msr_surrogates_1d(t["clin_diff_indep"], moran, n_surrogates=n_moran_nulls, seed=seed + idx_c)
            mi_obs = moran_i(t["clin_diff_indep"], moran)
            mi_surr = [moran_i(surr[k], moran) for k in range(min(20, n_moran_nulls))]
            _, v_obs = compute_spatial_variogram(t["clin_diff_indep"], moran["dist"])
            _, v_s0 = compute_spatial_variogram(surr[0], moran["dist"])
            msr_qc[cid] = {
                "kind": "glm",
                "moran_i_obs": round(mi_obs, 6),
                "moran_i_surr_max_abs_diff": round(float(onp.max(onp.abs(onp.array(mi_surr) - mi_obs))), 10),
                "variogram_r_sample0": round(_corr_vec(v_obs, v_s0), 4),
            }
        else:
            surr = generate_msr_surrogates_fc(t["clin_diff_indep_mat"], moran, n_surrogates=n_moran_nulls, seed=seed + idx_c)
            msr_qc[cid] = {
                "kind": "fc",
                "obs_triu_std": round(float(onp.std(t["clin_diff_indep"])), 6),
                "surr0_triu_std": round(float(onp.std(surr[0])), 6),
            }
        surrogates_by_cid[cid] = surr

    arms_out: Dict[str, Any] = {}
    for arm_name, j_pack in jacobians_by_arm.items():
        axis_names = [str(x) for x in j_pack["axis_names"]]
        has_lowrank = bool(onp.asarray(j_pack["has_lowrank"]).item())
        arm_res: Dict[str, Any] = {"has_lowrank": has_lowrank, "readouts": {}}

        for readout in ("hga_y", "y_only"):
            contrast_results: Dict[str, Any] = {}
            raw_glm_blocks: List[onp.ndarray] = []
            resid_glm_blocks: List[onp.ndarray] = []
            unique_glm_seen = set()
            raw_glm_unique_blocks: List[onp.ndarray] = []
            resid_glm_unique_blocks: List[onp.ndarray] = []
            raw_fc_blocks: List[onp.ndarray] = []
            resid_fc_blocks: List[onp.ndarray] = []

            pvals_raw_cv, pvals_resid_cv = [], []
            pvals_raw_sub, pvals_resid_sub = [], []
            cids_order = []
            glm_base_stack, glm_ctrl_stack, glm_hlvl_stack = [], [], []
            per_cid_mats: Dict[str, Dict[str, Any]] = {}

            for c_idx, spec in enumerate(PASSING_CLINICAL_CONTRASTS):
                cid = spec["id"]
                cids_order.append(cid)
                t = targets[cid]
                sim_key = spec["sim_key"]
                sim_base = onp.asarray(j_pack[f"base__{readout}__{sim_key}"], dtype=onp.float64)
                J_raw = onp.asarray(j_pack[f"jac__{readout}__{sim_key}"], dtype=onp.float64).T  # (D, 20)
                y_obs = onp.asarray(t["clin_diff_indep"], dtype=onp.float64)
                surr = surrogates_by_cid[cid]

                if t["kind"] == "glm":
                    nuis_list = [sim_base, t["ctrl_indep"], h_lvl]
                    glm_base_stack.append(-sim_base)
                    glm_ctrl_stack.append(-t["ctrl_indep"])
                    glm_hlvl_stack.append(-h_lvl)
                else:
                    nuis_list = [sim_base, t["ctrl_indep"], h_mean_edge, h_prod_edge]
                q_z = orthonormal_nuisance_basis(nuis_list, include_intercept=True)
                J_resid = project_out_nuisances(J_raw, q_z)
                y_resid = project_out_nuisances(y_obs, q_z)
                surr_resid = project_out_nuisances(surr.T, q_z).T

                per_cid_mats[cid] = {
                    "J_raw": J_raw,
                    "J_resid": J_resid,
                    "y_obs": y_obs,
                    "y_resid": y_resid,
                    "surr": surr,
                    "surr_resid": surr_resid,
                }

                if t["kind"] == "glm":
                    raw_glm_blocks.append(J_raw)
                    resid_glm_blocks.append(J_resid)
                    if sim_key not in unique_glm_seen:
                        unique_glm_seen.add(sim_key)
                        raw_glm_unique_blocks.append(J_raw)
                        resid_glm_unique_blocks.append(J_resid)
                else:
                    raw_fc_blocks.append(J_raw)
                    resid_fc_blocks.append(J_resid)

                # Retained fraction in Z^perp per axis
                raw_n = onp.linalg.norm(J_raw, axis=0)
                res_n = onp.linalg.norm(J_resid, axis=0)
                retained_frac = {
                    axis_names[i]: round(float(res_n[i] / raw_n[i]), 4) if raw_n[i] > 1e-12 else 0.0
                    for i in range(len(axis_names))
                }

                # SVD per individual contrast
                svd_raw = compute_svd_spectrum(J_raw, axis_names, normalize_columns=False)
                svd_raw_unit = compute_svd_spectrum(J_raw, axis_names, normalize_columns=True)
                svd_resid = compute_svd_spectrum(J_resid, axis_names, normalize_columns=False)
                svd_resid_unit = compute_svd_spectrum(J_resid, axis_names, normalize_columns=True)

                # Single-pass MSR Null evaluation (observed row 0 + null rows 1..M)
                y_raw_all = onp.vstack([y_obs[None, :], surr])
                r_cv_raw_all, r_a1_raw_all, sub_raw_all = _score_targets_ridge_cv_factored(
                    y_raw_all, J_raw, n_folds=5, seed=101 + c_idx
                )
                r_cv_raw_obs, r_cv_raw_null = float(r_cv_raw_all[0]), r_cv_raw_all[1:]
                r_a1_raw_obs = float(r_a1_raw_all[0])
                sub_raw_obs, sub_raw_null = float(sub_raw_all[0]), sub_raw_all[1:]

                y_res_all = onp.vstack([y_resid[None, :], surr_resid])
                r_cv_res_all, r_a1_res_all, sub_res_all = _score_targets_ridge_cv_factored(
                    y_res_all, J_resid, n_folds=5, seed=201 + c_idx
                )
                r_cv_res_obs, r_cv_res_null = float(r_cv_res_all[0]), r_cv_res_all[1:]
                r_a1_res_obs = float(r_a1_res_all[0])
                sub_res_obs, sub_res_null = float(sub_res_all[0]), sub_res_all[1:]

                p_cv_raw = float((1 + onp.sum(r_cv_raw_null >= r_cv_raw_obs)) / (n_moran_nulls + 1))
                p_sub_raw = float((1 + onp.sum(sub_raw_null >= sub_raw_obs)) / (n_moran_nulls + 1))
                p_cv_res = float((1 + onp.sum(r_cv_res_null >= r_cv_res_obs)) / (n_moran_nulls + 1))
                p_sub_res = float((1 + onp.sum(sub_res_null >= sub_res_obs)) / (n_moran_nulls + 1))

                pvals_raw_cv.append(p_cv_raw)
                pvals_raw_sub.append(p_sub_raw)
                pvals_resid_cv.append(p_cv_res)
                pvals_resid_sub.append(p_sub_res)

                oos_raw = _evaluate_patient_split_oos(t["patient_subs"], t["ctrl_test_subs"], J_raw, None, seed=301 + c_idx)
                oos_res = _evaluate_patient_split_oos(t["patient_subs"], t["ctrl_test_subs"], J_raw, q_z, seed=301 + c_idx)

                # Univariate correlation of baseline & nuisance vectors with clinical target
                contrast_results[cid] = {
                    "kind": t["kind"],
                    "pilot": spec["pilot"],
                    "comparison": spec["comparison"],
                    "contrast": spec["contrast"],
                    "n_patient": t["n_patient"],
                    "n_ctrl_train": t["n_ctrl_train"],
                    "n_ctrl_test": t["n_ctrl_test"],
                    "sh50_mean_r": spec["sh50_mean_r"],
                    "nuisance_corr": {
                        "r_clin_vs_sim_base": round(_corr_vec(y_obs, sim_base), 4),
                        "r_clin_vs_ctrl_indep": round(_corr_vec(y_obs, t["ctrl_indep"]), 4),
                        "r_clin_vs_h_lvl": round(_corr_vec(y_obs, h_lvl if t["kind"] == "glm" else h_mean_edge), 4),
                    },
                    "retained_norm_frac_after_resid": retained_frac,
                    "svd": {
                        "raw": {"r_eff": round(svd_raw["r_eff"], 4), "r_eff_var": round(svd_raw["r_eff_var"], 4), "n_active": svd_raw["n_active_axes"], "cond": round(svd_raw["condition_number"], 2), "cum_var_top3": [round(x, 4) for x in svd_raw["cumulative_variance_ratios"][:3]]},
                        "raw_unit": {"r_eff": round(svd_raw_unit["r_eff"], 4), "r_eff_var": round(svd_raw_unit["r_eff_var"], 4), "n_active": svd_raw_unit["n_active_axes"], "cond": round(svd_raw_unit["condition_number"], 2), "cum_var_top3": [round(x, 4) for x in svd_raw_unit["cumulative_variance_ratios"][:3]]},
                        "resid": {"r_eff": round(svd_resid["r_eff"], 4), "r_eff_var": round(svd_resid["r_eff_var"], 4), "n_active": svd_resid["n_active_axes"], "cond": round(svd_resid["condition_number"], 2), "cum_var_top3": [round(x, 4) for x in svd_resid["cumulative_variance_ratios"][:3]]},
                        "resid_unit": {"r_eff": round(svd_resid_unit["r_eff"], 4), "r_eff_var": round(svd_resid_unit["r_eff_var"], 4), "n_active": svd_resid_unit["n_active_axes"], "cond": round(svd_resid_unit["condition_number"], 2), "cum_var_top3": [round(x, 4) for x in svd_resid_unit["cumulative_variance_ratios"][:3]]},
                    },
                    "alignment": {
                        "raw_ridge_cv_r": round(r_cv_raw_obs, 4),
                        "raw_ridge_cv_a1_r": round(r_a1_raw_obs, 4),
                        "raw_ridge_cv_null_mean": round(float(onp.mean(r_cv_raw_null)), 4),
                        "raw_ridge_cv_null_p95": round(float(onp.percentile(r_cv_raw_null, 95)), 4),
                        "raw_ridge_cv_p": round(p_cv_raw, 4),
                        "raw_subspace_cos": round(sub_raw_obs, 4),
                        "raw_subspace_null_mean": round(float(onp.mean(sub_raw_null)), 4),
                        "raw_subspace_p": round(p_sub_raw, 4),
                        "raw_patient_half_oos_r": round(oos_raw, 4),
                        "resid_ridge_cv_r": round(r_cv_res_obs, 4),
                        "resid_ridge_cv_a1_r": round(r_a1_res_obs, 4),
                        "resid_ridge_cv_null_mean": round(float(onp.mean(r_cv_res_null)), 4),
                        "resid_ridge_cv_null_p95": round(float(onp.percentile(r_cv_res_null, 95)), 4),
                        "resid_ridge_cv_p": round(p_cv_res, 4),
                        "resid_subspace_cos": round(sub_res_obs, 4),
                        "resid_subspace_null_mean": round(float(onp.mean(sub_res_null)), 4),
                        "resid_subspace_p": round(p_sub_res, 4),
                        "resid_patient_half_oos_r": round(oos_res, 4),
                    },
                }

            q_raw_cv = benjamini_hochberg(pvals_raw_cv)
            q_raw_sub = benjamini_hochberg(pvals_raw_sub)
            q_res_cv = benjamini_hochberg(pvals_resid_cv)
            q_res_sub = benjamini_hochberg(pvals_resid_sub)
            for i, cid in enumerate(cids_order):
                al = contrast_results[cid]["alignment"]
                al["raw_ridge_cv_q_fdr"] = round(q_raw_cv[i], 4)
                al["raw_subspace_q_fdr"] = round(q_raw_sub[i], 4)
                al["resid_ridge_cv_q_fdr"] = round(q_res_cv[i], 4)
                al["resid_subspace_q_fdr"] = round(q_res_sub[i], 4)

            # Out-of-contrast parameter-weight transfer across same-disorder pairs
            transfer_pairs = (
                ("p3_schz_glm_sw_ns", "p3_schz_glm_incong_cong"),
                ("p3_schz_glm_incong_cong", "p3_schz_glm_sw_ns"),
                ("p3_bip_glm_incong_cong", "p5_bip_glm_risk_param"),
                ("p5_bip_glm_risk_param", "p3_bip_glm_incong_cong"),
                ("p3_schz_fc", "p5_schz_fc"),
                ("p5_schz_fc", "p3_schz_fc"),
            )
            cross_transfer: Dict[str, Any] = {}
            for src_id, dst_id in transfer_pairs:
                s_d, d_d = per_cid_mats[src_id], per_cid_mats[dst_id]
                w_raw = _fit_ridge_weights(s_d["y_obs"], s_d["J_raw"], alpha=1.0)
                pred_raw = d_d["J_raw"] @ w_raw
                r_raw_tr = _corr_vec(pred_raw, d_d["y_obs"])
                r_raw_null = _corr_many_to_many(onp.broadcast_to(pred_raw, d_d["surr"].shape), d_d["surr"])
                p_raw_tr = float((1 + onp.sum(r_raw_null >= r_raw_tr)) / (n_moran_nulls + 1))

                w_res = _fit_ridge_weights(s_d["y_resid"], s_d["J_resid"], alpha=1.0)
                pred_res = d_d["J_resid"] @ w_res
                r_res_tr = _corr_vec(pred_res, d_d["y_resid"])
                r_res_null = _corr_many_to_many(onp.broadcast_to(pred_res, d_d["surr_resid"].shape), d_d["surr_resid"])
                p_res_tr = float((1 + onp.sum(r_res_null >= r_res_tr)) / (n_moran_nulls + 1))
                cross_transfer[f"{src_id}__to__{dst_id}"] = {
                    "raw_r": round(r_raw_tr, 4),
                    "raw_p": round(p_raw_tr, 4),
                    "resid_r": round(r_res_tr, 4),
                    "resid_p": round(p_res_tr, 4),
                }

            # Concatenated SVD across all 5 GLMs (and unique 4 GLM task contrasts) and all 3 FCs
            def _svd_pack(mat: onp.ndarray) -> Dict[str, Any]:
                return {
                    "raw": compute_svd_spectrum(mat, axis_names, normalize_columns=False),
                    "unit": compute_svd_spectrum(mat, axis_names, normalize_columns=True),
                    "shared17_raw": compute_svd_spectrum(mat[:, : len(SHARED_17_AXES)], SHARED_17_AXES, normalize_columns=False),
                    "shared17_unit": compute_svd_spectrum(mat[:, : len(SHARED_17_AXES)], SHARED_17_AXES, normalize_columns=True),
                }

            glm5_raw_mat = onp.concatenate(raw_glm_blocks, axis=0)
            glm5_res_mat = onp.concatenate(resid_glm_blocks, axis=0)
            concat_svd = {
                "glm_5contrasts_raw": _svd_pack(glm5_raw_mat),
                "glm_5contrasts_resid": _svd_pack(glm5_res_mat),
                "glm_4unique_raw": _svd_pack(onp.concatenate(raw_glm_unique_blocks, axis=0)),
                "glm_4unique_resid": _svd_pack(onp.concatenate(resid_glm_unique_blocks, axis=0)),
                "fc_3contrasts_raw": _svd_pack(onp.concatenate(raw_fc_blocks, axis=0)),
                "fc_3contrasts_resid": _svd_pack(onp.concatenate(resid_fc_blocks, axis=0)),
            }

            # Dominant spatial mode correlations against [-sim_BOLD_base, -CTRL_indep, -h_lvl]
            u_raw, _, _ = onp.linalg.svd(glm5_raw_mat, full_matrices=False)
            neg_base = onp.concatenate(glm_base_stack, axis=0)
            neg_ctrl = onp.concatenate(glm_ctrl_stack, axis=0)
            neg_hlvl = onp.concatenate(glm_hlvl_stack, axis=0)
            dom_modes = {}
            for m_idx in range(min(2, u_raw.shape[1])):
                u_m = u_raw[:, m_idx]
                # Align sign with -sim_BOLD_base for readability
                if _corr_vec(u_m, neg_base) < 0:
                    u_m = -u_m
                dom_modes[f"raw_glm5_mode_{m_idx + 1}"] = {
                    "abs_r_with_neg_sim_bold_base": round(abs(_corr_vec(u_m, neg_base)), 4),
                    "abs_r_with_neg_ctrl_indep": round(abs(_corr_vec(u_m, neg_ctrl)), 4),
                    "abs_r_with_neg_h_lvl": round(abs(_corr_vec(u_m, neg_hlvl)), 4),
                }

            arm_res["readouts"][readout] = {
                "contrasts": contrast_results,
                "cross_contrast_transfer": cross_transfer,
                "concatenated_svd": concat_svd,
                "dominant_mode_diagnostics": dom_modes,
            }

        # Evaluate readout consistency across hga_y and y_only
        n_sig_resid_cv_both = 0
        n_sig_resid_sub_both = 0
        consistent_sig_contrasts: List[str] = []
        for spec in PASSING_CLINICAL_CONTRASTS:
            cid = spec["id"]
            a_hy = arm_res["readouts"]["hga_y"]["contrasts"][cid]["alignment"]
            a_yo = arm_res["readouts"]["y_only"]["contrasts"][cid]["alignment"]
            cv_both = (
                a_hy["resid_ridge_cv_q_fdr"] < 0.05
                and a_yo["resid_ridge_cv_q_fdr"] < 0.05
                and a_hy["resid_ridge_cv_r"] > 0.0
                and a_yo["resid_ridge_cv_r"] > 0.0
            )
            sub_both = (
                a_hy["resid_subspace_q_fdr"] < 0.05
                and a_yo["resid_subspace_q_fdr"] < 0.05
            )
            if cv_both:
                n_sig_resid_cv_both += 1
                consistent_sig_contrasts.append(cid)
            if sub_both:
                n_sig_resid_sub_both += 1

        arm_res["summary"] = {
            "glm_5_resid_raw_r_eff_hga_y": round(arm_res["readouts"]["hga_y"]["concatenated_svd"]["glm_5contrasts_resid"]["raw"]["r_eff"], 4),
            "glm_5_resid_unit_r_eff_hga_y": round(arm_res["readouts"]["hga_y"]["concatenated_svd"]["glm_5contrasts_resid"]["unit"]["r_eff"], 4),
            "glm_5_resid_raw_r_eff_y_only": round(arm_res["readouts"]["y_only"]["concatenated_svd"]["glm_5contrasts_resid"]["raw"]["r_eff"], 4),
            "glm_5_resid_unit_r_eff_y_only": round(arm_res["readouts"]["y_only"]["concatenated_svd"]["glm_5contrasts_resid"]["unit"]["r_eff"], 4),
            "fc_3_resid_raw_r_eff_hga_y": round(arm_res["readouts"]["hga_y"]["concatenated_svd"]["fc_3contrasts_resid"]["raw"]["r_eff"], 4),
            "fc_3_resid_unit_r_eff_hga_y": round(arm_res["readouts"]["hga_y"]["concatenated_svd"]["fc_3contrasts_resid"]["unit"]["r_eff"], 4),
            "fc_3_resid_raw_r_eff_y_only": round(arm_res["readouts"]["y_only"]["concatenated_svd"]["fc_3contrasts_resid"]["raw"]["r_eff"], 4),
            "fc_3_resid_unit_r_eff_y_only": round(arm_res["readouts"]["y_only"]["concatenated_svd"]["fc_3contrasts_resid"]["unit"]["r_eff"], 4),
            "n_sig_resid_ridge_cv_fdr05_both_readouts": n_sig_resid_cv_both,
            "n_sig_resid_subspace_fdr05_both_readouts": n_sig_resid_sub_both,
            "consistent_sig_contrasts_cv": consistent_sig_contrasts,
        }
        arms_out[arm_name] = arm_res

    # Pre-declared Decision Gate on primary arm
    prim = arms_out[primary_arm]["summary"]
    low_rank_glm = (
        prim["glm_5_resid_raw_r_eff_hga_y"] <= 2.0
        or prim["glm_5_resid_raw_r_eff_y_only"] <= 2.0
    )
    zero_sig_consistent = prim["n_sig_resid_ridge_cv_fdr05_both_readouts"] == 0
    if low_rank_glm or zero_sig_consistent:
        verdict = "CLOSE_CLINICAL_DISORDER_NAMING_LOW_RANK_SENSITIVITY"
    else:
        verdict = "PASS_IDENTIFIABLE_CLINICAL_SUBSPACE"

    return {
        "schema_version": "stage3_perturbation_jacobian_identifiability_v1",
        "primary_arm": primary_arm,
        "perturbation_step_unit": PERTURBATION_STEP_UNIT,
        "axis_names": list(ALL_20_AXES),
        "axis_descriptions": AXIS_DESCRIPTIONS,
        "n_moran_nulls": int(n_moran_nulls),
        "msr_quality_control": msr_qc,
        "arms": arms_out,
        "decision_gate": {
            "verdict": verdict,
            "low_rank_glm_triggered": bool(low_rank_glm),
            "zero_consistent_fdr05_contrasts_triggered": bool(zero_sig_consistent),
            "primary_glm_resid_raw_r_eff_hga_y": prim["glm_5_resid_raw_r_eff_hga_y"],
            "primary_glm_resid_unit_r_eff_hga_y": prim["glm_5_resid_unit_r_eff_hga_y"],
            "primary_glm_resid_raw_r_eff_y_only": prim["glm_5_resid_raw_r_eff_y_only"],
            "primary_glm_resid_unit_r_eff_y_only": prim["glm_5_resid_unit_r_eff_y_only"],
            "primary_n_sig_resid_cv_both": prim["n_sig_resid_ridge_cv_fdr05_both_readouts"],
            "primary_n_sig_resid_subspace_both": prim["n_sig_resid_subspace_fdr05_both_readouts"],
        },
    }
