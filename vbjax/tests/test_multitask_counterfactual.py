"""Unit & adversarial shortcut tests for the 2x2 counterfactual volatility benchmark."""

import os

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

from vbjax.app.multitask.tasks_counterfactual import (
    CELL_NAMES,
    T_CUE_CF,
    T_PROBE_CF,
    T_SEQ_CF,
    calibrate_static_clamp,
    evaluate_circuit_on_counterfactual_batch,
    fit_bayes_changepoint_baseline,
    fit_causal_fir_baseline,
    fit_probe_only_linear,
    rollout_counterfactual,
    sample_counterfactual_2x2_tuples,
    sample_history_flip_pairs,
    score_counterfactual_predictions,
    step_with_precision_trace_or_clamp,
    train_counterfactual_arm,
)
from vbjax.app.multitask.trainer import (
    PFC_NODES,
    V1_NODES,
    MultiTaskTrainerConfig,
    _compute_auroc_np,
    _materialize_core_params,
    count_trainable_params,
    init_unified_params,
    load_schaefer100_anatomy,
    make_core_hp,
)
from vbjax.multitask_ct_mhsa import (
    MultiTaskCTMHSAHyperparameters,
    init_multitask_ct_mhsa,
    make_zero_state,
    multitask_step,
    normalize_connectome,
)

SCHAEFER_NPZ = os.path.join(
    os.path.dirname(__file__), "..", "app", "visual_search", "schaefer100_hcp.npz"
)


def _make_mini_anatomy(n_regions: int = 12):
    rng = onp.random.default_rng(7)
    c_raw = rng.uniform(0.0, 1.0, size=(n_regions, n_regions)).astype(onp.float32)
    c_anat = normalize_connectome(c_raw, log_transform=True)
    lengths = rng.uniform(10.0, 200.0, size=(n_regions, n_regions)).astype(onp.float32)
    lengths = 0.5 * (lengths + lengths.T) * (1.0 - onp.eye(n_regions, dtype=onp.float32))
    h_lvl = onp.linspace(0.05, 0.95, n_regions, dtype=onp.float32)
    return {
        "c_anat": c_anat,
        "lengths": jnp.asarray(lengths, dtype=jnp.float32),
        "h_lvl": jnp.asarray(h_lvl, dtype=jnp.float32),
    }


def test_strict_counterfactual_invariance_and_l2_matching():
    rng = onp.random.default_rng(11)
    batch = sample_counterfactual_2x2_tuples(rng, n_tuples=64, dm=64, n_regions=100)
    ext = onp.asarray(batch.ext)
    lbl = onp.asarray(batch.lbl)
    assert ext.shape == (T_SEQ_CF, 256, 100, 64)
    # Channels 0 and -1 strictly reserved for differential M1 motor readout
    assert float(onp.max(onp.abs(ext[..., 0]))) == 0.0
    assert float(onp.max(onp.abs(ext[..., -1]))) == 0.0

    for t in range(64):
        sl = slice(4 * t, 4 * (t + 1))
        ext_t = ext[:, sl]
        lbl_t = lbl[sl]
        # Identical motor label across all 4 cells of the matched tuple
        assert onp.all(lbl_t == lbl_t[0])
        # Bitwise identical probe window across all 4 cells
        for c in range(1, 4):
            onp.testing.assert_array_equal(ext_t[T_PROBE_CF:, c], ext_t[T_PROBE_CF:, 0])
        # Matched context-window L2 energy (total and per-region V1 / PFC)
        ctx_norms = onp.linalg.norm(ext_t[:T_PROBE_CF].reshape(T_PROBE_CF, 4, -1), axis=(0, 2))
        onp.testing.assert_allclose(ctx_norms, ctx_norms[0], atol=1e-5, rtol=1e-5)
        v1_norms = onp.linalg.norm(ext_t[:T_PROBE_CF, :, list(V1_NODES)].reshape(T_PROBE_CF, 4, -1), axis=(0, 2))
        onp.testing.assert_allclose(v1_norms, v1_norms[0], atol=1e-5, rtol=1e-5)
        pfc_norms = onp.linalg.norm(ext_t[:T_PROBE_CF, :, list(PFC_NODES)].reshape(T_PROBE_CF, 4, -1), axis=(0, 2))
        onp.testing.assert_allclose(pfc_norms, pfc_norms[0], atol=1e-5, rtol=1e-5)

    # History-flip counterfactual pairs: bitwise equal probe + matched L2 + flipped labels
    flips = sample_history_flip_pairs(rng, n_pairs=64, dm=64, n_regions=100)
    f_ext = onp.asarray(flips.ext)
    f_lbl = onp.asarray(flips.lbl)
    assert f_ext.shape == (T_SEQ_CF, 128, 100, 64)
    for p in range(64):
        i0, i1 = 2 * p, 2 * p + 1
        onp.testing.assert_array_equal(f_ext[T_PROBE_CF:, i0], f_ext[T_PROBE_CF:, i1])
        n0 = float(onp.linalg.norm(f_ext[:T_PROBE_CF, i0]))
        n1 = float(onp.linalg.norm(f_ext[:T_PROBE_CF, i1]))
        assert abs(n0 - n1) < 1e-5
        assert f_lbl[i0] + f_lbl[i1] == 1.0


def test_zero_probe_only_linear_shortcut():
    rng_tr = onp.random.default_rng(101)
    rng_te = onp.random.default_rng(202)
    tr_batch = sample_counterfactual_2x2_tuples(rng_tr, n_tuples=256, dm=64, n_regions=100)
    te_batch = sample_counterfactual_2x2_tuples(rng_te, n_tuples=256, dm=64, n_regions=100)
    flip_batch = sample_history_flip_pairs(rng_te, n_pairs=256, dm=64, n_regions=100)

    probe_fn = fit_probe_only_linear([tr_batch], n_regions=100)
    probs_te, _ = probe_fn(te_batch.ext)
    lbl_te = onp.asarray(te_batch.lbl)
    cell_te = onp.asarray(te_batch.cell_id)
    overall_auroc = _compute_auroc_np(probs_te, lbl_te)
    assert abs(overall_auroc - 0.50) <= 0.04, f"Probe-only AUROC={overall_auroc:.4f}"
    for cid, cname in enumerate(CELL_NAMES):
        m = cell_te == cid
        au_c = _compute_auroc_np(probs_te[m], lbl_te[m])
        assert abs(au_c - 0.50) <= 0.04, f"Cell {cname} probe-only AUROC={au_c:.4f}"

    # On history-flip counterfactuals, probe-only linear classifier gives exact 0.50 accuracy
    probs_flip, _ = probe_fn(flip_batch.ext)
    acc_flip = float(onp.mean((probs_flip >= 0.5) == onp.asarray(flip_batch.lbl)))
    assert abs(acc_flip - 0.50) < 1e-6, f"Expected exact 0.50 on history-flip pairs, got {acc_flip:.6f}"


def test_open_loop_m_dispersion_and_u_strength_separation_schaefer100():
    anat = load_schaefer100_anatomy(SCHAEFER_NPZ)
    rng = onp.random.default_rng(303)
    batch = sample_counterfactual_2x2_tuples(rng, n_tuples=16, dm=64, n_regions=100)
    disp = onp.asarray(batch.disp_id)
    vol = onp.asarray(batch.vol_id)

    for seed in (42, 43):
        cfg = MultiTaskTrainerConfig(
            d_model=64,
            n_heads=8,
            d_k=16,
            region_rank=10,
            region_basis_mode="harmonic",
            tie_node_bias=True,
            freeze_conn_mult=True,
            tie_prec_beta=False,
            precision_mode="dual",
            matmul_precision="float32",
            seed=seed,
        )
        up, static, hp, max_lag = init_unified_params(
            cfg, jax.random.PRNGKey(seed), anat["c_anat"], anat["lengths"], anat["h_lvl"]
        )
        core = _materialize_core_params(
            up,
            100,
            freeze_region_embed=True,
            freeze_conn_mult=True,
            tie_node_bias=True,
            tie_prec_beta=False,
        )
        ev = evaluate_circuit_on_counterfactual_batch(
            core,
            static,
            hp,
            max_lag,
            batch,
            batch_size=32,
            matmul_precision="float32",
            return_uncertainty_stats=True,
        )
        unc = ev["uncertainty"]
        md = unc["v1_m_disp_at_probe"]
        us = unc["pfc_u_strength_at_probe"]
        rs = unc["pfc_rel_surp_probe_max"]

        # Factor 1: V1 m_dispersion high_disp > low_disp (within both stable and volatile)
        assert float(md[disp == 1].mean()) > float(md[disp == 0].mean()) + 0.08
        assert float(md[(disp == 1) & (vol == 0)].mean()) > float(md[(disp == 0) & (vol == 0)].mean()) + 0.08
        assert float(md[(disp == 1) & (vol == 1)].mean()) > float(md[(disp == 0) & (vol == 1)].mean()) + 0.08

        # Factor 2: PFC u_strength stable > volatile (within both low_disp and high_disp)
        assert float(us[vol == 0].mean()) > float(us[vol == 1].mean()) + 0.04
        assert float(us[(disp == 0) & (vol == 0)].mean()) > float(us[(disp == 0) & (vol == 1)].mean()) + 0.04
        assert float(us[(disp == 1) & (vol == 0)].mean()) > float(us[(disp == 1) & (vol == 1)].mean()) + 0.04

        # Probe surprise engages associative error port (> 0.85 >> 0.55 threshold)
        assert float(rs.min()) > 0.85

    # Also verify direct init_multitask_ct_mhsa open-loop rollout separation
    hp_raw = make_core_hp(
        MultiTaskTrainerConfig(d_model=64, n_heads=8, d_k=16, precision_mode="dual", seed=42),
        n_regions=100,
    )
    core_raw, static_raw, ml_raw = init_multitask_ct_mhsa(
        hp_raw, jax.random.PRNGKey(42), anat["c_anat"], anat["lengths"], hierarchy_levels=anat["h_lvl"]
    )
    ev_raw = evaluate_circuit_on_counterfactual_batch(
        core_raw, static_raw, hp_raw, ml_raw, batch, batch_size=32, matmul_precision="float32", return_uncertainty_stats=True
    )
    md_r = ev_raw["uncertainty"]["v1_m_disp_at_probe"]
    us_r = ev_raw["uncertainty"]["pfc_u_strength_at_probe"]
    assert float(md_r[disp == 1].mean()) > float(md_r[disp == 0].mean()) + 0.08
    assert float(us_r[vol == 0].mean()) > float(us_r[vol == 1].mean()) + 0.04


def test_bayes_changepoint_vs_causal_fir_and_interaction():
    rng_tr = onp.random.default_rng(404)
    rng_te = onp.random.default_rng(505)
    tr_batches = [sample_counterfactual_2x2_tuples(rng_tr, n_tuples=512, dm=64, n_regions=100)]
    te_batch = sample_counterfactual_2x2_tuples(rng_te, n_tuples=256, dm=64, n_regions=100)

    probe_fn = fit_probe_only_linear(tr_batches, n_regions=100)
    fir_fn = fit_causal_fir_baseline(tr_batches, n_regions=100)
    bayes_fn = fit_bayes_changepoint_baseline(tr_batches, n_regions=100)

    pp, _ = probe_fn(te_batch.ext)
    fp, fl = fir_fn(te_batch.ext)
    bp, bl = bayes_fn(te_batch.ext)

    fir_scores = score_counterfactual_predictions(fp, fl, te_batch, probe_probs=pp)
    bayes_scores = score_counterfactual_predictions(bp, bl, te_batch, probe_probs=pp, fir_probs=fp)

    assert bayes_scores["counterfactual_acc_delta_vs_fir"] > 0.03
    assert bayes_scores["counterfactual_neg_nll_delta_vs_fir"] > 0.05
    assert bayes_scores["reliability_x_volatility_interaction"]["acc"] > 0.10
    assert bayes_scores["reliability_x_volatility_interaction"]["neg_nll"] > 0.20
    assert bayes_scores["reliability_x_volatility_interaction"]["beta_sens"] > 1.2
    # Linear causal FIR cannot compute the bilinear rule-probe interaction
    assert abs(fir_scores["reliability_x_volatility_interaction"]["beta_sens"]) < 0.25


def test_precision_trace_clamp_exact_equivalence_and_param_parity():
    anat = load_schaefer100_anatomy(SCHAEFER_NPZ)
    counts = {}
    for mode in ("dual", "static_gain", "none"):
        cfg = MultiTaskTrainerConfig(
            d_model=64,
            n_heads=8,
            d_k=16,
            region_rank=10,
            region_basis_mode="harmonic",
            tie_node_bias=True,
            freeze_conn_mult=True,
            tie_prec_beta=False,
            precision_mode=mode,
            seed=42,
        )
        up, static, hp, max_lag = init_unified_params(
            cfg, jax.random.PRNGKey(42), anat["c_anat"], anat["lengths"], anat["h_lvl"]
        )
        counts[mode] = count_trainable_params(
            up,
            freeze_region_embed=True,
            c_anat=static.C_anat,
            precision_mode=mode,
            freeze_conn_mult=True,
            tie_node_bias=True,
            tie_prec_beta=False,
        )

    assert counts["dual"]["active_total"] == counts["static_gain"]["active_total"]
    assert counts["dual"]["active_total"] - counts["none"]["active_total"] == 100

    # Exact 1e-6 equivalence between step_with_precision_trace_or_clamp and multitask_step
    n, h, dk, dm = 4, 2, 4, 8
    c_anat = jnp.zeros((n, n), dtype=jnp.float32)
    lengths = jnp.zeros((n, n), dtype=jnp.float32)
    ext = jax.random.normal(jax.random.PRNGKey(9), (6, 2, n, dm)) * 0.5
    for mode in ("dual", "static_gain", "none"):
        hp_m = MultiTaskCTMHSAHyperparameters(
            n_regions=n, n_heads=h, d_k=dk, d_model=dm, precision_mode=mode
        )
        p_m, s_m, ml_m = init_multitask_ct_mhsa(hp_m, jax.random.PRNGKey(10), c_anat, lengths)
        st0 = make_zero_state(2, hp_m, ml_m)
        st_ref, d_ref = multitask_step(p_m, s_m, st0, ext[0], hp_m)
        st_tr, d_tr, g_tr, t_tr = step_with_precision_trace_or_clamp(p_m, s_m, st0, ext[0], hp_m)
        onp.testing.assert_allclose(onp.asarray(d_tr.y), onp.asarray(d_ref.y), atol=1e-6, rtol=1e-6)
        onp.testing.assert_allclose(onp.asarray(st_tr.M), onp.asarray(st_ref.M), atol=1e-6, rtol=1e-6)
        onp.testing.assert_allclose(
            onp.asarray(d_tr.hga_dendritic), onp.asarray(d_ref.hga_dendritic), atol=1e-6, rtol=1e-6
        )
        assert g_tr.shape == (2, n) and t_tr.shape == (2, n)

        # Clamped rollout produces exact constant gate & tonic equal to supplied constants
        g_c = jnp.full((n,), 0.65, dtype=jnp.float32)
        t_c = jnp.full((n,), 0.04, dtype=jnp.float32)
        _, _, g_seq, t_seq = rollout_counterfactual(
            p_m, s_m, st0, ext, hp_m, gate_clamp=g_c, tonic_clamp=t_c
        )
        onp.testing.assert_allclose(onp.asarray(g_seq), 0.65, atol=1e-6)
        onp.testing.assert_allclose(onp.asarray(t_seq), 0.04, atol=1e-6)

    hp_s4 = MultiTaskCTMHSAHyperparameters(
        n_regions=n, n_heads=h, d_k=dk, d_model=dm, precision_mode="static_gain", nr_eps_lin=0.12
    )
    p_s4, s_s4, ml_s4 = init_multitask_ct_mhsa(hp_s4, jax.random.PRNGKey(11), c_anat, lengths)
    st_s4 = make_zero_state(2, hp_s4, ml_s4)
    # Canonical rollout succeeds, whereas legacy precision-trace path fails loudly instead of stripping Stage 4 logic.
    _, diag_s4, _, _ = rollout_counterfactual(p_s4, s_s4, st_s4, ext, hp_s4, return_precision_traces=False)
    assert jnp.all(jnp.isfinite(diag_s4.y))
    with pytest.raises(ValueError, match="does not implement Stage 4 extensions"):
        rollout_counterfactual(p_s4, s_s4, st_s4, ext, hp_s4, return_precision_traces=True)


def test_counterfactual_trainer_smoke_dual_static_gain_none():
    anat = _make_mini_anatomy(n_regions=12)
    reports = {}
    params_by_mode = {}
    for mode in ("dual", "static_gain", "none"):
        cfg = MultiTaskTrainerConfig(
            d_model=32,
            n_heads=4,
            d_k=8,
            region_rank=4,
            region_basis_mode="harmonic",
            tie_node_bias=True,
            freeze_conn_mult=True,
            tie_prec_beta=False,
            precision_mode=mode,
            n_steps=2,
            warmup_steps=1,
            eval_every=1,
            matmul_precision="float32",
            seed=42,
        )
        up, static, hp, max_lag, rep = train_counterfactual_arm(
            cfg, anat, n_tuples_per_step=2, eval_tuples=8, verbose=False
        )
        reports[mode] = rep
        params_by_mode[mode] = (up, static, hp, max_lag)

        for leaf in jax.tree_util.tree_leaves(up):
            assert jnp.all(jnp.isfinite(leaf))
        assert up.core.b_node.shape == (1, 32)
        assert up.core.prec_log_beta.shape == (12,)
        assert onp.isfinite(rep["quick_eval"]["mean_nll"])
        assert onp.isfinite(rep["quick_eval"]["mean_acc"])
        assert len(rep["loss_trace"]) == 2

    # Matched active param count between dual and static_gain
    assert (
        reports["dual"]["param_counts"]["circuit_active_total"]
        == reports["static_gain"]["param_counts"]["circuit_active_total"]
    )
    # Dual static clamp calibration & eval smoke check
    up_d, st_d, hp_d, ml_d = params_by_mode["dual"]
    core_d = _materialize_core_params(
        up_d, 12, freeze_region_embed=True, freeze_conn_mult=True, tie_node_bias=True, tie_prec_beta=False
    )
    rng = onp.random.default_rng(77)
    cal_b = sample_counterfactual_2x2_tuples(rng, n_tuples=8, dm=32, n_regions=12)
    te_b = sample_counterfactual_2x2_tuples(rng, n_tuples=8, dm=32, n_regions=12)
    g_c, t_c, c_stats = calibrate_static_clamp(core_d, st_d, hp_d, ml_d, cal_b, batch_size=16)
    assert jnp.all(jnp.isfinite(g_c)) and jnp.all(jnp.isfinite(t_c))
    assert c_stats["gate_temporal_sd_v1"] > 0.0
    res_c = evaluate_circuit_on_counterfactual_batch(
        core_d, st_d, hp_d, ml_d, te_b, batch_size=16, gate_clamp=g_c, tonic_clamp=t_c
    )
    sc_c = score_counterfactual_predictions(res_c["probs"], res_c["logits"], te_b)
    assert onp.isfinite(sc_c["mean_nll"])
