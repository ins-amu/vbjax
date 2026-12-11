"""CPU unit tests for Stage 3 Track B4 perturbation Jacobian SVD & Moran null identifiability."""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

from vbjax.app.multitask.perturbation_identifiability import (
    ALL_20_AXES,
    PASSING_CLINICAL_CONTRASTS,
    _score_targets_ridge_cv_factored,
    apply_intrinsic_perturbation,
    benjamini_hochberg,
    build_identifiability_batches,
    build_moran_basis,
    compute_spatial_variogram,
    compute_svd_spectrum,
    compute_task_jacobians_jvp,
    generate_msr_surrogates_1d,
    generate_msr_surrogates_fc,
    make_task_hrf_forward_fn,
    moran_i,
    orthonormal_nuisance_basis,
    project_out_nuisances,
    run_identifiability_audit,
)
from vbjax.app.multitask.trainer import MultiTaskTrainerConfig, init_unified_params
from vbjax.multitask_ct_mhsa import normalize_connectome


def _make_mini_circuit(n_regions: int = 10, n_audio_feats: int = 32):
    rng = onp.random.default_rng(123)
    c_raw = rng.uniform(0.1, 1.0, size=(n_regions, n_regions)).astype(onp.float32)
    c_anat = normalize_connectome(c_raw, log_transform=True)
    lengths = rng.uniform(15.0, 150.0, size=(n_regions, n_regions)).astype(onp.float32)
    lengths = 0.5 * (lengths + lengths.T) * (1.0 - onp.eye(n_regions, dtype=onp.float32))
    # Ensure at least 3 sensory (<0.2) and 3 associative (>0.5) regions
    h_lvl = jnp.asarray(onp.linspace(0.05, 0.95, n_regions, dtype=onp.float32))

    cfg = MultiTaskTrainerConfig(
        d_model=64,
        n_heads=8,
        d_k=8,
        tie_regions=True,
        region_rank=4,
        region_basis_mode="harmonic",
        bold_mode="hrf",
        precision_mode="dual",
        tie_node_bias=True,
        tie_prec_beta=True,
        freeze_conn_mult=True,
        seeg_warmup_steps=4,
        seed=42,
    )
    up, static, hp, max_lag = init_unified_params(
        cfg, jax.random.PRNGKey(cfg.seed), c_anat, jnp.asarray(lengths), h_lvl, n_audio_feats=n_audio_feats
    )
    speech_val = rng.normal(0.0, 0.8, size=(4, 24, n_audio_feats)).astype(onp.float32)
    batches = build_identifiability_batches(
        d_model=cfg.d_model,
        n_regions=n_regions,
        speech_stim_val=speech_val,
        batch_openneuro=6,
        seed=99,
    )
    return up, static, hp, max_lag, cfg, batches


@pytest.mark.parametrize("task_name", ["p3", "p5", "p2"])
def test_jvp_matches_central_finite_differences_float64_rollout(task_name):
    """Verify exact float64 `jax.jvp` matches central finite differences (< 1e-2 rel L2) on hga+y and y-only."""
    from vbjax.multitask_ct_mhsa import make_zero_state, rollout_multitask
    from vbjax.app.multitask.perturbation_identifiability import _extract_bold_drives
    from vbjax.app.multitask.tasks_ext import A1_NODES, PFC_NODES
    from vbjax.app.multitask.trainer import _build_audio_ext_seq, _make_task_banks

    up, static, hp, max_lag, cfg, batches = _make_mini_circuit(n_regions=10)
    if task_name == "p3":
        ext32 = batches["p3"][0]
    elif task_name == "p5":
        ext32 = batches["p5"][0]
    else:
        a1 = jnp.asarray([i for i in A1_NODES if i < 10] or [0], dtype=jnp.int32)
        pfc = jnp.asarray([i for i in PFC_NODES if i < 10] or [2], dtype=jnp.int32)
        _, _, _, rules = _make_task_banks(hp.d_model)
        ext32 = _build_audio_ext_seq(up.seeg, batches["p2_stim_4c"], 10, a1, pfc, jnp.asarray(rules[3]))

    prev_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        def _to64(tree):
            return jax.tree_util.tree_map(
                lambda x: jnp.asarray(x, dtype=jnp.float64)
                if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating)
                else x,
                tree,
            )

        up64 = _to64(up)
        st64 = _to64(static)
        ext64 = jnp.asarray(ext32, dtype=jnp.float64)
        st0 = _to64(make_zero_state(int(ext64.shape[1]), hp, max_lag))

        def _rollout_fn(theta: jax.Array):
            cp, sp, hpp = apply_intrinsic_perturbation(up64, st64, hp, cfg, theta)
            _, diag = rollout_multitask(cp, sp, st0, ext64, hpp, use_checkpoint=False)
            d_hy, d_yo = _extract_bold_drives(diag)
            return {"hga_y": jnp.mean(d_hy, axis=0), "y_only": jnp.mean(d_yo, axis=0)}

        theta0 = jnp.zeros((len(ALL_20_AXES),), dtype=jnp.float64)
        eye = jnp.eye(len(ALL_20_AXES), dtype=jnp.float64)
        eps = 1e-6
        test_axes = (
            ALL_20_AXES.index("coupling_g"),
            ALL_20_AXES.index("prec_log_beta_assoc"),
            ALL_20_AXES.index("c_eff_td_a2s"),
            ALL_20_AXES.index("harm10_load_0"),
        )
        for ax_idx in test_axes:
            v = eye[ax_idx]
            _, jvp_tan = jax.jvp(_rollout_fn, (theta0,), (v,))
            f_plus = _rollout_fn(theta0 + eps * v)
            f_minus = _rollout_fn(theta0 - eps * v)
            for readout in ("hga_y", "y_only"):
                ad = onp.asarray(jvp_tan[readout], dtype=onp.float64)
                fd = onp.asarray((f_plus[readout] - f_minus[readout]) / (2.0 * eps), dtype=onp.float64)
                assert onp.all(onp.isfinite(ad))
                rel_err = float(onp.linalg.norm(ad - fd) / max(float(onp.linalg.norm(fd)), 1e-12))
                assert rel_err < 1e-2, f"x64 JVP vs FD {task_name}/{readout}/{ALL_20_AXES[ax_idx]}: {rel_err}"
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_jvp_matches_central_finite_differences_end_to_end_hrf_bold():
    """Verify end-to-end HRF-BOLD `jax.jvp` matches central finite differences on `coupling_g` & `prec_log_beta_assoc`."""
    up, static, hp, max_lag, cfg, batches = _make_mini_circuit(n_regions=10)
    fn = make_task_hrf_forward_fn(
        task_name="p3",
        up=up,
        static=static,
        hp=hp,
        max_lag=max_lag,
        cfg=cfg,
        batches=batches,
        n_runs_override=2,
    )
    theta0 = jnp.zeros((len(ALL_20_AXES),), dtype=jnp.float32)
    eye = jnp.eye(len(ALL_20_AXES), dtype=jnp.float32)

    for ax_name, eps in (("coupling_g", 5e-4), ("prec_log_beta_assoc", 5e-2)):
        v = eye[ALL_20_AXES.index(ax_name)]
        _, jvp_tan = jax.jvp(fn, (theta0,), (v,))
        f_plus = fn(theta0 + eps * v)
        f_minus = fn(theta0 - eps * v)

        # FC upper triangle has large SNR above float32 ULP floor -> strict rel L2 < 1e-2
        ad_fc = onp.asarray(jvp_tan["hga_y"]["p3_fc_total_triu"], dtype=onp.float64)
        fd_fc = onp.asarray((f_plus["hga_y"]["p3_fc_total_triu"] - f_minus["hga_y"]["p3_fc_total_triu"]) / (2.0 * eps), dtype=onp.float64)
        rel_fc = float(onp.linalg.norm(ad_fc - fd_fc) / max(float(onp.linalg.norm(fd_fc)), 1e-7))
        assert rel_fc < 1e-2, f"End-to-end HRF-FC JVP vs FD mismatch on {ax_name}: rel={rel_fc:.5f}"

        # Both readouts (GLM & FC) maintain cosine > 0.99
        for readout in ("hga_y", "y_only"):
            for out_key in ("p3_glm_sw_ns", "p3_fc_total_triu"):
                ad = onp.asarray(jvp_tan[readout][out_key], dtype=onp.float64)
                fd = onp.asarray((f_plus[readout][out_key] - f_minus[readout][out_key]) / (2.0 * eps), dtype=onp.float64)
                assert onp.all(onp.isfinite(ad))
                cos = float(onp.dot(ad, fd) / (onp.linalg.norm(ad) * onp.linalg.norm(fd) + 1e-12))
                assert cos > 0.99, f"End-to-end cos mismatch {readout}/{out_key}/{ax_name}: cos={cos:.5f}"


def test_w_loc_and_coupling_g_exact_collinearity_and_y_only_gate_independence():
    """Verify W_loc_scale and coupling_g are strictly collinear, and y_only excludes algebraic HGA."""
    up, static, hp, max_lag, cfg, batches = _make_mini_circuit(n_regions=10)
    fn_p3 = make_task_hrf_forward_fn("p3", up, static, hp, max_lag, cfg, batches, n_runs_override=2)
    base, jacs = compute_task_jacobians_jvp(fn_p3, n_axes=len(ALL_20_AXES), matmul_precision="float32")

    idx_g = ALL_20_AXES.index("coupling_g")
    idx_w = ALL_20_AXES.index("W_loc_scale")
    for readout in ("hga_y", "y_only"):
        for key in ("p3_glm_sw_ns", "p3_fc_total_triu"):
            jg = jacs[readout][key][idx_g]
            jw = jacs[readout][key][idx_w]
            cos = float(onp.dot(jg, jw) / (onp.linalg.norm(jg) * onp.linalg.norm(jw) + 1e-12))
            assert cos > 0.9999, f"Expected exact collinearity between coupling_g and W_loc_scale, got cos={cos:.6f}"

    # Perturbing prec_log_beta changes core_pert.prec_log_beta only (never readout parameters),
    # and base outputs differ cleanly between hga_y and y_only.
    core_p, _, _ = apply_intrinsic_perturbation(
        up, static, hp, cfg, jnp.eye(len(ALL_20_AXES), dtype=jnp.float32)[ALL_20_AXES.index("prec_log_beta_assoc")]
    )
    assert float(jnp.max(jnp.abs(core_p.readout_scale - up.core.readout_scale))) == 0.0
    assert not onp.allclose(base["hga_y"]["p3_glm_sw_ns"], base["y_only"]["p3_glm_sw_ns"])


def test_moran_eigenvector_orthonormality_and_variogram_preservation():
    """Verify Schaefer-100 Moran eigenvectors are orthonormal & MSR preserves Moran's I and spatial variogram."""
    schaefer_path = os.path.join(
        os.path.dirname(__file__), "..", "app", "visual_search", "schaefer100_hcp.npz"
    )
    d = onp.load(schaefer_path, allow_pickle=False)
    ras = d["ras_17"].astype(onp.float64)
    moran = build_moran_basis(ras)
    U = moran["U"]
    Q = moran["Q"]
    n = ras.shape[0]
    assert U.shape == (n, n - 1)
    assert Q.shape == (n, n)

    # Orthonormality and orthogonality to constant vector
    assert float(onp.max(onp.abs(U.T @ U - onp.eye(n - 1)))) < 1e-12
    assert float(onp.max(onp.abs(Q.T @ Q - onp.eye(n)))) < 1e-12
    assert float(onp.max(onp.abs(onp.sum(U, axis=0)))) < 1e-11

    # Smooth cortical spatial field (strong positive Moran's I)
    rng = onp.random.default_rng(7)
    x_smooth = 0.6 * onp.sin(ras[:, 0] / 25.0) + 0.4 * onp.cos(ras[:, 1] / 30.0) + 0.1 * rng.normal(size=n)
    mi_orig = moran_i(x_smooth, moran)
    assert mi_orig > 0.15

    surr = generate_msr_surrogates_1d(x_smooth, moran, n_surrogates=64, seed=42)
    assert surr.shape == (64, n)
    _, vg_orig = compute_spatial_variogram(x_smooth, moran["dist"], n_bins=8)
    vg_corrs = []
    for k in range(64):
        assert abs(float(onp.mean(surr[k])) - float(onp.mean(x_smooth))) < 1e-12
        assert abs(float(onp.var(surr[k])) - float(onp.var(x_smooth))) < 1e-12
        assert abs(moran_i(surr[k], moran) - mi_orig) < 1e-10
        _, vg_k = compute_spatial_variogram(surr[k], moran["dist"], n_bins=8)
        vg_corrs.append(float(onp.corrcoef(vg_orig, vg_k)[0, 1]))
    assert float(onp.mean(vg_corrs)) > 0.90

    # 2D FC MSR preserves symmetry and triu mean/std
    A = rng.normal(size=(n, n))
    F_sym = 0.5 * (A + A.T)
    onp.fill_diagonal(F_sym, 0.0)
    tri = onp.triu_indices(n, k=1)
    fc_surr = generate_msr_surrogates_fc(F_sym, moran, n_surrogates=16, seed=11)
    assert fc_surr.shape == (16, len(tri[0]))
    assert onp.isclose(float(onp.std(fc_surr[0])), float(onp.std(F_sym[tri])), rtol=1e-10, atol=1e-12)


def test_nuisance_projection_svd_rank_fdr_and_gate(tmp_path):
    """Verify exact nuisance orthogonalization, SVD r_eff, Ridge-CV null, BH-FDR, and Decision Gate."""
    rng = onp.random.default_rng(314)
    D, P = 100, 20
    n1 = rng.normal(size=D)
    n2 = rng.normal(size=D)
    n3 = onp.linspace(0.05, 0.95, D)
    q_z = orthonormal_nuisance_basis([n1, n2, n3], include_intercept=True)
    y = rng.normal(size=D)
    J = rng.normal(size=(D, P))
    y_res = project_out_nuisances(y, q_z)
    J_res = project_out_nuisances(J, q_z)
    for nuis in (onp.ones(D), n1, n2, n3):
        assert abs(float(onp.dot(y_res, nuis))) < 1e-11
        assert float(onp.max(onp.abs(J_res.T @ nuis))) < 1e-11

    # Exact rank-1 matrix has r_eff == 1.0
    u_vec = rng.normal(size=(D, 1))
    v_vec = rng.normal(size=(1, P))
    svd_r1 = compute_svd_spectrum(u_vec @ v_vec, ALL_20_AXES, normalize_columns=True)
    assert onp.isclose(svd_r1["r_eff"], 1.0, atol=1e-6)
    assert svd_r1["n_active_axes"] == P

    # BH-FDR monotonicity & exact step-up values
    q_vals = benjamini_hochberg([0.001, 0.04, 0.03, 0.8])
    assert onp.allclose(q_vals, [0.004, 0.0533333333, 0.0533333333, 0.8], atol=1e-6)

    # Synthetic end-to-end audit on rank-1 attenuated Jacobian -> must trigger CLOSE gate
    schaefer_path = os.path.join(
        os.path.dirname(__file__), "..", "app", "visual_search", "schaefer100_hcp.npz"
    )
    n_reg = 100
    n_edges = n_reg * (n_reg - 1) // 2
    tri = onp.triu_indices(n_reg, k=1)

    # Synthetic ucla_persub_local_only & p2 pilot files in tmp_path
    ucla_dict = {}
    for tag, glms in [("p3", ("glm_sw_ns", "glm_incong_cong")), ("p5", ("glm_risk_param",))]:
        n_sub = 40
        diags = onp.array(["CONTROL"] * 20 + ["SCHZ"] * 10 + ["BIPOLAR"] * 10)
        is_tr = onp.array([True] * 10 + [False] * 10 + [False] * 20)
        is_te = onp.array([False] * 10 + [True] * 10 + [False] * 20)
        ucla_dict[f"{tag}_glm_diags"] = diags
        ucla_dict[f"{tag}_glm_is_ctrl_train"] = is_tr
        ucla_dict[f"{tag}_glm_is_ctrl_test"] = is_te
        for gk in glms:
            ucla_dict[f"{tag}_{gk}"] = rng.normal(0.0, 1.0, size=(n_sub, n_reg)).astype(onp.float32)
        ucla_dict[f"{tag}_fc_diags"] = diags
        ucla_dict[f"{tag}_fc_is_ctrl_train"] = is_tr
        ucla_dict[f"{tag}_fc_is_ctrl_test"] = is_te
        fcs = rng.normal(0.0, 0.2, size=(n_sub, n_reg, n_reg)).astype(onp.float32)
        ucla_dict[f"{tag}_fc"] = 0.5 * (fcs + fcs.transpose(0, 2, 1))
    ucla_path = str(tmp_path / "ucla_syn.npz")
    onp.savez(ucla_path, **ucla_dict)

    p2_dict = {
        "groups": onp.array(["HC"] * 12 + ["AVH+"] * 8 + ["AVH-"] * 8),
        "is_train": onp.array([True] * 6 + [False] * 6 + [True] * 4 + [False] * 4 + [True] * 4 + [False] * 4),
        "sub_c_sent_gt_rev": rng.normal(0.0, 1.0, size=(28, n_reg)).astype(onp.float32),
    }
    p2_fcs = rng.normal(0.0, 0.2, size=(28, n_reg, n_reg)).astype(onp.float32)
    p2_dict["sub_fc"] = 0.5 * (p2_fcs + p2_fcs.transpose(0, 2, 1))
    p2_path = str(tmp_path / "p2_syn.npz")
    onp.savez(p2_path, **p2_dict)

    # Pure rank-1 Jacobian pack
    g_mode_100 = rng.normal(size=(1, n_reg)).astype(onp.float32)
    g_mode_fc = rng.normal(size=(1, n_edges)).astype(onp.float32)
    w_axes = rng.normal(size=(20, 1)).astype(onp.float32)
    j_pack = {
        "axis_names": onp.asarray(ALL_20_AXES),
        "has_lowrank": onp.asarray(True),
    }
    for r_name in ("hga_y", "y_only"):
        for spec in PASSING_CLINICAL_CONTRASTS:
            sk = spec["sim_key"]
            if spec["kind"] == "glm":
                j_pack[f"base__{r_name}__{sk}"] = rng.normal(size=(n_reg,)).astype(onp.float32)
                j_pack[f"jac__{r_name}__{sk}"] = (w_axes @ g_mode_100).astype(onp.float32)
            else:
                j_pack[f"base__{r_name}__{sk}"] = rng.normal(size=(n_edges,)).astype(onp.float32)
                j_pack[f"jac__{r_name}__{sk}"] = (w_axes @ g_mode_fc).astype(onp.float32)

    audit = run_identifiability_audit(
        {"syn_arm": j_pack},
        ucla_persub_npz=ucla_path,
        p2_pilot_npz=p2_path,
        schaefer_npz=schaefer_path,
        primary_arm="syn_arm",
        n_moran_nulls=40,
        seed=55,
    )
    assert audit["decision_gate"]["verdict"] == "CLOSE_CLINICAL_DISORDER_NAMING_LOW_RANK_SENSITIVITY"
    assert audit["decision_gate"]["low_rank_glm_triggered"] is True
    assert audit["arms"]["syn_arm"]["summary"]["glm_5_resid_raw_r_eff_hga_y"] <= 1.01
    # Verify factored Ridge-CV runs cleanly on random matrices
    r_cv, _, sub = _score_targets_ridge_cv_factored(rng.normal(size=(10, 100)), rng.normal(size=(100, 15)))
    assert r_cv.shape == (10,) and sub.shape == (10,)
