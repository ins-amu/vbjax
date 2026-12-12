"""Unit and invariant tests for Gate 2 sEEG spectro-temporal representation & pulvinar hub."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from vbjax.app.multitask.gate2_seeg_strf import (
    EpochRidge,
    GATE2_ALL_ARMS,
    GATE2_CANDIDATE_ARMS,
    check_privacy_patterns,
    compute_arm_param_counts,
    fit_y_only_ridge,
    gate2_cli_flags,
    lagged_causal,
    make_gate2_config,
    make_seeg_scorer,
    paired_epoch_bootstrap_ci,
    paired_seed_t_ci95_from_vectors,
    residual_to_trf_analysis,
    ridge_predict_seeg,
    rollout_seeg_checkpoint,
)
from vbjax.app.multitask.trainer import (
    load_schaefer100_anatomy,
    save_multitask_checkpoint,
    train_multitask,
)
from vbjax.multitask_ct_mhsa import (
    init_multitask_ct_mhsa,
    make_zero_state,
    normalize_connectome,
    rollout_multitask,
)
from vbjax.tests.test_multitask_trainer import _make_synthetic_bundle


def test_gate2_configs_and_exact_param_increments():
    """Verify locked Stage 4B flags, decoupled speech/music settings, and exact Schaefer-100 param counts."""
    anat = load_schaefer100_anatomy("vbjax/app/visual_search/schaefer100_hcp.npz")
    counts = {}
    for arm in GATE2_ALL_ARMS:
        cfg_sp = make_gate2_config(arm, "speech", seed=42)
        cfg_mu = make_gate2_config(arm, "music", seed=42)
        for cfg in (cfg_sp, cfg_mu):
            assert cfg.use_tribe_features is False
            assert cfg.seeg_readout_mode == "linear_y"
            assert cfg.precision_mode == "static_gain"
            assert cfg.b_node_init == pytest.approx(-0.35)
            assert cfg.region_rank == 10
            assert cfg.region_basis_mode == "harmonic"
            assert cfg.freeze_conn_mult is True
            assert cfg.tie_node_bias is True
            assert cfg.tie_prec_beta is True
            assert cfg.n_steps == 400
            assert cfg.batch_seeg == 4
            assert cfg.lr_max == pytest.approx(3.5e-3)
            assert all(
                getattr(cfg, w) == 0.0
                for w in (
                    "w_116", "w_148", "w_3500", "w_stopsignal", "w_4302",
                    "w_taskswitch", "w_dts", "w_bart", "w_212",
                )
            )
        assert cfg_sp.w_seeg_speech == 1.0 and cfg_sp.w_seeg_music == 0.0 and cfg_sp.include_seeg_music is False
        assert cfg_mu.w_seeg_speech == 0.0 and cfg_mu.w_seeg_music == 1.0 and cfg_mu.include_seeg_music is True
        counts[arm] = compute_arm_param_counts(cfg_sp, anat, n_audio_feats=16)

        flags_sp = gate2_cli_flags(cfg_sp, openneuro_npz="o.npz", seeg_npz="s.npz", out_dir="out", run_name="r")
        assert "--no-tribe" in flags_sp
        assert "--freeze-conn-mult" in flags_sp
        assert "--tie-node-bias" in flags_sp
        assert "--tie-prec-beta" in flags_sp
        assert ("--trainable-kv" in flags_sp) == cfg_sp.trainable_kv

    base = counts["v4_static_gain_tied"]
    assert base["core"] == 39779
    assert base["lowrank"] == 297120
    assert base["seeg_monitor"] == 7625
    assert base["seeg_monitor_active"] == 7624
    assert base["active_total"] == 334523
    assert base["circuit_active_total"] == 326899

    # trainable_kv adds W_K, W_V: core +2*(8*64*16)=+16,384; lowrank +2*(10*8*64*16)=+163,840 -> +180,224
    kv = counts["v4_trainable_kv"]
    assert kv["core"] - base["core"] == 16384
    assert kv["lowrank"] - base["lowrank"] == 163840
    assert kv["active_total"] - base["active_total"] == 180224
    assert kv["circuit_active_total"] - base["circuit_active_total"] == 180224

    # temporal_basis_k=4 adds W_strf: core +(8*5*64)=+2,560; lowrank +(10*8*5*64)=+25,600 -> +28,160
    tb = counts["v4_tbasis4"]
    assert tb["core"] - base["core"] == 2560
    assert tb["lowrank"] - base["lowrank"] == 25600
    assert tb["active_total"] - base["active_total"] == 28160
    assert tb["circuit_active_total"] - base["circuit_active_total"] == 28160

    # trainable_kv + temporal_basis_k=4 is exact additive sum (+208,384)
    kv_tb = counts["v4_trainable_kv_tbasis4"]
    assert kv_tb["active_total"] - base["active_total"] == 180224 + 28160
    assert kv_tb["circuit_active_total"] - base["circuit_active_total"] == 180224 + 28160

    # + nr_eps_lin=0.12 (0 params) + thal_rank=16 (basis_cols=11): 2*11*16 + 3*64*16 + 16 = +3,440
    pulv = counts["v4_trainable_kv_tbasis4_pulv16"]
    assert pulv["core"] - kv_tb["core"] == 3440
    assert pulv["lowrank"] == kv_tb["lowrank"]
    assert pulv["active_total"] - kv_tb["active_total"] == 3440
    assert pulv["circuit_active_total"] - kv_tb["circuit_active_total"] == 3440


def test_causal_strf_padding_and_zero_future_dependency():
    """Verify causal lagged padding and temporal_basis_k=4 + trainable_kv + pulv16 have zero future leak."""
    # 1. Within-epoch lagged_causal zero padding (zero cross-epoch bleeding)
    rng = np.random.default_rng(7)
    x = rng.normal(size=(3, 30, 4)).astype(np.float32)
    x_fut = x.copy()
    t0 = 15
    x_fut[:, t0:, :] += 25.0
    lagged_a = lagged_causal(x, list(range(10)))
    lagged_b = lagged_causal(x_fut, list(range(10)))
    assert float(np.max(np.abs(lagged_a[:, :t0] - lagged_b[:, :t0]))) == 0.0
    assert np.all(lagged_a[1, 0, 4:] == 0.0)  # epoch 1 t=0 does not bleed from epoch 0 tail

    # 2. Circuit STRF basis (temporal_basis_k=4) + trainable_kv + thal_rank=16 strict causality
    n, h, dk, dm = 6, 4, 8, 16
    c_raw = rng.uniform(0.1, 1.0, size=(n, n)).astype(np.float32)
    np.fill_diagonal(c_raw, 0.0)
    c_anat = normalize_connectome(c_raw, log_transform=False)
    lengths = np.where(c_raw > 0, 150.0, 0.0).astype(np.float32)

    from vbjax.multitask_ct_mhsa import MultiTaskCTMHSAHyperparameters

    hp = MultiTaskCTMHSAHyperparameters(
        n_regions=n,
        n_heads=h,
        d_k=dk,
        d_model=dm,
        dt_ms=25.0,
        v_c=3.0,
        precision_mode="static_gain",
        trainable_kv=True,
        temporal_basis_k=4,
        nr_eps_lin=0.12,
        thal_rank=4,
    )
    params, static, max_lag = init_multitask_ct_mhsa(hp, jax.random.PRNGKey(101), c_anat, lengths)
    assert static.strf_alphas is not None and static.strf_alphas.shape == (4,)

    ext_a = jax.random.normal(jax.random.PRNGKey(102), (24, 2, n, dm)) * 0.4
    ext_b = ext_a.at[t0:].add(3.0)
    _, d_a = rollout_multitask(params, static, make_zero_state(2, hp, max_lag), ext_a, hp, use_checkpoint=False)
    _, d_b = rollout_multitask(params, static, make_zero_state(2, hp, max_lag), ext_b, hp, use_checkpoint=False)

    assert float(jnp.max(jnp.abs(d_a.y[:t0] - d_b.y[:t0]))) == 0.0
    assert float(jnp.max(jnp.abs(d_a.hga_dendritic[:t0] - d_b.hga_dendritic[:t0]))) == 0.0
    assert float(jnp.max(jnp.abs(d_a.y[t0:] - d_b.y[t0:]))) > 1e-3


@pytest.mark.parametrize("arm", list(GATE2_CANDIDATE_ARMS.keys()))
@pytest.mark.parametrize("cond", ["speech", "music"])
def test_gate2_candidate_arms_forward_grad_finiteness_and_roundtrip(tmp_path, arm: str, cond: str):
    """Verify forward/grad finiteness, parameter tying/freezing, and checkpoint rollout parity."""
    n_r, dm, nf = 10, 16, 16
    anatomy, openneuro, seeg = _make_synthetic_bundle(n_regions=n_r, epoch_steps=20, n_audio_feats=nf)
    cfg = make_gate2_config(arm, cond, seed=42, n_steps=2, batch_seeg=2, eval_every=1, matmul_precision="float32")
    cfg = cfg._replace(
        d_model=dm,
        n_heads=4,
        d_k=4,
        region_rank=4,
        thal_rank=4 if cfg.thal_rank > 0 else 0,
        seeg_checkpoint_block=10,
        seeg_warmup_steps=4,
        warmup_steps=1,
    )

    params, static, rep = train_multitask(cfg, anatomy, openneuro, seeg, verbose=False)
    for leaf in jax.tree_util.tree_leaves(params):
        assert jnp.all(jnp.isfinite(leaf))

    # Locked anti-memorization controls remain strictly invariant / tied
    assert params.core.b_node.shape == (1, dm)
    assert params.core.prec_log_beta.shape == (1,)
    assert float(jnp.max(jnp.abs(params.core.conn_log_mult))) == 0.0
    assert params.seeg.W_seeg_y is not None and params.seeg.W_seeg_y.shape == (n_r, dm)

    if cfg.trainable_kv:
        assert params.core.W_K is not None and params.core.W_V is not None
        assert params.lowrank is not None and params.lowrank.dW_K is not None and params.lowrank.dW_V is not None
        assert float(jnp.linalg.norm(params.core.W_K - static.W_K[:1])) > 1e-6
        assert float(jnp.linalg.norm(params.lowrank.dW_K)) > 1e-6
    if cfg.temporal_basis_k > 0:
        assert params.core.W_strf is not None and params.core.W_strf.shape == (1, 4, 5, dm)
        assert params.lowrank is not None and params.lowrank.dW_strf is not None
        assert float(jnp.linalg.norm(params.lowrank.dW_strf)) > 1e-6
    if cfg.thal_rank > 0:
        assert params.core.U_thal_send is not None and params.core.W_thal_tgt is not None
        assert static.thal_basis is not None

    ckpt = tmp_path / f"{arm}_{cond}.npz"
    save_multitask_checkpoint(str(ckpt), params, cfg, rep, static=static)
    roll, cfg_loaded, _ = rollout_seeg_checkpoint(ckpt, cond, seeg, anatomy, batch_size=2)
    assert cfg_loaded == cfg

    # Verify rollout matches report's final_eval score within float32 tolerance
    mask = seeg[f"{cond}_parcel_cov_eval"].astype(bool)
    pw = seeg[f"{cond}_parcel_weight"]
    top = seeg[f"{cond}_top10_train_idx"]
    scorer = make_seeg_scorer(mask, pw, top, warmup_steps=4)
    sc = scorer(roll["val_native"], seeg[f"{cond}_hga_val_unseencohort"])
    rep_top10_r = rep["final_eval"][f"seeg_{cond}_val"]["scores_unseen"]["top10"]["r"]
    assert abs(float(sc["top10"]["r"]) - float(rep_top10_r)) < 1e-4


def test_y_only_ridge_and_residual_to_trf_invariants():
    """Verify zero val leakage, exact synthetic recovery, noise non-inflation, and CI helpers."""
    rng = np.random.default_rng(2026)
    e_tr, e_va, t_len, n_reg, d_m = 30, 12, 40, 6, 8
    warmup = 10
    mask = np.array([True, True, True, False, True, False])
    pw = np.array([1.0, 2.0, 1.5, 999.0, 0.5, 999.0], dtype=np.float32)
    top = np.array([0, 1], dtype=np.int32)

    # Synthetic audio stimulus driving causal TRF + nonlinear quadratic residual captured by CT-MHSA
    stim_tr = rng.normal(size=(e_tr, t_len, 4)).astype(np.float32)
    stim_va = rng.normal(size=(e_va, t_len, 4)).astype(np.float32)
    x_tr_lag = lagged_causal(stim_tr, [0, 1, 2])
    x_va_lag = lagged_causal(stim_va, [0, 1, 2])

    w_lin = rng.normal(0.0, 0.4, size=(12, n_reg)).astype(np.float32)
    trf_sig_tr = x_tr_lag @ w_lin
    trf_sig_va = x_va_lag @ w_lin
    nl_tr = 0.6 * np.tanh(stim_tr[..., :1] ** 2 - 1.0)
    nl_va = 0.6 * np.tanh(stim_va[..., :1] ** 2 - 1.0)
    noise_tr = rng.normal(0.0, 0.05, size=(e_tr, t_len, n_reg)).astype(np.float32)
    noise_va = rng.normal(0.0, 0.05, size=(e_va, t_len, n_reg)).astype(np.float32)

    y_hga_tr = trf_sig_tr + nl_tr + noise_tr
    y_hga_va = trf_sig_va + nl_va + noise_va
    # Corrupt uncovered parcels with NaNs/huge values to confirm strict masking
    y_hga_va[:, :, ~mask] = np.nan

    # Latent states encode nl + linear
    lat_tr = np.zeros((e_tr, t_len, n_reg, d_m), dtype=np.float32)
    lat_va = np.zeros((e_va, t_len, n_reg, d_m), dtype=np.float32)
    lat_tr[..., 0] = nl_tr
    lat_va[..., 0] = nl_va
    lat_tr[..., 1] = trf_sig_tr
    lat_va[..., 1] = trf_sig_va
    lat_tr[..., 2:] = rng.normal(0.0, 0.1, size=(e_tr, t_len, n_reg, d_m - 2)).astype(np.float32)
    lat_va[..., 2:] = rng.normal(0.0, 0.1, size=(e_va, t_len, n_reg, d_m - 2)).astype(np.float32)

    # 1. y_only_ridge invariance to val perturbations and uncovered parcels
    pred_r1, c1, b1 = fit_y_only_ridge(lat_tr, y_hga_tr, lat_va, mask, c_ridge=100.0, warmup_steps=warmup)
    lat_va_mod = lat_va.copy()
    lat_va_mod[:, :, ~mask, :] = 1e6
    pred_r2, c2, b2 = fit_y_only_ridge(lat_tr, y_hga_tr, lat_va_mod, mask, c_ridge=100.0, warmup_steps=warmup)
    np.testing.assert_allclose(c1, c2, atol=0.0)
    np.testing.assert_allclose(b1, b2, atol=0.0)
    np.testing.assert_allclose(pred_r1[:, :, mask], pred_r2[:, :, mask], atol=1e-6)
    assert np.all(pred_r1[:, :, ~mask] == 0.0)

    scorer = make_seeg_scorer(mask, pw, top, warmup_steps=warmup)
    sc_ridge = scorer(pred_r1, y_hga_va)
    assert float(sc_ridge["covered"]["r"]) > 0.90

    # 2. Residual-to-TRF recovers nonlinear residual when present
    trf_va, trf_oof, _ = ridge_predict_seeg(x_tr_lag, x_va_lag, y_hga_tr, mask, warmup_steps=warmup, oof=True)
    res_good = residual_to_trf_analysis(
        train_native=np.broadcast_to(nl_tr, y_hga_tr.shape),
        val_native=np.broadcast_to(nl_va, y_hga_va.shape),
        train_y=lat_tr,
        val_y=lat_va,
        trf_oof_pred=trf_oof,
        trf_val_pred=trf_va,
        y_train=y_hga_tr,
        y_val_unseen=y_hga_va,
        eval_mask=mask,
        score_fn=scorer,
        warmup_steps=warmup,
        nboot=200,
    )
    assert res_good["native_hga"]["residual_scores"]["covered"]["r"] > 0.85
    assert res_good["native_hga"]["delta_vs_trf"]["covered"]["r"] > 0.05
    assert res_good["native_hga"]["delta_vs_trf"]["covered"]["r2_pooled"] > 0.05
    assert res_good["native_hga"]["delta_paired_epoch_bootstrap95"]["covered"]["r"][0] > 0.0
    assert res_good["direct_native_vs_residual"]["covered"]["r"] > 0.85
    assert res_good["two_predictor_ridge"]["delta_vs_trf_1pred_recal"]["covered"]["r2_pooled"] > 0.05

    # 3. Pure orthogonal IID noise predictor does NOT spuriously boost combined R²
    noise_pred_tr = rng.normal(size=y_hga_tr.shape).astype(np.float32)
    noise_pred_va = rng.normal(size=y_hga_va.shape).astype(np.float32)
    res_null = residual_to_trf_analysis(
        train_native=noise_pred_tr,
        val_native=noise_pred_va,
        train_y=rng.normal(size=lat_tr.shape).astype(np.float32),
        val_y=rng.normal(size=lat_va.shape).astype(np.float32),
        trf_oof_pred=trf_oof,
        trf_val_pred=trf_va,
        y_train=y_hga_tr,
        y_val_unseen=y_hga_va,
        eval_mask=mask,
        score_fn=scorer,
        warmup_steps=warmup,
        nboot=200,
    )
    assert res_null["native_hga"]["delta_vs_trf"]["covered"]["r2_pooled"] <= 0.01
    assert res_null["two_predictor_ridge"]["delta_vs_trf_1pred_recal"]["covered"]["r2_pooled"] <= 0.01

    # 4. Seed paired t-CI (df = 2 for N=3) and 2000-rep epoch bootstrap + privacy checker
    vb = [0.25, 0.27, 0.26]
    va = [0.23, 0.24, 0.23]
    t_res = paired_seed_t_ci95_from_vectors(vb, va)
    diffs = np.array(vb) - np.array(va)
    t_crit = float(stats.t.ppf(0.975, df=2))
    half = t_crit * float(diffs.std(ddof=1)) / np.sqrt(3.0)
    assert t_res["df"] == 2
    assert t_res["n_seeds_improved"] == 3
    assert t_res["seed_paired_t_ci95"] == pytest.approx([float(diffs.mean() - half), float(diffs.mean() + half)])

    b_ci = paired_epoch_bootstrap_ci(trf_va, trf_va + 0.5 * nl_va, y_hga_va, scorer, nboot=200)
    assert b_ci["covered"]["r"]["delta"] > 0.0
    assert check_privacy_patterns('{"clean": 1.23}') == []
    assert len(check_privacy_patterns("sub-002 /mnt/tngark")) >= 2
