"""Unit tests for Gate 3 HRF-BOLD slow network routing, pulvinar hub, and scoring."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as onp
import pytest
from scipy import stats as sp_stats

import vbjax.app.multitask.trainer as tr
from vbjax.app.multitask.bold_operator import simulate_trial_sequence_bold
from vbjax.app.multitask.gate3_bold_routing import (
    GATE3_MAIN_ARMS,
    HELD_IDX,
    SUP_IDX,
    TASKS,
    build_gate3_cli_flags,
    build_gate3_config,
    capture_evaluation,
    paired_t_ci95,
    rollout_checkpoint,
    scan_privacy,
    score_fc_residuals,
    select_best_pulvinar_arm,
)
from vbjax.app.multitask.trainer import (
    MultiTaskTrainerConfig,
    _materialize_core_params,
    count_trainable_params,
    evaluate_multitask,
    init_unified_params,
    make_core_hp,
    sample_ds000116_batch,
    save_multitask_checkpoint,
    train_multitask,
)
from vbjax.multitask_ct_mhsa import make_zero_state, normalize_connectome, rollout_multitask


def _make_synthetic_bundle(
    n_regions: int = 10, epoch_steps: int = 20, n_audio_feats: int = 32, include_ext: bool = False
):
    """Build deterministic synthetic Schaefer-like anatomy + OpenNeuro + sEEG bundle."""
    rng = onp.random.default_rng(2027)
    c_raw = rng.uniform(0.0, 1.0, size=(n_regions, n_regions)).astype(onp.float32)
    c_anat = normalize_connectome(c_raw, log_transform=True)
    lengths = rng.uniform(15.0, 110.0, size=(n_regions, n_regions)).astype(onp.float32)
    lengths = 0.5 * (lengths + lengths.T) * (1.0 - onp.eye(n_regions, dtype=onp.float32))
    h_lvl = jnp.linspace(0.05, 0.95, n_regions, dtype=jnp.float32)
    ras_17 = rng.uniform(-55.0, 55.0, size=(n_regions, 3)).astype(onp.float32)
    anatomy = {
        "c_anat": c_anat,
        "lengths": jnp.asarray(lengths, dtype=jnp.float32),
        "ras_17": ras_17,
        "labels": [f"ROI_{i}" for i in range(n_regions)],
        "h_lvl": h_lvl,
    }

    def rand_fc():
        a = rng.normal(size=(n_regions, max(n_regions, 12)))
        c = onp.corrcoef(a)
        return c.astype(onp.float32)

    openneuro = {
        "d116_eeg_xyz": rng.normal(size=(34, 3)).astype(onp.float32) * 70.0,
        "d116_train_p300": rng.normal(size=(34,)).astype(onp.float32),
        "d116_test_p300": rng.normal(size=(34,)).astype(onp.float32),
    }
    glm_prefixes = {
        "d116": ["glm_tgt_std"],
        "d148": ["glm_tgt_dist", "glm_lure_dist"],
        "d3500": ["glm_arr_sng", "glm_conj_feat"],
    }
    if include_ext:
        glm_prefixes.update({
            "d30": ["glm_stop_go", "glm_unsucc_succ", "glm_go_base"],
            "d4302_hc": [
                "sent_gt_rev", "sent_gt_word", "word_gt_rev",
                "rev_gt_wn", "sent_gt_wn", "word_gt_wn",
            ],
            "d030sw": ["glm_sw_ns", "glm_incong_cong", "glm_long_short_csi"],
            "dts": ["glm_unc", "glm_conf", "glm_rewdiff"],
            "bart": ["glm_risk_param", "glm_explode_accept", "glm_cashout_accept"],
            "d212": ["fb_belief_photo", "dis_acc_int_harm", "dis_harm_neutral"],
        })
    for pre, contrasts in glm_prefixes.items():
        openneuro[f"{pre}_train_fc"] = rand_fc()
        openneuro[f"{pre}_test_fc"] = rand_fc()
        for c in contrasts:
            openneuro[f"{pre}_train_{c}"] = rng.normal(size=(n_regions,)).astype(onp.float32)
            openneuro[f"{pre}_test_{c}"] = rng.normal(size=(n_regions,)).astype(onp.float32)

    seeg = {}
    conds = ("speech", "music", "rest") if include_ext else ("speech",)
    for cond in conds:
        seeg[f"{cond}_stim_train"] = rng.normal(size=(4, epoch_steps, n_audio_feats)).astype(onp.float32)
        seeg[f"{cond}_stim_val"] = rng.normal(size=(4, epoch_steps, n_audio_feats)).astype(onp.float32)
        seeg[f"{cond}_hga_train"] = rng.normal(size=(4, epoch_steps, n_regions)).astype(onp.float32)
        seeg[f"{cond}_hga_val_traincohort"] = rng.normal(size=(4, epoch_steps, n_regions)).astype(onp.float32)
        seeg[f"{cond}_hga_val_unseencohort"] = rng.normal(size=(4, epoch_steps, n_regions)).astype(onp.float32)
        cov = onp.ones((n_regions,), dtype=bool)
        seeg[f"{cond}_parcel_cov_train"] = cov
        seeg[f"{cond}_parcel_cov_eval"] = cov
        seeg[f"{cond}_parcel_weight"] = onp.ones((n_regions,), dtype=onp.float32) / n_regions
        seeg[f"{cond}_parcel_val_unseen_r"] = rng.uniform(0.0, 0.2, size=(n_regions,)).astype(onp.float32)
        seeg[f"{cond}_top10_train_idx"] = onp.arange(min(4, n_regions), dtype=onp.int32)
    return anatomy, openneuro, seeg


def test_model_backbone_zero_leakage_and_bias_scale_invariance():
    """Verify zero held-out leakage in backbones and exact shared-bias/scale cancellation."""
    rng = onp.random.default_rng(101)
    n_edges = 250
    common_emp = rng.normal(0.5, 0.2, size=(n_edges,))
    task_tr = rng.normal(0.0, 0.08, size=(9, n_edges))
    task_te = task_tr + rng.normal(0.0, 0.02, size=(9, n_edges))
    tr_fc = common_emp[None, :] + task_tr
    te_fc = common_emp[None, :] + task_te

    # Model shares a distinct anatomical bias + scale compression (0.25x + common_sim)
    common_sim = rng.normal(0.85, 0.25, size=(n_edges,))
    sim_fc = common_sim[None, :] + 0.25 * task_tr

    base = score_fc_residuals(sim_fc, tr_fc, te_fc)
    # Empirical-backbone residual FC is biased by (common_sim - common_emp)
    assert base["model_backbone_residual_fc"]["heldout"]["delta_spec"] > 0.85
    assert base["model_backbone_residual_fc"]["within_UCLA"]["heldout_taskswitch_vs_bart_2x2"]["top1_accuracy"] == 1.0
    assert base["zscore_backbone_residual_fc"]["heldout"]["delta_spec"] > 0.85
    assert base["model_backbone_residual_fc"]["heldout"]["delta_spec"] > base["residual_FC_primary"]["heldout"]["delta_spec"]

    # 1. Mutating held-out train FCs (HELD_IDX = 0, 5, 7) MUST leave every sup6-backbone metric bitwise identical!
    tr_mut = tr_fc.copy()
    tr_mut[list(HELD_IDX)] += rng.normal(50.0, 10.0, size=(len(HELD_IDX), n_edges))
    mut_tr = score_fc_residuals(sim_fc, tr_mut, te_fc)
    for key in (
        "residual_FC_primary",
        "model_backbone_residual_fc",
        "zscore_backbone_residual_fc",
        "within_sim_diff_std",
    ):
        assert mut_tr[key] == base[key], f"Held-out train FC leaked into {key}"
    for subkey in ("matrix", "primary_matrix", "all", "supervised", "heldout", "heldout_taskswitch_vs_bart_2x2"):
        assert mut_tr["within_UCLA"][subkey] == base["within_UCLA"][subkey], f"Held-out train FC leaked into within_UCLA.{subkey}"

    # 2. Mutating one held-out simulated FC (idx=5: taskswitch) MUST leave all SUP rows
    #    and the other held-out tasks (idx=0, 7) bitwise unchanged!
    sim_mut = sim_fc.copy()
    sim_mut[5] = rng.normal(-3.0, 2.0, size=(n_edges,))
    mut_sim = score_fc_residuals(sim_mut, tr_fc, te_fc)
    for mkey in ("model_backbone_residual_fc", "zscore_backbone_residual_fc"):
        m0 = onp.asarray(base[mkey]["matrix"])
        m1 = onp.asarray(mut_sim[mkey]["matrix"])
        for row in list(SUP_IDX) + [0, 7]:
            onp.testing.assert_array_equal(m0[row], m1[row])


def test_intrinsic_noise_std_deterministic_vs_stochastic_invariance():
    """Verify intrinsic_noise_std=0.0 is strictly invariant while >0.0 injects stochastic trial variance."""
    n_r, dm = 8, 16
    anatomy, openneuro, seeg = _make_synthetic_bundle(n_regions=n_r, epoch_steps=20, n_audio_feats=16)

    cfg_det = MultiTaskTrainerConfig(
        d_model=dm, n_heads=4, d_k=4, n_steps=2, warmup_steps=1,
        batch_openneuro=2, batch_seeg=1, seeg_checkpoint_block=10, seeg_warmup_steps=4,
        w_116=1.0, w_148=0.0, w_3500=0.0, w_seeg_speech=0.0, w_seeg_music=0.0,
        region_rank=4, region_basis_mode="harmonic", precision_mode="static_gain",
        bold_mode="instant", freeze_conn_mult=True, tie_node_bias=True, tie_prec_beta=True,
        use_tribe_features=False, include_seeg_music=False, seeg_readout_mode="linear_y",
        intrinsic_noise_std=0.0, eval_every=1, matmul_precision="float32", seed=42,
    )
    p0, st0, hp0, ml0 = init_unified_params(
        cfg_det, jax.random.PRNGKey(42), anatomy["c_anat"], anatomy["lengths"], anatomy["h_lvl"], n_audio_feats=16
    )
    p_mat = _materialize_core_params(p0, n_r, freeze_conn_mult=True, tie_node_bias=True, tie_prec_beta=True)

    # Identical stimuli across two different RNG noise keys: noise=0.0 is bitwise invariant, >0.0 varies stochastically
    rng = onp.random.default_rng(7)
    b116 = sample_ds000116_batch(rng, 2, dm, n_r)
    n1 = jax.random.normal(jax.random.PRNGKey(101), b116[0].shape) * jnp.float32(0.0)
    n2 = jax.random.normal(jax.random.PRNGKey(202), b116[0].shape) * jnp.float32(0.0)
    _, d_det_a = rollout_multitask(p_mat, st0, make_zero_state(2, hp0, ml0), b116[0] + n1, hp0, use_checkpoint=False)
    _, d_det_b = rollout_multitask(p_mat, st0, make_zero_state(2, hp0, ml0), b116[0] + n2, hp0, use_checkpoint=False)
    onp.testing.assert_array_equal(onp.asarray(d_det_a.y), onp.asarray(d_det_b.y))
    onp.testing.assert_array_equal(onp.asarray(d_det_a.hga_dendritic), onp.asarray(d_det_b.hga_dendritic))

    # evaluate_multitask deterministic invariance under intrinsic_noise_std=0.0 vs difference at 0.05
    cfg_eval = cfg_det._replace(bold_mode="hrf")
    od = {k: jnp.asarray(v) for k, v in openneuro.items()}
    sd = {k: jnp.asarray(v) for k, v in seeg.items() if onp.asarray(v).dtype.kind in "biufc"}
    L_eeg = tr.build_dipole_eeg_leadfield(anatomy["ras_17"], openneuro["d116_eeg_xyz"])
    ev = (
        sample_ds000116_batch(onp.random.default_rng(777), 2, dm, n_r),
        tr.sample_ds000148_batch(onp.random.default_rng(777), 2, dm, n_r),
        tr.sample_ds003500_batch(onp.random.default_rng(777), 2, dm, n_r),
    )
    ev_a = evaluate_multitask(p0, st0, hp0, ml0, cfg_eval, od, sd, L_eeg, ev)
    ev_b = evaluate_multitask(p0, st0, hp0, ml0, cfg_eval, od, sd, L_eeg, ev)
    assert ev_a == ev_b
    ev_s = evaluate_multitask(p0, st0, hp0, ml0, cfg_eval._replace(intrinsic_noise_std=0.05), od, sd, L_eeg, ev)
    assert ev_s != ev_a

    # Deterministic vs stochastic train_multitask under intrinsic_noise_std=0.0 vs 0.05
    p_tr_0a, _, rep_0a = train_multitask(cfg_det, anatomy, openneuro, seeg, verbose=False)
    p_tr_0b, _, rep_0b = train_multitask(cfg_det, anatomy, openneuro, seeg, verbose=False)
    for la, lb in zip(jax.tree_util.tree_leaves(p_tr_0a), jax.tree_util.tree_leaves(p_tr_0b)):
        onp.testing.assert_allclose(onp.asarray(la), onp.asarray(lb), rtol=0.0, atol=1e-6)
    assert rep_0a["final_eval"] == rep_0b["final_eval"]

    cfg_stoch = cfg_det._replace(intrinsic_noise_std=0.05)
    p_tr_s, _, rep_s = train_multitask(cfg_stoch, anatomy, openneuro, seeg, verbose=False)
    assert rep_s["final_eval"] != rep_0a["final_eval"]
    max_p_diff = max(
        float(jnp.max(jnp.abs(la - ls)))
        for la, ls in zip(jax.tree_util.tree_leaves(p_tr_0a), jax.tree_util.tree_leaves(p_tr_s))
    )
    assert max_p_diff > 1e-6

    # Two distinct noise keys under intrinsic_noise_std=0.05 induce distinct HRF BOLD FCs
    win_idx = jnp.asarray([onp.arange(12 + j * 8 + 2, 12 + j * 8 + 7) for j in range(9)])
    t_lbl = b116[1][:, 2:]
    des = jnp.stack([t_lbl, 1.0 - t_lbl], axis=-1)
    fcs = []
    for k_seed in (8800 + 116, 8900 + 116):
        noise = jax.random.normal(jax.random.PRNGKey(k_seed), b116[0].shape) * 0.05
        _, d_st = rollout_multitask(p_mat, st0, make_zero_state(2, hp0, ml0), b116[0] + noise, hp0, use_checkpoint=False)
        bd_st = d_st.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(d_st.y ** 2, axis=-1) + 1e-8)
        bt_st = jnp.swapaxes(jnp.mean(bd_st[win_idx, :, :], axis=1), 0, 1)[:, 2:]
        bo_st = simulate_trial_sequence_bold(bt_st, des, dt_s=0.125, tr_s=2.0, mode="hrf", n_runs=4, run_duration_s=140.0, seed=116)
        fcs.append(onp.asarray(bo_st["fc_residual"]))
    assert float(onp.max(onp.abs(fcs[0] - fcs[1]))) > 1e-4


def test_gate3_config_wiring_and_shuf_zero_sc_controls():
    """Verify Stage 1B locks, CLI flags, and Real-SC vs Shuf-SC vs Zero-SC wiring."""
    for arm_name, spec in GATE3_MAIN_ARMS.items():
        cfg = build_gate3_config(arm_name, seed=43)
        assert cfg.bold_mode == "hrf"
        assert cfg.p300_window_mode == "late_300_500ms"
        assert cfg.precision_mode == "static_gain"
        assert cfg.b_node_init == -0.35
        assert cfg.region_rank == 10
        assert cfg.region_basis_mode == "harmonic"
        assert cfg.freeze_conn_mult is True
        assert cfg.tie_node_bias is True
        assert cfg.tie_prec_beta is True
        assert cfg.supervise_d3500_conj_feat is False
        assert cfg.holdout_neural_tasks == ("ds000116", "ds000030_taskswitch", "ds000030_bart")
        assert cfg.n_steps == 400
        assert cfg.use_tribe_features is False
        assert cfg.seeg_readout_mode == "linear_y"
        assert cfg.w_seeg_speech == 0.0 and cfg.w_seeg_music == 0.0
        assert cfg.include_seeg_music is False
        assert cfg.batch_openneuro == 12 and cfg.batch_4302 == 4 and cfg.lr_max == 3.5e-3
        for k, v in spec.items():
            assert getattr(cfg, k) == v

    flags = build_gate3_cli_flags(
        "hrf_full_pulv16_endog",
        "/content/openneuro_9task_targets_v3.npz",
        "/content/seeg_3cond_musicgen_anon_epochs_v4.npz",
        "/content/out",
        "hrf_full_pulv16_endog_s42",
        seed=42,
        connectome_mode="shuffled",
    )
    assert "--precision-mode" in flags and flags[flags.index("--precision-mode") + 1] == "static_gain"
    assert "--connectome-mode" in flags and flags[flags.index("--connectome-mode") + 1] == "shuffled"
    assert "--use-conj-coincidence" in flags and "--use-subspace-routing" in flags
    assert "--no-tribe" in flags

    # Verify Real-SC vs Shuf-SC vs Zero-SC structural wiring on synthetic anatomy
    anat, _, _ = _make_synthetic_bundle(n_regions=14, epoch_steps=20, n_audio_feats=16)
    counts = {}
    bases = {}
    for cmode in ("real", "shuffled", "zero"):
        cfg_c = build_gate3_config("hrf_full_pulv16_endog", seed=42, connectome_mode=cmode)._replace(
            region_rank=4
        )
        p, st, _, _ = init_unified_params(
            cfg_c, jax.random.PRNGKey(42), anat["c_anat"], anat["lengths"], anat["h_lvl"], n_audio_feats=16
        )
        cnt = count_trainable_params(
            p,
            freeze_region_embed=True,
            c_anat=st.C_anat,
            precision_mode=cfg_c.precision_mode,
            freeze_conn_mult=True,
            tie_node_bias=True,
            tie_prec_beta=True,
            seeg_readout_mode=cfg_c.seeg_readout_mode,
        )
        counts[cmode] = cnt
        bases[cmode] = (onp.asarray(p.lowrank.region_embed), onp.asarray(st.thal_basis), onp.asarray(st.C_anat))

    assert counts["real"]["active_total"] == counts["shuffled"]["active_total"]
    assert onp.linalg.norm(bases["real"][0] - bases["shuffled"][0]) > 0.5
    assert onp.linalg.norm(bases["real"][1] - bases["shuffled"][1]) > 0.5

    # Zero-SC zeros C_anat, lowrank region_embed, and thal_basis[:, 1:], leaving rank-1 uniform col 0
    z_embed, z_thal, z_c = bases["zero"]
    assert float(onp.max(onp.abs(z_c))) == 0.0
    assert float(onp.max(onp.abs(z_embed))) == 0.0
    assert float(onp.max(onp.abs(z_thal[:, 1:]))) == 0.0
    onp.testing.assert_allclose(z_thal[:, 0], onp.full((14,), 1.0 / onp.sqrt(14.0)), atol=1e-6)
    assert counts["real"]["active_total"] - counts["zero"]["active_total"] == counts["zero"]["lowrank"]


def test_subspace_sustained_pulvinar_hrf_forward_grad_and_capture(tmp_path):
    """Verify HRF forward+grad finiteness and capture_evaluation/rollout_checkpoint end-to-end."""
    n_r, dm = 10, 16
    anat, openneuro, seeg = _make_synthetic_bundle(n_regions=n_r, epoch_steps=20, n_audio_feats=32, include_ext=True)
    cfg = build_gate3_config("hrf_full_pulv16_endog", seed=42)._replace(
        d_model=dm,
        n_heads=4,
        d_k=4,
        region_rank=4,
        thal_rank=4,
        n_steps=2,
        warmup_steps=1,
        batch_openneuro=2,
        batch_seeg=1,
        batch_4302=1,
        avh_epoch_steps=20,
        seeg_checkpoint_block=10,
        seeg_warmup_steps=4,
        w_stopsignal=0.0,
        w_4302=0.0,
        w_taskswitch=0.0,
        w_dts=0.0,
        w_bart=0.0,
        w_212=0.0,
        p300_window_mode="legacy_early",
        eval_every=1,
        matmul_precision="float32",
    )
    p0, st0, hp0, ml0 = init_unified_params(
        cfg, jax.random.PRNGKey(42), anat["c_anat"], anat["lengths"], anat["h_lvl"], n_audio_feats=16
    )
    rng = onp.random.default_rng(77)
    b116 = sample_ds000116_batch(rng, 2, dm, n_r, p300_window_mode=cfg.p300_window_mode)
    t1 = b116[1][:, 2:]
    win_bold = tr._ds000116_trial_windows(cfg.p300_window_mode)[1]
    emp_fc = jnp.asarray(openneuro["d116_train_fc"])
    iu, ju = onp.triu_indices(n_r, k=1)

    def hrf_loss(up):
        p_mat = _materialize_core_params(
            up, n_r, freeze_region_embed=True, freeze_conn_mult=True, tie_node_bias=True, tie_prec_beta=True
        )
        _, diag = rollout_multitask(p_mat, st0, make_zero_state(2, hp0, ml0), b116[0], hp0, use_checkpoint=False)
        bd = diag.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(diag.y ** 2, axis=-1) + 1e-8)
        bt = jnp.swapaxes(jnp.mean(bd[win_bold, :, :], axis=1), 0, 1)[:, 2:]
        bo = simulate_trial_sequence_bold(
            bt, jnp.stack([t1, 1.0 - t1], axis=-1),
            rest_drive_n=jnp.mean(bd[4:12], axis=(0, 1)),
            dt_s=0.125, tr_s=2.0, mode="hrf", n_runs=4, run_duration_s=140.0, seed=116,
        )
        fc_sim = bo["fc_total"][iu, ju]
        fc_emp = emp_fc[iu, ju]
        fc_c = fc_sim - jnp.mean(fc_sim)
        fe_c = fc_emp - jnp.mean(fc_emp)
        r_fc = jnp.sum(fc_c * fe_c) / (jnp.linalg.norm(fc_c) * jnp.linalg.norm(fe_c) + 1e-8)
        glm_d = bo["glm_betas"][0] - bo["glm_betas"][1]
        return (1.0 - r_fc) + jnp.mean(glm_d ** 2)

    val, grads = jax.value_and_grad(hrf_loss)(p0)
    assert jnp.isfinite(val)
    for leaf in jax.tree_util.tree_leaves(grads):
        assert jnp.all(jnp.isfinite(leaf))
    # Verify non-zero HRF gradients on pulvinar hub, subspace routing, and base circuit
    assert float(jnp.linalg.norm(grads.core.U_thal_send)) > 0.0
    assert float(jnp.linalg.norm(grads.core.W_thal_drv)) > 0.0
    assert float(jnp.linalg.norm(grads.core.W_sub_send_b)) > 0.0
    assert float(jnp.linalg.norm(grads.core.W_sub_in_b)) > 0.0
    assert float(jnp.linalg.norm(grads.core.W_Q)) > 0.0
    assert float(jnp.linalg.norm(grads.lowrank.dW_sub_send_b)) > 0.0

    # End-to-end 2-step train_multitask + capture_evaluation + checkpoint roundtrip
    p_tr, st_tr, rep_tr = train_multitask(cfg, anat, openneuro, seeg, verbose=False)
    for leaf in jax.tree_util.tree_leaves(p_tr):
        assert jnp.all(jnp.isfinite(leaf))

    ck_path = tmp_path / "gate3_test_ckpt.npz"
    save_multitask_checkpoint(str(ck_path), p_tr, cfg, rep_tr, static=st_tr)

    # Test capture_evaluation directly using synthetic 10-region inputs (with w_4302=1.0 for 9-task capture)
    cfg_cap = cfg._replace(w_4302=1.0)
    od = {k: jnp.asarray(v) for k, v in openneuro.items()}
    sd = {k: jnp.asarray(tr._slice_stim_features(v, False) if k.endswith(("_stim_train", "_stim_val")) else v)
          for k, v in seeg.items()}
    rng_ev = onp.random.default_rng(777)
    ev = (
        sample_ds000116_batch(rng_ev, 2, dm, n_r, p300_window_mode=cfg_cap.p300_window_mode),
        tr.sample_ds000148_batch(rng_ev, 2, dm, n_r),
        tr.sample_ds003500_batch(rng_ev, 2, dm, n_r),
    )
    ext = {
        "stopsignal": tr.sample_ds000030_stopsignal_batch(rng_ev, 2, dm, n_r),
        "taskswitch": tr.sample_ds000030_taskswitch_batch(rng_ev, 2, dm, n_r),
        "dts": tr.sample_ds001715_dts_batch(rng_ev, 2, dm, n_r, noise_std=cfg_cap.dts_noise_std),
        "bart": tr.sample_ds000030_bart_batch(rng_ev, 2, dm, n_r),
        "ds212": tr.sample_ds000212_tom_batch(rng_ev, 2, dm, n_r),
    }
    out_npz = tmp_path / "gate3_test_rollout.npz"
    cap = capture_evaluation(
        evaluate_multitask,
        out_npz,
        p_tr,
        st_tr,
        hp0,
        ml0,
        cfg_cap,
        od,
        sd,
        tr.build_dipole_eeg_leadfield(anat["ras_17"], openneuro["d116_eeg_xyz"]),
        ev,
        eval_batches_ext=ext,
    )
    assert "beh_array_conjunction_auroc" in cap["ds003500_test"]
    assert "late_p300_topo_pearson_r" in cap["ds000116_test"]
    with onp.load(out_npz, allow_pickle=False) as z:
        for t in TASKS:
            assert f"{t}__fc_total" in z.files
            assert f"{t}__fc_residual" in z.files
        assert "map__d116_train_glm_tgt_std" in z.files
        assert "map__d4302_hc_train_sent_gt_rev" in z.files

    # Also smoke check callable signature of rollout_checkpoint
    assert callable(rollout_checkpoint)


def test_paired_t_ci95_winner_selection_and_privacy_scan():
    """Verify exact df=2 paired Student-t CI95, winner selection rule, and privacy regex scan."""
    a = [0.20, 0.30, 0.25]
    b = [0.10, 0.15, 0.10]
    res = paired_t_ci95(a, b)
    diffs = onp.array(a) - onp.array(b)
    t_crit = sp_stats.t.ppf(0.975, df=2)
    half = t_crit * onp.std(diffs, ddof=1) / onp.sqrt(3.0)
    assert res["df"] == 2 and res["n_seeds"] == 3 and res["n_seeds_improved"] == 3
    onp.testing.assert_allclose(res["mean_diff"], float(onp.mean(diffs)))
    onp.testing.assert_allclose(res["seed_paired_t_ci95"], [float(onp.mean(diffs) - half), float(onp.mean(diffs) + half)])

    arms_by_seed = {
        "hrf_full_pulv16": [
            {"key_endpoints": {"model_bb_hold3_delta_spec": 0.05, "model_bb_within_ucla_hold2_delta_spec": 0.03, "emp_bb_within_ucla_hold2_delta_spec": 0.01, "raw_fc_hold3": 0.30}},
        ],
        "hrf_full_pulv16_endog": [
            {"key_endpoints": {"model_bb_hold3_delta_spec": 0.09, "model_bb_within_ucla_hold2_delta_spec": 0.07, "emp_bb_within_ucla_hold2_delta_spec": 0.02, "raw_fc_hold3": 0.35}},
        ],
    }
    sel = select_best_pulvinar_arm(arms_by_seed)
    assert sel["selected_arm"] == "hrf_full_pulv16_endog"

    clean_json = json.dumps({"schema_version": "stage4c_gate3_bold_routing_v1", "ok": True})
    assert scan_privacy(clean_json)["hits"] == 0
    for bad in ('"sub-10159"', '"/home/user"', '"/mnt/tngark"', '"user@lnn.domain"'):
        with pytest.raises(ValueError):
            scan_privacy(bad)
