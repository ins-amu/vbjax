"""Unit and smoke tests for Stage 4D Unified Core Triad suite."""

from __future__ import annotations

import os
import tempfile

import jax
import numpy as np

from vbjax.app.multitask.stage4d_unified_core import (
    CORE_HELD_IDX,
    CORE_MAP_VARS,
    CORE_SUP_IDX,
    CORE_TASKS,
    CORE_UCLA_IDX,
    HOLDOUT_TASKS,
    STAGE4D_ARMS,
    build_stage4d_cli_flags,
    build_stage4d_config,
    capture_core_evaluation,
    rollout_core_openneuro_checkpoint,
    score_core_fc_residuals,
    verify_stage4d_checkpoint_locks,
)
from vbjax.app.multitask.trainer import (
    _make_task_banks,
    load_schaefer100_anatomy,
    save_multitask_checkpoint,
    train_multitask,
)


def _make_synthetic_core_bundles(n_regions: int = 100, t_ep: int = 28):
    rng = np.random.default_rng(7)
    fc_tr = []
    fc_te = []
    for i in range(6):
        a = rng.normal(size=(n_regions, 12)).astype(np.float32) + 0.3 * i
        c = np.corrcoef(a).astype(np.float32)
        fc_tr.append(c)
        fc_te.append((0.9 * c + 0.1 * np.eye(n_regions, dtype=np.float32)).astype(np.float32))
    prefixes = ("d116", "d148", "d3500", "d30", "d030sw", "bart")
    open_d = {"d116_eeg_xyz": rng.normal(size=(16, 3)).astype(np.float32), "d116_test_p300": rng.normal(size=(16,)).astype(np.float32)}
    for pre, tr_c, te_c in zip(prefixes, fc_tr, fc_te):
        open_d[f"{pre}_train_fc"] = tr_c
        open_d[f"{pre}_test_fc"] = te_c
    for mkey, _ in CORE_MAP_VARS:
        v = rng.normal(size=(n_regions,)).astype(np.float32)
        open_d[mkey] = v
        open_d[mkey.replace("_train_", "_test_")] = (0.8 * v + 0.2 * rng.normal(size=(n_regions,))).astype(np.float32)

    seeg_d = {}
    for cond in ("speech", "music"):
        seeg_d[f"{cond}_stim_train"] = rng.normal(size=(4, t_ep, 32)).astype(np.float32)
        seeg_d[f"{cond}_stim_val"] = rng.normal(size=(4, t_ep, 32)).astype(np.float32)
        seeg_d[f"{cond}_hga_train"] = rng.normal(size=(4, t_ep, n_regions)).astype(np.float32)
        seeg_d[f"{cond}_hga_val_traincohort"] = rng.normal(size=(4, t_ep, n_regions)).astype(np.float32)
        seeg_d[f"{cond}_hga_val_unseencohort"] = rng.normal(size=(4, t_ep, n_regions)).astype(np.float32)
        cov = np.zeros(n_regions, dtype=bool)
        cov[:24] = True
        seeg_d[f"{cond}_parcel_cov_eval"] = cov
        pw = np.zeros(n_regions, dtype=np.float32)
        pw[:24] = 1.0 / 24.0
        seeg_d[f"{cond}_parcel_weight"] = pw
        seeg_d[f"{cond}_top10_train_idx"] = np.arange(10, dtype=np.int32)
        seeg_d[f"{cond}_parcel_val_unseen_r"] = np.full(n_regions, 0.2, dtype=np.float32)
    return open_d, seeg_d


def test_stage4d_config_locks_and_cli_flags():
    for arm in STAGE4D_ARMS:
        cfg = build_stage4d_config(arm, seed=42, n_steps=500)
        assert cfg.precision_mode == "static_gain"
        assert cfg.b_node_init == -0.35
        assert cfg.bold_mode == "hrf"
        assert cfg.p300_window_mode == "late_300_500ms"
        assert cfg.use_conj_coincidence is True
        assert not cfg.use_tribe_features
        assert cfg.seeg_readout_mode == "linear_y"
        assert cfg.freeze_conn_mult and cfg.tie_node_bias and cfg.tie_prec_beta
        assert not cfg.supervise_d3500_conj_feat
        assert cfg.w_4302 == 0.0 and cfg.w_dts == 0.0 and cfg.w_212 == 0.0
        assert cfg.w_116 == 1.0 and cfg.w_148 == 1.0 and cfg.w_3500 == 1.0
        assert cfg.w_stopsignal == 1.0 and cfg.w_taskswitch == 1.0 and cfg.w_bart == 1.0
        assert cfg.w_seeg_speech == 1.0 and cfg.w_seeg_music == 1.0
        assert tuple(cfg.holdout_neural_tasks) == HOLDOUT_TASKS

        flags = build_stage4d_cli_flags(arm, "on.npz", "sg.npz", "/tmp/o", f"{arm}_s42", seed=42)
        assert "--use-conj-coincidence" in flags
        assert "--no-tribe" in flags
        assert "--w-4302" in flags and flags[flags.index("--w-4302") + 1] == "0.0"
        if arm == "core_stage4_unified":
            assert "--trainable-kv" in flags
            assert "--use-subspace-routing" in flags
        else:
            assert "--trainable-kv" not in flags
            assert "--use-subspace-routing" not in flags


def test_score_core_fc_residuals_zero_leakage():
    rng = np.random.default_rng(11)
    n_edges = 100 * 99 // 2
    sim = rng.normal(size=(6, n_edges))
    tr = rng.normal(size=(6, n_edges))
    te = rng.normal(size=(6, n_edges))

    res_a = score_core_fc_residuals(sim, tr, te)

    # Perturb ONLY held-out train/simulated FCs and verify supervised backbones stay invariant:
    # Actually changing held-out FCs CANNOT change supervised rows or backbone, so verify
    # changing held-out tr[CORE_HELD_IDX] has ZERO effect on ANYTHING because tr[held] is unused!
    tr_mod = tr.copy()
    tr_mod[list(CORE_HELD_IDX)] += 999.0
    res_b = score_core_fc_residuals(sim, tr_mod, te)
    np.testing.assert_allclose(res_a["model_backbone_residual_FC"]["matrix"], res_b["model_backbone_residual_FC"]["matrix"])
    np.testing.assert_allclose(res_a["residual_FC_core_emp_bb"]["matrix"], res_b["residual_FC_core_emp_bb"]["matrix"])
    np.testing.assert_allclose(res_a["zscore_backbone_residual_FC"]["matrix"], res_b["zscore_backbone_residual_FC"]["matrix"])
    assert CORE_SUP_IDX == (1, 2, 3) and CORE_UCLA_IDX == (3, 4, 5)


def test_stage4d_2step_core_smoke_and_rollout_capture():
    anatomy = load_schaefer100_anatomy("vbjax/app/visual_search/schaefer100_hcp.npz")
    open_d, seeg_d = _make_synthetic_core_bundles(n_regions=100, t_ep=24)
    cfg = build_stage4d_config("core_stage4_unified", seed=42, n_steps=2)._replace(
        batch_openneuro=1,
        batch_seeg=1,
        avh_epoch_steps=24,
        seeg_checkpoint_block=6,
        seeg_warmup_steps=4,
        eval_every=2,
        matmul_precision="float32",
    )
    params, static, report = train_multitask(cfg, anatomy, open_d, seeg_d, verbose=False)
    last_row = report["loss_trace"][-1]
    assert all(np.isfinite(float(v)) for k, v in last_row.items() if k != "step")
    for parked_k in ("l4302", "ldts", "l212"):
        assert parked_k not in last_row
    assert "ds004302_test" not in report["final_eval"]
    assert "seeg_speech_val" in report["final_eval"]
    assert "seeg_music_val" in report["final_eval"]

    with tempfile.TemporaryDirectory() as tmpd:
        ckpt = os.path.join(tmpd, "core_ckpt.npz")
        roll = os.path.join(tmpd, "core_rollout.npz")
        save_multitask_checkpoint(ckpt, params, cfg, report, static=static)
        locks = verify_stage4d_checkpoint_locks(ckpt, cfg)
        assert locks["parked_tasks_zero_weight"]
        metrics = rollout_core_openneuro_checkpoint(ckpt, open_d, seeg_d, roll)
        assert abs(metrics["ds003500_test"]["pooled_v1_linear_ac_auroc"] - 0.5) < 1e-6
        assert "ds004302_test" not in metrics
        with np.load(roll, allow_pickle=False) as z:
            for t in CORE_TASKS:
                assert f"{t}__fc_total" in z.files
            assert not any(k.startswith("ds004302__") or k.startswith("ds001715__") for k in z.files)
