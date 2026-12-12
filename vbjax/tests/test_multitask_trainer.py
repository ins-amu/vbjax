"""Self-contained CPU & GPU unit tests for the unified 5-task trainer (OpenNeuro + 3-cond sEEG)."""

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

from vbjax.app.multitask.trainer import (
    MultiTaskTrainerConfig,
    apply_connectome_mode,
    compute_connectome_harmonics,
    load_multitask_checkpoint,
    save_multitask_checkpoint,
    train_multitask,
)
from vbjax.multitask_ct_mhsa import normalize_connectome


def _make_synthetic_bundle(n_regions: int = 12, epoch_steps: int = 40, n_audio_feats: int = 32):
    rng = onp.random.default_rng(7)
    c_raw = rng.uniform(0.0, 1.0, size=(n_regions, n_regions)).astype(onp.float32)
    c_anat = normalize_connectome(c_raw, log_transform=True)
    lengths = rng.uniform(10.0, 200.0, size=(n_regions, n_regions)).astype(onp.float32)
    lengths = 0.5 * (lengths + lengths.T) * (1.0 - onp.eye(n_regions, dtype=onp.float32))
    ras = rng.uniform(-50.0, 50.0, size=(n_regions, 3)).astype(onp.float32)
    h_lvl = onp.linspace(0.05, 0.95, n_regions, dtype=onp.float32)

    anatomy = {
        "c_anat": c_anat,
        "lengths": jnp.asarray(lengths, dtype=jnp.float32),
        "ras_17": ras,
        "labels": [f"ROI_{i}" for i in range(n_regions)],
        "h_lvl": jnp.asarray(h_lvl, dtype=jnp.float32),
    }

    def _sym_fc():
        a = rng.normal(0.0, 0.3, size=(n_regions, n_regions)).astype(onp.float32)
        fc = 0.5 * (a + a.T)
        onp.fill_diagonal(fc, 1.0)
        return fc

    openneuro = {
        "d116_train_glm_tgt_std": rng.normal(0.0, 1.0, size=(n_regions,)).astype(onp.float32),
        "d116_test_glm_tgt_std": rng.normal(0.0, 1.0, size=(n_regions,)).astype(onp.float32),
        "d116_train_fc": _sym_fc(),
        "d116_test_fc": _sym_fc(),
        "d116_train_p300": rng.normal(0.0, 1.0, size=(12,)).astype(onp.float32),
        "d116_test_p300": rng.normal(0.0, 1.0, size=(12,)).astype(onp.float32),
        "d116_eeg_xyz": rng.uniform(-90.0, 90.0, size=(12, 3)).astype(onp.float32),
        "d148_train_glm_tgt_dist": rng.normal(0.0, 1.0, size=(n_regions,)).astype(onp.float32),
        "d148_test_glm_tgt_dist": rng.normal(0.0, 1.0, size=(n_regions,)).astype(onp.float32),
        "d148_train_glm_lure_dist": rng.normal(0.0, 1.0, size=(n_regions,)).astype(onp.float32),
        "d148_test_glm_lure_dist": rng.normal(0.0, 1.0, size=(n_regions,)).astype(onp.float32),
        "d148_train_fc": _sym_fc(),
        "d148_test_fc": _sym_fc(),
        "d3500_train_glm_arr_sng": rng.normal(0.0, 1.0, size=(n_regions,)).astype(onp.float32),
        "d3500_test_glm_arr_sng": rng.normal(0.0, 1.0, size=(n_regions,)).astype(onp.float32),
        "d3500_train_glm_conj_feat": rng.normal(0.0, 1.0, size=(n_regions,)).astype(onp.float32),
        "d3500_test_glm_conj_feat": rng.normal(0.0, 1.0, size=(n_regions,)).astype(onp.float32),
        "d3500_train_fc": _sym_fc(),
        "d3500_test_fc": _sym_fc(),
    }

    seeg = {}
    w_proj = rng.normal(0.0, 0.3, size=(n_audio_feats, n_regions)).astype(onp.float32)
    for cond in ("speech", "music", "rest"):
        s_tr = (
            onp.zeros((6, epoch_steps, n_audio_feats), dtype=onp.float32)
            if cond == "rest"
            else rng.normal(0.0, 1.0, size=(6, epoch_steps, n_audio_feats)).astype(onp.float32)
        )
        s_va = (
            onp.zeros((3, epoch_steps, n_audio_feats), dtype=onp.float32)
            if cond == "rest"
            else rng.normal(0.0, 1.0, size=(3, epoch_steps, n_audio_feats)).astype(onp.float32)
        )
        h_tr = onp.tanh(s_tr @ w_proj + rng.normal(0.0, 0.2, (6, epoch_steps, n_regions))).astype(onp.float32)
        h_va = onp.tanh(s_va @ w_proj + rng.normal(0.0, 0.2, (3, epoch_steps, n_regions))).astype(onp.float32)
        seeg[f"{cond}_stim_train"] = s_tr
        seeg[f"{cond}_hga_train"] = h_tr
        seeg[f"{cond}_stim_val"] = s_va
        seeg[f"{cond}_hga_val_traincohort"] = h_va
        seeg[f"{cond}_hga_val_unseencohort"] = h_va + rng.normal(0.0, 0.1, h_va.shape).astype(onp.float32)
        seeg[f"{cond}_parcel_weight"] = onp.ones((n_regions,), dtype=onp.float32)
        seeg[f"{cond}_parcel_cov_train"] = onp.ones((n_regions,), dtype=onp.bool_)
        seeg[f"{cond}_parcel_cov_eval"] = onp.ones((n_regions,), dtype=onp.bool_)
        seeg[f"{cond}_parcel_train_internal_r"] = onp.full((n_regions,), 0.4, dtype=onp.float32)
        seeg[f"{cond}_parcel_val_unseen_r"] = onp.full((n_regions,), 0.4, dtype=onp.float32)
        seeg[f"{cond}_top10_train_idx"] = onp.arange(min(10, n_regions), dtype=onp.int32)
    return anatomy, openneuro, seeg


def test_unified_tied_trainer_3cond_seeg_and_static_checkpoint_roundtrip(tmp_path):
    anatomy, openneuro, seeg = _make_synthetic_bundle(n_regions=12, epoch_steps=40, n_audio_feats=32)
    cfg = MultiTaskTrainerConfig(
        d_model=24,
        n_heads=4,
        d_k=8,
        tie_regions=True,
        connectome_mode="real",
        supervise_openneuro_brain=True,
        use_tribe_features=True,
        include_seeg_music=True,
        n_steps=4,
        warmup_steps=2,
        batch_openneuro=4,
        batch_seeg=3,
        seeg_checkpoint_block=10,
        seeg_warmup_steps=5,
        eval_every=2,
        matmul_precision="float32",
    )
    params, static, report = train_multitask(cfg, anatomy, openneuro, seeg, verbose=False)

    # Tied microcircuit has leading dim 1 on W_Q/W_Y/W_E/W_loc
    assert params.core.W_Q.shape[0] == 1
    assert params.core.W_loc.shape[0] == 1
    for leaf in jax.tree_util.tree_leaves(params):
        assert jnp.all(jnp.isfinite(leaf))

    assert set(report["final_eval"].keys()) == {
        "ds000116_test",
        "ds000148_test",
        "ds003500_test",
        "seeg_speech_val",
        "seeg_music_val",
        "seeg_rest_val",
    }

    ckpt_path = str(tmp_path / "mt_tied_ckpt.npz")
    save_multitask_checkpoint(ckpt_path, params, cfg, report, static=static)
    params_l, cfg_l, rep_l, static_l = load_multitask_checkpoint(ckpt_path)
    assert cfg_l == cfg
    assert rep_l["param_counts"] == report["param_counts"]
    assert float(jnp.max(jnp.abs(static.W_K - static_l["W_K"]))) == 0.0
    assert float(jnp.max(jnp.abs(static.W_V - static_l["W_V"]))) == 0.0
    for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(params_l)):
        assert float(jnp.max(jnp.abs(a - b))) == 0.0


def test_lowrank_region_sharing_trainer_and_checkpoint_roundtrip(tmp_path):
    anatomy, openneuro, seeg = _make_synthetic_bundle(n_regions=12, epoch_steps=40, n_audio_feats=16)
    cfg = MultiTaskTrainerConfig(
        d_model=24,
        n_heads=4,
        d_k=8,
        tie_regions=True,
        region_rank=3,
        basis_l2=1e-3,
        use_tribe_features=False,
        include_seeg_music=True,
        n_steps=4,
        warmup_steps=2,
        batch_openneuro=4,
        batch_seeg=3,
        seeg_checkpoint_block=10,
        seeg_warmup_steps=5,
        eval_every=2,
        matmul_precision="float32",
    )
    params, static, report = train_multitask(cfg, anatomy, openneuro, seeg, verbose=False)
    assert params.lowrank is not None
    assert params.lowrank.region_embed.shape == (12, 3)
    assert params.lowrank.dW_Q.shape == (3, 4, 24, 8)
    assert report["param_counts"]["lowrank"] > 0
    for leaf in jax.tree_util.tree_leaves(params):
        assert jnp.all(jnp.isfinite(leaf))

    ckpt_path = str(tmp_path / "mt_lr3_ckpt.npz")
    save_multitask_checkpoint(ckpt_path, params, cfg, report, static=static)
    params_l, cfg_l, rep_l, static_l = load_multitask_checkpoint(ckpt_path)
    assert cfg_l.region_rank == 3
    assert params_l.lowrank is not None
    assert float(jnp.max(jnp.abs(static.W_K - static_l["W_K"]))) == 0.0
    for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(params_l)):
        assert float(jnp.max(jnp.abs(a - b))) == 0.0


def test_connectome_harmonic_basis_freezes_embed_and_respects_sc(tmp_path):
    anatomy, openneuro, seeg = _make_synthetic_bundle(n_regions=12, epoch_steps=40, n_audio_feats=16)
    h_real = compute_connectome_harmonics(anatomy["c_anat"], rank=4)
    c_shuf, _ = apply_connectome_mode(anatomy["c_anat"], anatomy["lengths"], "shuffled", seed=42)
    h_shuf = compute_connectome_harmonics(c_shuf, rank=4)
    # Orthogonal and unit-row-norm scaled: H^T H == (N / R) * I_R
    gram = onp.asarray(h_real.T @ h_real) * (4.0 / 12.0)
    assert onp.allclose(gram, onp.eye(4), atol=1e-4)
    assert float(jnp.max(jnp.abs(h_real - h_shuf))) > 0.1

    cfg = MultiTaskTrainerConfig(
        d_model=24,
        n_heads=4,
        d_k=8,
        tie_regions=True,
        region_rank=4,
        region_basis_mode="harmonic",
        basis_l2=1e-3,
        use_tribe_features=False,
        include_seeg_music=True,
        n_steps=4,
        warmup_steps=2,
        batch_openneuro=4,
        batch_seeg=3,
        seeg_checkpoint_block=10,
        seeg_warmup_steps=5,
        eval_every=2,
        matmul_precision="float32",
    )
    params, static, report = train_multitask(cfg, anatomy, openneuro, seeg, verbose=False)
    assert params.lowrank is not None
    # Harmonic basis must stay strictly bit-for-bit frozen across optimization & weight decay
    assert onp.array_equal(onp.asarray(params.lowrank.region_embed), onp.asarray(h_real))
    for leaf in jax.tree_util.tree_leaves(params):
        assert jnp.all(jnp.isfinite(leaf))

    ckpt_path = str(tmp_path / "mt_harm4_ckpt.npz")
    save_multitask_checkpoint(ckpt_path, params, cfg, report, static=static)
    params_l, cfg_l, _, _ = load_multitask_checkpoint(ckpt_path)
    assert cfg_l.region_basis_mode == "harmonic"
    assert params_l.lowrank is not None
    assert onp.array_equal(onp.asarray(params_l.lowrank.region_embed), onp.asarray(h_real))


def test_predictive_nextword_and_music_chroma_heads(tmp_path):
    anatomy, openneuro, seeg = _make_synthetic_bundle(n_regions=12, epoch_steps=40, n_audio_feats=32)
    rng = onp.random.default_rng(19)
    # Add synthetic next-word (16-dim) and next-chroma (12-dim) predictive targets + masks
    for split, n_ep in [("train", 6), ("val", 3)]:
        t_sp = rng.normal(0.0, 1.0, size=(n_ep, 40, 16)).astype(onp.float32)
        t_sp /= onp.linalg.norm(t_sp, axis=-1, keepdims=True) + 1e-6
        m_sp = (rng.uniform(0.0, 1.0, size=(n_ep, 40)) < 0.25).astype(onp.float32)
        seeg[f"speech_nextword_tgt_{split}"] = t_sp
        seeg[f"speech_nextword_mask_{split}"] = m_sp
        t_mu = rng.normal(0.0, 1.0, size=(n_ep, 40, 12)).astype(onp.float32)
        t_mu /= onp.linalg.norm(t_mu, axis=-1, keepdims=True) + 1e-6
        seeg[f"music_nextchroma_tgt_{split}"] = t_mu
        seeg[f"music_nextchroma_mask_{split}"] = onp.ones((n_ep, 40), dtype=onp.float32)

    cfg = MultiTaskTrainerConfig(
        d_model=24,
        n_heads=4,
        d_k=8,
        tie_regions=True,
        region_rank=4,
        region_basis_mode="harmonic",
        use_tribe_features=True,
        include_seeg_music=True,
        w_lex_pred=0.5,
        w_music_pred=0.3,
        n_steps=4,
        warmup_steps=2,
        batch_openneuro=4,
        batch_seeg=3,
        seeg_checkpoint_block=10,
        seeg_warmup_steps=5,
        eval_every=2,
        matmul_precision="float32",
    )
    params, static, report = train_multitask(cfg, anatomy, openneuro, seeg, verbose=False)
    assert params.pred_head is not None
    assert "val_nextword_cos" in report["final_eval"]["seeg_speech_val"]
    assert "val_nextchroma_cos" in report["final_eval"]["seeg_music_val"]
    for leaf in jax.tree_util.tree_leaves(params):
        assert jnp.all(jnp.isfinite(leaf))

    ckpt_path = str(tmp_path / "mt_pred_ckpt.npz")
    save_multitask_checkpoint(ckpt_path, params, cfg, report, static=static)
    params_l, cfg_l, _, _ = load_multitask_checkpoint(ckpt_path)
    assert cfg_l.w_lex_pred == 0.5 and cfg_l.w_music_pred == 0.3
    assert params_l.pred_head is not None
    for a, b in zip(jax.tree_util.tree_leaves(params.pred_head), jax.tree_util.tree_leaves(params_l.pred_head)):
        assert float(jnp.max(jnp.abs(a - b))) == 0.0


def test_unified_11task_trainer_smoke_and_checkpoint_roundtrip(tmp_path):
    """Verify all 11 tasks (3 base OpenNeuro + 6 extended Open-fMIND + 2 sEEG) train cleanly with 0 added params."""
    n_r = 12
    anatomy, openneuro, seeg = _make_synthetic_bundle(n_regions=n_r, epoch_steps=40, n_audio_feats=32)
    rng = onp.random.default_rng(111)
    # Add synthetic targets for all 6 extended tasks
    def _glm():
        return rng.normal(0.0, 1.0, size=(n_r,)).astype(onp.float32)
    def _fc():
        a = rng.normal(0.0, 0.3, size=(n_r, n_r)).astype(onp.float32)
        a = 0.5 * (a + a.T)
        onp.fill_diagonal(a, 1.0)
        return a
    for k in (
        "d30_train_glm_stop_go", "d30_test_glm_stop_go", "d30_train_glm_unsucc_succ", "d30_test_glm_unsucc_succ",
        "d30_train_glm_go_base", "d30_test_glm_go_base",
        "d4302_hc_train_sent_gt_rev", "d4302_hc_test_sent_gt_rev", "d4302_hc_train_sent_gt_word", "d4302_hc_test_sent_gt_word",
        "d4302_hc_train_word_gt_rev", "d4302_hc_test_word_gt_rev", "d4302_hc_train_rev_gt_wn", "d4302_hc_test_rev_gt_wn",
        "d4302_hc_train_sent_gt_wn", "d4302_hc_test_sent_gt_wn",
        "d4302_hc_train_word_gt_wn", "d4302_hc_test_word_gt_wn",
        "d030sw_train_glm_sw_ns", "d030sw_test_glm_sw_ns", "d030sw_train_glm_incong_cong", "d030sw_test_glm_incong_cong",
        "d030sw_train_glm_long_short_csi", "d030sw_test_glm_long_short_csi",
        "dts_train_glm_unc", "dts_test_glm_unc", "dts_train_glm_conf", "dts_test_glm_conf",
        "dts_train_glm_rewdiff", "dts_test_glm_rewdiff",
        "bart_train_glm_risk_param", "bart_test_glm_risk_param", "bart_train_glm_explode_accept", "bart_test_glm_explode_accept",
        "bart_train_glm_cashout_accept", "bart_test_glm_cashout_accept",
        "d212_train_fb_belief_photo", "d212_test_fb_belief_photo", "d212_train_dis_acc_int_harm", "d212_test_dis_acc_int_harm",
        "d212_train_dis_harm_neutral", "d212_test_dis_harm_neutral",
    ):
        openneuro[k] = _glm()
    for k in (
        "d30_train_fc", "d30_test_fc", "d4302_hc_train_fc", "d4302_hc_test_fc",
        "d030sw_train_fc", "d030sw_test_fc", "dts_train_fc", "dts_test_fc",
        "bart_train_fc", "bart_test_fc", "d212_train_fc", "d212_test_fc",
    ):
        openneuro[k] = _fc()

    cfg = MultiTaskTrainerConfig(
        d_model=24, n_heads=4, d_k=8, tie_regions=True, region_rank=4, region_basis_mode="harmonic",
        w_116=1.0, w_148=1.0, w_3500=1.0, w_stopsignal=0.7, w_4302=0.6, w_taskswitch=0.6,
        w_dts=0.7, w_bart=0.7, w_212=0.7, w_seeg_speech=1.5, w_seeg_music=1.5,
        n_steps=2, warmup_steps=1, batch_openneuro=4, batch_seeg=2, batch_4302=2, avh_epoch_steps=20,
        seeg_checkpoint_block=10, seeg_warmup_steps=5, eval_every=1, matmul_precision="float32",
    )
    params, static, report = train_multitask(cfg, anatomy, openneuro, seeg, verbose=False)
    for k in (
        "ds000116_test", "ds000148_test", "ds003500_test",
        "ds000030_stopsignal_test", "ds004302_test", "ds000030_taskswitch_test",
        "ds001715_dts_test", "ds000030_bart_test", "ds000212_tom_test",
        "seeg_speech_val", "seeg_music_val",
    ):
        assert k in report["final_eval"], f"Missing eval key {k}"
    for leaf in jax.tree_util.tree_leaves(params):
        assert jnp.all(jnp.isfinite(leaf))

    ckpt_path = str(tmp_path / "mt_11task_ckpt.npz")
    save_multitask_checkpoint(ckpt_path, params, cfg, report, static=static)
    _, cfg_l, _, _ = load_multitask_checkpoint(ckpt_path)
    assert cfg_l.w_stopsignal == 0.7 and cfg_l.w_212 == 0.7
    assert "stop_post_inh_acc" in report["final_eval"]["ds000030_stopsignal_test"]
    assert "est_noiseless_ceiling_top10_tr" in report["final_eval"]["seeg_speech_val"]
    assert "active_total" in report["param_counts"]

    for task, contrasts in {
        "ds000030_stopsignal_test": ("stop_go", "unsucc_succ", "go_base"),
        "ds004302_test": ("sent_rev", "rev_wn", "sent_word", "sent_wn", "word_wn", "word_rev"),
        "ds000030_bart_test": ("risk_param", "explode_accept", "cashout_accept"),
    }.items():
        for contrast in contrasts:
            assert f"train_glm_{contrast}_cos" in report["final_eval"][task]
            assert f"test_glm_{contrast}_cos" in report["final_eval"][task]
    speech_scores = report["final_eval"]["seeg_speech_val"]
    assert speech_scores["val_r_nonaud_unseen"] == speech_scores["val_r_covered_minus_top10_unseen"]
    assert "non_auditory_anat" in speech_scores["scores_unseen"]
    assert "r2_pooled" in speech_scores["scores_unseen"]["covered"]


def test_adversarial_shortcut_regressions():
    """Verify every shortcut caught by the 3 independent adversarial reviews is eliminated."""
    from vbjax.app.multitask.trainer import (
        PFC_NODES, V1_NODES, T_CUE, T_TRIAL, T_ON, N_TRIALS,
        _compute_auroc_np, sample_ds003500_batch,
    )
    from vbjax.app.multitask.tasks_ext import (
        T_CUE_SW, T_TRIAL_SW, N_TRIALS_SW, T_EP_212, N_EP_212,
        make_ds004302_speech_hierarchy_batch,
        sample_ds000030_taskswitch_batch,
        sample_ds000212_tom_batch,
        sample_ds001715_dts_batch,
    )
    rng = onp.random.default_rng(123)

    # 1. ds003500 Visual Search: pooled V1 linear bag-of-features cannot beat chance on Array-Conjunction!
    ext3, lbl3, arr3, conj3 = sample_ds003500_batch(rng, B=128, dm=64, n_regions=100)
    ext3_np = onp.asarray(ext3)
    v1 = list(V1_NODES)
    scores_lin, labels_ac = [], []
    for b in range(128):
        tgt = ext3_np[2, b, v1[0], :]
        for j in range(2, N_TRIALS):
            if float(arr3[b, j]) > 0.5 and float(conj3[b, j]) > 0.5:
                t0 = T_CUE + j * T_TRIAL
                v1_pool = ext3_np[t0, b, v1, :].sum(axis=0)
                scores_lin.append(float(onp.dot(v1_pool, tgt)))
                labels_ac.append(float(lbl3[b, j]))
    au_bag = _compute_auroc_np(onp.array(scores_lin), onp.array(labels_ac))
    assert abs(au_bag - 0.5) < 0.05, f"Pooled V1 linear bag-of-features shortcut still exists: AUROC={au_bag:.4f}"

    # 2. P6 ds000212 ToM: s0 is mathematically irreducible (deleting setup phase drops Bayes-optimal accuracy!)
    ext6, lbl6, bel6, _, _, _, _, _, _ = sample_ds000212_tom_batch(rng, B=256, dm=64, n_regions=100)
    ext6_np = onp.asarray(ext6)
    lbl6_np = onp.asarray(lbl6)
    # Group outcomes by (out_v, obs, bel_p) ignoring s0 completely
    groups: dict[tuple[int, int, int], list[float]] = {}
    for b in range(256):
        for ei in range(N_EP_212):
            t0 = T_CUE + ei * T_EP_212
            v_out = ext6_np[t0 + 5, b, v1[0], :]
            v_prb = ext6_np[t0 + 8, b, v1[0], :]
            out_v = int(v_out[3] > 0.5)
            obs = int(v_out[10] > 0.5)
            bel_p = int(v_prb[7] > 0.5)
            groups.setdefault((out_v, obs, bel_p), []).append(float(lbl6_np[b, ei]))
    # Unobserved belief trials MUST contain both lbl=0 and lbl=1 for the same (out_v, obs=0, bel_p=1)
    assert min(groups[(1, 0, 1)]) == 0.0 and max(groups[(1, 0, 1)]) == 1.0
    assert min(groups[(0, 0, 1)]) == 0.0 and max(groups[(0, 0, 1)]) == 1.0
    s0_free_best_acc = sum(max(sum(v), len(v) - sum(v)) for v in groups.values()) / sum(len(v) for v in groups.values())
    assert s0_free_best_acc < 0.96, f"s0-free shortcut still too strong: {s0_free_best_acc:.4f}"

    # 3. P3 Task-Switch: zero cue-stimulus overlap AND identical PFC cue energy for long vs short CSI
    ext_sw, _, _, _, long_csi, _ = sample_ds000030_taskswitch_batch(rng, B=32, dm=64, n_regions=100)
    ext_sw_np = onp.asarray(ext_sw)
    p0 = PFC_NODES[0]
    e_long, e_short = [], []
    for b in range(32):
        for j in range(N_TRIALS_SW):
            t0 = T_CUE_SW + j * T_TRIAL_SW
            # Cue channels 36..39 must be ZERO at stimulus onset t0+5..t0+9 (blank gap + no overlap)
            assert float(onp.abs(ext_sw_np[t0 + 5 : t0 + 9, b, p0, 36:40]).max()) == 0.0
            en = float(onp.abs(ext_sw_np[t0 : t0 + 5, b, p0, 36:40]).sum())
            (e_long if float(long_csi[b, j]) > 0.5 else e_short).append(en)
    assert onp.allclose(onp.mean(e_long), onp.mean(e_short), rtol=1e-5)

    # 4. P2 ds004302 Speech: stim_rev and stim_wn preserve ch 16..31 variance (no hard-zero shortcut!)
    sp_fake = rng.normal(0.0, 1.0, size=(4, 40, 32)).astype(onp.float32)
    st_4c = onp.asarray(make_ds004302_speech_hierarchy_batch(sp_fake, rng, B=None, t_steps=40))
    std_sent = st_4c[0:4, :, 16:].std()
    std_rev = st_4c[8:12, :, 16:].std()
    std_wn = st_4c[12:16, :, 16:].std()
    assert abs(std_rev - std_sent) < 1e-4
    assert abs(std_wn - std_sent) < 0.25

    # 5. P4 DTS: equal-reward max-conflict (mc=-cc) has higher uncertainty than congruent (mc=cc)
    _, _, _, unc_z, incong, _, cid, mc, cc = sample_ds001715_dts_batch(rng, B=60, dm=64, n_regions=100)
    eq = onp.asarray(cid)[:, None] == 0
    zero_ev = eq & (onp.abs(onp.asarray(mc) + onp.asarray(cc)) < 1e-5)
    hi_ev = eq & (onp.abs(onp.asarray(mc) + onp.asarray(cc)) >= 6.0)
    assert float(onp.asarray(unc_z)[zero_ev].mean()) > float(onp.asarray(unc_z)[hi_ev].mean()) + 1.0


@pytest.mark.parametrize("global_brain_off", [True, False])
def test_heldout_neural_targets_cannot_change_parameter_updates(global_brain_off, tmp_path):
    """All canonical fMRI/EEG + P2 targets are adversarially replaced, not stimuli."""
    from vbjax.app.multitask.trainer import init_unified_params

    # P2's word-shuffle sampler requires at least one 20-bin word chunk.
    anatomy, targets, seeg = _make_synthetic_bundle(n_regions=8, epoch_steps=20, n_audio_feats=16)
    seeg = {k: v for k, v in seeg.items() if k.startswith("speech_")}
    rng = onp.random.default_rng(92)
    for split in ("train", "test"):
        for contrast in ("sent_gt_rev", "sent_gt_word", "word_gt_rev", "rev_gt_wn", "sent_gt_wn", "word_gt_wn"):
            targets[f"d4302_hc_{split}_{contrast}"] = rng.normal(size=8).astype(onp.float32)
        targets[f"d4302_hc_{split}_fc"] = rng.normal(size=(8, 8)).astype(onp.float32)
    cfg = MultiTaskTrainerConfig(
        d_model=12, n_heads=2, d_k=2, n_steps=1, warmup_steps=1,
        batch_openneuro=2, batch_seeg=1, batch_4302=1, avh_epoch_steps=20,
        seeg_warmup_steps=2, include_seeg_music=False, use_tribe_features=False,
        w_seeg_speech=0, w_seeg_music=0, w_4302=1, balanced_grad=False,
        supervise_openneuro_brain=not global_brain_off,
        holdout_neural_tasks=() if global_brain_off else ("ds000116", "ds000148", "ds003500", "ds004302"),
        weight_decay=0, matmul_precision="float32",
    )
    changed_targets = {
        k: (v if k == "d116_eeg_xyz" else rng.normal(size=v.shape).astype(onp.float32))
        for k, v in targets.items()
    }
    p1, static, report1 = train_multitask(cfg, anatomy, targets, seeg, verbose=False)
    p2, _, report2 = train_multitask(cfg, anatomy, changed_targets, seeg, verbose=False)
    for a, b in zip(jax.tree_util.tree_leaves(p1), jax.tree_util.tree_leaves(p2), strict=True):
        onp.testing.assert_array_equal(a, b)
    initial, _, _, _ = init_unified_params(cfg, jax.random.PRNGKey(cfg.seed), anatomy["c_anat"],
                                         anatomy["lengths"], anatomy["h_lvl"], n_audio_feats=16)
    assert any(not onp.array_equal(a, b) for a, b in zip(jax.tree_util.tree_leaves(initial), jax.tree_util.tree_leaves(p1), strict=True))
    # Neural-only P2 is not optimized, but its held-out metrics remain visible.
    assert "ds004302_test" in report1["final_eval"]
    assert report1["final_eval"]["ds004302_test"] != report2["final_eval"]["ds004302_test"]
    assert "l4302" not in report1["loss_trace"][0]
    for loss in ("l116", "l148", "l3500"):
        assert report1["loss_trace"][0][loss] > 0
    path = str(tmp_path / "holdout.npz")
    save_multitask_checkpoint(path, p1, cfg, static=static)
    _, loaded_cfg, _, _ = load_multitask_checkpoint(path)
    assert loaded_cfg == cfg


def test_count_trainable_params_uses_effective_zero_sc_and_frozen_harmonics():
    from vbjax.app.multitask.trainer import count_trainable_params, init_unified_params

    anatomy, _, _ = _make_synthetic_bundle(n_regions=8)
    base_cfg = MultiTaskTrainerConfig(d_model=12, n_heads=2, d_k=2, region_rank=2, region_basis_mode="harmonic")
    counts = {}
    params_by_mode = {}
    for mode in ("real", "zero"):
        params, static, _, _ = init_unified_params(base_cfg._replace(connectome_mode=mode),
                                                 jax.random.PRNGKey(1), anatomy["c_anat"],
                                                 anatomy["lengths"], anatomy["h_lvl"])
        counts[mode] = count_trainable_params(params, freeze_region_embed=True, c_anat=static.C_anat)
        params_by_mode[mode] = params
    assert counts["real"]["total"] == counts["zero"]["total"]
    n_edges = int(onp.count_nonzero(anatomy["c_anat"]))
    n_deltas = sum(
        int(x.size)
        for k, x in params_by_mode["zero"].lowrank._asdict().items()
        if k != "region_embed" and x is not None
    )
    assert counts["real"]["active_total"] - counts["zero"]["active_total"] == n_edges + n_deltas
    # A learnable zero-initialized embedding can activate its deltas; don't mark them dead.
    learnable = count_trainable_params(params_by_mode["zero"], c_anat=jnp.zeros((8, 8)))
    assert learnable["active_total"] == learnable["total"] - 64



def test_per_task_neural_supervision_only_disables_selected_tasks():
    from vbjax.app.multitask.trainer import OPENNEURO_TASK_IDS, _train_neural

    cfg = MultiTaskTrainerConfig(holdout_neural_tasks=("ds004302", "ds000116"))
    for task in OPENNEURO_TASK_IDS:
        assert _train_neural(cfg, task) == (task not in cfg.holdout_neural_tasks)
        assert not _train_neural(cfg._replace(supervise_openneuro_brain=False), task)
    with pytest.raises(ValueError, match="Unknown holdout_neural_tasks"):
        train_multitask(cfg._replace(holdout_neural_tasks=("misspelled",)), {}, {}, {}, verbose=False)


def test_seeg_dynamical_summary_empty_coverage_is_finite():
    from vbjax.app.multitask.trainer import _compute_dynamical_summary

    assert _compute_dynamical_summary(onp.zeros((4, 2, 3)), onp.zeros(3, bool)) == {
        "tau_1e_s": 0.0, "diff_norm_std": 0.0,
    }


def test_trainer_handles_v3_npz_string_and_scalar_metadata():
    anatomy, openneuro, seeg = _make_synthetic_bundle(n_regions=8, epoch_steps=20, n_audio_feats=32)
    rng = onp.random.default_rng(123)
    seeg["music_nextchroma_tgt_train"] = rng.normal(size=(6, 20, 16)).astype(onp.float32)
    seeg["music_nextchroma_mask_train"] = onp.ones((6, 20), dtype=onp.float32)
    seeg["music_nextchroma_tgt_val"] = rng.normal(size=(3, 20, 16)).astype(onp.float32)
    seeg["music_nextchroma_mask_val"] = onp.ones((3, 20), dtype=onp.float32)
    seeg["music_pred_target_desc"] = onp.array("musicgen_small_16pc_codebook_lead100ms_4bins_purged")
    seeg["music_pred_horizon_bins"] = onp.array(4, dtype=onp.int32)
    seeg["music_pred_dim"] = onp.array(16, dtype=onp.int32)
    seeg["music_pred_boundary_purged"] = onp.array(True, dtype=onp.bool_)

    cfg = MultiTaskTrainerConfig(
        d_model=12, n_heads=2, d_k=4, n_steps=1, warmup_steps=1,
        batch_openneuro=2, batch_seeg=2, seeg_checkpoint_block=10,
        seeg_warmup_steps=4, w_music_pred=0.5, eval_every=1, matmul_precision="float32",
    )
    _, _, report = train_multitask(cfg, anatomy, openneuro, seeg, verbose=False)
    meta = report["data_metadata"]
    assert meta["music_pred_target_desc"] == "musicgen_small_16pc_codebook_lead100ms_4bins_purged"
    assert meta["music_pred_horizon_bins"] == 4
    assert meta["music_pred_dim"] == 16
    assert meta["music_pred_boundary_purged"] is True
    assert "val_nextchroma_cos" in report["final_eval"]["seeg_music_val"]


def test_anti_memorization_controls_freeze_conn_mult_tie_bias_and_tie_prec_beta():
    """Verify exact zero updates on frozen conn_log_mult, tied regional values, and active_total reductions."""
    from vbjax.app.multitask.trainer import (
        _materialize_core_params,
        count_trainable_params,
        init_unified_params,
    )

    n_r, dm = 8, 12
    anatomy, openneuro, seeg = _make_synthetic_bundle(n_regions=n_r, epoch_steps=20, n_audio_feats=16)
    base_cfg = MultiTaskTrainerConfig(
        d_model=dm, n_heads=2, d_k=4, n_steps=2, warmup_steps=1,
        batch_openneuro=2, batch_seeg=2, seeg_checkpoint_block=10,
        seeg_warmup_steps=4, use_tribe_features=False, include_seeg_music=False,
        w_seeg_music=0.0, weight_decay=1e-2, eval_every=1, matmul_precision="float32",
    )
    ctrl_cfg = base_cfg._replace(
        freeze_conn_mult=True,
        tie_node_bias=True,
        tie_prec_beta=True,
    )

    p_base, st_base, _, _ = init_unified_params(
        base_cfg, jax.random.PRNGKey(base_cfg.seed), anatomy["c_anat"],
        anatomy["lengths"], anatomy["h_lvl"], n_audio_feats=16,
    )
    p_ctrl_init, st_ctrl, _, _ = init_unified_params(
        ctrl_cfg, jax.random.PRNGKey(ctrl_cfg.seed), anatomy["c_anat"],
        anatomy["lengths"], anatomy["h_lvl"], n_audio_feats=16,
    )
    c_base = count_trainable_params(p_base, c_anat=st_base.C_anat, precision_mode=base_cfg.precision_mode)
    c_ctrl = count_trainable_params(
        p_ctrl_init,
        c_anat=st_ctrl.C_anat,
        precision_mode=ctrl_cfg.precision_mode,
        freeze_conn_mult=True,
        tie_node_bias=True,
        tie_prec_beta=True,
    )
    n_nonzero_edges = int(onp.count_nonzero(st_base.C_anat))
    expected_drop = n_nonzero_edges + (n_r - 1) * dm + (n_r - 1)
    assert c_base["active_total"] - c_ctrl["active_total"] == expected_drop

    # Untied parameter struct passed with tie flags must also report identical active_total reduction
    c_base_flagged = count_trainable_params(
        p_base,
        c_anat=st_base.C_anat,
        precision_mode=base_cfg.precision_mode,
        freeze_conn_mult=True,
        tie_node_bias=True,
        tie_prec_beta=True,
    )
    assert c_base_flagged["active_total"] == c_ctrl["active_total"]

    params_tr, _, report = train_multitask(ctrl_cfg, anatomy, openneuro, seeg, verbose=False)
    assert report["param_counts"]["active_total"] == c_ctrl["active_total"]
    # Frozen conn_log_mult must stay bit-for-bit identical to init even with weight_decay=1e-2
    onp.testing.assert_array_equal(
        onp.asarray(params_tr.core.conn_log_mult),
        onp.asarray(p_ctrl_init.core.conn_log_mult),
    )
    # Tied b_node and prec_log_beta have shape (1, dm) and (1,) and materialize identically across all regions
    assert params_tr.core.b_node.shape == (1, dm)
    assert params_tr.core.prec_log_beta.shape == (1,)
    mat = _materialize_core_params(
        params_tr, n_r, freeze_conn_mult=True, tie_node_bias=True, tie_prec_beta=True
    )
    assert mat.b_node.shape == (n_r, dm)
    assert mat.prec_log_beta.shape == (n_r,)
    for r in range(1, n_r):
        onp.testing.assert_array_equal(onp.asarray(mat.b_node[r]), onp.asarray(mat.b_node[0]))
        assert float(mat.prec_log_beta[r]) == float(mat.prec_log_beta[0])


def test_supervise_d3500_conj_feat_false_default_invariance():
    """Replacing d3500_train_glm_conj_feat with noise gives bitwise-identical updates by default."""
    anatomy, openneuro, seeg = _make_synthetic_bundle(n_regions=8, epoch_steps=20, n_audio_feats=16)
    cfg = MultiTaskTrainerConfig(
        d_model=12, n_heads=2, d_k=4, n_steps=2, warmup_steps=1,
        batch_openneuro=2, batch_seeg=2, seeg_checkpoint_block=10,
        seeg_warmup_steps=4, use_tribe_features=False, include_seeg_music=False,
        w_116=0.0, w_148=0.0, w_3500=1.0, w_seeg_speech=0.0, w_seeg_music=0.0,
        balanced_grad=False, weight_decay=0.0, eval_every=1, matmul_precision="float32",
    )
    assert cfg.supervise_d3500_conj_feat is False

    rng = onp.random.default_rng(999)
    open_perturbed = dict(openneuro)
    open_perturbed["d3500_train_glm_conj_feat"] = rng.normal(0.0, 5.0, size=(8,)).astype(onp.float32)

    p1, _, rep1 = train_multitask(cfg, anatomy, openneuro, seeg, verbose=False)
    p2, _, rep2 = train_multitask(cfg, anatomy, open_perturbed, seeg, verbose=False)
    for a, b in zip(jax.tree_util.tree_leaves(p1), jax.tree_util.tree_leaves(p2), strict=True):
        onp.testing.assert_array_equal(a, b)
    # Eval still reports train & test conj>feat honestly
    assert "train_glm_conj_feat_cos" in rep1["final_eval"]["ds003500_test"]
    assert "test_glm_conj_feat_cos" in rep1["final_eval"]["ds003500_test"]
    assert rep1["final_eval"]["ds003500_test"]["train_glm_conj_feat_cos"] != rep2["final_eval"]["ds003500_test"]["train_glm_conj_feat_cos"]

    # Enabling supervise_d3500_conj_feat=True MUST respond to d3500_train_glm_conj_feat
    p3, _, _ = train_multitask(cfg._replace(supervise_d3500_conj_feat=True), anatomy, openneuro, seeg, verbose=False)
    p4, _, _ = train_multitask(cfg._replace(supervise_d3500_conj_feat=True), anatomy, open_perturbed, seeg, verbose=False)
    assert any(
        not onp.array_equal(onp.asarray(a), onp.asarray(b))
        for a, b in zip(jax.tree_util.tree_leaves(p3), jax.tree_util.tree_leaves(p4), strict=True)
    )


@pytest.mark.parametrize("bold_mode", ["hrf", "bw"])
def test_bold_mode_end_to_end_trainer_smoke_and_checkpoint_roundtrip(bold_mode, tmp_path):
    """2-step run with bold_mode='hrf'|'bw' gives finite losses/grads, test_fc_resid_r, and checkpoint roundtrip."""
    anatomy, openneuro, seeg = _make_synthetic_bundle(n_regions=8, epoch_steps=20, n_audio_feats=16)
    cfg = MultiTaskTrainerConfig(
        d_model=12, n_heads=2, d_k=4, n_steps=2, warmup_steps=1,
        batch_openneuro=2, batch_seeg=2, seeg_checkpoint_block=10,
        seeg_warmup_steps=4, use_tribe_features=False, include_seeg_music=False,
        w_seeg_music=0.0, bold_mode=bold_mode, eval_every=1, matmul_precision="float32",
    )
    params, static, report = train_multitask(cfg, anatomy, openneuro, seeg, verbose=False)

    for leaf in jax.tree_util.tree_leaves(params):
        assert jnp.all(jnp.isfinite(leaf))
    for row in report["loss_trace"]:
        for k in ("l116", "l148", "l3500", "lspeech", "gnorm"):
            assert onp.isfinite(row[k]), f"{bold_mode}: non-finite {k}={row[k]}"
    for task_key in ("ds000116_test", "ds000148_test", "ds003500_test"):
        ev = report["final_eval"][task_key]
        assert "test_fc_r" in ev and onp.isfinite(ev["test_fc_r"])
        assert "test_fc_resid_r" in ev and onp.isfinite(ev["test_fc_resid_r"])

    ckpt_path = str(tmp_path / f"mt_{bold_mode}_ckpt.npz")
    save_multitask_checkpoint(ckpt_path, params, cfg, report, static=static)
    params_l, cfg_l, rep_l, _ = load_multitask_checkpoint(ckpt_path)
    assert cfg_l == cfg
    assert cfg_l.bold_mode == bold_mode
    assert rep_l["final_eval"]["ds000116_test"]["test_fc_resid_r"] == report["final_eval"]["ds000116_test"]["test_fc_resid_r"]
    for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(params_l), strict=True):
        onp.testing.assert_array_equal(a, b)


def test_p300_window_mode_late_300_500ms_spacing_and_non_overlapping_window():
    """Verify oddball SOA >= 600 ms and non-overlapping 300-500 ms (+12..+20) ERP window."""
    from vbjax.app.multitask.trainer import (
        N_TRIALS,
        T_CUE,
        T_ON,
        T_TRIAL_116_LATE,
        V1_NODES,
        _ds000116_trial_windows,
        sample_ds000116_batch,
    )

    dt_ms = 25.0
    assert T_TRIAL_116_LATE * dt_ms >= 600.0
    rng = onp.random.default_rng(71)
    ext_late, lbl_late = sample_ds000116_batch(rng, B=4, dm=16, n_regions=8, p300_window_mode="late_300_500ms")
    assert ext_late.shape == (T_CUE + N_TRIALS * T_TRIAL_116_LATE, 4, 8, 16)
    assert lbl_late.shape == (4, N_TRIALS)

    _, _, win_erp = _ds000116_trial_windows("late_300_500ms")
    win_erp_np = onp.asarray(win_erp)
    v1_0 = [i for i in V1_NODES if i < 8][0]
    ext_np = onp.asarray(ext_late)
    for j in range(N_TRIALS):
        t0 = T_CUE + j * T_TRIAL_116_LATE
        t_next = t0 + T_TRIAL_116_LATE
        # Stimulus active on [t0, t0 + T_ON), strictly silent on [t0 + T_ON, t_next)
        assert float(onp.abs(ext_np[t0 : t0 + T_ON, :, v1_0, 1:9]).max()) > 0.5
        assert float(onp.abs(ext_np[t0 + T_ON : t_next, :, v1_0, 1:9]).max()) == 0.0
        # ERP sampling window is +12..+20 (300-500 ms) strictly before next stimulus onset
        assert int(win_erp_np[j, 0]) == t0 + 12
        assert int(win_erp_np[j, -1]) == t0 + 19
        assert int(win_erp_np[j, -1]) < t_next
        assert (int(win_erp_np[j, 0]) - t0) * dt_ms == 300.0
        assert (int(win_erp_np[j, -1]) + 1 - t0) * dt_ms == 500.0

    # End-to-end 1-step smoke test with p300_window_mode='late_300_500ms'
    anatomy, openneuro, seeg = _make_synthetic_bundle(n_regions=8, epoch_steps=20, n_audio_feats=16)
    cfg = MultiTaskTrainerConfig(
        d_model=12, n_heads=2, d_k=4, n_steps=1, warmup_steps=1,
        batch_openneuro=2, batch_seeg=2, seeg_checkpoint_block=10,
        seeg_warmup_steps=4, use_tribe_features=False, include_seeg_music=False,
        w_148=0.0, w_3500=0.0, w_seeg_speech=0.0, w_seeg_music=0.0,
        p300_window_mode="late_300_500ms", eval_every=1, matmul_precision="float32",
    )
    params, _, report = train_multitask(cfg, anatomy, openneuro, seeg, verbose=False)
    for leaf in jax.tree_util.tree_leaves(params):
        assert jnp.all(jnp.isfinite(leaf))
    assert onp.isfinite(report["final_eval"]["ds000116_test"]["test_p300_topo_cos"])


def test_seeg_readout_mode_linear_y_and_legacy_checkpoint_compat(tmp_path):
    """Verify linear_y sEEG readout trains/evaluates/roundtrips and legacy checkpoints still load cleanly."""
    import json

    n_r, dm = 8, 12
    anatomy, openneuro, seeg = _make_synthetic_bundle(n_regions=n_r, epoch_steps=20, n_audio_feats=16)
    cfg = MultiTaskTrainerConfig(
        d_model=dm, n_heads=2, d_k=4, n_steps=2, warmup_steps=1,
        batch_openneuro=2, batch_seeg=2, seeg_checkpoint_block=10,
        seeg_warmup_steps=4, use_tribe_features=False, include_seeg_music=True,
        w_116=0.0, w_148=0.0, w_3500=0.0, w_seeg_speech=1.0, w_seeg_music=1.0,
        seeg_readout_mode="linear_y", eval_every=1, matmul_precision="float32",
    )
    params, static, report = train_multitask(cfg, anatomy, openneuro, seeg, verbose=False)
    assert params.seeg.W_seeg_y is not None
    assert params.seeg.W_seeg_y.shape == (n_r, dm)
    for leaf in jax.tree_util.tree_leaves(params):
        assert jnp.all(jnp.isfinite(leaf))
    assert onp.isfinite(report["final_eval"]["seeg_speech_val"]["val_r_cov_unseen"])
    assert onp.isfinite(report["final_eval"]["seeg_music_val"]["val_r_cov_unseen"])

    ckpt_path = str(tmp_path / "mt_linear_y_ckpt.npz")
    save_multitask_checkpoint(ckpt_path, params, cfg, report, static=static)
    params_l, cfg_l, _, _ = load_multitask_checkpoint(ckpt_path)
    assert cfg_l == cfg
    assert params_l.seeg.W_seeg_y is not None
    onp.testing.assert_array_equal(onp.asarray(params.seeg.W_seeg_y), onp.asarray(params_l.seeg.W_seeg_y))

    # Simulate pre-Stage-1A legacy checkpoint lacking new config keys and seeg__W_seeg_y
    legacy_path = str(tmp_path / "mt_legacy_ckpt.npz")
    raw = dict(onp.load(ckpt_path, allow_pickle=False))
    raw.pop("seeg__W_seeg_y", None)
    cfg_dict = json.loads(str(raw["meta__config_json"]))
    for new_k in (
        "bold_mode", "freeze_conn_mult", "tie_node_bias", "tie_prec_beta",
        "supervise_d3500_conj_feat", "seeg_readout_mode", "p300_window_mode",
    ):
        cfg_dict.pop(new_k, None)
    raw["meta__config_json"] = onp.array(json.dumps(cfg_dict))
    onp.savez_compressed(legacy_path, **raw)

    p_leg, cfg_leg, _, _ = load_multitask_checkpoint(legacy_path)
    assert p_leg.seeg.W_seeg_y is None
    assert cfg_leg.bold_mode == "instant"
    assert cfg_leg.freeze_conn_mult is False
    assert cfg_leg.tie_node_bias is False
    assert cfg_leg.tie_prec_beta is False
    assert cfg_leg.supervise_d3500_conj_feat is False
    assert cfg_leg.seeg_readout_mode == "scalar"
    assert cfg_leg.p300_window_mode == "legacy_early"
    assert cfg_leg.seeg_a1_lags == 0

    # Verify loading an actual Stage 1B / Stage 2A checkpoint works if present locally
    import os
    s2a_ckpt = "/home/marmaduke@lnn.timone.univ-mrs.fr/.gemini/antigravity-cli/brain/af445f74-336c-4a97-a3e4-efd5f560c5e9/scratch/stage2a_runs/seeg_fast16_linear_y_dual_s42_ckpt.npz"
    if os.path.exists(s2a_ckpt):
        _, s2a_cfg, _, _ = load_multitask_checkpoint(s2a_ckpt)
        assert s2a_cfg.seeg_a1_lags == 0


def test_static_gain_param_parity_and_causal_a1_stem(tmp_path):
    """Verify static_gain matches dual active_total and seeg_a1_lags=6 is strictly causal + roundtrips."""
    from vbjax.app.multitask.trainer import _build_audio_ext_seq, count_trainable_params, init_unified_params

    n_r, dm, F = 8, 12, 16
    anatomy, openneuro, seeg = _make_synthetic_bundle(n_regions=n_r, epoch_steps=20, n_audio_feats=F)
    cfg_dual = MultiTaskTrainerConfig(
        d_model=dm, n_heads=2, d_k=4, n_steps=2, warmup_steps=1,
        batch_openneuro=2, batch_seeg=2, seeg_checkpoint_block=10,
        seeg_warmup_steps=4, use_tribe_features=False, include_seeg_music=True,
        w_116=0.0, w_148=0.0, w_3500=0.0, w_seeg_speech=1.0, w_seeg_music=1.0,
        precision_mode="dual", seeg_readout_mode="linear_y", eval_every=1, matmul_precision="float32",
    )
    cfg_sg = cfg_dual._replace(precision_mode="static_gain")

    for tie_beta in (False, True):
        c_d = cfg_dual._replace(tie_prec_beta=tie_beta)
        c_s = cfg_sg._replace(tie_prec_beta=tie_beta)
        pd, sd, _, _ = init_unified_params(c_d, jax.random.PRNGKey(c_d.seed), anatomy["c_anat"], anatomy["lengths"], anatomy["h_lvl"], n_audio_feats=F)
        ps, ss, _, _ = init_unified_params(c_s, jax.random.PRNGKey(c_s.seed), anatomy["c_anat"], anatomy["lengths"], anatomy["h_lvl"], n_audio_feats=F)
        cd = count_trainable_params(pd, c_anat=sd.C_anat, precision_mode=c_d.precision_mode, tie_prec_beta=tie_beta, seeg_readout_mode="linear_y")
        cs = count_trainable_params(ps, c_anat=ss.C_anat, precision_mode=c_s.precision_mode, tie_prec_beta=tie_beta, seeg_readout_mode="linear_y")
        assert cd["active_total"] == cs["active_total"]

    # Causal A1 lag-stem test (seeg_a1_lags = 6 -> 7 taps)
    cfg_stem = cfg_sg._replace(seeg_a1_lags=6)
    p_st, st_st, rep_st = train_multitask(cfg_stem, anatomy, openneuro, seeg, verbose=False)
    assert p_st.seeg.W_audio_in.shape == (F * 7, dm)
    for leaf in jax.tree_util.tree_leaves(p_st):
        assert jnp.all(jnp.isfinite(leaf))

    stim_a = jnp.asarray(seeg["speech_stim_val"])
    t0 = 10
    rng = onp.random.default_rng(88)
    stim_b_np = onp.array(stim_a, copy=True)
    stim_b_np[:, t0:, :] += rng.normal(0.0, 2.0, size=stim_b_np[:, t0:, :].shape).astype(onp.float32)
    stim_b = jnp.asarray(stim_b_np)
    a1_i = jnp.asarray([0, 1], dtype=jnp.int32)
    pfc_i = jnp.asarray([2, 3], dtype=jnp.int32)
    rule = jnp.zeros((dm,), dtype=jnp.float32).at[-1].set(1.0)
    ext_a = _build_audio_ext_seq(p_st.seeg, stim_a, n_r, a1_i, pfc_i, rule)
    ext_b = _build_audio_ext_seq(p_st.seeg, stim_b, n_r, a1_i, pfc_i, rule)
    assert float(jnp.max(jnp.abs(ext_a[:t0] - ext_b[:t0]))) == 0.0
    assert float(jnp.max(jnp.abs(ext_a[t0:] - ext_b[t0:]))) > 1e-2

    ck = str(tmp_path / "mt_sg_stem6_ckpt.npz")
    save_multitask_checkpoint(ck, p_st, cfg_stem, rep_st, static=st_st)
    p_l, cfg_l, _, _ = load_multitask_checkpoint(ck)
    assert cfg_l == cfg_stem
    onp.testing.assert_array_equal(onp.asarray(p_st.seeg.W_audio_in), onp.asarray(p_l.seeg.W_audio_in))


def test_subspace_routing_sustained_kv_conj_and_checkpoint_roundtrip(tmp_path):
    """Verify Stage 4 switches: step-0 subspace invariance, active_total, Zero-SC noise, and roundtrip."""
    from vbjax.app.multitask.bold_operator import simulate_trial_sequence_bold
    from vbjax.app.multitask.trainer import (
        _materialize_core_params,
        count_trainable_params,
        init_unified_params,
        make_core_hp,
        sample_ds000116_batch,
    )
    from vbjax.multitask_ct_mhsa import make_zero_state, rollout_multitask

    n_r, dm = 10, 16
    anatomy, openneuro, seeg = _make_synthetic_bundle(n_regions=n_r, epoch_steps=20, n_audio_feats=16)

    cfg_base = MultiTaskTrainerConfig(
        d_model=dm, n_heads=4, d_k=4, n_steps=2, warmup_steps=1,
        batch_openneuro=2, batch_seeg=2, seeg_checkpoint_block=10, seeg_warmup_steps=4,
        region_rank=4, region_basis_mode="harmonic", precision_mode="static_gain",
        bold_mode="hrf", freeze_conn_mult=True, tie_node_bias=True, tie_prec_beta=True,
        use_tribe_features=False, seeg_readout_mode="linear_y",
        eval_every=1, matmul_precision="float32",
    )
    cfg_sub = cfg_base._replace(use_subspace_routing=True)
    pb, sb, _, ml_b = init_unified_params(cfg_base, jax.random.PRNGKey(11), anatomy["c_anat"], anatomy["lengths"], anatomy["h_lvl"], n_audio_feats=16)
    ps, ss, _, ml_s = init_unified_params(cfg_sub, jax.random.PRNGKey(11), anatomy["c_anat"], anatomy["lengths"], anatomy["h_lvl"], n_audio_feats=16)
    rng_b = onp.random.default_rng(12)
    b116 = sample_ds000116_batch(rng_b, 2, dm, n_r)
    _, d_b = rollout_multitask(_materialize_core_params(pb, n_r), sb, make_zero_state(2, make_core_hp(cfg_base, n_r), ml_b), b116[0], make_core_hp(cfg_base, n_r), use_checkpoint=False)
    _, d_s = rollout_multitask(_materialize_core_params(ps, n_r), ss, make_zero_state(2, make_core_hp(cfg_sub, n_r), ml_s), b116[0], make_core_hp(cfg_sub, n_r), use_checkpoint=False)
    assert float(jnp.max(jnp.abs(d_b.y - d_s.y))) < 1e-5

    cfg_full = cfg_sub._replace(
        nr_eps_lin=0.12,
        b_node_init=-0.20,
        thal_rank=4,
        use_conj_coincidence=True,
        trainable_kv=True,
        temporal_basis_k=3,
        sustained_kv_mix=0.20,
        intrinsic_noise_std=0.05,
    )
    pf, sf, _, _ = init_unified_params(cfg_full, jax.random.PRNGKey(13), anatomy["c_anat"], anatomy["lengths"], anatomy["h_lvl"], n_audio_feats=16)
    cnt_b = count_trainable_params(pb, freeze_region_embed=True, c_anat=sb.C_anat, precision_mode="static_gain", freeze_conn_mult=True, tie_node_bias=True, tie_prec_beta=True, seeg_readout_mode="linear_y")
    cnt_f = count_trainable_params(pf, freeze_region_embed=True, c_anat=sf.C_anat, precision_mode="static_gain", freeze_conn_mult=True, tie_node_bias=True, tie_prec_beta=True, seeg_readout_mode="linear_y")
    assert cnt_f["active_total"] > cnt_b["active_total"]

    p_tr, st_tr, rep_tr = train_multitask(cfg_full, anatomy, openneuro, seeg, verbose=False)
    for leaf in jax.tree_util.tree_leaves(p_tr):
        assert jnp.all(jnp.isfinite(leaf))
    assert rep_tr["param_counts"]["active_total"] == cnt_f["active_total"]

    ck_full = str(tmp_path / "mt_stage4_full_ckpt.npz")
    save_multitask_checkpoint(ck_full, p_tr, cfg_full, rep_tr, static=st_tr)
    p_l, cfg_l, _, saved_st = load_multitask_checkpoint(ck_full)
    assert cfg_l == cfg_full
    assert "thal_basis" in saved_st and "strf_alphas" in saved_st
    assert p_l.core.W_strf is not None and p_l.core.U_thal_send is not None
    onp.testing.assert_array_equal(onp.asarray(p_tr.core.U_thal_send), onp.asarray(p_l.core.U_thal_send))
    onp.testing.assert_array_equal(onp.asarray(p_tr.core.W_strf), onp.asarray(p_l.core.W_strf))
    onp.testing.assert_array_equal(onp.asarray(p_tr.lowrank.dW_K), onp.asarray(p_l.lowrank.dW_K))

    # Zero-SC + intrinsic_noise_std > 0 must yield ~0 off-diagonal residual FC (independent parcels)
    cfg_zero = cfg_base._replace(
        connectome_mode="zero",
        intrinsic_noise_std=0.10,
        thal_rank=0,
    )
    c_z, l_z = apply_connectome_mode(anatomy["c_anat"], anatomy["lengths"], "zero", seed=42)
    pz, sz, _, ml_z = init_unified_params(cfg_zero, jax.random.PRNGKey(42), c_z, l_z, anatomy["h_lvl"], n_audio_feats=16)
    hp_z = make_core_hp(cfg_zero, n_r)
    pz_mat = _materialize_core_params(pz, n_r, freeze_conn_mult=True, tie_node_bias=True, tie_prec_beta=True)
    pz_mat = pz_mat._replace(W_sub_in_a=None) if pz_mat.W_sub_in_a is not None else pz_mat
    noise_ext = jax.random.normal(jax.random.PRNGKey(99), b116[0].shape) * 0.10
    _, d_z = rollout_multitask(pz_mat, sz, make_zero_state(2, hp_z, ml_z), b116[0] + noise_ext, hp_z, use_checkpoint=False)
    bd_z = d_z.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(d_z.y ** 2, axis=-1) + 1e-8)
    win_idx = jnp.asarray([onp.arange(12 + j * 8 + 2, 12 + j * 8 + 7) for j in range(9)])
    bt_z = jnp.swapaxes(jnp.mean(bd_z[win_idx, :, :], axis=1), 0, 1)[:, 2:]
    t_z = b116[1][:, 2:]
    bo_z = simulate_trial_sequence_bold(bt_z, jnp.stack([t_z, 1.0 - t_z], axis=-1), dt_s=0.125, tr_s=2.0, mode="hrf", n_runs=8, run_duration_s=140.0, seed=116)
    iu, ju = onp.triu_indices(n_r, k=1)
    mean_abs_fc_res = float(onp.mean(onp.abs(onp.asarray(bo_z["fc_residual"])[iu, ju])))
    assert mean_abs_fc_res < 0.25, f"Expected near-zero residual FC under Zero-SC, got {mean_abs_fc_res:.4f}"


