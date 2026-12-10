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
    n_deltas = sum(int(x.size) for k, x in params_by_mode["zero"].lowrank._asdict().items() if k != "region_embed")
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

