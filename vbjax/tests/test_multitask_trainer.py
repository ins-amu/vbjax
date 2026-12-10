"""Self-contained CPU & GPU unit tests for the unified 5-task trainer (OpenNeuro + 3-cond sEEG)."""

import jax
import jax.numpy as jnp
import numpy as onp

from vbjax.app.multitask.trainer import (
    MultiTaskTrainerConfig,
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
