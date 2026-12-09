"""Self-contained CPU & GPU unit tests for the unified 4-task GPU trainer."""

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


def _make_synthetic_4task_bundle(n_regions: int = 12, epoch_steps: int = 40):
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
        "vis_extra": (1, 2),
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

    # Synthetic anonymized speech stimulus & coherent HGA response
    stim_tr = rng.normal(0.0, 1.0, size=(6, epoch_steps, 16)).astype(onp.float32)
    stim_val = rng.normal(0.0, 1.0, size=(3, epoch_steps, 16)).astype(onp.float32)
    w_proj = rng.normal(0.0, 0.3, size=(16, n_regions)).astype(onp.float32)
    hga_tr = onp.tanh(stim_tr @ w_proj).astype(onp.float32)
    hga_val = onp.tanh(stim_val @ w_proj).astype(onp.float32)

    seeg = {
        "stim_epochs_train": stim_tr,
        "hga_epochs_train": hga_tr,
        "stim_epochs_val": stim_val,
        "hga_epochs_val_train_cohort": hga_val,
        "hga_epochs_val_unseen_cohort": hga_val + rng.normal(0.0, 0.1, hga_val.shape).astype(onp.float32),
        "parcel_weight": onp.ones((n_regions,), dtype=onp.float32),
        "parcel_split_r": onp.full((n_regions,), 0.5, dtype=onp.float32),
        "parcel_covered_mask": onp.ones((n_regions,), dtype=onp.bool_),
    }
    return anatomy, openneuro, seeg


def test_unified_4task_trainer_step_and_checkpoint_roundtrip(tmp_path):
    anatomy, openneuro, seeg = _make_synthetic_4task_bundle(n_regions=12, epoch_steps=40)
    cfg = MultiTaskTrainerConfig(
        d_model=24,
        n_heads=4,
        d_k=8,
        n_steps=4,
        warmup_steps=2,
        batch_openneuro=4,
        batch_seeg=3,
        seeg_checkpoint_block=10,
        seeg_warmup_steps=5,
        eval_every=2,
        matmul_precision="float32",
    )
    params, report = train_multitask(cfg, anatomy, openneuro, seeg, verbose=False)

    for leaf in jax.tree_util.tree_leaves(params):
        assert jnp.all(jnp.isfinite(leaf))

    assert len(report["loss_trace"]) >= 2
    for row in report["loss_trace"]:
        for k in ("l116", "l148", "l3500", "lseeg", "gnorm"):
            assert onp.isfinite(row[k])
    assert set(report["final_eval"].keys()) == {
        "ds000116_test",
        "ds000148_test",
        "ds003500_test",
        "seeg_speech_val",
    }

    # Checkpoint round-trip
    ckpt_path = str(tmp_path / "mt_ckpt.npz")
    save_multitask_checkpoint(ckpt_path, params, cfg, report)
    params_loaded, cfg_loaded, rep_loaded = load_multitask_checkpoint(ckpt_path)
    assert cfg_loaded == cfg
    assert rep_loaded["max_lag"] == report["max_lag"]
    for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(params_loaded)):
        assert float(jnp.max(jnp.abs(a - b))) == 0.0
