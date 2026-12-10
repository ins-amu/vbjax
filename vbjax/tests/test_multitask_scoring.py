"""Adversarial tests for canonical fixed-mask, within-run neural scoring."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vbjax.app.multitask.scoring import (
    compute_within_run_fc,
    score_glm_map,
    score_seeg,
    score_seeg_baselines,
)


def test_compute_within_run_fc_rejects_between_run_offset_confound():
    rng = np.random.default_rng(42)
    runs = rng.normal(size=(4, 10000, 3)).astype(np.float32)
    runs += np.array([-30, -10, 10, 30], dtype=np.float32)[:, None, None]
    pooled = np.corrcoef(runs.reshape(-1, 3), rowvar=False)
    assert pooled[0, 1] > 0.99
    for aggregation in ("mean", "fisher"):
        fc = compute_within_run_fc(runs, aggregation=aggregation)
        assert abs(float(fc[0, 1])) < 0.02
        np.testing.assert_allclose(fc, compute_within_run_fc(runs - runs.mean(axis=1, keepdims=True),
                                                          aggregation=aggregation), atol=1e-6)
    # Variable-length sequences are runs too, not one pooled time series.
    assert compute_within_run_fc([runs[0, :20], runs[1, :30]]).shape == (3, 3)


def test_score_glm_map_sign_offset_and_scale_errors():
    target = np.array([-2, -1, 0, 1, 2], dtype=np.float32)
    exact = score_glm_map(target, target)
    flipped = score_glm_map(-target, target)
    shifted = score_glm_map(target + 4, target)
    scaled = score_glm_map(3 * target, target)
    assert float(exact["r"]) == pytest.approx(1)
    assert float(exact["rmse"]) == 0
    assert float(flipped["r"]) == pytest.approx(-1)
    assert float(flipped["cosine"]) == pytest.approx(-1)
    assert float(flipped["optimal_scale"]) == pytest.approx(-1)
    assert float(shifted["r"]) == pytest.approx(1)
    assert float(shifted["cosine"]) < 0.5
    assert float(shifted["rmse"]) == pytest.approx(4)
    assert float(shifted["optimal_scale_residual_norm"]) > 1
    assert float(scaled["r"]) == pytest.approx(1)
    assert float(scaled["rmse"]) > 1
    assert float(scaled["optimal_scale"]) == pytest.approx(1 / 3)
    assert float(scaled["optimal_scale_residual_norm"]) < 1e-6


def _assert_scores_equal(a, b):
    for subset in a:
        for metric in a[subset]:
            np.testing.assert_allclose(a[subset][metric], b[subset][metric], atol=1e-7)


def test_score_seeg_fixed_mask_ignores_zero_missing_and_arbitrary_uncovered_parcels():
    rng = np.random.default_rng(4)
    target = rng.normal(size=(3, 12, 6)).astype(np.float32)
    pred = target + rng.normal(size=target.shape).astype(np.float32)
    mask = np.array([True, True, False, True, False, False])
    kwargs: dict[str, Any] = {"parcel_weights": np.array([1, 2, 1e6, 3, 1e6, 1e6]),
                              "top10_indices": (0, 2), "auditory_indices": (1, 2)}
    scores = score_seeg(pred, target, mask, **kwargs)
    for replacement in (0, 1e9, np.nan):
        p, t = pred.copy(), target.copy()
        p[..., ~mask], t[..., ~mask] = replacement, -replacement
        _assert_scores_equal(scores, score_seeg(p, t, mask, **kwargs))
    error = ((pred - target) ** 2).mean(axis=(0, 1))
    assert float(scores["covered"]["mse"]) == pytest.approx(error[mask].mean())
    assert float(scores["covered"]["weighted_mse"]) == pytest.approx(np.average(error[mask], weights=[1, 2, 3]))
    assert float(scores["top10"]["mse"]) == pytest.approx(error[0])
    assert float(scores["covered_minus_top10"]["mse"]) == pytest.approx(error[[1, 3]].mean())
    assert float(scores["auditory"]["mse"]) == pytest.approx(error[1])
    assert float(scores["non_auditory_anat"]["mse"]) == pytest.approx(error[[0, 3]].mean())
    # Same function accepts device arrays and a dynamic mask under jit.
    compiled = jax.jit(lambda p, t, m: score_seeg(p, t, m, **kwargs))
    _assert_scores_equal(scores, compiled(jnp.asarray(pred), jnp.asarray(target), jnp.asarray(mask)))


def test_score_seeg_epoch_mean_r_and_heldout_r2_definitions():
    target = np.array([[[0, 0], [1, 10], [2, 20]],
                       [[10, 0], [11, 10], [12, 20]]], dtype=np.float32)
    pred = target.copy()
    pred[1, :, 0] = target[1, ::-1, 0]  # epoch r values +1, -1 -> mean zero
    pred[..., 1] += 3
    scores = score_seeg(pred, target, np.ones(2, bool))
    assert float(scores["top10"]["r"]) == 0  # empty subset convention
    first = score_seeg(pred, target, np.array([True, False]))
    assert float(first["covered"]["r"]) == pytest.approx(0, abs=1e-6)
    sse = ((target - pred) ** 2).sum(axis=(0, 1))
    sst = ((target - target.mean(axis=(0, 1))) ** 2).sum(axis=(0, 1))
    assert float(scores["covered"]["r2_pooled"]) == pytest.approx(1 - sse.sum() / sst.sum())
    assert float(scores["covered"]["r2_mean_parcel"]) == pytest.approx((1 - sse / sst).mean())


def test_score_seeg_delayed_impulse_warmup_is_identical_for_models_and_baselines():
    target = np.zeros((2, 8, 2), dtype=np.float32)
    target[:, 1, :] = 100  # excluded transient
    target[:, 4, :] = 1  # retained delayed impulse
    pred = np.zeros_like(target)
    pred[:, 2, :] = -999  # excluded model transient
    mask = np.ones(2, bool)
    kwargs: dict[str, Any] = {"top10_indices": (0,), "auditory_indices": (1,)}
    full = score_seeg(pred, target, mask, warmup_steps=3, **kwargs)
    trimmed = score_seeg(pred[:, 3:], target[:, 3:], mask, **kwargs)
    _assert_scores_equal(full, trimmed)
    assert float(full["covered"]["mse"]) == pytest.approx(1 / 5)
    baselines = score_seeg_baselines(target, mask, train_target=target, warmup_steps=3, **kwargs)
    trimmed_baselines = score_seeg_baselines(target[:, 3:], mask, train_target=target[:, 3:], **kwargs)
    for baseline in baselines:
        _assert_scores_equal(baselines[baseline], trimmed_baselines[baseline])
    _assert_scores_equal(full, baselines["zero"])


def test_score_seeg_zero_and_train_intercept_baseline_sanity():
    rng = np.random.default_rng(9)
    train = rng.normal(size=(10, 100, 4)).astype(np.float32) + 2
    target = rng.normal(size=(3, 100, 4)).astype(np.float32) + 2
    baselines = score_seeg_baselines(target, np.ones(4, bool), train_target=train)
    for subset in ("covered", "non_auditory_anat"):
        assert float(baselines["zero"][subset]["r"]) == 0
        assert float(baselines["zero"][subset]["r2_pooled"]) <= 0
        assert float(baselines["zero"][subset]["r2_mean_parcel"]) <= 0
        assert float(baselines["train_mean"][subset]["r"]) == 0
        assert float(baselines["train_mean"][subset]["mse"]) < float(baselines["zero"][subset]["mse"])
    intercept = jnp.broadcast_to(jnp.mean(jnp.asarray(train), axis=(0, 1)), target.shape)
    _assert_scores_equal(baselines["train_mean"], score_seeg(intercept, target, np.ones(4, bool)))


def test_score_seeg_empty_masks_and_constant_targets_are_finite():
    constant = np.full((2, 5, 3), 2.345, dtype=np.float32)
    scores = score_seeg(constant, constant, np.zeros(3, bool))
    assert all(float(v) == 0 for subset in scores.values() for v in subset.values())
    scores = score_seeg(constant, constant, np.ones(3, bool))
    assert float(scores["covered"]["r"]) == 0
    assert float(scores["covered"]["r2_pooled"]) == 1
    zero_scores = score_seeg(np.zeros_like(constant), constant, np.ones(3, bool))
    assert float(zero_scores["covered"]["r2_pooled"]) == 0
    assert float(zero_scores["covered"]["r2_mean_parcel"]) == 0
    with pytest.raises(ValueError, match="warmup"):
        score_seeg(constant, constant, np.ones(3, bool), warmup_steps=5)


@pytest.mark.parametrize("constant", [0.0, 2.345])
def test_compute_within_run_fc_constant_parcels_have_finite_gradients(constant):
    runs = jnp.full((2, 8, 3), constant)
    scores = compute_within_run_fc(runs)
    np.testing.assert_array_equal(scores, np.zeros((3, 3)))
    grad = jax.grad(lambda x: jnp.sum(compute_within_run_fc(x)))(runs)
    assert bool(jnp.all(jnp.isfinite(grad)))
