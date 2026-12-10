"""Canonical held-out neural scores; accepts NumPy arrays and JAX arrays (also under jit).

Masks are fixed by the caller, never inferred from target/prediction values. Empty
subsets score zero. Constant signals have Pearson r=0; constant-target R² is 1
for exact predictions and 0 otherwise (the finite-score convention).
"""

from __future__ import annotations

import jax.numpy as jnp

AUDITORY_TEMPORAL_NODES = (9, 60, 40, 41, 49, 82, 97, 98)


def _divide(num, den):
    return num / jnp.where(den > 0, den, 1)


def _pearson(pred, target, axis):
    # Remove a reference sample first: a constant intercept must have exactly
    # zero variance, even when float32 reduction of many repeated values drifts.
    p = pred - jnp.expand_dims(jnp.take(pred, 0, axis=axis), axis)
    t = target - jnp.expand_dims(jnp.take(target, 0, axis=axis), axis)
    p = p - jnp.mean(p, axis=axis, keepdims=True)
    t = t - jnp.mean(t, axis=axis, keepdims=True)
    power = jnp.sum(p * p, axis=axis) * jnp.sum(t * t, axis=axis)
    # Guard before sqrt as well as division, keeping zero-signal gradients finite.
    return _divide(jnp.sum(p * t, axis=axis), jnp.sqrt(jnp.where(power > 0, power, 1)))


def score_seeg(
    pred, target, eval_mask, *, parcel_weights=None, warmup_steps=0,
    top10_indices=(), auditory_indices=AUDITORY_TEMPORAL_NODES,
):
    """Score (epoch, time, parcel) arrays on five explicitly named subsets.

    ``r`` averages temporal Pearson r over epochs, then equally over parcels.
    MSE averages squared error over epochs/time, then over masked parcels;
    ``weighted_mse`` instead normalizes parcel_weights *within each subset*.
    R² uses held-out SST about each parcel's held-out mean over epochs/time:
    ``r2_pooled`` sums parcel SSE/SST before division, ``r2_mean_parcel``
    averages individual parcel R². No fitted scale or offset is applied.
    Warmup is trimmed once, identically for predictions and targets.
    """
    pred, target = jnp.asarray(pred), jnp.asarray(target)
    mask = jnp.asarray(eval_mask, dtype=bool)
    if pred.ndim != 3 or pred.shape != target.shape or mask.shape != (pred.shape[-1],):
        raise ValueError("Expected matching (E, T, N) arrays and an (N,) eval_mask")
    if not 0 <= warmup_steps < pred.shape[1]:
        raise ValueError("warmup_steps must leave at least one time bin")
    weights = jnp.ones(mask.shape) if parcel_weights is None else jnp.asarray(parcel_weights)
    if weights.shape != mask.shape:
        raise ValueError("parcel_weights must have shape (N,)")
    # Mask before arithmetic so even NaN/Inf placeholders outside coverage cannot leak.
    p = jnp.where(mask, pred[:, warmup_steps:], 0)
    t = jnp.where(mask, target[:, warmup_steps:], 0)
    r_parcel = jnp.mean(_pearson(p, t, axis=1), axis=0)
    sse = jnp.sum((p - t) ** 2, axis=(0, 1))
    t_relative = t - t[:1, :1]
    sst = jnp.sum((t_relative - jnp.mean(t_relative, axis=(0, 1), keepdims=True)) ** 2, axis=(0, 1))
    mse = sse / (p.shape[0] * p.shape[1])
    r2 = jnp.where(sst > 0, 1 - _divide(sse, sst), (sse == 0).astype(p.dtype))
    nodes = jnp.arange(mask.size)
    top10 = jnp.isin(nodes, jnp.asarray(top10_indices, dtype=jnp.int32)) & mask
    auditory = jnp.isin(nodes, jnp.asarray(auditory_indices, dtype=jnp.int32)) & mask
    subsets = {
        "covered": mask,
        "top10": top10,
        "covered_minus_top10": mask & ~top10,
        "auditory": auditory,
        "non_auditory_anat": mask & ~auditory,
    }
    result = {}
    for name, subset in subsets.items():
        def mean(values, subset=subset):
            return _divide(jnp.sum(jnp.where(subset, values, 0)), jnp.sum(subset))
        w = jnp.where(subset, weights, 0)
        ss_e = jnp.sum(jnp.where(subset, sse, 0))
        ss_t = jnp.sum(jnp.where(subset, sst, 0))
        pooled = jnp.where(ss_t > 0, 1 - _divide(ss_e, ss_t), (ss_e == 0).astype(p.dtype))
        result[name] = {
            "r": mean(r_parcel),
            "mse": mean(mse),
            "weighted_mse": _divide(jnp.sum(w * mse), jnp.sum(w)),
            "r2_pooled": jnp.where(jnp.any(subset), pooled, 0),
            "r2_mean_parcel": mean(r2),
        }
    return result


def score_seeg_baselines(target, eval_mask, *, train_target, warmup_steps=0, **kwargs):
    """Zero and train-only per-parcel intercept baselines via exactly score_seeg.

    The intercept is estimated after the same warmup trim on the training data;
    neither baseline fits anything to the held-out target.
    """
    target, train = jnp.asarray(target), jnp.asarray(train_target)
    if train.ndim != 3 or train.shape[-1] != target.shape[-1] or not 0 <= warmup_steps < train.shape[1]:
        raise ValueError("train_target must be (E, T, N) with time bins after warmup")
    intercept = jnp.mean(train[:, warmup_steps:], axis=(0, 1))
    return {
        "zero": score_seeg(jnp.zeros_like(target), target, eval_mask, warmup_steps=warmup_steps, **kwargs),
        "train_mean": score_seeg(jnp.broadcast_to(intercept, target.shape), target, eval_mask,
                                 warmup_steps=warmup_steps, **kwargs),
    }


def compute_within_run_fc(bold_runs, *, aggregation="fisher"):
    """Correlate each (T, N) run separately, then aggregate with equal run weight.

    Accepts a (runs, T, N) array or a sequence of variable-length runs. Never
    concatenate runs: between-run/condition offsets are not FC. ``mean`` gives
    an arithmetic correlation mean, ``fisher`` averages clipped Fisher z values.
    """
    correlations = []
    for run in bold_runs:
        x = jnp.asarray(run)
        if x.ndim != 2 or x.shape[0] < 2:
            raise ValueError("Each run must be (T, N) with at least two samples")
        x = x - x[:1]
        x = x - jnp.mean(x, axis=0, keepdims=True)
        power = jnp.sum(x * x, axis=0)
        norm = jnp.sqrt(jnp.where(power > 0, power, 1))
        correlations.append(_divide(x.T @ x, norm[:, None] * norm[None, :]))
    if not correlations:
        raise ValueError("At least one run is required")
    fc = jnp.stack(correlations)
    if aggregation == "mean":
        return jnp.mean(fc, axis=0)
    if aggregation != "fisher":
        raise ValueError("aggregation must be 'fisher' or 'mean'")
    result = jnp.tanh(jnp.mean(jnp.arctanh(jnp.clip(fc, -1 + 1e-6, 1 - 1e-6)), axis=0))
    idx = jnp.arange(result.shape[0])
    return result.at[idx, idx].set(jnp.mean(fc, axis=0)[idx, idx])


def score_glm_map(pred, target):
    """Map shape, absolute error, and min_alpha ||target - alpha*pred||₂.

    Optimal scale is an unconstrained scalar with no offset fit. A sign reversal
    can have zero scale-fit residual, but remains visible in r/cosine and scale.
    """
    p, t = jnp.asarray(pred).reshape(-1), jnp.asarray(target).reshape(-1)
    if p.shape != t.shape or p.size == 0:
        raise ValueError("GLM maps must have matching nonempty shapes")
    scale = _divide(jnp.sum(p * t), jnp.sum(p * p))
    return {
        "r": _pearson(p, t, axis=0),
        "cosine": _divide(jnp.sum(p * t), jnp.linalg.norm(p) * jnp.linalg.norm(t)),
        "rmse": jnp.sqrt(jnp.mean((p - t) ** 2)),
        "optimal_scale": scale,
        "optimal_scale_residual_norm": jnp.linalg.norm(t - scale * p),
    }
