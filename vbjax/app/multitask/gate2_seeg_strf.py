"""Gate 2 sEEG Spectro-Temporal Representation & Pulvinar Hub evaluation utilities.

Implements the calibrated Stage 4B sEEG experiment protocol on strictly causal `v4`
anonymized epochs:
  - Locked `fast16` (`use_tribe_features=False`), `linear_y` readout, `static_gain`
    precision (`b_node_init=-0.35`, `region_rank=10`, `region_basis_mode="harmonic"`),
    and Stage 1A anti-memorization controls (`freeze_conn_mult=True`,
    `tie_node_bias=True`, `tie_prec_beta=True`).
  - Decoupled Speech-only (`w_seeg_speech=1.0, w_seeg_music=0.0, include_seeg_music=False`)
    and Music-only (`w_seeg_speech=0.0, w_seeg_music=1.0, include_seeg_music=True`) configs.
  - Exact checkpoint rollout preserving `W_K`, `W_V`, `thal_basis`, and `strf_alphas`.
  - Train-only `y_only` L2 ridge (`C_ridge=100.0`) and native `W_seeg_y @ y + b` readouts.
  - Stage 2C-matched `EpochRidge` strictly causal 500 ms TRF (`lags 0..20`, `dt=25 ms`)
    and Residual-to-TRF analyses (Stage 2C residual ridge + direct residual + 2-predictor ridge).
  - Seed-level paired Student-t 95% CIs (`df = N - 1`) and 2000-replicate paired epoch
    bootstrap 95% CIs on 3-seed mean predictions.
"""

from __future__ import annotations

import functools
import hashlib
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as la
from scipy import stats

from vbjax.app.multitask.scoring import (
    AUDITORY_TEMPORAL_NODES,
    score_seeg,
    score_seeg_baselines,
)
from vbjax.app.multitask.trainer import (
    A1_NODES,
    PFC_NODES,
    MultiTaskTrainerConfig,
    UnifiedParams,
    _build_audio_ext_seq,
    _make_task_banks,
    _materialize_core_params,
    _predict_seeg_hga,
    apply_connectome_mode,
    count_trainable_params,
    init_unified_params,
    load_multitask_checkpoint,
    make_core_hp,
)
from vbjax.multitask_ct_mhsa import (
    MultiTaskCTMHSAHyperparameters,
    MultiTaskParams,
    MultiTaskStatic,
    init_multitask_ct_mhsa,
    make_zero_state,
    rollout_multitask,
)

WARMUP_STEPS = 20  # 20 * 25 ms = 500 ms at 40 Hz
SEEDS: Tuple[int, ...] = (42, 43, 44)
SUBSETS: Tuple[str, ...] = (
    "covered",
    "top10",
    "covered_minus_top10",
    "auditory",
    "non_auditory_anat",
)
METRICS: Tuple[str, ...] = ("r", "mse", "weighted_mse", "r2_pooled", "r2_mean_parcel")
BOOT_METRICS: Tuple[str, ...] = ("r", "mse", "weighted_mse", "r2_pooled")

ALPHAS = np.logspace(-6, 4, 11)
NFOLD = 5
TRF_TAPS_500MS = list(range(21))  # lags 0..20 inclusive -> 0..500 ms at dt=25 ms

GATE2_BASELINE_ARMS: Dict[str, Dict[str, Any]] = {
    "v4_static_gain_tied": {
        "trainable_kv": False,
        "temporal_basis_k": 0,
        "nr_eps_lin": 0.0,
        "thal_rank": 0,
    },
}

GATE2_CANDIDATE_ARMS: Dict[str, Dict[str, Any]] = {
    "v4_trainable_kv": {
        "trainable_kv": True,
        "temporal_basis_k": 0,
        "nr_eps_lin": 0.0,
        "thal_rank": 0,
    },
    "v4_tbasis4": {
        "trainable_kv": False,
        "temporal_basis_k": 4,
        "nr_eps_lin": 0.0,
        "thal_rank": 0,
    },
    "v4_trainable_kv_tbasis4": {
        "trainable_kv": True,
        "temporal_basis_k": 4,
        "nr_eps_lin": 0.0,
        "thal_rank": 0,
    },
    "v4_trainable_kv_tbasis4_pulv16": {
        "trainable_kv": True,
        "temporal_basis_k": 4,
        "nr_eps_lin": 0.12,
        "thal_rank": 16,
    },
}

GATE2_ALL_ARMS: Dict[str, Dict[str, Any]] = {
    **GATE2_BASELINE_ARMS,
    **GATE2_CANDIDATE_ARMS,
}

PRIVACY_FORBIDDEN_PATTERNS: Tuple[str, ...] = (
    r"(?i)\bsub-[a-z0-9]+",
    r"(?i)\b(?:subject|patient|channel)[_-]?\d+",
    r"/mnt/",
    r"/home/",
    r"(?i)\.(?:edf|vhdr|eeg)\b",
    r"(?i)lnn\.timone",
    r"(?i)@lnn\.",
)


def to_plain(x: Any) -> Any:
    """Recursively convert NumPy/JAX containers and scalars into plain Python types."""
    if isinstance(x, dict):
        return {k: to_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_plain(v) for v in x]
    if isinstance(x, (np.ndarray, jax.Array)):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def sha256_file(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_privacy_patterns(text: str) -> List[str]:
    """Return any forbidden privacy patterns detected in serialized text."""
    return [pat for pat in PRIVACY_FORBIDDEN_PATTERNS if re.search(pat, text)]


def make_gate2_config(
    arm_name: str,
    cond: str,
    *,
    seed: int = 42,
    n_steps: int = 400,
    lr_max: float = 3.5e-3,
    batch_seeg: int = 4,
    eval_every: int = 100,
    matmul_precision: str = "tensorfloat32",
) -> MultiTaskTrainerConfig:
    """Build Stage 4B calibrated decoupled sEEG config matching Stage 2C protocol."""
    if arm_name not in GATE2_ALL_ARMS:
        raise ValueError(f"Unknown Gate 2 arm {arm_name!r}; expected one of {sorted(GATE2_ALL_ARMS)}")
    if cond not in ("speech", "music"):
        raise ValueError(f"Unknown sEEG condition {cond!r}; expected 'speech' or 'music'")

    arm_spec = GATE2_ALL_ARMS[arm_name]
    is_speech = cond == "speech"
    return MultiTaskTrainerConfig(
        d_model=64,
        n_heads=8,
        d_k=16,
        dt_ms=25.0,
        v_c=3.0,
        coupling_g=0.85,
        tau_adapt_ms=150.0,
        use_error_port=True,
        precision_mode="static_gain",
        shared_kv_basis=True,
        tie_regions=True,
        region_rank=10,
        region_basis_mode="harmonic",
        basis_l2=1e-3,
        connectome_mode="real",
        supervise_openneuro_brain=True,
        holdout_neural_tasks=(),
        use_tribe_features=False,
        include_seeg_music=(not is_speech),
        n_steps=int(n_steps),
        lr_max=float(lr_max),
        lr_min=float(lr_max) * 0.1,
        warmup_steps=25,
        weight_decay=1e-4,
        clip_norm=1.5,
        matmul_precision=matmul_precision,
        seed=int(seed),
        balanced_grad=True,
        w_116=0.0,
        w_148=0.0,
        w_3500=0.0,
        w_stopsignal=0.0,
        w_4302=0.0,
        w_taskswitch=0.0,
        w_dts=0.0,
        w_bart=0.0,
        w_212=0.0,
        w_seeg_speech=1.0 if is_speech else 0.0,
        w_seeg_music=0.0 if is_speech else 1.0,
        w_lex_pred=0.0,
        w_music_pred=0.0,
        batch_openneuro=12,
        batch_seeg=int(batch_seeg),
        batch_4302=4,
        avh_epoch_steps=100,
        seeg_checkpoint_block=20,
        seeg_warmup_steps=WARMUP_STEPS,
        eval_every=int(eval_every),
        bold_mode="instant",
        freeze_conn_mult=True,
        tie_node_bias=True,
        tie_prec_beta=True,
        supervise_d3500_conj_feat=False,
        seeg_readout_mode="linear_y",
        p300_window_mode="legacy_early",
        seeg_a1_lags=0,
        nr_eps_lin=float(arm_spec["nr_eps_lin"]),
        b_node_init=-0.35,
        thal_rank=int(arm_spec["thal_rank"]),
        thal_scale=0.35,
        use_conj_coincidence=False,
        trainable_kv=bool(arm_spec["trainable_kv"]),
        temporal_basis_k=int(arm_spec["temporal_basis_k"]),
        use_subspace_routing=False,
        sustained_kv_mix=0.0,
        intrinsic_noise_std=0.0,
    )


def gate2_cli_flags(
    cfg: MultiTaskTrainerConfig,
    *,
    openneuro_npz: str,
    seeg_npz: str,
    out_dir: str,
    run_name: str,
) -> List[str]:
    """Convert a Gate 2 `MultiTaskTrainerConfig` into exact `run_train.py` CLI flags."""
    flags = [
        "--openneuro-npz", openneuro_npz,
        "--seeg-npz", seeg_npz,
        "--out-dir", out_dir,
        "--run-name", run_name,
        "--d-model", str(cfg.d_model),
        "--n-heads", str(cfg.n_heads),
        "--n-steps", str(cfg.n_steps),
        "--lr-max", str(cfg.lr_max),
        "--batch-seeg", str(cfg.batch_seeg),
        "--w-116", "0",
        "--w-148", "0",
        "--w-3500", "0",
        "--w-stopsignal", "0",
        "--w-4302", "0",
        "--w-taskswitch", "0",
        "--w-dts", "0",
        "--w-bart", "0",
        "--w-212", "0",
        "--w-seeg-speech", str(cfg.w_seeg_speech),
        "--w-seeg-music", str(cfg.w_seeg_music),
        "--region-rank", str(cfg.region_rank),
        "--region-basis-mode", str(cfg.region_basis_mode),
        "--connectome-mode", str(cfg.connectome_mode),
        "--precision-mode", str(cfg.precision_mode),
        "--seeg-readout-mode", str(cfg.seeg_readout_mode),
        "--b-node-init", str(cfg.b_node_init),
        "--nr-eps-lin", str(cfg.nr_eps_lin),
        "--thal-rank", str(cfg.thal_rank),
        "--thal-scale", str(cfg.thal_scale),
        "--temporal-basis-k", str(cfg.temporal_basis_k),
        "--precision", str(cfg.matmul_precision),
        "--seed", str(cfg.seed),
    ]
    if not cfg.use_tribe_features:
        flags.append("--no-tribe")
    if cfg.freeze_conn_mult:
        flags.append("--freeze-conn-mult")
    if cfg.tie_node_bias:
        flags.append("--tie-node-bias")
    if cfg.tie_prec_beta:
        flags.append("--tie-prec-beta")
    if cfg.trainable_kv:
        flags.append("--trainable-kv")
    return flags


def compute_arm_param_counts(
    cfg: MultiTaskTrainerConfig,
    anatomy: Dict[str, Any],
    *,
    n_audio_feats: int = 16,
) -> Dict[str, int]:
    """Compute exact parameter counts via `count_trainable_params`, plus `circuit_active_total`."""
    params, static, _, _ = init_unified_params(
        cfg,
        jax.random.PRNGKey(cfg.seed),
        anatomy["c_anat"],
        anatomy["lengths"],
        anatomy["h_lvl"],
        n_audio_feats=n_audio_feats,
    )
    counts = count_trainable_params(
        params,
        freeze_region_embed=(cfg.region_basis_mode == "harmonic"),
        c_anat=static.C_anat,
        precision_mode=cfg.precision_mode,
        freeze_conn_mult=cfg.freeze_conn_mult,
        tie_node_bias=cfg.tie_node_bias,
        tie_prec_beta=cfg.tie_prec_beta,
        seeg_readout_mode=cfg.seeg_readout_mode,
    )
    seeg_active = int(counts["seeg_monitor"]) - (1 if cfg.seeg_readout_mode == "linear_y" else 0)
    counts["seeg_monitor_active"] = seeg_active
    counts["circuit_active_total"] = int(counts["active_total"]) - seeg_active
    return counts


def predict_y_only_native(seeg_p: Any, y_etnd: np.ndarray, readout_mode: str) -> np.ndarray:
    """Compute Stage 2C's gate-independent native readout (`W_seeg_y @ y + seeg_bias`)."""
    bias = np.asarray(seeg_p.seeg_bias, dtype=np.float32)[None, None, :]
    if readout_mode == "linear_y" and seeg_p.W_seeg_y is not None:
        w_y = np.asarray(seeg_p.W_seeg_y, dtype=np.float32)
        return np.einsum("etnd,nd->etn", y_etnd, w_y) + bias
    scale = np.asarray(seeg_p.seeg_scale, dtype=np.float32)[None, None, :]
    ymix = float(seeg_p.seeg_y_mix)
    return scale * (ymix * y_etnd[..., 0]) + bias


def fit_y_only_ridge(
    train_y: np.ndarray,
    train_hga: np.ndarray,
    val_y: np.ndarray,
    eval_mask: np.ndarray,
    *,
    c_ridge: float = 100.0,
    warmup_steps: int = WARMUP_STEPS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit per-parcel L2 ridge (`C_ridge`) from `train_y` to `train_hga` and predict on `val_y`.

    Fits strictly on training epochs (`train_y[:, warmup_steps:]`, `train_hga[:, warmup_steps:]`)
    with unpenalized centered intercept and zero validation data access. Uncovered parcels
    remain strictly zero.
    """
    mask = np.asarray(eval_mask, dtype=bool)
    e_tr, t_tr, n_reg, d_model = train_y.shape
    e_va, t_va, n_va, d_va = val_y.shape
    if n_reg != mask.size or n_va != n_reg or d_va != d_model:
        raise ValueError("Mismatched shapes across train_y, val_y, and eval_mask")
    if train_hga.shape != (e_tr, t_tr, n_reg):
        raise ValueError("train_hga shape mismatch")
    if not 0 <= warmup_steps < t_tr:
        raise ValueError("warmup_steps must leave at least one training time step")

    pred_val = np.zeros((e_va, t_va, n_reg), dtype=np.float32)
    coefs = np.zeros((n_reg, d_model), dtype=np.float64)
    intercepts = np.zeros((n_reg,), dtype=np.float64)
    reg_eye = float(c_ridge) * np.eye(d_model, dtype=np.float64)

    for p in np.flatnonzero(mask):
        x_tr = np.asarray(train_y[:, warmup_steps:, p, :], dtype=np.float64).reshape(-1, d_model)
        y_tr = np.asarray(train_hga[:, warmup_steps:, p], dtype=np.float64).reshape(-1)
        mx = x_tr.mean(axis=0)
        my = float(y_tr.mean())
        xc = x_tr - mx
        yc = y_tr - my
        w = la.solve(xc.T @ xc + reg_eye, xc.T @ yc, assume_a="pos", check_finite=False)
        b = my - float(mx @ w)
        coefs[p] = w
        intercepts[p] = b
        x_va = np.asarray(val_y[:, :, p, :], dtype=np.float64)
        pred_val[:, :, p] = (x_va @ w + b).astype(np.float32)

    return pred_val, coefs, intercepts


def lagged_causal(x: np.ndarray, taps: Sequence[int]) -> np.ndarray:
    """Stack causal/shifted taps within each epoch independently (zero-padded across boundaries)."""
    out = []
    for k in taps:
        z = np.zeros_like(x)
        if k == 0:
            z[:] = x
        elif k > 0:
            z[:, k:] = x[:, :-k]
        else:
            z[:, :k] = x[:, -k:]
        out.append(z)
    return np.concatenate(out, axis=-1)


def interleaved_folds(indices: np.ndarray, nfold: int = NFOLD) -> List[np.ndarray]:
    """Balanced deterministic interleaved epoch CV folds."""
    return [indices[i::nfold] for i in range(nfold)]


class EpochRidge:
    """Stage 0C/2C float64 epoch sufficient-statistics ridge regression with inner CV."""

    def __init__(self, x: np.ndarray, y: np.ndarray, alphas: np.ndarray = ALPHAS, nfold: int = NFOLD):
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        self.alphas = np.asarray(alphas, dtype=np.float64)
        self.nfold = int(nfold)
        self.xx = self.x.transpose(0, 2, 1) @ self.x
        self.xy = self.x.transpose(0, 2, 1) @ self.y
        self.sx = self.x.sum(1)
        self.sy = self.y.sum(1)
        self.yy = np.einsum("etn,etn->en", self.y, self.y)
        self.nt = self.x.shape[1]
        self.ids = np.arange(self.x.shape[0])

    def solution(self, ids: np.ndarray, alpha=None):
        n = len(ids) * self.nt
        mx, my = self.sx[ids].sum(0) / n, self.sy[ids].sum(0) / n
        cxx = self.xx[ids].sum(0) - n * np.outer(mx, mx)
        cxy = self.xy[ids].sum(0) - n * np.outer(mx, my)
        sd = np.sqrt(np.maximum(np.diag(cxx) / n, 1e-12))
        eig, vec = la.eigh(cxx / sd[:, None] / sd[None, :], check_finite=False)
        rhs = vec.T @ (cxy / sd[:, None])
        aa = self.alphas if alpha is None else np.atleast_1d(alpha)
        coef = (
            np.einsum(
                "fk,akn->afn",
                vec,
                rhs[None] / (np.maximum(eig, 0)[None, :, None] + n * aa[:, None, None]),
                optimize=True,
            )
            / sd[None, :, None]
        )
        bias = my[None] - np.einsum("f,afn->an", mx, coef)
        return coef, bias

    def select(self, ids: np.ndarray) -> np.ndarray:
        loss = np.zeros((len(self.alphas), self.y.shape[-1]))
        for held in interleaved_folds(ids, self.nfold):
            if len(held) == 0:
                continue
            fit = np.setdiff1d(ids, held)
            b, a = self.solution(fit)
            loss += (
                np.einsum("afn,fg,agn->an", b, self.xx[held].sum(0), b, optimize=True)
                + 2 * np.einsum("an,f,afn->an", a, self.sx[held].sum(0), b)
                + len(held) * self.nt * a * a
                - 2 * np.einsum("afn,fn->an", b, self.xy[held].sum(0))
                - 2 * a * self.sy[held].sum(0)[None]
                + self.yy[held].sum(0)[None]
            )
        return self.alphas[np.argmin(loss, axis=0)]

    def fit(self, ids: Optional[np.ndarray] = None):
        ids = self.ids if ids is None else ids
        alpha = self.select(ids)
        b, a = self.solution(ids)
        ai = np.searchsorted(self.alphas, alpha)
        target = np.arange(self.y.shape[-1])
        return b[ai, :, target].T, a[ai, target], alpha


def ridge_predict_seeg(
    xtr: np.ndarray,
    xval: np.ndarray,
    ytr: np.ndarray,
    mask: np.ndarray,
    *,
    warmup_steps: int = WARMUP_STEPS,
    oof: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """Exact Stage 0C/2C per-parcel or shared-design EpochRidge prediction + optional nested OOF."""
    mask_b = np.asarray(mask, dtype=bool)
    local = xtr.ndim == 4
    pred = np.zeros((xval.shape[0], xval.shape[1], ytr.shape[2]), np.float32)
    oo = np.zeros_like(ytr) if oof else None
    chosen: List[float] = []
    groups = list(np.flatnonzero(mask_b)) if local else [None]
    for p in groups:
        xt = xtr[:, warmup_steps:, p] if local else xtr[:, warmup_steps:]
        xv = xval[:, :, p] if local else xval
        yt = ytr[:, warmup_steps:, p : p + 1] if local else ytr[:, warmup_steps:]
        rr = EpochRidge(xt, yt)
        b, a, alpha = rr.fit()
        pv = xv @ b + a
        if local:
            pred[..., p] = pv[..., 0]
        else:
            pred[:] = pv
        chosen.extend(alpha.tolist() if local else alpha[mask_b].tolist())
        if oof and oo is not None:
            for held in interleaved_folds(rr.ids):
                if len(held) == 0:
                    continue
                fit = np.setdiff1d(rr.ids, held)
                bh, ah, _ = rr.fit(fit)
                yh = rr.x[held] @ bh + ah
                if local:
                    oo[held, warmup_steps:, p] = yh[..., 0]
                else:
                    oo[held, warmup_steps:] = yh
        del rr
    meta = {
        "alpha_counts_covered": {str(a): chosen.count(a) for a in ALPHAS},
        "alpha_lower_boundary_count": chosen.count(ALPHAS[0]),
        "alpha_upper_boundary_count": chosen.count(ALPHAS[-1]),
        "fit_scope": "train_epochs_only",
        "alpha_selection": "independent_per_target_parcel",
        "design": "per_parcel" if local else "shared",
    }
    return pred, oo, meta


def make_seeg_scorer(
    eval_mask: np.ndarray,
    parcel_weights: np.ndarray,
    top10_indices: np.ndarray,
    *,
    warmup_steps: int = WARMUP_STEPS,
):
    """Return a JIT-compiled canonical `score_seeg` callable for fixed masks."""
    mask_j = jnp.asarray(eval_mask, dtype=bool)
    weights_j = jnp.asarray(parcel_weights, dtype=jnp.float32)
    top_j = jnp.asarray(top10_indices, dtype=jnp.int32)

    @jax.jit
    def score(pred: jax.Array, target: jax.Array):
        return score_seeg(
            pred,
            target,
            mask_j,
            parcel_weights=weights_j,
            warmup_steps=warmup_steps,
            top10_indices=top_j,
            auditory_indices=AUDITORY_TEMPORAL_NODES,
        )

    return score


def score_both_cohorts(
    pred: np.ndarray,
    y_unseen: np.ndarray,
    y_traincohort: np.ndarray,
    score_fn,
) -> Dict[str, Any]:
    """Score predictions against both unseen-cohort and train-cohort validation targets."""
    u = to_plain(score_fn(pred, y_unseen))
    t = to_plain(score_fn(pred, y_traincohort))
    return {
        "unseencohort": u,
        "traincohort": t,
        "traincohort_minus_unseen_r": {s: float(t[s]["r"] - u[s]["r"]) for s in SUBSETS},
    }


def paired_epoch_bootstrap_ci(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    target: np.ndarray,
    score_fn,
    *,
    nboot: int = 2000,
    seed: int = 20261210,
) -> Dict[str, Any]:
    """Paired epoch block-bootstrap 95% CI of `score(pred_b) - score(pred_a)`."""
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, len(target), (nboot, len(target)), dtype=np.int32)

    @jax.jit
    def calc(a, b, t, ii):
        def one(ix):
            sa, sb = score_fn(a[ix], t[ix]), score_fn(b[ix], t[ix])
            return jnp.stack([sb[s][m] - sa[s][m] for s in SUBSETS for m in BOOT_METRICS])

        return jax.lax.map(one, ii)

    vals = np.asarray(calc(jnp.asarray(pred_a), jnp.asarray(pred_b), jnp.asarray(target), jnp.asarray(ids)))
    pt_a, pt_b = to_plain(score_fn(pred_a, target)), to_plain(score_fn(pred_b, target))
    lo, hi = np.quantile(vals, [0.025, 0.975], axis=0).reshape(2, len(SUBSETS), len(BOOT_METRICS))
    out: Dict[str, Any] = {}
    for i, s in enumerate(SUBSETS):
        out[s] = {}
        for j, m in enumerate(BOOT_METRICS):
            out[s][m] = {
                "delta": float(pt_b[s][m] - pt_a[s][m]),
                "ci95": [float(lo[i, j]), float(hi[i, j])],
            }
    return out


def paired_seed_mean_bootstrap_ci(
    preds_a: Sequence[np.ndarray],
    preds_b: Sequence[np.ndarray],
    target: np.ndarray,
    score_fn,
    *,
    nboot: int = 2000,
    seed: int = 20261210,
) -> Dict[str, Any]:
    """Paired epoch block-bootstrap 95% CI of mean-across-seeds score delta."""
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, len(target), (nboot, len(target)), dtype=np.int32)
    pa = jnp.stack([jnp.asarray(x) for x in preds_a], axis=0)
    pb = jnp.stack([jnp.asarray(x) for x in preds_b], axis=0)
    tt = jnp.asarray(target)

    @jax.jit
    def calc(a_k, b_k, t, ii):
        def one(ix):
            def one_seed(ab):
                ak, bk = ab
                sa, sb = score_fn(ak[ix], t[ix]), score_fn(bk[ix], t[ix])
                return jnp.stack([sb[s][m] - sa[s][m] for s in SUBSETS for m in BOOT_METRICS])

            return jnp.mean(jax.lax.map(one_seed, (a_k, b_k)), axis=0)

        return jax.lax.map(one, ii)

    vals = np.asarray(calc(pa, pb, tt, jnp.asarray(ids)))
    lo, hi = np.quantile(vals, [0.025, 0.975], axis=0).reshape(2, len(SUBSETS), len(BOOT_METRICS))
    pt_diffs = []
    for x, y in zip(preds_a, preds_b):
        sa, sb = to_plain(score_fn(x, target)), to_plain(score_fn(y, target))
        pt_diffs.append([sb[s][m] - sa[s][m] for s in SUBSETS for m in BOOT_METRICS])
    pt_mean = np.mean(pt_diffs, axis=0).reshape(len(SUBSETS), len(BOOT_METRICS))
    out: Dict[str, Any] = {}
    for i, s in enumerate(SUBSETS):
        out[s] = {}
        for j, m in enumerate(BOOT_METRICS):
            out[s][m] = {
                "mean_delta": float(pt_mean[i, j]),
                "ci95": [float(lo[i, j]), float(hi[i, j])],
            }
    return out


def summarize_seeds(entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize mean, sample SD, min, max, and per-seed values over cohorts/subsets/metrics."""
    out: Dict[str, Any] = {}
    for cohort in ("unseencohort", "traincohort"):
        out[cohort] = {}
        for s in SUBSETS:
            out[cohort][s] = {}
            for m in METRICS:
                vals = np.array([e[cohort][s][m] for e in entries], dtype=np.float64)
                out[cohort][s][m] = {
                    "mean": float(vals.mean()),
                    "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                    "per_seed": [float(v) for v in vals],
                }
    return out


def paired_seed_t_ci95_from_vectors(
    vals_b: Sequence[float],
    vals_a: Sequence[float],
    *,
    lower_is_better: bool = False,
) -> Dict[str, Any]:
    """Exact paired Student-t 95% CI (`df = N - 1`) for `vals_b - vals_a` across seeds."""
    vb = np.asarray(vals_b, dtype=np.float64)
    va = np.asarray(vals_a, dtype=np.float64)
    if vb.shape != va.shape or vb.ndim != 1 or vb.size < 2:
        raise ValueError("Paired seed Student-t CI requires matching 1D arrays with N >= 2")
    diffs = vb - va
    n = int(diffs.size)
    mean_d = float(diffs.mean())
    sd_d = float(diffs.std(ddof=1))
    se_d = sd_d / float(np.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    half = t_crit * se_d
    better = (diffs < 0.0) if lower_is_better else (diffs > 0.0)
    return {
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "se_diff": se_d,
        "df": n - 1,
        "t_crit": t_crit,
        "seed_paired_t_ci95": [float(mean_d - half), float(mean_d + half)],
        "per_seed_diff": [float(v) for v in diffs],
        "n_seeds_improved": int(np.sum(better)),
        "n_seeds": n,
    }


def summarize_paired_seed_diffs(
    entries_b: Sequence[Dict[str, Any]],
    entries_a: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute paired seed diffs and exact Student-t 95% CIs (`df = N - 1`) over all subsets/metrics."""
    out: Dict[str, Any] = {}
    for cohort in ("unseencohort", "traincohort"):
        out[cohort] = {}
        for s in SUBSETS:
            out[cohort][s] = {}
            for m in METRICS:
                vb = [eb[cohort][s][m] for eb in entries_b]
                va = [ea[cohort][s][m] for ea in entries_a]
                out[cohort][s][m] = paired_seed_t_ci95_from_vectors(
                    vb, va, lower_is_better=(m in ("mse", "weighted_mse"))
                )
    return out


def summarize_seed_vs_scalar_baseline(
    entries_b: Sequence[Dict[str, Any]],
    baseline_scores: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute paired seed diffs and `df=N-1` t-CIs against a fixed baseline (`trf500ms_fast16`)."""
    out: Dict[str, Any] = {}
    for cohort in ("unseencohort", "traincohort"):
        out[cohort] = {}
        for s in SUBSETS:
            out[cohort][s] = {}
            for m in METRICS:
                vb = [eb[cohort][s][m] for eb in entries_b]
                va = [baseline_scores[cohort][s][m]] * len(vb)
                out[cohort][s][m] = paired_seed_t_ci95_from_vectors(
                    vb, va, lower_is_better=(m in ("mse", "weighted_mse"))
                )
    return out


def residual_to_trf_analysis(
    *,
    train_native: np.ndarray,
    val_native: np.ndarray,
    train_y: np.ndarray,
    val_y: np.ndarray,
    trf_oof_pred: np.ndarray,
    trf_val_pred: np.ndarray,
    y_train: np.ndarray,
    y_val_unseen: np.ndarray,
    eval_mask: np.ndarray,
    score_fn,
    trf_base_unseen: Optional[Dict[str, Any]] = None,
    warmup_steps: int = WARMUP_STEPS,
    nboot: int = 2000,
    boot_seed: int = 20261210,
) -> Dict[str, Any]:
    """Run complete Residual-to-TRF analysis matching Stage 2C + explicit 2-predictor ridge.

    Returns:
      - `native_hga` & `signed_y`: exact Stage 2C `EpochRidge` residual fit on
        `rtrain = y_train - trf_oof_pred`, evaluated against `rtrue = y_val_unseen - trf_val_pred`
        and combined as `trf_val_pred + pred_resid`.
      - `direct_native_vs_residual`: direct zero-refit score of `val_native` against `rtrue`.
      - `two_predictor_ridge`: strictly train-fit `EpochRidge` on `[trf_oof_pred, train_native]`
        vs `[trf_oof_pred]` alone, reporting deltas vs both recalibrated 1-predictor TRF and raw TRF.
    """
    mask = np.asarray(eval_mask, dtype=bool)
    if trf_base_unseen is None:
        trf_base_unseen = to_plain(score_fn(trf_val_pred, y_val_unseen))

    rtrain = y_train - trf_oof_pred
    rtrue = y_val_unseen - trf_val_pred

    # 1. Stage 2C canonical residual ridge on `native_hga` and `signed_y`
    feats = {
        "native_hga": (train_native[..., None], val_native[..., None]),
        "signed_y": (train_y, val_y),
    }
    out: Dict[str, Any] = {}
    for fname, (xt, xv) in feats.items():
        pr, _, rmeta = ridge_predict_seeg(xt, xv, rtrain, mask, warmup_steps=warmup_steps, oof=False)
        combined = trf_val_pred + pr
        comb_sc = to_plain(score_fn(combined, y_val_unseen))
        res_sc = to_plain(score_fn(pr, rtrue))
        delta_sc = {
            s: {m: float(comb_sc[s][m] - trf_base_unseen[s][m]) for m in BOOT_METRICS}
            for s in SUBSETS
        }
        b_ci = paired_epoch_bootstrap_ci(
            trf_val_pred, combined, y_val_unseen, score_fn, nboot=nboot, seed=boot_seed
        )
        out[fname] = {
            "fit": rmeta,
            "residual_scores": res_sc,
            "combined_scores": comb_sc,
            "delta_vs_trf": delta_sc,
            "delta_paired_epoch_bootstrap95": {
                s: {m: b_ci[s][m]["ci95"] for m in BOOT_METRICS} for s in SUBSETS
            },
        }

    # 2. Direct zero-refit native CT-MHSA vs TRF residual (y_true - y_hat_trf)
    out["direct_native_vs_residual"] = to_plain(score_fn(val_native, rtrue))

    # 3. 2-predictor ridge [trf_oof, train_native] vs 1-predictor [trf_oof] (fit on train epochs ONLY)
    x_1_tr = trf_oof_pred[..., None]
    x_1_va = trf_val_pred[..., None]
    pred_1, _, meta_1 = ridge_predict_seeg(x_1_tr, x_1_va, y_train, mask, warmup_steps=warmup_steps, oof=False)

    x_2_tr = np.stack([trf_oof_pred, train_native], axis=-1)
    x_2_va = np.stack([trf_val_pred, val_native], axis=-1)
    pred_2, _, meta_2 = ridge_predict_seeg(x_2_tr, x_2_va, y_train, mask, warmup_steps=warmup_steps, oof=False)

    sc_1 = to_plain(score_fn(pred_1, y_val_unseen))
    sc_2 = to_plain(score_fn(pred_2, y_val_unseen))
    ci_2_vs_raw = paired_epoch_bootstrap_ci(
        trf_val_pred, pred_2, y_val_unseen, score_fn, nboot=nboot, seed=boot_seed
    )
    ci_2_vs_1 = paired_epoch_bootstrap_ci(
        pred_1, pred_2, y_val_unseen, score_fn, nboot=nboot, seed=boot_seed
    )
    out["two_predictor_ridge"] = {
        "fit_1pred": meta_1,
        "fit_2pred": meta_2,
        "trf_1pred_recal_scores": sc_1,
        "two_pred_scores": sc_2,
        "delta_vs_trf_raw": {
            s: {m: float(sc_2[s][m] - trf_base_unseen[s][m]) for m in BOOT_METRICS}
            for s in SUBSETS
        },
        "delta_vs_trf_1pred_recal": {
            s: {m: float(sc_2[s][m] - sc_1[s][m]) for m in BOOT_METRICS}
            for s in SUBSETS
        },
        "delta_vs_trf_raw_boot95": {
            s: {m: ci_2_vs_raw[s][m]["ci95"] for m in BOOT_METRICS} for s in SUBSETS
        },
        "delta_vs_trf_1pred_recal_boot95": {
            s: {m: ci_2_vs_1[s][m]["ci95"] for m in BOOT_METRICS} for s in SUBSETS
        },
    }
    return out


@functools.lru_cache(maxsize=16)
def _compiled_rollout_fn(
    hp: MultiTaskCTMHSAHyperparameters,
    max_lag: int,
    n_regions: int,
    readout_mode: str,
    matmul_precision: str,
):
    a1_idx = jnp.asarray([i for i in A1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    pfc_idx = jnp.asarray([i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)], dtype=jnp.int32)

    @jax.jit
    def run_batch(core, static, seeg_p, rule, stim_b: jax.Array):
        ext = _build_audio_ext_seq(seeg_p, stim_b, n_regions, a1_idx, pfc_idx, rule)
        with jax.default_matmul_precision(matmul_precision):
            _, d = rollout_multitask(
                core, static, make_zero_state(stim_b.shape[0], hp, max_lag), ext, hp, use_checkpoint=False
            )
        native = _predict_seeg_hga(seeg_p, d.hga_dendritic, d.y, readout_mode)
        return tuple(jnp.swapaxes(v, 0, 1) for v in (d.y, d.hga_dendritic, native))

    return run_batch


def rollout_seeg_params(
    params: UnifiedParams,
    static_saved: Dict[str, jax.Array],
    cfg: MultiTaskTrainerConfig,
    cond: str,
    stim_train: np.ndarray,
    stim_val: np.ndarray,
    anatomy: Dict[str, Any],
    *,
    batch_size: int = 8,
) -> Dict[str, np.ndarray]:
    """Roll out a trained sEEG model on train and val stimuli, preserving all static tensors."""
    n_regions = int(anatomy["c_anat"].shape[0])
    cu, lu = apply_connectome_mode(
        anatomy["c_anat"], anatomy["lengths"], cfg.connectome_mode, seed=cfg.seed
    )
    hp = make_core_hp(cfg, n_regions=n_regions)
    thal_basis = static_saved.get("thal_basis", None)
    _, static, ml = init_multitask_ct_mhsa(
        hp,
        jax.random.PRNGKey(cfg.seed),
        cu,
        lu,
        hierarchy_levels=anatomy["h_lvl"],
        thal_basis=thal_basis,
    )
    static = static._replace(
        W_K=static_saved["W_K"],
        W_V=static_saved["W_V"],
        thal_basis=static_saved.get("thal_basis", static.thal_basis),
        strf_alphas=static_saved.get("strf_alphas", static.strf_alphas),
    )
    core = _materialize_core_params(
        params,
        n_regions,
        freeze_region_embed=(cfg.region_basis_mode == "harmonic"),
        freeze_conn_mult=cfg.freeze_conn_mult,
        tie_node_bias=cfg.tie_node_bias,
        tie_prec_beta=cfg.tie_prec_beta,
    )
    rule = jnp.asarray(_make_task_banks(hp.d_model)[3][3 if cond == "speech" else 4])
    nf = 32 if cfg.use_tribe_features else 16
    run_batch = _compiled_rollout_fn(
        hp, ml, n_regions, cfg.seeg_readout_mode, cfg.matmul_precision
    )

    def eval_split(stim_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        s_in = stim_arr[..., :nf].astype(np.float32)
        ys, hgas, nats = [], [], []
        bs = max(1, int(batch_size))
        for start in range(0, len(s_in), bs):
            chunk = s_in[start : start + bs]
            actual = len(chunk)
            if actual < bs:
                pad = np.repeat(chunk[:1], bs - actual, axis=0)
                chunk = np.concatenate([chunk, pad], axis=0)
            y_b, hga_b, nat_b = run_batch(core, static, params.seeg, rule, jnp.asarray(chunk))
            ys.append(np.asarray(y_b, dtype=np.float32)[:actual])
            hgas.append(np.asarray(hga_b, dtype=np.float32)[:actual])
            nats.append(np.asarray(nat_b, dtype=np.float32)[:actual])
        return np.concatenate(ys, axis=0), np.concatenate(hgas, axis=0), np.concatenate(nats, axis=0)

    train_y, train_hga, train_native = eval_split(stim_train)
    val_y, val_hga, val_native = eval_split(stim_val)
    return {
        "feature_count": np.array(nf, dtype=np.int32),
        "d_model": np.array(hp.d_model, dtype=np.int32),
        "train_y": train_y,
        "train_hga": train_hga,
        "train_native": train_native,
        "train_y_only_native": predict_y_only_native(params.seeg, train_y, cfg.seeg_readout_mode),
        "val_y": val_y,
        "val_hga": val_hga,
        "val_native": val_native,
        "val_y_only_native": predict_y_only_native(params.seeg, val_y, cfg.seeg_readout_mode),
    }


def rollout_seeg_checkpoint(
    ckpt_path: str | Path,
    cond: str,
    data: Dict[str, np.ndarray],
    anatomy: Dict[str, Any],
    *,
    batch_size: int = 8,
    clear_cache: bool = False,
) -> Tuple[Dict[str, np.ndarray], MultiTaskTrainerConfig, Dict[str, Any]]:
    """Load checkpoint and roll out `cond` train/val stimuli cleanly."""
    params, cfg, report, static_saved = load_multitask_checkpoint(str(ckpt_path))
    roll = rollout_seeg_params(
        params,
        static_saved,
        cfg,
        cond,
        data[f"{cond}_stim_train"],
        data[f"{cond}_stim_val"],
        anatomy,
        batch_size=batch_size,
    )
    if clear_cache:
        jax.clear_caches()
    return roll, cfg, report
