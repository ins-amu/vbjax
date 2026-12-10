"""Unified multi-task GPU trainer for vbjax.multitask_ct_mhsa on Schaefer-100.

Trains ONE shared-weight `MultiTaskCTMHSA` whole-brain circuit jointly across:
  1. OpenNeuro ds000116 (Visual Oddball: Behavior + fMRI GLM + 34-ch EEG P300 + FC)
     - Shortcut-free: equal 1.0x target/standard gain and randomized identity per sequence.
  2. OpenNeuro ds000148 (Figural 2-Back w/ 1-Back Lures: Behavior + fMRI GLM + FC)
  3. OpenNeuro ds003500 (Visual Search: Behavior + fMRI GLM + FC)
     - Shortcut-free: all array/conjunction distractor competition enters V1 only.
  4. Anonymized 3-condition sEEG HGA (`speech`, `music`, `rest`) at 40 Hz (`dt = 25 ms`)
     with 32-dim multi-timescale audio features (16 fast cochlear/onset/timing + 16 TRIBE v2).

Supports:
- Shared-microcircuit parameter tying (`tie_regions=True` -> ~56K core params vs ~2.99M untied)
- Supervised vs. behavior-only (`supervise_openneuro_brain=False`) emergent neural alignment
- Connectome controls (`connectome_mode="real" | "zero" | "shuffled"`)
- Self-contained checkpoint serialization (including frozen `static.W_K` and `static.W_V`)
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as onp

from vbjax.multitask_ct_mhsa import (
    MultiTaskCTMHSAHyperparameters,
    MultiTaskParams,
    MultiTaskStatic,
    init_multitask_ct_mhsa,
    make_zero_state,
    normalize_connectome,
    rollout_multitask,
)


class MultiTaskTrainerConfig(NamedTuple):
    # Core architecture
    d_model: int = 64
    n_heads: int = 8
    d_k: int = 16
    dt_ms: float = 25.0
    v_c: float = 3.0
    coupling_g: float = 0.85
    tau_adapt_ms: float = 150.0
    use_error_port: bool = True
    precision_mode: str = "dual"
    shared_kv_basis: bool = True
    tie_regions: bool = True
    region_rank: int = 0           # 0 -> pure tied/untied; >0 -> W_base + A(N,R) @ dW(R,...)
    region_basis_mode: str = "free"  # "free" | "harmonic" (frozen SC Laplacian) | "harmonic_learn"
    basis_l2: float = 1e-3         # gentle L2 regularization on regional specialization basis
    connectome_mode: str = "real"  # "real" | "zero" | "shuffled"
    # Supervision & task switches
    supervise_openneuro_brain: bool = True
    use_tribe_features: bool = True
    include_seeg_music: bool = True
    # Optimization
    n_steps: int = 500
    lr_max: float = 3.5e-3
    lr_min: float = 3.5e-4
    warmup_steps: int = 25
    weight_decay: float = 1e-4
    clip_norm: float = 1.5
    matmul_precision: str = "tensorfloat32"
    seed: int = 42
    # Multi-task balancing & batching
    balanced_grad: bool = True
    w_116: float = 1.0
    w_148: float = 1.0
    w_3500: float = 1.0
    w_seeg_speech: float = 1.0
    w_seeg_music: float = 1.0
    w_lex_pred: float = 0.0        # auxiliary causal pre-word next-word prediction from associative cortex
    w_music_pred: float = 0.0      # auxiliary causal +500 ms harmonic chroma prediction from associative cortex
    batch_openneuro: int = 12
    batch_seeg: int = 8
    seeg_checkpoint_block: int = 20
    seeg_warmup_steps: int = 20
    eval_every: int = 100


class SeegMonitorParams(NamedTuple):
    W_audio_in: jax.Array    # (F_audio, d_model) shared across speech & music into A1
    seeg_scale: jax.Array    # (N,) per-parcel HGA gain
    seeg_bias: jax.Array     # (N,) per-parcel HGA offset
    seeg_y_mix: jax.Array    # () scalar mixing weight on y[..., 0]


class LowRankRegionParams(NamedTuple):
    region_embed: jax.Array   # (N, R) shared regional loading matrix
    dW_Q: jax.Array           # (R, H, d_model, d_k)
    dW_Y: jax.Array           # (R, H, d_k, d_model)
    dW_E: jax.Array           # (R, H, d_k, d_model)
    dW_gate_ret: jax.Array    # (R, H, d_model)
    db_gate_ret: jax.Array    # (R, H)
    dW_gate_err: jax.Array    # (R, H, d_model)
    db_gate_err: jax.Array    # (R, H)
    dW_loc: jax.Array         # (R, d_model, d_model)


class PredictiveHeadParams(NamedTuple):
    W_lex_pred: jax.Array     # (d_model, 16) associative cortex -> upcoming word static wte PCs
    b_lex_pred: jax.Array     # (16,)
    W_music_pred: jax.Array   # (d_model, 12) associative cortex -> +500 ms music chromagram
    b_music_pred: jax.Array   # (12,)


class UnifiedParams(NamedTuple):
    core: MultiTaskParams
    seeg: SeegMonitorParams
    lowrank: Optional[LowRankRegionParams] = None
    pred_head: Optional[PredictiveHeadParams] = None


# Anatomically pinned bilateral Schaefer-100 (17-Network) ROI groups
V1_NODES = (2, 53, 0, 50)
A1_NODES = (9, 60)
AUDITORY_TEMPORAL_NODES = (9, 60, 40, 41, 49, 82, 97, 98)
ASSOC_PRED_NODES = (40, 41, 49, 82, 97, 98, 31, 32, 80, 81)
PFC_NODES = (31, 32, 80, 81)
M1_NODES = (7, 8, 56, 57)

T_CUE, T_TRIAL, T_ON, N_TRIALS = 12, 8, 3, 9
T_SEQ_OPEN = T_CUE + N_TRIALS * T_TRIAL  # 84 steps


def load_schaefer100_anatomy(schaefer_npz: str) -> Dict[str, Any]:
    """Load Schaefer-100 HCP connectome, Yeo-17 hierarchy levels, and parcel centroids."""
    d = onp.load(schaefer_npz, allow_pickle=False)
    sc_raw = d["sc_raw"].astype(onp.float32)
    lengths = d["lengths"].astype(onp.float32)
    ras_17 = d["ras_17"].astype(onp.float32)
    labels = [str(x) for x in d["labels_17"]]
    c_anat = normalize_connectome(sc_raw, log_transform=True)

    h_lvl = onp.full((100,), 0.55, dtype=onp.float32)
    for i, lab in enumerate(labels):
        if any(k in lab for k in ("VisCent", "VisPeri", "SomMotA", "SomMotB")):
            h_lvl[i] = 0.05
        elif any(k in lab for k in ("ContA", "ContB", "ContC", "Default", "Limbic", "TempPar")):
            h_lvl[i] = 0.95
    return {
        "c_anat": c_anat,
        "lengths": jnp.asarray(lengths, dtype=jnp.float32),
        "ras_17": ras_17,
        "labels": labels,
        "h_lvl": jnp.asarray(h_lvl, dtype=jnp.float32),
    }


def apply_connectome_mode(
    c_anat: jax.Array, lengths: jax.Array, mode: str, seed: int = 0
) -> Tuple[jax.Array, jax.Array]:
    """Return real, zeroed, or symmetric-shuffled connectome for structural control experiments."""
    if mode == "real":
        return c_anat, lengths
    if mode == "zero":
        return jnp.zeros_like(c_anat), jnp.zeros_like(lengths)
    if mode == "shuffled":
        rng = onp.random.default_rng(seed + 999)
        n = c_anat.shape[0]
        iu, ju = onp.triu_indices(n, k=1)
        c_np = onp.asarray(c_anat, dtype=onp.float32)
        l_np = onp.asarray(lengths, dtype=onp.float32)
        perm = rng.permutation(len(iu))
        c_sh = onp.zeros_like(c_np)
        l_sh = onp.zeros_like(l_np)
        c_sh[iu, ju] = c_sh[ju, iu] = c_np[iu, ju][perm]
        l_sh[iu, ju] = l_sh[ju, iu] = l_np[iu, ju][perm]
        rho = float(onp.max(onp.abs(onp.linalg.eigvals(c_sh))))
        c_sh = c_sh / (rho + 1e-8)
        return jnp.asarray(c_sh, dtype=jnp.float32), jnp.asarray(l_sh, dtype=jnp.float32)
    raise ValueError(f"Unknown connectome_mode={mode!r}")


def build_dipole_eeg_leadfield(ras_17: onp.ndarray, eeg_xyz: onp.ndarray) -> jax.Array:
    """Build average-referenced spherical radial dipole leadfield `(n_ch, N)` in MNI mm."""
    head_center = onp.array([0.0, -18.0, 12.0], dtype=onp.float32)
    ori = ras_17 - head_center[None, :]
    ori = ori / (onp.linalg.norm(ori, axis=-1, keepdims=True) + 1e-6)
    diff = eeg_xyz[:, None, :] - ras_17[None, :, :]
    r2 = onp.sum(diff ** 2, axis=-1) + 15.0 ** 2
    L = onp.sum(diff * ori[None, :, :], axis=-1) / (r2 ** 1.5)
    L = L - L.mean(axis=0, keepdims=True)
    L = L / (onp.std(L) + 1e-8)
    return jnp.asarray(L, dtype=jnp.float32)


def make_core_hp(cfg: MultiTaskTrainerConfig, n_regions: int = 100) -> MultiTaskCTMHSAHyperparameters:
    if cfg.n_heads == 4:
        taus = (50.0, 200.0, 800.0, 3200.0)
        etas = (0.30, 0.28, 0.24, 0.14)
    elif cfg.n_heads == 8:
        taus = (50.0, 120.0, 250.0, 500.0, 1000.0, 1800.0, 3200.0, 6000.0)
        etas = (0.32, 0.30, 0.28, 0.25, 0.22, 0.18, 0.14, 0.10)
    else:
        taus = tuple(float(x) for x in onp.geomspace(50.0, 6000.0, cfg.n_heads))
        etas = tuple(float(x) for x in onp.linspace(0.32, 0.10, cfg.n_heads))
    return MultiTaskCTMHSAHyperparameters(
        n_regions=n_regions,
        n_heads=cfg.n_heads,
        d_k=cfg.d_k,
        d_model=cfg.d_model,
        dt_ms=cfg.dt_ms,
        v_c=cfg.v_c,
        coupling_g=cfg.coupling_g,
        tau_adapt_ms=cfg.tau_adapt_ms,
        base_taus_ms=taus,
        write_etas=etas,
        use_error_port=cfg.use_error_port,
        precision_mode=cfg.precision_mode,
        shared_kv_basis=cfg.shared_kv_basis,
    )


def compute_connectome_harmonics(c_mat: jax.Array, rank: int) -> jax.Array:
    """Compute the `rank` smoothest non-trivial eigenvectors of the normalized SC Laplacian.

    Uses `L_sym = I - D^{-1/2} C D^{-1/2}` on the active connectome `c_mat` (so real SC yields
    anatomical connectome harmonics while shuffled SC yields random graph modes). Returns
    `(N, rank)` float32 scaled by `sqrt(N / rank)` so mean per-region row norm is 1.0
    (matching unconstrained `free` initialization across all ranks).
    """
    c_np = onp.asarray(c_mat, dtype=onp.float64)
    n = c_np.shape[0]
    r = int(rank)
    if r <= 0:
        return jnp.zeros((n, 0), dtype=jnp.float32)
    c_sym = 0.5 * (c_np + c_np.T) * (1.0 - onp.eye(n, dtype=onp.float64))
    if float(onp.max(onp.abs(c_sym))) < 1e-8:
        return jnp.zeros((n, r), dtype=jnp.float32)
    deg = onp.sum(onp.maximum(c_sym, 0.0), axis=1)
    inv_sqrt_d = onp.where(deg > 1e-8, 1.0 / onp.sqrt(onp.maximum(deg, 1e-8)), 0.0)
    lap = onp.eye(n, dtype=onp.float64) - (inv_sqrt_d[:, None] * c_sym * inv_sqrt_d[None, :])
    lap = 0.5 * (lap + lap.T)
    _, evecs = onp.linalg.eigh(lap)
    # Skip mode 0 (trivial constant/degree eigenmode captured by W_base)
    max_avail = min(r, max(n - 1, 0))
    basis = onp.zeros((n, r), dtype=onp.float64)
    if max_avail > 0:
        modes = evecs[:, 1 : 1 + max_avail].copy()
        # Deterministic sign convention per eigenvector
        for j in range(max_avail):
            idx_max = int(onp.argmax(onp.abs(modes[:, j])))
            if modes[idx_max, j] < 0.0:
                modes[:, j] = -modes[:, j]
        basis[:, :max_avail] = modes * onp.sqrt(float(n) / float(r))
    return jnp.asarray(basis, dtype=jnp.float32)


def _materialize_core_params(
    up: UnifiedParams, n_regions: int, freeze_region_embed: bool = False
) -> MultiTaskParams:
    """Materialize `(N, ...)` microcircuit weights from tied, low-rank, or untied params."""
    core = up.core
    lr = up.lowrank
    embed = None if lr is None else (jax.lax.stop_gradient(lr.region_embed) if freeze_region_embed else lr.region_embed)

    def _expand(base: jax.Array, delta: Optional[jax.Array] = None) -> jax.Array:
        out = jnp.broadcast_to(base, (n_regions,) + base.shape[1:]) if (base.ndim >= 2 and base.shape[0] == 1) else base
        if embed is not None and delta is not None:
            # embed: (N, R), delta: (R, ...) -> (N, ...)
            out = out + jnp.tensordot(embed, delta, axes=([1], [0]))
        return out

    return core._replace(
        W_Q=_expand(core.W_Q, None if lr is None else lr.dW_Q),
        W_Y=_expand(core.W_Y, None if lr is None else lr.dW_Y),
        W_E=_expand(core.W_E, None if lr is None else lr.dW_E),
        W_gate_ret=_expand(core.W_gate_ret, None if lr is None else lr.dW_gate_ret),
        b_gate_ret=_expand(core.b_gate_ret, None if lr is None else lr.db_gate_ret),
        W_gate_err=_expand(core.W_gate_err, None if lr is None else lr.dW_gate_err),
        b_gate_err=_expand(core.b_gate_err, None if lr is None else lr.db_gate_err),
        W_loc=_expand(core.W_loc, None if lr is None else lr.dW_loc),
    )


def init_unified_params(
    cfg: MultiTaskTrainerConfig,
    key: jax.Array,
    c_anat: jax.Array,
    lengths: jax.Array,
    h_lvl: jax.Array,
    n_audio_feats: int = 32,
    music_pred_dim: int = 12,
) -> Tuple[UnifiedParams, MultiTaskStatic, MultiTaskCTMHSAHyperparameters, int]:
    n_regions = int(c_anat.shape[0])
    c_use, l_use = apply_connectome_mode(c_anat, lengths, cfg.connectome_mode, seed=cfg.seed)
    hp = make_core_hp(cfg, n_regions=n_regions)
    k_core, k_aud, k_lr, k_pr = jax.random.split(key, 4)
    core_p, static, max_lag = init_multitask_ct_mhsa(
        hp, k_core, c_use, l_use, hierarchy_levels=h_lvl
    )
    use_base = cfg.tie_regions or (cfg.region_rank > 0)
    if use_base:
        core_p = core_p._replace(
            W_Q=core_p.W_Q[:1],
            W_Y=core_p.W_Y[:1],
            W_E=core_p.W_E[:1],
            W_gate_ret=core_p.W_gate_ret[:1],
            b_gate_ret=core_p.b_gate_ret[:1],
            W_gate_err=core_p.W_gate_err[:1],
            b_gate_err=core_p.b_gate_err[:1],
            W_loc=core_p.W_loc[:1],
        )

    lowrank_p: Optional[LowRankRegionParams] = None
    if cfg.region_rank > 0:
        R = int(cfg.region_rank)
        h, dk, dm = hp.n_heads, hp.d_k, hp.d_model
        ks = jax.random.split(k_lr, 9)
        # Regional loading matrix A (N, R): free (hierarchy-seeded) or SC Laplacian harmonics
        if cfg.region_basis_mode in ("harmonic", "harmonic_learn"):
            embed = compute_connectome_harmonics(c_use, R)
        elif cfg.region_basis_mode == "free":
            embed = jax.random.normal(ks[0], (n_regions, R)) * float(1.0 / onp.sqrt(R))
            embed = embed.at[:, 0].set(2.0 * (jnp.asarray(h_lvl, dtype=jnp.float32) - 0.5))
        else:
            raise ValueError(f"Unknown region_basis_mode={cfg.region_basis_mode!r}")
        s_qk = 0.08 * float(onp.sqrt(2.0 / (dm + dk)))
        s_out = 0.08 * float(onp.sqrt(2.0 / (h * dk + dm)))
        s_gate = 0.08 * float(1.0 / onp.sqrt(dm))
        s_loc = 0.08 * float(1.0 / onp.sqrt(dm))
        lowrank_p = LowRankRegionParams(
            region_embed=embed,
            dW_Q=jax.random.normal(ks[1], (R, h, dm, dk)) * s_qk,
            dW_Y=jax.random.normal(ks[2], (R, h, dk, dm)) * s_out,
            dW_E=jax.random.normal(ks[3], (R, h, dk, dm)) * (0.5 * s_out),
            dW_gate_ret=jax.random.normal(ks[4], (R, h, dm)) * s_gate,
            db_gate_ret=jnp.zeros((R, h), dtype=jnp.float32),
            dW_gate_err=jax.random.normal(ks[5], (R, h, dm)) * s_gate,
            db_gate_err=jnp.zeros((R, h), dtype=jnp.float32),
            dW_loc=jax.random.normal(ks[6], (R, dm, dm)) * s_loc,
        )

    seeg_p = SeegMonitorParams(
        W_audio_in=jax.random.normal(k_aud, (n_audio_feats, cfg.d_model))
        * float(0.6 / onp.sqrt(n_audio_feats)),
        seeg_scale=jnp.ones((n_regions,), dtype=jnp.float32) * 3.0,
        seeg_bias=jnp.zeros((n_regions,), dtype=jnp.float32),
        seeg_y_mix=jnp.array(0.25, dtype=jnp.float32),
    )
    pred_head_p: Optional[PredictiveHeadParams] = None
    if cfg.w_lex_pred > 0.0 or cfg.w_music_pred > 0.0:
        kp1, kp2 = jax.random.split(k_pr, 2)
        pred_head_p = PredictiveHeadParams(
            W_lex_pred=jax.random.normal(kp1, (cfg.d_model, 16)) * float(1.0 / onp.sqrt(cfg.d_model)),
            b_lex_pred=jnp.zeros((16,), dtype=jnp.float32),
            W_music_pred=jax.random.normal(kp2, (cfg.d_model, music_pred_dim)) * float(1.0 / onp.sqrt(cfg.d_model)),
            b_music_pred=jnp.zeros((music_pred_dim,), dtype=jnp.float32),
        )
    return UnifiedParams(core=core_p, seeg=seeg_p, lowrank=lowrank_p, pred_head=pred_head_p), static, hp, max_lag


def count_trainable_params(params: UnifiedParams, freeze_region_embed: bool = False) -> Dict[str, int]:
    n_core = int(sum(int(x.size) for x in jax.tree_util.tree_leaves(params.core)))
    n_seeg = int(sum(int(x.size) for x in jax.tree_util.tree_leaves(params.seeg)))
    if params.lowrank is not None:
        n_lr = int(sum(
            int(getattr(params.lowrank, k).size)
            for k in LowRankRegionParams._fields
            if not (freeze_region_embed and k == "region_embed")
        ))
    else:
        n_lr = 0
    n_pr = int(sum(int(x.size) for x in jax.tree_util.tree_leaves(params.pred_head))) if params.pred_head is not None else 0
    return {"core": n_core, "lowrank": n_lr, "seeg_monitor": n_seeg, "pred_head": n_pr, "total": n_core + n_lr + n_seeg + n_pr}


def _make_task_banks(dm: int):
    # Channel 0 strictly reserved for M1 motor readout.
    # Visual stimuli live on 2 orthogonal feature axes (color ch 1..4 x shape ch 5..8) so
    # conjunction search has true feature-sharing distractor competition in V1!
    colors = onp.zeros((4, dm), dtype=onp.float32)
    shapes = onp.zeros((4, dm), dtype=onp.float32)
    for i in range(4):
        colors[i, 1 + i] = 1.35
        shapes[i, 5 + i] = 1.35

    # 4 canonical visual items (color_i + shape_i) for oddball & 2-back
    vis = colors + shapes

    # 6 tonic PFC rule vectors (last 12 channels of d_model)
    rules = onp.zeros((6, dm), dtype=onp.float32)
    for r in range(6):
        c0 = max(10, dm - 12 + 2 * r)
        rules[r, [c0, min(c0 + 1, dm - 1)]] = 1.8
    # 0: ds000116 Oddball, 1: ds000148 2-Back, 2: ds003500 Search,
    # 3: sEEG Speech, 4: sEEG Music, 5: sEEG Rest
    return vis, colors, shapes, rules


def sample_ds000116_batch(rng: onp.random.Generator, B: int, dm: int, n_regions: int = 100):
    """Shortcut-free visual oddball: equal 1.0x gain & randomized standard identity per sequence."""
    vis, _, _, rules = _make_task_banks(dm)
    ext = onp.zeros((T_SEQ_OPEN, B, n_regions, dm), dtype=onp.float32)
    lbl = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    pfc = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]
    for b in range(B):
        for p in pfc:
            ext[:, b, p, :] += rules[0][None, :]
        std_item = int(rng.integers(0, 4))
        dev_pool = [c for c in range(4) if c != std_item]
        for j in range(N_TRIALS):
            t0 = T_CUE + j * T_TRIAL
            is_tgt = (j >= 2) and (rng.random() < 0.25)
            item = int(rng.choice(dev_pool)) if is_tgt else std_item
            if is_tgt:
                lbl[b, j] = 1.0
            for vn in v1:
                ext[t0 : t0 + T_ON, b, vn, :] += vis[item][None, :]
    return jnp.asarray(ext), jnp.asarray(lbl)


def sample_ds000148_batch(rng: onp.random.Generator, B: int, dm: int, n_regions: int = 100):
    """Figural 2-Back with explicit 1-Back lures in V1."""
    vis, _, _, rules = _make_task_banks(dm)
    ext = onp.zeros((T_SEQ_OPEN, B, n_regions, dm), dtype=onp.float32)
    lbl = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    is_lure = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    pfc = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]
    for b in range(B):
        for p in pfc:
            ext[:, b, p, :] += rules[1][None, :]
        items = onp.zeros((N_TRIALS,), dtype=onp.int32)
        items[0] = int(rng.integers(0, 4))
        items[1] = int(rng.choice([c for c in range(4) if c != items[0]]))
        for j in range(2, N_TRIALS):
            u = rng.random()
            if u < 0.35:
                items[j] = items[j - 2]
                lbl[b, j] = 1.0
            elif u < 0.65 and items[j - 1] != items[j - 2]:
                items[j] = items[j - 1]
                is_lure[b, j] = 1.0
            else:
                foils = [c for c in range(4) if c not in (items[j - 2], items[j - 1])]
                items[j] = int(rng.choice(foils))
        for j in range(N_TRIALS):
            t0 = T_CUE + j * T_TRIAL
            for vn in v1:
                ext[t0 : t0 + T_ON, b, vn, :] += vis[items[j]][None, :]
    return jnp.asarray(ext), jnp.asarray(lbl), jnp.asarray(is_lure)


def sample_ds003500_batch(rng: onp.random.Generator, B: int, dm: int, n_regions: int = 100):
    """Shortcut-free Feature/Conjunction Visual Search: ALL visual array input enters V1 only!

    - Single: 1 item in V1 (either target or distractor).
    - Array: target (if present) + 2 distractor items competing inside V1.
    - Feature distractors differ in BOTH color & shape; Conjunction distractors share either
      target's color OR target's shape (genuine conjunction binding competition in V1!).
    """
    _, colors, shapes, rules = _make_task_banks(dm)
    ext = onp.zeros((T_SEQ_OPEN, B, n_regions, dm), dtype=onp.float32)
    lbl = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    is_arr = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    is_conj = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    pfc = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]

    for b in range(B):
        for p in pfc:
            ext[:, b, p, :] += rules[2][None, :]
        tc, ts = int(rng.integers(0, 4)), int(rng.integers(0, 4))
        tgt_vec = colors[tc] + shapes[ts]
        other_c = [c for c in range(4) if c != tc]
        other_s = [s for s in range(4) if s != ts]
        for vn in v1:
            ext[2 : T_CUE - 2, b, vn, :] += tgt_vec[None, :]

        for j in range(N_TRIALS):
            t0 = T_CUE + j * T_TRIAL
            arr = (b + j) % 2 == 1
            conj = ((b // 2) + j) % 2 == 1
            is_arr[b, j] = 1.0 if arr else 0.0
            is_conj[b, j] = 1.0 if conj else 0.0
            present = (j >= 2) and (rng.random() < 0.50)

            def _make_dist(is_c: bool):
                if is_c:
                    if rng.random() < 0.5:
                        return colors[tc] + shapes[int(rng.choice(other_s))]
                    return colors[int(rng.choice(other_c))] + shapes[ts]
                return colors[int(rng.choice(other_c))] + shapes[int(rng.choice(other_s))]

            if present:
                lbl[b, j] = 1.0
                v1_drive = tgt_vec.copy()
                if arr:
                    v1_drive = v1_drive + 0.45 * _make_dist(conj) + 0.45 * _make_dist(conj)
            else:
                v1_drive = _make_dist(conj)
                if arr:
                    v1_drive = v1_drive + 0.45 * _make_dist(conj) + 0.45 * _make_dist(conj)

            for vn in v1:
                ext[t0 : t0 + T_ON, b, vn, :] += v1_drive[None, :]
    return jnp.asarray(ext), jnp.asarray(lbl), jnp.asarray(is_arr), jnp.asarray(is_conj)


def _cos_sim(a: jax.Array, b: jax.Array) -> jax.Array:
    a_c = a - jnp.mean(a)
    b_c = b - jnp.mean(b)
    return jnp.sum(a_c * b_c) / (jnp.linalg.norm(a_c) * jnp.linalg.norm(b_c) + 1e-8)


def _compute_auroc_np(scores: onp.ndarray, labels: onp.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(onp.mean((diff > 0).astype(onp.float32) + 0.5 * (diff == 0).astype(onp.float32)))


def _adamw_init(params: UnifiedParams):
    return (
        jax.tree_util.tree_map(jnp.zeros_like, params),
        jax.tree_util.tree_map(jnp.zeros_like, params),
        jnp.int32(0),
    )


def _adamw_step(params, grads, opt_state, lr, clip_norm=1.5, wd=1e-4):
    m, v, step = opt_state
    step_n = step + jnp.int32(1)
    gnorm = jnp.sqrt(sum(jnp.sum(g ** 2) for g in jax.tree_util.tree_leaves(grads)) + 1e-12)
    scale = jnp.minimum(1.0, clip_norm / gnorm)
    grads_c = jax.tree_util.tree_map(lambda g: g * scale, grads)
    m_n = jax.tree_util.tree_map(lambda mi, gi: 0.9 * mi + 0.1 * gi, m, grads_c)
    v_n = jax.tree_util.tree_map(lambda vi, gi: 0.999 * vi + 0.001 * (gi ** 2), v, grads_c)
    bc1 = 1.0 - 0.9 ** step_n
    bc2 = 1.0 - 0.999 ** step_n
    p_n = jax.tree_util.tree_map(
        lambda pi, mi, vi: pi * (1.0 - lr * wd) - lr * (mi / bc1) / (jnp.sqrt(vi / bc2) + 1e-8),
        params, m_n, v_n,
    )
    return p_n, (m_n, v_n, step_n), gnorm


def _build_audio_ext_seq(
    seeg_p: SeegMonitorParams,
    stim_btf: jax.Array,
    n_regions: int,
    a1_idx: jax.Array,
    pfc_idx: jax.Array,
    cond_rule: jax.Array,
) -> jax.Array:
    stim_tbf = jnp.swapaxes(stim_btf, 0, 1)  # (T, B, F)
    aud_drive = jnp.einsum("tbf,fd->tbd", stim_tbf, seeg_p.W_audio_in)
    T, B, dm = aud_drive.shape
    ext = jnp.zeros((T, B, n_regions, dm), dtype=jnp.float32)
    ext = ext.at[:, :, a1_idx, :].add(aud_drive[:, :, None, :])
    ext = ext.at[:, :, pfc_idx, :].add(cond_rule[None, None, None, :])
    return ext


def _predictive_contrastive_loss(
    y_assoc_tbd: jax.Array,
    W: jax.Array,
    b: jax.Array,
    tgt_btd: jax.Array,
    mask_bt: jax.Array,
    w0: int,
    tau: float = 0.25,
) -> Tuple[jax.Array, jax.Array]:
    """Causal anticipatory embedding prediction loss (cosine + cross-epoch InfoNCE) from associative cortex."""
    # y_assoc_tbd: (T_v, B, d_model), tgt_btd: (B, T, D_tgt), mask_bt: (B, T)
    pred_raw = jnp.einsum("tbd,df->tbf", y_assoc_tbd, W) + b[None, None, :]
    pred_n = pred_raw / (jnp.linalg.norm(pred_raw, axis=-1, keepdims=True) + 1e-6)
    tgt_tbf = jnp.swapaxes(tgt_btd, 0, 1)[w0:]
    tgt_n = tgt_tbf / (jnp.linalg.norm(tgt_tbf, axis=-1, keepdims=True) + 1e-6)
    msk_tb = jnp.swapaxes(mask_bt, 0, 1)[w0:]
    w_sum = jnp.sum(msk_tb) + 1e-6

    pos_cos = jnp.sum(pred_n * tgt_n, axis=-1)  # (T_v, B)
    mean_cos = jnp.sum(msk_tb * pos_cos) / w_sum
    l_cos = 1.0 - mean_cos

    # Cross-epoch contrastive pool: stride-4 targets across batch -> (K, D_tgt)
    T_v, B, F = pred_n.shape
    stride = max(1, T_v // 16)
    pool_t = tgt_n[::stride]          # (S, B, F)
    pool_m = msk_tb[::stride]         # (S, B)
    pool_k = pool_t.reshape(-1, F)    # (K, F)
    pool_mk = pool_m.reshape(-1)      # (K,)

    # Similarities between every (t, b) prediction and pool targets: (T_v, B, K)
    sim_all = jnp.einsum("tbf,kf->tbk", pred_n, pool_k) / tau
    # Exclude near-identical targets (same word across adjacent frames) from negative denominator
    tgt_sim = jnp.einsum("tbf,kf->tbk", tgt_n, pool_k)
    neg_valid = (pool_mk[None, None, :] > 0.5) & (tgt_sim < 0.97)
    neg_logits = jnp.where(neg_valid, sim_all, -1e4)
    pos_logit = (pos_cos / tau)[..., None]
    denom = jax.nn.logsumexp(jnp.concatenate([pos_logit, neg_logits], axis=-1), axis=-1)
    l_nce = jnp.sum(msk_tb * (denom - pos_logit[..., 0])) / w_sum
    return 0.5 * l_cos + 0.5 * l_nce, mean_cos


def _seeg_temporal_corr_and_mse(
    pred_tbn: jax.Array,
    tgt_tbn: jax.Array,
    parcel_weight: jax.Array,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    p_c = pred_tbn - jnp.mean(pred_tbn, axis=0, keepdims=True)
    t_c = tgt_tbn - jnp.mean(tgt_tbn, axis=0, keepdims=True)
    num = jnp.sum(p_c * t_c, axis=0)
    den = jnp.sqrt(jnp.sum(p_c ** 2, axis=0) * jnp.sum(t_c ** 2, axis=0) + 1e-8)
    r_parcel = jnp.mean(num / den, axis=0)
    w_norm = parcel_weight / (jnp.sum(parcel_weight) + 1e-8)
    corr_loss = 1.0 - jnp.sum(w_norm * r_parcel)
    mse_parcel = jnp.mean((pred_tbn - tgt_tbn) ** 2, axis=(0, 1))
    mse_loss = jnp.sum(w_norm * mse_parcel)
    return corr_loss, mse_loss, r_parcel


def _compute_dynamical_summary(hga_tbn: onp.ndarray, cov_mask: onp.ndarray, dt_s: float = 0.025) -> Dict[str, float]:
    """Compute intrinsic timescale tau_1e (s) and high-frequency switching rate on (T, B, N)."""
    X = hga_tbn[:, :, cov_mask]  # (T, B, Nc)
    Xc = X - X.mean(axis=0, keepdims=True)
    var = (Xc ** 2).mean(axis=0) + 1e-8
    T = Xc.shape[0]
    max_lag = min(40, T // 3)
    acfs = []
    for lag in range(1, max_lag + 1):
        c = (Xc[:-lag] * Xc[lag:]).mean(axis=0) / var
        acfs.append(float(onp.mean(c)))
    tau_1e = float(max_lag * dt_s)
    for lag, val in enumerate(acfs, start=1):
        if val <= 1.0 / onp.e:
            tau_1e = float(lag * dt_s)
            break
    # Normalized temporal derivative energy (proxy for dynamic switching / complexity)
    diff_std = float(onp.mean(onp.std(onp.diff(Xc, axis=0), axis=0) / onp.sqrt(var)))
    return {"tau_1e_s": round(tau_1e, 4), "diff_norm_std": round(diff_std, 4)}


def _slice_stim_features(arr: onp.ndarray, use_tribe: bool) -> onp.ndarray:
    if use_tribe or arr.shape[-1] <= 16:
        return arr.astype(onp.float32)
    return arr[..., :16].astype(onp.float32)


def evaluate_multitask(
    params: UnifiedParams,
    static: MultiTaskStatic,
    hp: MultiTaskCTMHSAHyperparameters,
    max_lag: int,
    cfg: MultiTaskTrainerConfig,
    openneuro_data: Dict[str, jax.Array],
    seeg_data: Dict[str, jax.Array],
    L_eeg: jax.Array,
    eval_batches_open: Tuple[Any, Any, Any],
) -> Dict[str, Any]:
    """Evaluate ONE shared model on strictly held-out OpenNeuro + 3-condition sEEG splits."""
    n_regions = hp.n_regions
    core_mat = _materialize_core_params(params, n_regions)
    m1_idx = jnp.asarray([i for i in M1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    a1_idx = jnp.asarray([i for i in A1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    pfc_idx = jnp.asarray([i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)], dtype=jnp.int32)
    assoc_idx = jnp.asarray([i for i in ASSOC_PRED_NODES if i < n_regions] or [min(2, n_regions - 1)], dtype=jnp.int32)
    aud_temp_idx = onp.array([i for i in AUDITORY_TEMPORAL_NODES if i < n_regions], dtype=onp.int32)
    win_idx = jnp.asarray(
        [onp.arange(T_CUE + j * T_TRIAL + 2, T_CUE + j * T_TRIAL + 7) for j in range(N_TRIALS)]
    )
    triu_i, triu_j = onp.triu_indices(n_regions, k=1)
    triu_i_j, triu_j_j = jnp.asarray(triu_i, dtype=jnp.int32), jnp.asarray(triu_j, dtype=jnp.int32)
    _, _, _, rules = _make_task_banks(hp.d_model)
    rule_sp = jnp.asarray(rules[3], dtype=jnp.float32)
    rule_mu = jnp.asarray(rules[4], dtype=jnp.float32)
    rule_re = jnp.asarray(rules[5], dtype=jnp.float32)

    def _masked_mean(arr, mask):
        w = mask[..., None]
        return jnp.sum(arr * w, axis=(0, 1)) / (jnp.sum(w) + 1e-6)

    def _fc_corr(bold_tbn, emp_fc):
        X = bold_tbn.reshape(-1, n_regions)
        Xc = X - jnp.mean(X, axis=0, keepdims=True)
        Xn = Xc / (jnp.linalg.norm(Xc, axis=0, keepdims=True) + 1e-6)
        fc_sim = Xn.T @ Xn
        return _cos_sim(fc_sim[triu_i_j, triu_j_j], emp_fc[triu_i_j, triu_j_j])

    def _trial_feats(ext_b):
        st0 = make_zero_state(ext_b.shape[1], hp, max_lag)
        _, diag = rollout_multitask(core_mat, static, st0, ext_b, hp, use_checkpoint=False)
        m1 = jnp.mean(diag.y[:, :, m1_idx, 0], axis=-1)
        resp = jnp.mean(m1[win_idx, :], axis=1).T
        logits = core_mat.readout_scale * resp + core_mat.readout_bias
        bold_drive = diag.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(diag.y ** 2, axis=-1) + 1e-8)
        bold_tr = jnp.swapaxes(jnp.mean(bold_drive[win_idx, :, :], axis=1), 0, 1)
        erp_drive = diag.y[..., 0] + 0.5 * diag.hga_dendritic
        erp_tr = jnp.swapaxes(jnp.mean(erp_drive[win_idx, :, :], axis=1), 0, 1)
        return jax.nn.sigmoid(logits)[:, 2:], bold_tr[:, 2:], erp_tr[:, 2:], bold_drive[T_CUE:]

    def _eval_seeg_cond(cond: str, cond_rule: jax.Array, add_rest_noise: bool = False):
        stim_val = seeg_data[f"{cond}_stim_val"]
        ext = _build_audio_ext_seq(params.seeg, stim_val, n_regions, a1_idx, pfc_idx, cond_rule)
        if add_rest_noise:
            ext = ext + jax.random.normal(jax.random.PRNGKey(321), ext.shape) * 0.05
        st0 = make_zero_state(stim_val.shape[0], hp, max_lag)
        _, diag = rollout_multitask(core_mat, static, st0, ext, hp, use_checkpoint=False)
        w0 = cfg.seeg_warmup_steps
        raw = diag.hga_dendritic[w0:] + params.seeg.seeg_y_mix * diag.y[w0:, :, :, 0]
        pred = params.seeg.seeg_scale[None, None, :] * raw + params.seeg.seeg_bias[None, None, :]
        y_assoc = jnp.mean(diag.y[w0:, :, assoc_idx, :], axis=2)
        return pred, y_assoc

    ev116, ev148, ev3500 = eval_batches_open
    with jax.default_matmul_precision(cfg.matmul_precision):
        p1, b1, erp1, bs1 = _trial_feats(ev116[0])
        p2, b2, _, bs2 = _trial_feats(ev148[0])
        p3, b3, _, bs3 = _trial_feats(ev3500[0])
        pred_sp, y_assoc_sp = _eval_seeg_cond("speech", rule_sp)
        pred_mu, y_assoc_mu = _eval_seeg_cond("music", rule_mu) if "music_stim_val" in seeg_data else (None, None)
        pred_re, _ = _eval_seeg_cond("rest", rule_re, add_rest_noise=True) if "rest_stim_val" in seeg_data else (None, None)
        jax.block_until_ready(pred_sp)

    # OpenNeuro held-out metrics (both train and test reported explicitly for transparency!)
    t1 = ev116[1][:, 2:]
    glm1 = _masked_mean(b1, t1) - _masked_mean(b1, 1.0 - t1)
    p300_s = L_eeg @ (_masked_mean(erp1, t1) - _masked_mean(erp1, 1.0 - t1))
    m116 = {
        "beh_auroc": round(_compute_auroc_np(onp.asarray(p1), onp.asarray(t1)), 4),
        "train_glm_tgt_std_cos": round(float(_cos_sim(glm1, openneuro_data["d116_train_glm_tgt_std"])), 4),
        "test_glm_tgt_std_cos": round(float(_cos_sim(glm1, openneuro_data["d116_test_glm_tgt_std"])), 4),
        "test_p300_topo_cos": round(float(_cos_sim(p300_s, openneuro_data["d116_test_p300"])), 4),
        "test_fc_r": round(float(_fc_corr(bs1, openneuro_data["d116_test_fc"])), 4),
    }

    t2, lu2 = ev148[1][:, 2:], ev148[2][:, 2:]
    d2 = jnp.clip(1.0 - t2 - lu2, 0.0, 1.0)
    glm2_td = _masked_mean(b2, t2) - _masked_mean(b2, d2)
    glm2_ld = _masked_mean(b2, lu2) - _masked_mean(b2, d2)
    p2_np, t2_np, lu2_np = onp.asarray(p2), onp.asarray(t2), onp.asarray(lu2)
    auroc_tl = _compute_auroc_np(
        onp.concatenate([p2_np[t2_np > 0.5], p2_np[lu2_np > 0.5]]),
        onp.concatenate([onp.ones(int((t2_np > 0.5).sum())), onp.zeros(int((lu2_np > 0.5).sum()))]),
    )
    m148 = {
        "beh_auroc": round(_compute_auroc_np(p2_np, t2_np), 4),
        "beh_tgt_vs_lure_auroc": round(auroc_tl, 4),
        "test_glm_tgt_dist_cos": round(float(_cos_sim(glm2_td, openneuro_data["d148_test_glm_tgt_dist"])), 4),
        "test_glm_lure_dist_cos": round(float(_cos_sim(glm2_ld, openneuro_data["d148_test_glm_lure_dist"])), 4),
        "test_fc_r": round(float(_fc_corr(bs2, openneuro_data["d148_test_fc"])), 4),
    }

    t3, arr3, conj3 = ev3500[1][:, 2:], ev3500[2][:, 2:], ev3500[3][:, 2:]
    glm3_as = _masked_mean(b3, arr3) - _masked_mean(b3, 1.0 - arr3)
    glm3_cf = _masked_mean(b3, conj3) - _masked_mean(b3, 1.0 - conj3)
    m3500 = {
        "beh_auroc": round(_compute_auroc_np(onp.asarray(p3), onp.asarray(t3)), 4),
        "train_glm_arr_sng_cos": round(float(_cos_sim(glm3_as, openneuro_data["d3500_train_glm_arr_sng"])), 4),
        "test_glm_arr_sng_cos": round(float(_cos_sim(glm3_as, openneuro_data["d3500_test_glm_arr_sng"])), 4),
        "test_glm_conj_feat_cos": round(float(_cos_sim(glm3_cf, openneuro_data["d3500_test_glm_conj_feat"])), 4),
        "test_fc_r": round(float(_fc_corr(bs3, openneuro_data["d3500_test_fc"])), 4),
    }

    # Leak-free sEEG held-out metrics (using top10_train_idx selected strictly on train!)
    def _summarize_seeg(cond: str, pred_tbn: jax.Array):
        w0 = cfg.seeg_warmup_steps
        pw = seeg_data[f"{cond}_parcel_weight"]
        cov_eval = onp.asarray(seeg_data[f"{cond}_parcel_cov_eval"]).astype(bool)
        top10_tr = onp.asarray(seeg_data[f"{cond}_top10_train_idx"]).astype(onp.int32)
        val_ceil = onp.asarray(seeg_data[f"{cond}_parcel_val_unseen_r"])
        tgt_tr = jnp.swapaxes(seeg_data[f"{cond}_hga_val_traincohort"], 0, 1)[w0:]
        tgt_un = jnp.swapaxes(seeg_data[f"{cond}_hga_val_unseencohort"], 0, 1)[w0:]
        _, _, r_tr_p = _seeg_temporal_corr_and_mse(pred_tbn, tgt_tr, pw)
        _, mse_un, r_un_p = _seeg_temporal_corr_and_mse(pred_tbn, tgt_un, pw)
        r_tr_np, r_un_np = onp.asarray(r_tr_p), onp.asarray(r_un_p)
        aud_cov = [i for i in aud_temp_idx if cov_eval[i]]
        non_top10 = cov_eval.copy()
        non_top10[top10_tr] = False
        dyn = _compute_dynamical_summary(onp.asarray(pred_tbn), cov_eval, dt_s=cfg.dt_ms / 1000.0)
        return {
            "val_r_cov_unseen": round(float(onp.mean(r_un_np[cov_eval])), 4) if cov_eval.any() else 0.0,
            "val_r_cov_traincohort": round(float(onp.mean(r_tr_np[cov_eval])), 4) if cov_eval.any() else 0.0,
            "val_r_top10_tr_unseen": round(float(onp.mean(r_un_np[top10_tr])), 4) if len(top10_tr) else 0.0,
            "val_r_nonaud_unseen": round(float(onp.mean(r_un_np[non_top10])), 4) if non_top10.any() else 0.0,
            "val_r_aud_temp_unseen": round(float(onp.mean(r_un_np[aud_cov])), 4) if aud_cov else 0.0,
            "true_val_ceiling_top10_tr": round(float(onp.mean(val_ceil[top10_tr])), 4) if len(top10_tr) else 0.0,
            "true_val_ceiling_cov": round(float(onp.mean(val_ceil[cov_eval])), 4) if cov_eval.any() else 0.0,
            "val_mse_unseen": round(float(mse_un), 4),
            "sim_dynamics": dyn,
        }

    out: Dict[str, Any] = {
        "ds000116_test": m116,
        "ds000148_test": m148,
        "ds003500_test": m3500,
        "seeg_speech_val": _summarize_seeg("speech", pred_sp),
    }
    if params.pred_head is not None and "speech_nextword_tgt_val" in seeg_data:
        _, nw_cos = _predictive_contrastive_loss(
            y_assoc_sp, params.pred_head.W_lex_pred, params.pred_head.b_lex_pred,
            seeg_data["speech_nextword_tgt_val"], seeg_data["speech_nextword_mask_val"], cfg.seeg_warmup_steps,
        )
        out["seeg_speech_val"]["val_nextword_cos"] = round(float(nw_cos), 4)
    if pred_mu is not None:
        out["seeg_music_val"] = _summarize_seeg("music", pred_mu)
        if params.pred_head is not None and "music_nextchroma_tgt_val" in seeg_data:
            _, mc_cos = _predictive_contrastive_loss(
                y_assoc_mu, params.pred_head.W_music_pred, params.pred_head.b_music_pred,
                seeg_data["music_nextchroma_tgt_val"], seeg_data["music_nextchroma_mask_val"], cfg.seeg_warmup_steps,
            )
            out["seeg_music_val"]["val_nextchroma_cos"] = round(float(mc_cos), 4)
    if pred_re is not None:
        cov_re = onp.asarray(seeg_data["rest_parcel_cov_eval"]).astype(bool)
        w0 = cfg.seeg_warmup_steps
        emp_re = onp.asarray(jnp.swapaxes(seeg_data["rest_hga_val_unseencohort"], 0, 1)[w0:])
        out["seeg_rest_val"] = {
            "sim_dynamics": _compute_dynamical_summary(onp.asarray(pred_re), cov_re, dt_s=cfg.dt_ms / 1000.0),
            "emp_dynamics": _compute_dynamical_summary(emp_re, cov_re, dt_s=cfg.dt_ms / 1000.0),
        }
    return out


def train_multitask(
    cfg: MultiTaskTrainerConfig,
    anatomy: Dict[str, Any],
    openneuro_npz: Dict[str, onp.ndarray],
    seeg_npz: Dict[str, onp.ndarray],
    verbose: bool = True,
) -> Tuple[UnifiedParams, MultiTaskStatic, Dict[str, Any]]:
    """Run unified multi-task GPU training and return `(params, static, report)`."""
    t_start = time.perf_counter()
    c_anat = anatomy["c_anat"]
    lengths = anatomy["lengths"]
    h_lvl = anatomy["h_lvl"]
    ras_17 = anatomy["ras_17"]
    n_regions = int(c_anat.shape[0])

    open_dev = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in openneuro_npz.items()}

    # Slice stimulus features (16 fast vs 32 fast+TRIBE) consistently across all sEEG conditions
    seeg_proc: Dict[str, onp.ndarray] = {}
    for k, v in seeg_npz.items():
        if k.endswith("_stim_train") or k.endswith("_stim_val"):
            seeg_proc[k] = _slice_stim_features(onp.asarray(v), cfg.use_tribe_features)
        else:
            seeg_proc[k] = onp.asarray(v)

    seeg_dev = {
        k: jnp.asarray(
            v,
            dtype=jnp.bool_ if v.dtype == onp.bool_ else (jnp.int32 if onp.issubdtype(v.dtype, onp.integer) else jnp.float32),
        )
        for k, v in seeg_proc.items()
    }
    L_eeg = build_dipole_eeg_leadfield(ras_17, onp.asarray(openneuro_npz["d116_eeg_xyz"]))

    n_audio_feats = int(seeg_proc["speech_stim_train"].shape[-1])
    music_pred_dim = (
        int(seeg_proc["music_nextchroma_tgt_train"].shape[-1])
        if "music_nextchroma_tgt_train" in seeg_proc
        else 12
    )
    params, static, hp, max_lag = init_unified_params(
        cfg, jax.random.PRNGKey(cfg.seed), c_anat, lengths, h_lvl,
        n_audio_feats=n_audio_feats, music_pred_dim=music_pred_dim,
    )
    freeze_embed = cfg.region_basis_mode == "harmonic"
    p_counts = count_trainable_params(params, freeze_region_embed=freeze_embed)

    m1_idx = jnp.asarray([i for i in M1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    a1_idx = jnp.asarray([i for i in A1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    pfc_idx = jnp.asarray([i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)], dtype=jnp.int32)
    assoc_idx = jnp.asarray([i for i in ASSOC_PRED_NODES if i < n_regions] or [min(2, n_regions - 1)], dtype=jnp.int32)
    win_idx = jnp.asarray(
        [onp.arange(T_CUE + j * T_TRIAL + 2, T_CUE + j * T_TRIAL + 7) for j in range(N_TRIALS)]
    )
    triu_i, triu_j = onp.triu_indices(n_regions, k=1)
    triu_i_j, triu_j_j = jnp.asarray(triu_i, dtype=jnp.int32), jnp.asarray(triu_j, dtype=jnp.int32)
    _, _, _, rules = _make_task_banks(hp.d_model)
    rule_sp = jnp.asarray(rules[3], dtype=jnp.float32)
    rule_mu = jnp.asarray(rules[4], dtype=jnp.float32)

    def _masked_mean(arr, mask):
        w = mask[..., None]
        return jnp.sum(arr * w, axis=(0, 1)) / (jnp.sum(w) + 1e-6)

    def _bce(logits, tgt, pos_w=2.0):
        bce = jnp.maximum(logits, 0.0) - logits * tgt + jnp.logaddexp(0.0, -jnp.abs(logits))
        return jnp.mean(bce * jnp.where(tgt > 0.5, pos_w, 1.0))

    def _fc_corr(bold_tbn, emp_fc):
        X = bold_tbn.reshape(-1, n_regions)
        Xc = X - jnp.mean(X, axis=0, keepdims=True)
        Xn = Xc / (jnp.linalg.norm(Xc, axis=0, keepdims=True) + 1e-6)
        fc_sim = Xn.T @ Xn
        return _cos_sim(fc_sim[triu_i_j, triu_j_j], emp_fc[triu_i_j, triu_j_j])

    def _basis_reg(up: UnifiedParams) -> jax.Array:
        if up.lowrank is None or cfg.basis_l2 <= 0.0:
            return jnp.float32(0.0)
        leaves = [getattr(up.lowrank, k) for k in LowRankRegionParams._fields if k != "region_embed"]
        ms = sum(jnp.mean(x * x) for x in leaves) / float(len(leaves))
        return jnp.float32(cfg.basis_l2) * ms

    def _trial_feats(up: UnifiedParams, ext_b):
        p_core = _materialize_core_params(up, n_regions, freeze_region_embed=freeze_embed)
        st0 = make_zero_state(ext_b.shape[1], hp, max_lag)
        _, diag = rollout_multitask(p_core, static, st0, ext_b, hp, use_checkpoint=True)
        m1 = jnp.mean(diag.y[:, :, m1_idx, 0], axis=-1)
        resp = jnp.mean(m1[win_idx, :], axis=1).T
        logits = p_core.readout_scale * resp + p_core.readout_bias
        bold_drive = diag.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(diag.y ** 2, axis=-1) + 1e-8)
        bold_tr = jnp.swapaxes(jnp.mean(bold_drive[win_idx, :, :], axis=1), 0, 1)
        erp_drive = diag.y[..., 0] + 0.5 * diag.hga_dendritic
        erp_tr = jnp.swapaxes(jnp.mean(erp_drive[win_idx, :, :], axis=1), 0, 1)
        return logits, bold_tr, erp_tr, bold_drive[T_CUE:]

    def loss_116(up: UnifiedParams, ext_b, lbl_b):
        logits, bold_tr, erp_tr, bold_seq = _trial_feats(up, ext_b)
        tgt = lbl_b[:, 2:]
        l_beh = _bce(logits[:, 2:], tgt, pos_w=2.5)
        if not cfg.supervise_openneuro_brain:
            return l_beh + _basis_reg(up)
        b_v, e_v = bold_tr[:, 2:], erp_tr[:, 2:]
        glm_sim = _masked_mean(b_v, tgt) - _masked_mean(b_v, 1.0 - tgt)
        l_glm = 1.0 - _cos_sim(glm_sim, open_dev["d116_train_glm_tgt_std"])
        p300_scalp = L_eeg @ (_masked_mean(e_v, tgt) - _masked_mean(e_v, 1.0 - tgt))
        l_eeg = 1.0 - _cos_sim(p300_scalp, open_dev["d116_train_p300"])
        l_fc = 1.0 - _fc_corr(bold_seq, open_dev["d116_train_fc"])
        return l_beh + 0.50 * l_glm + 0.35 * l_eeg + 0.25 * l_fc + _basis_reg(up)

    def loss_148(up: UnifiedParams, ext_b, lbl_b, lure_b):
        logits, bold_tr, _, bold_seq = _trial_feats(up, ext_b)
        tgt, lure = lbl_b[:, 2:], lure_b[:, 2:]
        l_beh = _bce(logits[:, 2:], tgt, pos_w=2.0)
        if not cfg.supervise_openneuro_brain:
            return l_beh + _basis_reg(up)
        dist = jnp.clip(1.0 - tgt - lure, 0.0, 1.0)
        b_v = bold_tr[:, 2:]
        glm_td = _masked_mean(b_v, tgt) - _masked_mean(b_v, dist)
        glm_ld = _masked_mean(b_v, lure) - _masked_mean(b_v, dist)
        l_glm = 0.35 * (1.0 - _cos_sim(glm_td, open_dev["d148_train_glm_tgt_dist"])) + \
                0.35 * (1.0 - _cos_sim(glm_ld, open_dev["d148_train_glm_lure_dist"]))
        l_fc = 1.0 - _fc_corr(bold_seq, open_dev["d148_train_fc"])
        return l_beh + l_glm + 0.25 * l_fc + _basis_reg(up)

    def loss_3500(up: UnifiedParams, ext_b, lbl_b, arr_b, conj_b):
        logits, bold_tr, _, bold_seq = _trial_feats(up, ext_b)
        tgt = lbl_b[:, 2:]
        l_beh = _bce(logits[:, 2:], tgt, pos_w=1.5)
        if not cfg.supervise_openneuro_brain:
            return l_beh + _basis_reg(up)
        arr, conj = arr_b[:, 2:], conj_b[:, 2:]
        b_v = bold_tr[:, 2:]
        glm_as = _masked_mean(b_v, arr) - _masked_mean(b_v, 1.0 - arr)
        glm_cf = _masked_mean(b_v, conj) - _masked_mean(b_v, 1.0 - conj)
        l_glm = 0.35 * (1.0 - _cos_sim(glm_as, open_dev["d3500_train_glm_arr_sng"])) + \
                0.10 * (1.0 - _cos_sim(glm_cf, open_dev["d3500_train_glm_conj_feat"]))
        l_fc = 1.0 - _fc_corr(bold_seq, open_dev["d3500_train_fc"])
        return l_beh + l_glm + 0.25 * l_fc + _basis_reg(up)

    seeg_t_ep = int(seeg_proc["speech_stim_train"].shape[1])
    seeg_blk = cfg.seeg_checkpoint_block if (cfg.seeg_checkpoint_block > 1 and seeg_t_ep % cfg.seeg_checkpoint_block == 0) else 0
    pw_sp = seeg_dev["speech_parcel_weight"]
    has_music = cfg.include_seeg_music and ("music_stim_train" in seeg_proc) and (cfg.w_seeg_music > 0.0)
    pw_mu = seeg_dev["music_parcel_weight"] if has_music else pw_sp
    has_lex_pred = (cfg.w_lex_pred > 0.0) and ("speech_nextword_tgt_train" in seeg_proc)
    has_music_pred = has_music and (cfg.w_music_pred > 0.0) and ("music_nextchroma_tgt_train" in seeg_proc)

    def _loss_seeg_cond(up: UnifiedParams, stim_btf, hga_btn, cond_rule, pw_c, pred_tgt=None, pred_mask=None, is_speech=True):
        p_core = _materialize_core_params(up, n_regions, freeze_region_embed=freeze_embed)
        ext_s = _build_audio_ext_seq(up.seeg, stim_btf, n_regions, a1_idx, pfc_idx, cond_rule)
        st0 = make_zero_state(stim_btf.shape[0], hp, max_lag)
        _, diag = rollout_multitask(
            p_core, static, st0, ext_s, hp,
            use_checkpoint=True, checkpoint_block=seeg_blk, inner_checkpoint=True,
        )
        w0 = cfg.seeg_warmup_steps
        raw = diag.hga_dendritic[w0:] + up.seeg.seeg_y_mix * diag.y[w0:, :, :, 0]
        pred = up.seeg.seeg_scale[None, None, :] * raw + up.seeg.seeg_bias[None, None, :]
        tgt = jnp.swapaxes(hga_btn, 0, 1)[w0:]
        l_corr, l_mse, _ = _seeg_temporal_corr_and_mse(pred, tgt, pw_c)
        loss = l_corr + 0.25 * l_mse + _basis_reg(up)
        if up.pred_head is not None and pred_tgt is not None and pred_mask is not None:
            y_assoc = jnp.mean(diag.y[w0:, :, assoc_idx, :], axis=2)
            if is_speech and has_lex_pred:
                l_pr, _ = _predictive_contrastive_loss(
                    y_assoc, up.pred_head.W_lex_pred, up.pred_head.b_lex_pred, pred_tgt, pred_mask, w0
                )
                loss = loss + jnp.float32(cfg.w_lex_pred) * l_pr
            elif (not is_speech) and has_music_pred:
                l_pr, _ = _predictive_contrastive_loss(
                    y_assoc, up.pred_head.W_music_pred, up.pred_head.b_music_pred, pred_tgt, pred_mask, w0
                )
                loss = loss + jnp.float32(cfg.w_music_pred) * l_pr
        return loss

    def _norm_tree(g):
        nrm = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(g)) + 1e-12)
        return jax.tree_util.tree_map(lambda x: x / nrm, g)

    w_mu_eff = cfg.w_seeg_music if has_music else 0.0
    w_sum = max(cfg.w_116 + cfg.w_148 + cfg.w_3500 + cfg.w_seeg_speech + w_mu_eff, 1e-8)

    with jax.default_matmul_precision(cfg.matmul_precision):
        @jax.jit
        def train_step(up, opt_st, b116, b148, b3500, bsp, bmu, lr):
            grads_acc = jax.tree_util.tree_map(jnp.zeros_like, up)
            l1 = l2 = l3 = l4 = l5 = jnp.float32(0.0)
            if cfg.w_116 > 0.0:
                l1, g1 = jax.value_and_grad(loss_116)(up, *b116)
                g1_u = _norm_tree(g1) if cfg.balanced_grad else g1
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (cfg.w_116 / w_sum) * b, grads_acc, g1_u)
            if cfg.w_148 > 0.0:
                l2, g2 = jax.value_and_grad(loss_148)(up, *b148)
                g2_u = _norm_tree(g2) if cfg.balanced_grad else g2
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (cfg.w_148 / w_sum) * b, grads_acc, g2_u)
            if cfg.w_3500 > 0.0:
                l3, g3 = jax.value_and_grad(loss_3500)(up, *b3500)
                g3_u = _norm_tree(g3) if cfg.balanced_grad else g3
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (cfg.w_3500 / w_sum) * b, grads_acc, g3_u)
            if cfg.w_seeg_speech > 0.0:
                if has_lex_pred:
                    l4, g4 = jax.value_and_grad(
                        lambda p, s, h, pt, pm: _loss_seeg_cond(p, s, h, rule_sp, pw_sp, pt, pm, True)
                    )(up, *bsp)
                else:
                    l4, g4 = jax.value_and_grad(
                        lambda p, s, h: _loss_seeg_cond(p, s, h, rule_sp, pw_sp)
                    )(up, bsp[0], bsp[1])
                g4_u = _norm_tree(g4) if cfg.balanced_grad else g4
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (cfg.w_seeg_speech / w_sum) * b, grads_acc, g4_u)
            if has_music:
                if has_music_pred:
                    l5, g5 = jax.value_and_grad(
                        lambda p, s, h, pt, pm: _loss_seeg_cond(p, s, h, rule_mu, pw_mu, pt, pm, False)
                    )(up, *bmu)
                else:
                    l5, g5 = jax.value_and_grad(
                        lambda p, s, h: _loss_seeg_cond(p, s, h, rule_mu, pw_mu)
                    )(up, bmu[0], bmu[1])
                g5_u = _norm_tree(g5) if cfg.balanced_grad else g5
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (w_mu_eff / w_sum) * b, grads_acc, g5_u)
            # Re-normalize combined gradient so AdamW eps/weight-decay ratio is IDENTICAL across arms!
            if cfg.balanced_grad:
                grads_acc = _norm_tree(grads_acc)
            up_n, opt_n, gn = _adamw_step(
                up, grads_acc, opt_st, lr=lr, clip_norm=cfg.clip_norm, wd=cfg.weight_decay
            )
            if freeze_embed and up_n.lowrank is not None:
                # Keep connectome-harmonic basis strictly invariant (immune to AdamW weight decay)
                up_n = up_n._replace(
                    lowrank=up_n.lowrank._replace(region_embed=up.lowrank.region_embed)
                )
            return up_n, opt_n, (l1, l2, l3, l4, l5), gn

        rng_ev = onp.random.default_rng(777)
        ev_b = min(32, max(16, cfg.batch_openneuro * 2))
        ev_open = (
            sample_ds000116_batch(rng_ev, ev_b, cfg.d_model, n_regions),
            sample_ds000148_batch(rng_ev, ev_b, cfg.d_model, n_regions),
            sample_ds003500_batch(rng_ev, ev_b, cfg.d_model, n_regions),
        )

        sp_stim_tr, sp_hga_tr = seeg_proc["speech_stim_train"], seeg_proc["speech_hga_train"]
        sp_pt_tr = seeg_proc.get("speech_nextword_tgt_train") if has_lex_pred else None
        sp_pm_tr = seeg_proc.get("speech_nextword_mask_train") if has_lex_pred else None
        n_sp = sp_stim_tr.shape[0]
        if has_music:
            mu_stim_tr, mu_hga_tr = seeg_proc["music_stim_train"], seeg_proc["music_hga_train"]
            mu_pt_tr = seeg_proc.get("music_nextchroma_tgt_train") if has_music_pred else None
            mu_pm_tr = seeg_proc.get("music_nextchroma_mask_train") if has_music_pred else None
            n_mu = mu_stim_tr.shape[0]
        else:
            mu_stim_tr, mu_hga_tr, mu_pt_tr, mu_pm_tr, n_mu = sp_stim_tr, sp_hga_tr, None, None, n_sp

        opt_st = _adamw_init(params)
        rng_tr = onp.random.default_rng(cfg.seed + 100)
        step_ms = []
        loss_trace = []

        for s in range(cfg.n_steps):
            b116 = sample_ds000116_batch(rng_tr, cfg.batch_openneuro, cfg.d_model, n_regions)
            b148 = sample_ds000148_batch(rng_tr, cfg.batch_openneuro, cfg.d_model, n_regions)
            b3500 = sample_ds003500_batch(rng_tr, cfg.batch_openneuro, cfg.d_model, n_regions)
            i_sp = rng_tr.integers(0, n_sp, size=(cfg.batch_seeg,))
            bsp = (
                (jnp.asarray(sp_stim_tr[i_sp]), jnp.asarray(sp_hga_tr[i_sp]), jnp.asarray(sp_pt_tr[i_sp]), jnp.asarray(sp_pm_tr[i_sp]))
                if has_lex_pred
                else (jnp.asarray(sp_stim_tr[i_sp]), jnp.asarray(sp_hga_tr[i_sp]))
            )
            i_mu = rng_tr.integers(0, n_mu, size=(cfg.batch_seeg,))
            bmu = (
                (jnp.asarray(mu_stim_tr[i_mu]), jnp.asarray(mu_hga_tr[i_mu]), jnp.asarray(mu_pt_tr[i_mu]), jnp.asarray(mu_pm_tr[i_mu]))
                if has_music_pred
                else (jnp.asarray(mu_stim_tr[i_mu]), jnp.asarray(mu_hga_tr[i_mu]))
            )

            if s < cfg.warmup_steps:
                lr_v = cfg.lr_max * (s + 1) / max(cfg.warmup_steps, 1)
            else:
                cos_d = 0.5 * (1.0 + onp.cos(onp.pi * (s - cfg.warmup_steps) / max(cfg.n_steps - cfg.warmup_steps, 1)))
                lr_v = cfg.lr_min + (cfg.lr_max - cfg.lr_min) * cos_d

            t0 = time.perf_counter()
            params, opt_st, (l1, l2, l3, l4, l5), gn = train_step(
                params, opt_st, b116, b148, b3500, bsp, bmu, jnp.float32(lr_v)
            )
            jax.block_until_ready(l1)
            if s >= 1:
                step_ms.append((time.perf_counter() - t0) * 1000.0)

            if s == 0 or (s + 1) % max(cfg.eval_every, 1) == 0 or s == cfg.n_steps - 1:
                loss_trace.append({
                    "step": int(s),
                    "l116": round(float(l1), 4),
                    "l148": round(float(l2), 4),
                    "l3500": round(float(l3), 4),
                    "lspeech": round(float(l4), 4),
                    "lmusic": round(float(l5), 4),
                    "gnorm": round(float(gn), 4),
                })
                if verbose:
                    print(
                        f"step {s:4d}/{cfg.n_steps} | l116={float(l1):.3f} l148={float(l2):.3f} "
                        f"l3500={float(l3):.3f} lsp={float(l4):.3f} lmu={float(l5):.3f}",
                        flush=True,
                    )

        final_eval = evaluate_multitask(
            params, static, hp, max_lag, cfg, open_dev, seeg_dev, L_eeg, ev_open
        )

    mem = jax.devices()[0].memory_stats() or {}
    report = {
        "config": cfg._asdict(),
        "param_counts": p_counts,
        "device": str(jax.devices()[0]),
        "max_lag": int(max_lag),
        "wall_s": round(time.perf_counter() - t_start, 2),
        "step_median_ms": round(float(onp.median(step_ms)), 1) if step_ms else 0.0,
        "peak_vram_mb": round(mem.get("peak_bytes_in_use", 0) / (1024 ** 2), 1),
        "loss_trace": loss_trace,
        "final_eval": final_eval,
    }
    return params, static, report


def save_multitask_checkpoint(
    out_npz: str,
    params: UnifiedParams,
    cfg: MultiTaskTrainerConfig,
    report: Optional[Dict[str, Any]] = None,
    static: Optional[MultiTaskStatic] = None,
) -> str:
    """Save UnifiedParams + frozen static (W_K, W_V) + config/metrics cleanly (zero pickle)."""
    arrays = {}
    for k in params.core._fields:
        arrays[f"core__{k}"] = onp.asarray(getattr(params.core, k))
    for k in params.seeg._fields:
        arrays[f"seeg__{k}"] = onp.asarray(getattr(params.seeg, k))
    if params.lowrank is not None:
        for k in params.lowrank._fields:
            arrays[f"lowrank__{k}"] = onp.asarray(getattr(params.lowrank, k))
    if params.pred_head is not None:
        for k in params.pred_head._fields:
            arrays[f"pred_head__{k}"] = onp.asarray(getattr(params.pred_head, k))
    if static is not None:
        arrays["static__W_K"] = onp.asarray(static.W_K)
        arrays["static__W_V"] = onp.asarray(static.W_V)
    arrays["meta__config_json"] = onp.array(json.dumps(cfg._asdict()))
    if report is not None:
        arrays["meta__report_json"] = onp.array(json.dumps(report))
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    onp.savez_compressed(out_npz, **arrays)
    return out_npz


def load_multitask_checkpoint(
    ckpt_npz: str,
) -> Tuple[UnifiedParams, MultiTaskTrainerConfig, Dict[str, Any], Dict[str, jax.Array]]:
    """Load UnifiedParams, config, report, and saved static tensors (`W_K`, `W_V`)."""
    d = onp.load(ckpt_npz, allow_pickle=False)
    core = MultiTaskParams(**{k: jnp.asarray(d[f"core__{k}"]) for k in MultiTaskParams._fields})
    seeg = SeegMonitorParams(**{k: jnp.asarray(d[f"seeg__{k}"]) for k in SeegMonitorParams._fields})
    lowrank = (
        LowRankRegionParams(**{k: jnp.asarray(d[f"lowrank__{k}"]) for k in LowRankRegionParams._fields})
        if any(k.startswith("lowrank__") for k in d.files)
        else None
    )
    pred_head = (
        PredictiveHeadParams(**{k: jnp.asarray(d[f"pred_head__{k}"]) for k in PredictiveHeadParams._fields})
        if any(k.startswith("pred_head__") for k in d.files)
        else None
    )
    cfg = MultiTaskTrainerConfig(**json.loads(str(d["meta__config_json"])))
    rep = json.loads(str(d["meta__report_json"])) if "meta__report_json" in d.files else {}
    static_saved = {
        k[len("static__") :]: jnp.asarray(d[k])
        for k in d.files
        if k.startswith("static__")
    }
    return UnifiedParams(core=core, seeg=seeg, lowrank=lowrank, pred_head=pred_head), cfg, rep, static_saved
