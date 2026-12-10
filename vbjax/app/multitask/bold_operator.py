"""Differentiable canonical HRF and Balloon-Windkessel BOLD forward operators.

Provides strictly SC-noise-free (`g_sar = 0.0`, identity parcel projection)
hemodynamic forward models for Stage 1A multi-task CT-MHSA training and evaluation:

- `spm_double_gamma_hrf`: Canonical normalized SPM double-gamma HRF kernel.
- `hrf_convolve_timeseries`: Exact causal linear FFT convolution + warmup trim
  + TR downsampling + optional matched DCT high-pass filtering.
- `bw_integrate_timeseries`: Differentiable Heun-integrated Balloon-Windkessel ODE
  (`vbjax.neural_mass.bold_dfun`) in seconds, with baseline centering, resting
  warm-up to `(0, 1, 1, 1)`, positivity guards (`f, v, q >= 1e-3`), and TR sampling.
- `make_scanner_event_schedule`, `simulate_event_schedule_bold`, and
  `simulate_trial_sequence_bold`: Realistic scanner-length (`>= 120 s`, jittered
  `1.5-4.0 s` ITIs) event-schedule synthesizers returning filtered BOLD runs,
  within-run total FC, matched OLS GLM betas, and task-regressed residual FC.
"""

from __future__ import annotations

from typing import Literal, overload

import jax
import jax.numpy as jnp
import numpy as onp
from scipy.stats import gamma as scipy_gamma

from vbjax.app.multitask.scoring import compute_within_run_fc
from vbjax.app.visual_search.empirical_bridge import (
    glm_betas_jax,
    make_dct_filter_matrix,
)
from vbjax.neural_mass import BOLDTheta, bold_dfun, compute_bold_theta

# Canonical Friston et al. (2003) / SPM Balloon-Windkessel parameters:
# signal decay kappa = 0.65 s^-1 (tau_s = 1/0.65 = 1.54 s),
# autoregulatory feedback gamma = 0.41 s^-1 (tau_f = 1/0.41 = 2.44 s),
# mean venous transit time tau_0 = 0.98 s, Grubb alpha = 0.32, resting E_0 = 0.4.
FRISTON_BOLD_THETA: BOLDTheta = compute_bold_theta(
    tau_s=1.0 / 0.65,
    tau_f=1.0 / 0.41,
    tau_o=0.98,
    alpha=0.32,
    e0=0.4,
)


def spm_double_gamma_hrf(dt_s: float = 0.025, duration_s: float = 32.0) -> jax.Array:
    """Canonical SPM double-gamma HRF kernel normalized to unit integral (`sum(h) == 1`).

    Uses SPM canonical response delay (6 s, shape=6) and undershoot (16 s, shape=16,
    ratio 1/6) sampled at `dt_s` seconds over `[0, duration_s)`.
    """
    if dt_s <= 0.0 or duration_s <= 0.0:
        raise ValueError(f"dt_s and duration_s must be positive, got dt_s={dt_s}, duration_s={duration_s}")
    n_steps = max(1, int(round(duration_s / dt_s)))
    t = onp.arange(n_steps, dtype=onp.float64) * float(dt_s)
    h = scipy_gamma.pdf(t, 6.0) - scipy_gamma.pdf(t, 16.0) / 6.0
    h_sum = float(onp.sum(h))
    if abs(h_sum) > 1e-12:
        h = h / h_sum
    return jnp.asarray(h, dtype=jnp.float32)


def _apply_dct_filter_tbn(bold_tbn: jax.Array, eff_tr_s: float, dct_hp_hz: float) -> jax.Array:
    if dct_hp_hz <= 0.0 or bold_tbn.shape[0] < 2:
        return bold_tbn
    F = jnp.asarray(
        make_dct_filter_matrix(int(bold_tbn.shape[0]), float(eff_tr_s), hp_hz=float(dct_hp_hz)),
        dtype=bold_tbn.dtype,
    )
    return jnp.einsum("st,tbn->sbn", F, bold_tbn)


def hrf_convolve_timeseries(
    neural_tbn: jax.Array,
    dt_s: float = 0.025,
    tr_s: float | None = 2.0,
    duration_s: float = 32.0,
    warmup_s: float = 0.0,
    dct_hp_hz: float = 0.0,
) -> jax.Array:
    """Causally convolve continuous neural drive `(T, B, N)` with canonical SPM HRF.

    Uses exact linear causal convolution via zero-padded `rfft`/`irfft` (no circular
    wrap-around, zero cross-parcel mixing), trims `warmup_s`, downsamples to `tr_s`
    (pass `tr_s=dt_s` or `tr_s=None` for full-rate output), and optionally applies
    matched DCT high-pass filtering.
    """
    x = jnp.asarray(neural_tbn, dtype=jnp.float32)
    squeeze_b = x.ndim == 2
    if squeeze_b:
        x = x[:, None, :]
    if x.ndim != 3:
        raise ValueError(f"Expected neural_tbn with shape (T, B, N) or (T, N), got {x.shape}")

    T = int(x.shape[0])
    h = spm_double_gamma_hrf(dt_s=dt_s, duration_s=duration_s)
    L = int(h.shape[0])

    # Zero-pad to >= T + L - 1 so circular FFT convolution equals exact linear causal convolution on [0, T).
    # Subtract initial resting value x[0] before convolution and add back h_sum * x[0] afterwards
    # (equivalent to causal left-edge padding x[t<0] = x[0]): strictly causal, strictly linear,
    # zero step-on artifact on positive resting baselines, and identical to zero-padding when x[0]=0.
    x0 = x[:1]
    x_rel = x - x0
    n_fft = 1 << int(onp.ceil(onp.log2(max(T + L - 1, 2))))
    X_f = jnp.fft.rfft(x_rel, n=n_fft, axis=0)
    H_f = jnp.fft.rfft(h, n=n_fft)[:, None, None]
    bold_full = jnp.fft.irfft(X_f * H_f, n=n_fft, axis=0)[:T] + jnp.sum(h) * x0

    warmup_steps = int(round(warmup_s / dt_s))
    if warmup_steps < 0 or warmup_steps >= T:
        raise ValueError(f"warmup_s={warmup_s} ({warmup_steps} steps) must satisfy 0 <= warmup_steps < T={T}")
    bold_trim = bold_full[warmup_steps:]

    stride = 1 if (tr_s is None or tr_s <= dt_s) else max(1, int(round(tr_s / dt_s)))
    bold_tr = bold_trim[::stride]
    bold_tr = _apply_dct_filter_tbn(bold_tr, float(dt_s) * stride, dct_hp_hz)
    return bold_tr[:, 0, :] if squeeze_b else bold_tr


@overload
def bw_integrate_timeseries(
    neural_tbn: jax.Array,
    dt_s: float = 0.025,
    tr_s: float | None = 2.0,
    warmup_s: float = 10.0,
    drive_scale: float = 0.1,
    dct_hp_hz: float = 0.0,
    u_base: jax.Array | None = None,
    theta: BOLDTheta | None = None,
    min_state: float = 1e-3,
    init_state: jax.Array | None = None,
    return_states: Literal[False] = False,
) -> jax.Array: ...


@overload
def bw_integrate_timeseries(
    neural_tbn: jax.Array,
    dt_s: float = 0.025,
    tr_s: float | None = 2.0,
    warmup_s: float = 10.0,
    drive_scale: float = 0.1,
    dct_hp_hz: float = 0.0,
    u_base: jax.Array | None = None,
    theta: BOLDTheta | None = None,
    min_state: float = 1e-3,
    init_state: jax.Array | None = None,
    *,
    return_states: Literal[True],
) -> tuple[jax.Array, jax.Array]: ...


def bw_integrate_timeseries(
    neural_tbn: jax.Array,
    dt_s: float = 0.025,
    tr_s: float | None = 2.0,
    warmup_s: float = 10.0,
    drive_scale: float = 0.1,
    dct_hp_hz: float = 0.0,
    u_base: jax.Array | None = None,
    theta: BOLDTheta | None = None,
    min_state: float = 1e-3,
    init_state: jax.Array | None = None,
    return_states: bool = False,
):
    """Differentiable Heun-integrated Balloon-Windkessel BOLD operator in seconds.

    Centers the positive neural drive around a steady-state resting baseline
    (`u_drive = drive_scale * (u - u_base)`), runs a resting warm-up of `warmup_s`
    so `(s, f, v, q)` starts at steady state `(0, 1, 1, 1)`, carries hemodynamic state
    across TRs with strict positivity guards (`f, v, q >= min_state`), and downsamples
    to `tr_s` with optional matched DCT high-pass filtering.
    """
    x = jnp.asarray(neural_tbn, dtype=jnp.float32)
    squeeze_b = x.ndim == 2
    if squeeze_b:
        x = x[:, None, :]
    if x.ndim != 3:
        raise ValueError(f"Expected neural_tbn with shape (T, B, N) or (T, N), got {x.shape}")
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s}")

    _, B, N = x.shape
    p = FRISTON_BOLD_THETA if theta is None else theta
    dt = jnp.float32(dt_s)
    eps_state = jnp.float32(min_state)

    if u_base is None:
        u_base_arr = jnp.mean(x, axis=0, keepdims=True)
    else:
        ub = jnp.asarray(u_base, dtype=jnp.float32)
        if ub.ndim == 1:
            u_base_arr = ub[None, None, :]
        elif ub.ndim == 2:
            u_base_arr = ub[None, :, :]
        else:
            u_base_arr = ub
    u_drive = jnp.float32(drive_scale) * (x - u_base_arr)

    if init_state is None:
        state0 = jnp.stack(
            [
                jnp.zeros((B, N), dtype=jnp.float32),
                jnp.ones((B, N), dtype=jnp.float32),
                jnp.ones((B, N), dtype=jnp.float32),
                jnp.ones((B, N), dtype=jnp.float32),
            ],
            axis=0,
        )
    else:
        state0 = jnp.asarray(init_state, dtype=jnp.float32)

    def _clamp(sfvq: jax.Array) -> jax.Array:
        return jnp.stack(
            [
                sfvq[0],
                jnp.maximum(sfvq[1], eps_state),
                jnp.maximum(sfvq[2], eps_state),
                jnp.maximum(sfvq[3], eps_state),
            ],
            axis=0,
        )

    def _heun_core(sfvq: jax.Array, u_t: jax.Array) -> tuple[jax.Array, jax.Array]:
        u_c = jnp.clip(u_t, -1.5, 2.5)
        sfvq_c = _clamp(sfvq)
        k1 = bold_dfun(sfvq_c, u_c, p)
        sfvq1 = _clamp(sfvq_c + dt * k1)
        k2 = bold_dfun(sfvq1, u_c, p)
        sfvq_next = _clamp(sfvq_c + jnp.float32(0.5) * dt * (k1 + k2))
        _, _, v, q = sfvq_next
        y_bold = p.v0 * (
            p.k1 * (1.0 - q)
            + p.k2 * (1.0 - q / v)
            + p.k3 * (1.0 - v)
        )
        return sfvq_next, y_bold

    warmup_steps = int(round(warmup_s / dt_s))
    if warmup_steps > 0:
        def _warm_step(sfvq: jax.Array, _: None):
            sfvq_n, _ = _heun_core(sfvq, jnp.zeros((B, N), dtype=jnp.float32))
            return sfvq_n, None

        state0, _ = jax.lax.scan(_warm_step, state0, None, length=warmup_steps)

    if return_states:
        def _scan_with_states(sfvq: jax.Array, u_t: jax.Array):
            sfvq_n, y_b = _heun_core(sfvq, u_t)
            return sfvq_n, (y_b, sfvq_n)

        _, (bold_full, sfvq_full) = jax.lax.scan(jax.checkpoint(_scan_with_states), state0, u_drive)
    else:
        _, bold_full = jax.lax.scan(jax.checkpoint(_heun_core), state0, u_drive)
        sfvq_full = None

    stride = 1 if (tr_s is None or tr_s <= dt_s) else max(1, int(round(tr_s / dt_s)))
    bold_tr = bold_full[::stride]
    bold_tr = _apply_dct_filter_tbn(bold_tr, float(dt_s) * stride, dct_hp_hz)
    if squeeze_b:
        bold_tr = bold_tr[:, 0, :]
    if return_states and sfvq_full is not None:
        sfvq_tr = sfvq_full[::stride]
        if squeeze_b:
            sfvq_tr = sfvq_tr[:, :, 0, :]
        return bold_tr, sfvq_tr
    return bold_tr


def make_scanner_event_schedule(
    n_conditions: int,
    n_runs: int = 4,
    run_duration_s: float = 140.0,
    dt_s: float = 0.25,
    event_dur_s: float = 0.5,
    iti_range_s: tuple[float, float] = (1.5, 4.0),
    lead_in_s: float = 4.0,
    seed: int = 0,
) -> onp.ndarray:
    """Generate deterministic jittered scanner event schedules `(R, T_steps, K)`.

    Places non-overlapping condition events of duration `event_dur_s` separated by
    uniformly jittered ITIs in `iti_range_s` (e.g. `1.5-4.0 s`) over `run_duration_s`
    so each run yields `>= 60` TRs at `TR = 2.0 s` and balanced condition counts.
    """
    rng = onp.random.default_rng(seed)
    t_steps = max(1, int(round(run_duration_s / dt_s)))
    dur_steps = max(1, int(round(event_dur_s / dt_s)))
    iti_lo, iti_hi = float(iti_range_s[0]), float(iti_range_s[1])
    design = onp.zeros((n_runs, t_steps, n_conditions), dtype=onp.float32)

    for r in range(n_runs):
        t_cur = float(lead_in_s)
        onsets = []
        while t_cur + event_dur_s < run_duration_s - 2.0:
            idx0 = int(round(t_cur / dt_s))
            if idx0 + dur_steps <= t_steps:
                onsets.append(idx0)
            t_cur += event_dur_s + float(rng.uniform(iti_lo, iti_hi))
        n_ev = len(onsets)
        if n_ev == 0:
            continue
        # Balanced random condition assignment per run
        reps = int(onp.ceil(n_ev / max(n_conditions, 1)))
        conds = onp.tile(onp.arange(n_conditions, dtype=onp.int32), reps)[:n_ev]
        rng.shuffle(conds)
        for idx0, c in zip(onsets, conds, strict=True):
            design[r, idx0 : idx0 + dur_steps, c] = 1.0
    return design


def make_trial_slot_index_schedule(
    n_trials_pool: int,
    n_runs: int = 4,
    run_duration_s: float = 140.0,
    dt_s: float = 0.125,
    event_dur_s: float = 0.5,
    iti_range_s: tuple[float, float] = (1.5, 4.0),
    lead_in_s: float = 4.0,
    seed: int = 0,
) -> onp.ndarray:
    """Generate static `(R, T_steps)` int32 gather indices mapping scanner ticks to trials.

    `0` denotes ITI/fixation rest; `1..n_trials_pool` indexes individual simulated trials.
    """
    rng = onp.random.default_rng(seed)
    t_steps = max(1, int(round(run_duration_s / dt_s)))
    dur_steps = max(1, int(round(event_dur_s / dt_s)))
    iti_lo, iti_hi = float(iti_range_s[0]), float(iti_range_s[1])
    step_idx = onp.zeros((n_runs, t_steps), dtype=onp.int32)

    for r in range(n_runs):
        t_cur = float(lead_in_s)
        onsets = []
        while t_cur + event_dur_s < run_duration_s - 2.0:
            idx0 = int(round(t_cur / dt_s))
            if idx0 + dur_steps <= t_steps:
                onsets.append(idx0)
            t_cur += event_dur_s + float(rng.uniform(iti_lo, iti_hi))
        n_ev = len(onsets)
        if n_ev == 0 or n_trials_pool <= 0:
            continue
        reps = int(onp.ceil(n_ev / n_trials_pool))
        pool = onp.concatenate([rng.permutation(n_trials_pool) for _ in range(reps)])[:n_ev]
        for idx0, tr_i in zip(onsets, pool, strict=True):
            step_idx[r, idx0 : idx0 + dur_steps] = int(tr_i) + 1
    return step_idx


def _run_schedule_hemodynamics(
    u_rtn: jax.Array,
    event_design_rtk: jax.Array,
    dt_s: float,
    tr_s: float,
    mode: str,
    dct_hp_hz: float,
    hrf_duration_s: float,
    bw_warmup_s: float,
    bw_drive_scale: float,
) -> dict[str, jax.Array]:
    """Run HRF or BW forward model, matched DCT filter, OLS GLM, total & residual FC."""
    if mode not in ("hrf", "bw"):
        raise ValueError(f"Unknown hemodynamic mode={mode!r}; expected 'hrf' or 'bw'")

    u_trn = jnp.swapaxes(u_rtn, 0, 1)  # (T_steps, R, N)
    if mode == "hrf":
        bold_tr_trn = hrf_convolve_timeseries(
            u_trn,
            dt_s=dt_s,
            tr_s=tr_s,
            duration_s=hrf_duration_s,
            warmup_s=0.0,
            dct_hp_hz=0.0,
        )
    else:
        bold_tr_trn = bw_integrate_timeseries(
            u_trn,
            dt_s=dt_s,
            tr_s=tr_s,
            warmup_s=bw_warmup_s,
            drive_scale=bw_drive_scale,
            dct_hp_hz=0.0,
        )

    # Matched hemodynamic design matrix: canonical SPM HRF for 'hrf',
    # small-signal linearized Balloon-Windkessel response for 'bw'.
    design_trk = jnp.swapaxes(event_design_rtk, 0, 1)
    if mode == "hrf":
        X_tr_trk = hrf_convolve_timeseries(
            design_trk,
            dt_s=dt_s,
            tr_s=tr_s,
            duration_s=hrf_duration_s,
            warmup_s=0.0,
            dct_hp_hz=0.0,
        )
    else:
        X_tr_trk = bw_integrate_timeseries(
            design_trk,
            dt_s=dt_s,
            tr_s=tr_s,
            warmup_s=bw_warmup_s,
            drive_scale=0.01,
            dct_hp_hz=0.0,
            u_base=jnp.zeros((design_trk.shape[2],), dtype=jnp.float32),
        ) / jnp.float32(0.01)
    bold_runs = jnp.swapaxes(bold_tr_trn, 0, 1)  # (R, T_tr, N)
    X_tr_rtk = jnp.swapaxes(X_tr_trk, 0, 1)     # (R, T_tr, K)

    T_tr = int(bold_runs.shape[1])
    stride = 1 if (tr_s is None or tr_s <= dt_s) else max(1, int(round(tr_s / dt_s)))
    eff_tr = float(dt_s) * stride
    F_mat = (
        jnp.asarray(make_dct_filter_matrix(T_tr, eff_tr, hp_hz=float(dct_hp_hz)), dtype=jnp.float32)
        if (dct_hp_hz > 0.0 and T_tr >= 2)
        else None
    )
    if F_mat is not None:
        bold_runs = jnp.einsum("st,rtn->rsn", F_mat, bold_runs)

    fc_total = compute_within_run_fc(bold_runs)

    def _run_glm_and_resid(bold_tn: jax.Array, X_tk: jax.Array) -> tuple[jax.Array, jax.Array]:
        betas_nk = glm_betas_jax(bold_tn.T, X_tk, F_filter=F_mat)  # (N, K)
        X_f = (F_mat @ X_tk) if F_mat is not None else X_tk
        Y_f = (F_mat @ bold_tn) if F_mat is not None else bold_tn
        # Design matrix depends only on event timing; stop_gradient avoids SVD backward instability.
        X_aug = jax.lax.stop_gradient(
            jnp.concatenate([X_f, jnp.ones((X_f.shape[0], 1), dtype=jnp.float32)], axis=1)
        )
        u_svd, s_svd, _ = jnp.linalg.svd(X_aug, full_matrices=False)
        keep = (s_svd > jnp.float32(1e-5) * jnp.maximum(jnp.max(s_svd), jnp.float32(1e-8))).astype(Y_f.dtype)
        u_eff = u_svd * keep[None, :]
        Y_resid = Y_f - u_eff @ (u_eff.T @ Y_f)
        # Guard against correlating float32 rounding residuals when true residual is identically zero.
        p_tot = jnp.sum(Y_f * Y_f, axis=0)
        p_res = jnp.sum(Y_resid * Y_resid, axis=0)
        Y_resid = jnp.where((p_res > jnp.float32(1e-8) * (p_tot + jnp.float32(1e-12)))[None, :], Y_resid, jnp.float32(0.0))
        return betas_nk.T, Y_resid

    betas_rkn, bold_residual = jax.vmap(_run_glm_and_resid)(bold_runs, X_tr_rtk)
    glm_betas = jnp.mean(betas_rkn, axis=0)  # (K, N)
    fc_residual = compute_within_run_fc(bold_residual)

    return {
        "bold_runs": bold_runs,
        "bold_residual": bold_residual,
        "fc_total": fc_total,
        "fc_residual": fc_residual,
        "glm_betas": glm_betas,
        "X_tr": X_tr_rtk,
    }


def simulate_event_schedule_bold(
    trial_neural_bkn: jax.Array,
    event_design_tk: jax.Array | None = None,
    dt_s: float = 0.025,
    tr_s: float = 2.0,
    mode: str = "hrf",
    dct_hp_hz: float = 0.0039,
    rest_drive: jax.Array | None = None,
    background_neural_rtn: jax.Array | None = None,
    n_runs: int = 4,
    run_duration_s: float = 140.0,
    event_dur_s: float = 0.5,
    iti_range_s: tuple[float, float] = (1.5, 4.0),
    hrf_duration_s: float = 32.0,
    bw_warmup_s: float = 10.0,
    bw_drive_scale: float = 0.1,
    seed: int = 0,
) -> dict[str, jax.Array]:
    """Place simulated condition/trial responses onto scanner schedules and compute BOLD/GLM/FC.

    Supports `trial_neural_bkn` with shapes:
    - `(K, N)`: condition-averaged drives across `K` conditions and `N` parcels.
    - `(B, K, N)`: per-run condition drives across `R = B` runs.
    - `(B, K, T_ev, N)`: per-run, per-condition trial waveforms (averaged over `T_ev`
      when an external `event_design_tk` boxcar is supplied, or placed directly onto
      non-overlapping jittered event windows when `event_design_tk is None`).

    Zero SC-correlated observation noise (`g_sar = 0.0`, identity parcel projection).
    """
    arr = jnp.asarray(trial_neural_bkn, dtype=jnp.float32)

    if arr.ndim == 2:
        K, N = arr.shape
        if event_design_tk is None:
            design = jnp.asarray(
                make_scanner_event_schedule(
                    K, n_runs=n_runs, run_duration_s=run_duration_s,
                    dt_s=dt_s, event_dur_s=event_dur_s, iti_range_s=iti_range_s, seed=seed,
                )
            )
        else:
            d_in = jnp.asarray(event_design_tk, dtype=jnp.float32)
            design = d_in[None, :, :] if d_in.ndim == 2 else d_in
        u_ev = jnp.einsum("rtk,kn->rtn", design, arr)

    elif arr.ndim == 3:
        B, K, N = arr.shape
        if event_design_tk is None:
            design = jnp.asarray(
                make_scanner_event_schedule(
                    K, n_runs=B, run_duration_s=run_duration_s,
                    dt_s=dt_s, event_dur_s=event_dur_s, iti_range_s=iti_range_s, seed=seed,
                )
            )
        else:
            d_in = jnp.asarray(event_design_tk, dtype=jnp.float32)
            design = jnp.broadcast_to(d_in[None, :, :], (B, d_in.shape[0], K)) if d_in.ndim == 2 else d_in
        u_ev = jnp.einsum("rtk,rkn->rtn", design, arr)

    elif arr.ndim == 4:
        B, K, T_ev, N = arr.shape
        if event_design_tk is None:
            # Place full (T_ev, N) trial waveforms onto jittered scanner events
            rng = onp.random.default_rng(seed)
            t_steps = max(T_ev + 4, int(round(run_duration_s / dt_s)))
            iti_lo, iti_hi = float(iti_range_s[0]), float(iti_range_s[1])
            ev_dur_s = float(T_ev) * float(dt_s)
            design_np = onp.zeros((B, t_steps, K), dtype=onp.float32)
            slot_cond_np = onp.zeros((B, t_steps), dtype=onp.int32)  # 0 = ITI, 1..(K*T_ev) = (k, tau)
            for r in range(B):
                t_cur = 4.0
                onsets = []
                while t_cur + ev_dur_s < run_duration_s - 2.0:
                    idx0 = int(round(t_cur / dt_s))
                    if idx0 + T_ev <= t_steps:
                        onsets.append(idx0)
                    t_cur += ev_dur_s + float(rng.uniform(iti_lo, iti_hi))
                n_ev = len(onsets)
                if n_ev == 0:
                    continue
                reps = int(onp.ceil(n_ev / max(K, 1)))
                conds = onp.tile(onp.arange(K, dtype=onp.int32), reps)[:n_ev]
                rng.shuffle(conds)
                for idx0, c in zip(onsets, conds, strict=True):
                    design_np[r, idx0 : idx0 + T_ev, c] = 1.0
                    slot_cond_np[r, idx0 : idx0 + T_ev] = 1 + int(c) * T_ev + onp.arange(T_ev, dtype=onp.int32)
            design = jnp.asarray(design_np)
            slot_idx = jnp.asarray(slot_cond_np)
            # Table per run: row 0 = zeros (ITI), rows 1..K*T_ev = flattened (K, T_ev, N)
            flat_b = arr.reshape(B, K * T_ev, N)
            pad_b = jnp.concatenate([jnp.zeros((B, 1, N), dtype=jnp.float32), flat_b], axis=1)
            u_ev = jnp.take_along_axis(pad_b, slot_idx[:, :, None], axis=1)
        else:
            d_in = jnp.asarray(event_design_tk, dtype=jnp.float32)
            design = jnp.broadcast_to(d_in[None, :, :], (B, d_in.shape[0], K)) if d_in.ndim == 2 else d_in
            cond_bkn = jnp.mean(arr, axis=2)
            u_ev = jnp.einsum("rtk,rkn->rtn", design, cond_bkn)
    else:
        raise ValueError(f"Expected trial_neural_bkn with ndim in (2, 3, 4), got shape {arr.shape}")

    if rest_drive is not None:
        rest_arr = jnp.asarray(rest_drive, dtype=jnp.float32)
        if rest_arr.ndim == 1:
            rest_arr = rest_arr[None, None, :]
        elif rest_arr.ndim == 2:
            rest_arr = rest_arr[:, None, :]
        active = jnp.clip(jnp.sum(design, axis=-1, keepdims=True), 0.0, 1.0)
        u_rtn = u_ev + (1.0 - active) * rest_arr
    else:
        u_rtn = u_ev

    if background_neural_rtn is not None:
        u_rtn = u_rtn + jnp.asarray(background_neural_rtn, dtype=jnp.float32)

    return _run_schedule_hemodynamics(
        u_rtn=u_rtn,
        event_design_rtk=design,
        dt_s=dt_s,
        tr_s=tr_s,
        mode=mode,
        dct_hp_hz=dct_hp_hz,
        hrf_duration_s=hrf_duration_s,
        bw_warmup_s=bw_warmup_s,
        bw_drive_scale=bw_drive_scale,
    )


def simulate_trial_sequence_bold(
    trial_neural_bjn: jax.Array,
    trial_design_bjk: jax.Array,
    rest_drive_n: jax.Array | None = None,
    dt_s: float = 0.125,
    tr_s: float = 2.0,
    mode: str = "hrf",
    dct_hp_hz: float = 0.0039,
    n_runs: int = 4,
    run_duration_s: float = 140.0,
    event_dur_s: float = 0.5,
    iti_range_s: tuple[float, float] = (1.5, 4.0),
    hrf_duration_s: float = 32.0,
    bw_warmup_s: float = 10.0,
    bw_drive_scale: float = 0.1,
    seed: int = 0,
) -> dict[str, jax.Array]:
    """Place individual simulated trials `(B, J, N)` with design `(B, J, K)` onto scanner runs.

    Preserves trial-to-trial circuit variability across scanner events so that:
    - `glm_betas` `(K, N)` captures matched HRF-convolved OLS condition/parametric contrasts,
    - `fc_total` `(N, N)` captures within-run total BOLD FC, and
    - `fc_residual` `(N, N)` captures genuine task-regressed intrinsic/state-dependent FC.
    """
    z = jnp.asarray(trial_neural_bjn, dtype=jnp.float32)
    c = jnp.asarray(trial_design_bjk, dtype=jnp.float32)
    B, J, N = z.shape
    K = c.shape[-1]
    M = B * J

    z_mn = z.reshape(M, N)
    c_mk = c.reshape(M, K)
    rest_row = (
        jnp.asarray(rest_drive_n, dtype=jnp.float32).reshape(1, N)
        if rest_drive_n is not None
        else jnp.zeros((1, N), dtype=jnp.float32)
    )
    z_pad = jnp.concatenate([rest_row, z_mn], axis=0)                     # (M+1, N)
    c_pad = jnp.concatenate([jnp.zeros((1, K), dtype=jnp.float32), c_mk], axis=0)  # (M+1, K)

    step_idx = jnp.asarray(
        make_trial_slot_index_schedule(
            n_trials_pool=M,
            n_runs=n_runs,
            run_duration_s=run_duration_s,
            dt_s=dt_s,
            event_dur_s=event_dur_s,
            iti_range_s=iti_range_s,
            seed=seed,
        )
    )  # (R, T_steps)
    u_rtn = z_pad[step_idx]        # (R, T_steps, N)
    design_rtk = c_pad[step_idx]   # (R, T_steps, K)

    return _run_schedule_hemodynamics(
        u_rtn=u_rtn,
        event_design_rtk=design_rtk,
        dt_s=dt_s,
        tr_s=tr_s,
        mode=mode,
        dct_hp_hz=dct_hp_hz,
        hrf_duration_s=hrf_duration_s,
        bw_warmup_s=bw_warmup_s,
        bw_drive_scale=bw_drive_scale,
    )
