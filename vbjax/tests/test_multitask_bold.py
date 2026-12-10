"""Physics, autodiff, convergence, and anti-confound tests for `bold_operator.py`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

from vbjax.app.multitask.bold_operator import (
    bw_integrate_timeseries,
    hrf_convolve_timeseries,
    make_scanner_event_schedule,
    simulate_event_schedule_bold,
    simulate_trial_sequence_bold,
    spm_double_gamma_hrf,
)


def test_spm_hrf_properties_and_strict_causality():
    h = spm_double_gamma_hrf(dt_s=0.025, duration_s=32.0)
    assert h.shape == (1280,)
    assert onp.isclose(float(jnp.sum(h)), 1.0, atol=1e-5)
    # Peak occurs near 5 s (index ~200), undershoot near 15 s (index ~600)
    peak_t = int(jnp.argmax(h)) * 0.025
    trough_t = int(jnp.argmin(h)) * 0.025
    assert 4.5 <= peak_t <= 5.5
    assert 14.0 <= trough_t <= 16.5

    # Strict causality: impulse at t_imp must produce identically 0 output for all t < t_imp
    T, t_imp = 400, 120
    u = jnp.zeros((T, 1, 2), dtype=jnp.float32).at[t_imp, 0, 0].set(1.0)
    y = hrf_convolve_timeseries(u, dt_s=0.025, tr_s=0.025, duration_s=32.0, warmup_s=0.0, dct_hp_hz=0.0)
    assert float(jnp.max(jnp.abs(y[:t_imp, 0, 0]))) < 1e-6
    assert float(jnp.max(jnp.abs(y[:, 0, 1]))) < 1e-6  # zero cross-parcel leakage
    assert float(jnp.max(y[t_imp:, 0, 0])) > 1e-4


@pytest.mark.parametrize("mode", ["hrf", "bw"])
def test_5hz_ringing_attenuation_exceeds_20db(mode: str):
    """5 Hz sinusoid (200 ms flashing trials at dt=25 ms) must be attenuated > 20 dB vs 0.03 Hz."""
    dt_s = 0.025
    duration_s = 160.0
    n_steps = int(round(duration_s / dt_s))
    t = onp.arange(n_steps, dtype=onp.float32) * dt_s

    u_slow = jnp.asarray((1.0 + 0.5 * onp.sin(2.0 * onp.pi * 0.03 * t))[:, None, None])
    u_fast = jnp.asarray((1.0 + 0.5 * onp.sin(2.0 * onp.pi * 5.0 * t))[:, None, None])

    if mode == "hrf":
        y_slow = hrf_convolve_timeseries(u_slow, dt_s=dt_s, tr_s=dt_s, duration_s=32.0, warmup_s=32.0, dct_hp_hz=0.0)
        y_fast = hrf_convolve_timeseries(u_fast, dt_s=dt_s, tr_s=dt_s, duration_s=32.0, warmup_s=32.0, dct_hp_hz=0.0)
    else:
        y_slow = bw_integrate_timeseries(u_slow, dt_s=dt_s, tr_s=dt_s, warmup_s=10.0, drive_scale=0.1, dct_hp_hz=0.0)
        y_fast = bw_integrate_timeseries(u_fast, dt_s=dt_s, tr_s=dt_s, warmup_s=10.0, drive_scale=0.1, dct_hp_hz=0.0)
        # Measure steady-state response after initial 32 s transient
        trim = int(round(32.0 / dt_s))
        y_slow = y_slow[trim:]
        y_fast = y_fast[trim:]

    std_slow = float(jnp.std(y_slow))
    std_fast = float(jnp.std(y_fast))
    gain = std_fast / (std_slow + 1e-12)
    atten_db = -20.0 * onp.log10(max(gain, 1e-12))

    assert std_slow > 1e-3
    assert gain < 0.1, f"{mode}: 5 Hz gain={gain:.5f} (atten={atten_db:.2f} dB) must be < 0.1 (> 20 dB)"
    assert gain * gain < 0.01
    assert atten_db > 20.0


@pytest.mark.parametrize("mode", ["hrf", "bw"])
def test_finite_difference_directional_gradient_check(mode: str):
    """Verify jax.grad matches central finite differences within < 1% relative error."""
    rng = onp.random.default_rng(17)

    # 1. Direct timeseries operator directional derivative check (unit-RMS perturbation for float32 FD stability)
    T, B, N = 160, 2, 4
    dt_s = 0.25
    u0 = jnp.asarray(0.5 + 0.2 * rng.normal(size=(T, B, N)).astype(onp.float32))
    v_dir = jnp.asarray(rng.normal(size=(T, B, N)).astype(onp.float32))
    v_dir = v_dir / jnp.sqrt(jnp.mean(v_dir ** 2))
    w_out = jnp.asarray(rng.normal(size=(T // 8, B, N)).astype(onp.float32))

    def _loss_ts(u):
        if mode == "hrf":
            y = hrf_convolve_timeseries(u, dt_s=dt_s, tr_s=2.0, duration_s=32.0, warmup_s=0.0, dct_hp_hz=0.0039)
        else:
            y = bw_integrate_timeseries(u, dt_s=dt_s, tr_s=2.0, warmup_s=4.0, drive_scale=0.1, dct_hp_hz=0.0039)
        return jnp.sum(y * w_out)

    g_ts = jax.grad(_loss_ts)(u0)
    assert jnp.all(jnp.isfinite(g_ts))
    dir_ad = float(jnp.sum(g_ts * v_dir))
    eps = 2e-2 if mode == "bw" else 1e-3
    dir_fd = float((_loss_ts(u0 + eps * v_dir) - _loss_ts(u0 - eps * v_dir)) / (2.0 * eps))
    rel_err_ts = abs(dir_ad - dir_fd) / max(abs(dir_fd), 1e-6)
    assert rel_err_ts < 0.01, f"{mode} timeseries grad rel_err={rel_err_ts:.5f} (ad={dir_ad}, fd={dir_fd})"

    # 2. End-to-end simulate_event_schedule_bold -> glm_betas + fc_total directional gradient check
    K, N_r = 2, 5
    cond0 = jnp.asarray(0.4 + 0.2 * rng.normal(size=(3, K, N_r)).astype(onp.float32))
    d_cond = jnp.asarray(rng.normal(size=(3, K, N_r)).astype(onp.float32))
    d_cond = d_cond / jnp.sqrt(jnp.mean(d_cond ** 2))
    w_beta = jnp.asarray(rng.normal(size=(K, N_r)).astype(onp.float32))
    w_fc = jnp.asarray(rng.normal(size=(N_r, N_r)).astype(onp.float32))
    design = jnp.asarray(
        make_scanner_event_schedule(K, n_runs=3, run_duration_s=120.0, dt_s=0.25, seed=9)
    )
    # Small full-rank background avoids rank-2 r=0.99999 arctanh singularity in finite-difference curvature
    bg_fd = jnp.asarray(rng.normal(0.0, 0.15, size=(3, design.shape[1], N_r)).astype(onp.float32))

    def _loss_sched(c_in):
        out = simulate_event_schedule_bold(
            c_in,
            event_design_tk=design,
            dt_s=0.25,
            tr_s=2.0,
            mode=mode,
            dct_hp_hz=0.0039,
            background_neural_rtn=bg_fd,
            bw_warmup_s=4.0,
            bw_drive_scale=0.1,
        )
        return jnp.sum(out["glm_betas"] * w_beta) + 0.5 * jnp.sum(out["fc_total"] * w_fc)

    g_sched = jax.grad(_loss_sched)(cond0)
    assert jnp.all(jnp.isfinite(g_sched))
    ad_s = float(jnp.sum(g_sched * d_cond))
    eps_s = 1e-2 if mode == "bw" else 1e-3
    fd_s = float((_loss_sched(cond0 + eps_s * d_cond) - _loss_sched(cond0 - eps_s * d_cond)) / (2.0 * eps_s))
    rel_err_s = abs(ad_s - fd_s) / max(abs(fd_s), 1e-6)
    assert rel_err_s < 0.01, f"{mode} schedule grad rel_err={rel_err_s:.5f} (ad={ad_s}, fd={fd_s})"


def test_bw_positivity_steady_state_warmup_and_dt_halving_convergence():
    """Verify (f, v, q) > 0, zero resting BOLD drift after warmup, and dt-halving convergence < 2%."""
    dt_coarse = 0.025
    dt_fine = 0.0125
    dur_s = 40.0

    # 1. Resting constant input -> exact zero BOLD drift & steady state (0, 1, 1, 1)
    u_rest = jnp.full((int(round(dur_s / dt_coarse)), 2, 4), 0.75, dtype=jnp.float32)
    # Also test settling from a perturbed initial state via warmup_s=24.0 (~7.8 Friston decay constants)
    pert_init = jnp.stack(
        [
            jnp.full((2, 4), 0.15, dtype=jnp.float32),
            jnp.full((2, 4), 1.25, dtype=jnp.float32),
            jnp.full((2, 4), 1.10, dtype=jnp.float32),
            jnp.full((2, 4), 0.90, dtype=jnp.float32),
        ],
        axis=0,
    )
    y_rest, sfvq_rest = bw_integrate_timeseries(
        u_rest, dt_s=dt_coarse, tr_s=1.0, warmup_s=24.0, drive_scale=0.1,
        dct_hp_hz=0.0, init_state=pert_init, return_states=True,
    )
    assert float(jnp.max(jnp.abs(y_rest))) < 5e-3
    assert float(jnp.min(sfvq_rest[:, 1:])) > 0.0

    # Exact steady-state start -> strictly zero BOLD drift
    y_rest_exact = bw_integrate_timeseries(
        u_rest, dt_s=dt_coarse, tr_s=1.0, warmup_s=10.0, drive_scale=0.1, dct_hp_hz=0.0,
    )
    assert float(jnp.max(jnp.abs(y_rest_exact))) < 1e-6

    # 2. Extreme negative/positive pulses -> positivity clamp prevents NaN and keeps (f, v, q) > 0
    t_c = onp.arange(int(round(dur_s / dt_coarse)), dtype=onp.float32) * dt_coarse
    u_extreme = jnp.asarray((5.0 * onp.sin(2.0 * onp.pi * 0.1 * t_c))[:, None, None])
    y_ext, sfvq_ext = bw_integrate_timeseries(
        u_extreme, dt_s=dt_coarse, tr_s=0.5, warmup_s=10.0, drive_scale=1.0,
        dct_hp_hz=0.0, return_states=True,
    )
    assert jnp.all(jnp.isfinite(y_ext))
    assert jnp.all(jnp.isfinite(sfvq_ext))
    assert float(jnp.min(sfvq_ext[:, 1:])) >= 1e-3

    # 3. dt-halving convergence: dt=0.025 s vs dt=0.0125 s on smooth stimulus (< 2% rel error)
    t_f = onp.arange(int(round(dur_s / dt_fine)), dtype=onp.float32) * dt_fine
    u_c = jnp.asarray((0.8 + 0.6 * onp.sin(2.0 * onp.pi * 0.05 * t_c) + 0.3 * onp.cos(2.0 * onp.pi * 0.12 * t_c))[:, None, None])
    u_f = jnp.asarray((0.8 + 0.6 * onp.sin(2.0 * onp.pi * 0.05 * t_f) + 0.3 * onp.cos(2.0 * onp.pi * 0.12 * t_f))[:, None, None])

    y_c = bw_integrate_timeseries(u_c, dt_s=dt_coarse, tr_s=0.5, warmup_s=10.0, drive_scale=0.1, dct_hp_hz=0.0)
    y_f = bw_integrate_timeseries(u_f, dt_s=dt_fine, tr_s=0.5, warmup_s=10.0, drive_scale=0.1, dct_hp_hz=0.0)
    assert y_c.shape == y_f.shape
    rel_err = float(jnp.linalg.norm(y_c - y_f) / (jnp.linalg.norm(y_f) + 1e-8))
    assert rel_err < 0.02, f"BW dt-halving rel_err={rel_err:.5f} >= 0.02"


@pytest.mark.parametrize("mode", ["hrf", "bw"])
def test_task_regressed_residual_fc_removes_design_locked_coactivation(mode: str):
    """On a 2-condition schedule with uncorrelated background, fc_residual removes task coactivation."""
    rng = onp.random.default_rng(101)
    N, K, R = 8, 2, 6
    # Strong shared spatial pattern driven by condition 0 vs condition 1
    cond_drives = jnp.asarray(
        onp.stack(
            [
                onp.array([1.2, 1.1, 1.0, 0.9, 0.2, 0.2, 0.1, 0.1], dtype=onp.float32),
                onp.array([0.2, 0.2, 0.1, 0.1, 1.2, 1.1, 1.0, 0.9], dtype=onp.float32),
            ],
            axis=0,
        )
    )
    design = jnp.asarray(
        make_scanner_event_schedule(K, n_runs=R, run_duration_s=160.0, dt_s=0.25, seed=7)
    )
    # Add independent zero-correlation background noise across parcels
    bg_noise = jnp.asarray(rng.normal(0.0, 0.20, size=(R, design.shape[1], N)).astype(onp.float32))

    out = simulate_event_schedule_bold(
        cond_drives,
        event_design_tk=design,
        dt_s=0.25,
        tr_s=2.0,
        mode=mode,
        dct_hp_hz=0.0039,
        background_neural_rtn=bg_noise,
        bw_warmup_s=8.0,
        bw_drive_scale=0.1,
    )
    assert out["bold_runs"].shape == (R, 80, N)
    assert out["glm_betas"].shape == (K, N)
    assert out["fc_total"].shape == (N, N)
    assert out["fc_residual"].shape == (N, N)

    iu, ju = onp.triu_indices(N, k=1)
    mean_abs_total = float(onp.mean(onp.abs(onp.asarray(out["fc_total"])[iu, ju])))
    mean_abs_resid = float(onp.mean(onp.abs(onp.asarray(out["fc_residual"])[iu, ju])))
    assert mean_abs_total > 0.40, f"{mode}: expected strong task coactivation in fc_total, got {mean_abs_total:.4f}"
    assert mean_abs_resid < 0.25 * mean_abs_total, (
        f"{mode}: fc_residual ({mean_abs_resid:.4f}) failed to remove design-locked coactivation ({mean_abs_total:.4f})"
    )

    # Pure zero-noise condition-locked signal in HRF mode must leave ~0 residual FC
    if mode == "hrf":
        out_pure = simulate_event_schedule_bold(
            cond_drives, event_design_tk=design, dt_s=0.25, tr_s=2.0, mode="hrf", dct_hp_hz=0.0039,
        )
        pure_resid = float(onp.max(onp.abs(onp.asarray(out_pure["fc_residual"])[iu, ju])))
        assert pure_resid < 1e-4


@pytest.mark.parametrize("mode", ["hrf", "bw"])
def test_zero_sc_noise_guarantee_independent_parcels_stay_uncorrelated(mode: str):
    """Independent per-parcel drives must produce near-zero off-diagonal FC (zero SC-noise injection)."""
    rng = onp.random.default_rng(2026)
    R, N = 20, 10
    dt_s = 0.25
    T_steps = int(round(192.0 / dt_s))
    # Independent parcel drives (identical marginal distribution, zero cross-parcel correlation)
    u_indep = jnp.asarray(rng.normal(0.5, 0.4, size=(T_steps, R, N)).astype(onp.float32))

    if mode == "hrf":
        bold_trn = hrf_convolve_timeseries(u_indep, dt_s=dt_s, tr_s=2.0, duration_s=32.0, warmup_s=32.0, dct_hp_hz=0.0039)
    else:
        bold_trn = bw_integrate_timeseries(u_indep, dt_s=dt_s, tr_s=2.0, warmup_s=8.0, drive_scale=0.1, dct_hp_hz=0.0039)

    from vbjax.app.multitask.scoring import compute_within_run_fc
    fc = onp.asarray(compute_within_run_fc(jnp.swapaxes(bold_trn, 0, 1)))
    iu, ju = onp.triu_indices(N, k=1)
    mean_abs_offdiag = float(onp.mean(onp.abs(fc[iu, ju])))
    max_abs_offdiag = float(onp.max(onp.abs(fc[iu, ju])))
    assert mean_abs_offdiag < 0.08, f"{mode}: spurious off-diagonal FC mean={mean_abs_offdiag:.4f}"
    assert max_abs_offdiag < 0.25, f"{mode}: spurious off-diagonal FC max={max_abs_offdiag:.4f}"


@pytest.mark.parametrize("mode", ["hrf", "bw"])
def test_simulate_trial_sequence_bold_preserves_gradients_and_glm_recovery(mode: str):
    """simulate_trial_sequence_bold recovers condition contrasts & backprops finite gradients."""
    rng = onp.random.default_rng(55)
    B, J, N = 4, 7, 6
    cond_lbl = (rng.random((B, J)) < 0.5).astype(onp.float32)
    design = jnp.asarray(onp.stack([cond_lbl, 1.0 - cond_lbl], axis=-1))  # (B, J, 2)
    true_diff = onp.array([1.0, 0.8, 0.4, -0.4, -0.8, -1.0], dtype=onp.float32)
    trials = jnp.asarray(
        0.5 + cond_lbl[..., None] * true_diff[None, None, :]
        + rng.normal(0.0, 0.1, size=(B, J, N)).astype(onp.float32)
    )
    rest = jnp.full((N,), 0.4, dtype=jnp.float32)

    def _obj(tr_in):
        out = simulate_trial_sequence_bold(
            tr_in, design, rest_drive_n=rest, dt_s=0.25, tr_s=2.0, mode=mode,
            n_runs=3, run_duration_s=120.0, bw_warmup_s=4.0, seed=11,
        )
        contrast = out["glm_betas"][0] - out["glm_betas"][1]
        return jnp.sum(contrast * jnp.asarray(true_diff)) + 0.1 * jnp.sum(out["fc_total"] ** 2)

    out = simulate_trial_sequence_bold(
        trials, design, rest_drive_n=rest, dt_s=0.25, tr_s=2.0, mode=mode,
        n_runs=3, run_duration_s=120.0, bw_warmup_s=4.0, seed=11,
    )
    contrast_est = onp.asarray(out["glm_betas"][0] - out["glm_betas"][1])
    r_contrast = float(onp.corrcoef(contrast_est, true_diff)[0, 1])
    assert r_contrast > 0.95, f"{mode}: GLM contrast recovery r={r_contrast:.4f}"

    g = jax.grad(_obj)(trials)
    assert jnp.all(jnp.isfinite(g))
    assert float(jnp.linalg.norm(g)) > 1e-4
