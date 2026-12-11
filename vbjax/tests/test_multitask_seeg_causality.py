"""Adversarial causality and fidelity tests for 40 Hz sEEG HGA extraction."""

import numpy as np
import pytest

from vbjax.app.multitask.data_prep import _extract_subject_hga_40hz_causal


def test_stage0c_100hz_burst_strictly_causal_pre_onset_zero():
    """Exact Stage 0C burst test: 100 Hz burst at t=3.000 s (bin 120) must have 0.0 pre-onset leak."""
    t = np.arange(3000) / 500.0
    burst = np.where((t >= 3.0) & (t < 3.6), np.sin(2 * np.pi * 100 * t), 0.0).astype(np.float32)
    output = _extract_subject_hga_40hz_causal(np.stack([burst, -burst]))[:, 0]
    null = _extract_subject_hga_40hz_causal(np.zeros((2, 3000), dtype=np.float32))[:, 0]

    assert output.shape == (240,)
    assert null.shape == (240,)
    max_pre_diff = float(np.max(np.abs(output[:120] - null[:120])))
    post_diff = float(np.max(np.abs(output[120:160] - null[120:160])))
    assert max_pre_diff == 0.0
    assert max_pre_diff <= 1e-7
    assert post_diff > 10.0


@pytest.mark.parametrize(
    ("sfreq", "bin_t0"),
    [
        (500.0, 120),
        (500.0, 121),
        (1000.0, 120),
        (512.0, 121),
    ],
)
def test_future_dc_step_and_impulse_zero_pre_onset_change(sfreq: float, bin_t0: int):
    """Future DC steps and impulses at bin >= t0 must produce exact 0.0 change in all bins < t0."""
    n_samp = int(round(6.0 * sfreq))
    j0 = int(np.ceil(bin_t0 * sfreq / 40.0))
    t = np.arange(n_samp) / sfreq
    rng = np.random.default_rng(17)
    base = (42.0 + 0.05 * rng.standard_normal((4, n_samp))).astype(np.float32)

    perturbed = base.copy()
    perturbed[:, j0:] += 15.0  # large future DC step
    perturbed[:, j0] += 50.0   # sharp impulse right at boundary
    perturbed[:, j0:] += (2.0 * np.sin(2 * np.pi * 100.0 * t[j0:])).astype(np.float32)

    out_base = _extract_subject_hga_40hz_causal(base, sfreq=sfreq)
    out_pert = _extract_subject_hga_40hz_causal(perturbed, sfreq=sfreq)

    expected_len = int(np.ceil(n_samp * 2 / 25)) if abs(sfreq - 500.0) < 1e-3 else int(np.ceil(n_samp * 40.0 / sfreq))
    assert out_base.shape == (expected_len, 4)
    assert out_pert.shape == (expected_len, 4)
    assert np.all(np.isfinite(out_base))
    assert np.all(np.isfinite(out_pert))
    assert float(np.max(np.abs(out_pert[:bin_t0] - out_base[:bin_t0]))) == 0.0
    assert float(np.max(np.abs(out_pert[bin_t0:] - out_base[bin_t0:]))) > 1.0


def test_100hz_amplitude_modulation_fidelity_and_shapes():
    """Verify 100 Hz envelope recovery fidelity and exact output shapes across channel chunks & lengths."""
    sfreq = 500.0
    n_samp = 5000  # 10 s -> 400 bins at 40 Hz
    t = np.arange(n_samp) / sfreq
    mod = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.6 * t))
    sig = (mod * np.sin(2 * np.pi * 100.0 * t)).astype(np.float32)

    # Also test >32 channels to exercise multi-chunk loop (chunk=32)
    raw = np.tile(sig[None, :], (40, 1))
    out = _extract_subject_hga_40hz_causal(raw, sfreq=sfreq)
    assert out.shape == (400, 40)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out[:, 0], out[:, 39])

    # After 0.5 s filter warmup (20 bins), recovered envelope should correlate tightly with true modulation
    t_40 = np.arange(400) / 40.0
    mod_40 = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.6 * t_40))
    env_rec = np.exp(out[20:, 0])
    r = float(np.corrcoef(env_rec, mod_40[20:])[0, 1])
    assert r > 0.97

    # Also check step-amplitude scaling fidelity: 3x carrier amplitude -> +log(3) in log-HGA plateau
    step_sig = np.where(t >= 4.0, 3.0 * np.sin(2 * np.pi * 100.0 * t), np.sin(2 * np.pi * 100.0 * t)).astype(np.float32)
    out_step = _extract_subject_hga_40hz_causal(step_sig[None, :], sfreq=sfreq)[:, 0]
    delta_log = float(np.mean(out_step[220:380]) - np.mean(out_step[40:150]))
    assert abs(delta_log - np.log(3.0)) < 0.05

    # Arbitrary non-multiple-of-25 lengths and empty input shape checks
    for n_test in (1, 12, 13, 25, 3001, 3013):
        x_test = np.zeros((3, n_test), dtype=np.float32)
        y_500 = _extract_subject_hga_40hz_causal(x_test, sfreq=500.0)
        y_512 = _extract_subject_hga_40hz_causal(x_test, sfreq=512.0)
        assert y_500.shape == (int(np.ceil(n_test * 2 / 25)), 3)
        assert y_512.shape == (int(np.ceil(n_test * 40.0 / 512.0)), 3)
    assert _extract_subject_hga_40hz_causal(np.zeros((3, 0), dtype=np.float32)).shape == (0, 3)
