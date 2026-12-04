"""Unit tests for continuous foveal stream rollout, 34-ch CAR EEG monitors, and
OpenNeuro ds000116 (Visual Oddball) + ds000148 (Figural 2-Back + Lures) generators.
"""

import jax
import jax.numpy as np
import numpy as onp

from vbjax.app.visual_search.data import IMAGE_SIZE
from vbjax.app.visual_search.empirical_bridge import (
    build_schaefer100_mappings,
    make_dct_filter_matrix,
    simulate_continuous_run_bold,
    spm_hrf_np,
)
from vbjax.app.visual_search.fit_ds000116 import make_ds000116_stream_batch
from vbjax.app.visual_search.fit_ds000148 import FIGURES_8_EQUATED, make_ds000148_stream_batch
from vbjax.app.visual_search.forward_monitors import (
    build_custom_eeg_leadfield,
    build_schaefer100_eeg_leadfield,
    compute_erp_dipole,
)
from vbjax.app.visual_search.model import (
    default_visual_search_hp,
    init_visual_search,
    load_right_connectome,
    make_fresh_state,
)
from vbjax.app.visual_search.train import make_stream_rollout


def test_stream_rollout_memory_persistence_vs_reset():
    c76, l76, _ = load_right_connectome(76)
    hp = default_visual_search_hp(
        n_regions=76,
        n_tasks=2,
        n_classes=2,
        dt=10.0,
        v_c=10.0,
        lam=0.25,
        steps_per_token=6,
        bilateral_mode=True,
        symmetric_motor=True,
        timescale_mode="hierarchical",
        freeze_conn=True,
    )
    params, st_proto, lags = init_visual_search(hp, jax.random.PRNGKey(17), c76, l76)
    st = make_fresh_state(st_proto, 2)

    rng = onp.random.default_rng(7)
    b = make_ds000148_stream_batch(rng, 2, seq_len=3, base_rate_mode="balanced_train", slot_mode="pfc_2slot")
    imgs_base = onp.asarray(b["images_seq"])
    # Same trial-1 & trial-2 images, different trial-0 image
    imgs_alt = imgs_base.copy()
    imgs_alt[:, 0] = onp.roll(imgs_alt[:, 0], shift=3, axis=1) * 1.3
    tids = b["task_ids_seq"]

    roll_cont = make_stream_rollout(hp, post_blank_steps=2, deterministic_conn=True, return_traces=True, reset_each_trial=False)
    roll_reset = make_stream_rollout(hp, post_blank_steps=2, deterministic_conn=True, return_traces=False, reset_each_trial=True)

    log_a, slog_a, _, _, _, x_a, y_a = roll_cont(params, st, lags, np.array(imgs_base), tids, None)
    log_b, slog_b, _, _, _, _, _ = roll_cont(params, st, lags, np.array(imgs_alt), tids, None)
    assert x_a.shape == (2, 3, 8, 76, 64)
    assert y_a.shape == (2, 3, 8, 76, 64)
    assert slog_a.shape == (2, 3, 8, 2)
    # Continuous M carries trial-0 state into trial-1 and trial-2
    assert float(np.max(np.abs(log_a[:, 1, :] - log_b[:, 1, :]))) > 1e-4
    assert float(np.max(np.abs(slog_a[:, 1, 2, :] - slog_b[:, 1, 2, :]))) > 1e-4

    # Reset M=0 isolates trial-1 completely from trial-0
    log_ra, _, _, _, _ = roll_reset(params, st, lags, np.array(imgs_base), tids, None)
    log_rb, _, _, _, _ = roll_reset(params, st, lags, np.array(imgs_alt), tids, None)
    assert float(np.max(np.abs(log_ra[:, 1, :] - log_rb[:, 1, :]))) < 1e-5

    # Differentiable gradient check across stream rollout
    def _loss(p):
        lgs, slgs, _, _, _ = roll_cont(p, st, lags, np.array(imgs_base), tids, None)[:5]
        return np.sum(lgs ** 2) + np.sum(slgs ** 2)

    loss_val, grads = jax.value_and_grad(_loss)(params)
    assert onp.isfinite(float(loss_val))
    assert float(np.linalg.norm(grads.core.W_Q)) > 1e-6
    assert float(np.linalg.norm(grads.head_answer_w)) > 1e-6


def test_ds000116_34ch_leadfield_and_zero_drift_glm():
    # Build 34 unit-sphere ALS electrodes scaled to 95 mm
    thetas = onp.linspace(-onp.pi, onp.pi, 34, endpoint=False)
    phis = onp.linspace(0.05, 0.9 * onp.pi / 2.0, 34)
    xyz = 95.0 * onp.stack(
        [onp.cos(phis) * onp.cos(thetas), onp.cos(phis) * onp.sin(thetas), onp.sin(phis)],
        axis=-1,
    ).astype(onp.float32)
    lf76 = build_custom_eeg_leadfield(xyz, n_regions=76, common_avg_ref=True)
    lf100 = build_schaefer100_eeg_leadfield(xyz, common_avg_ref=True)
    g76, g100 = lf76["gain"], lf100["gain"]
    assert g76.shape == (34, 76) and g100.shape == (34, 100)
    # CAR zero column-mean & zero callosal columns
    assert float(onp.max(onp.abs(onp.mean(g76, axis=0)))) < 1e-5
    assert float(onp.max(onp.abs(onp.mean(g100, axis=0)))) < 1e-5
    assert float(onp.max(onp.abs(g76[:, 37]))) == 0.0
    assert float(onp.max(onp.abs(g76[:, 75]))) == 0.0

    # ERP dipole ablation check
    x = np.ones((2, 4, 76, 64), dtype=np.float32) * 0.2
    y = np.ones((2, 4, 76, 64), dtype=np.float32) * 0.5
    s = np.ones((2, 4, 76, 2), dtype=np.float32) * 0.3
    d_comb = compute_erp_dipole(x, y, s, surp_weight=0.45, firing_weight=0.55)
    d_surp = compute_erp_dipole(x, y, s, surp_weight=1.0, firing_weight=0.0)
    d_fire = compute_erp_dipole(x, y, s, surp_weight=0.0, firing_weight=1.0)
    assert d_comb.shape == (2, 4, 76)
    assert float(np.min(d_surp)) > 0.0 and float(np.min(d_fire)) > 0.0

    # Zero-drift exact integer BOLD/HRF alignment for ds000148 (TR=1.8 s, n_vols=262)
    tr_s, n_vols, dt_b = 1.8, 262, 0.05
    total_s = tr_s * n_vols  # 471.6 s -> exactly 9432 steps
    assert round(total_s / dt_b) == 9432
    t_b = onp.arange(0, 9432, dtype=onp.float64) * dt_b
    t_h = onp.arange(0, 9432, dtype=onp.float64) * dt_b
    sched = onp.full((9432,), -1, dtype=onp.int32)
    c_evt = onp.zeros((9432,), dtype=onp.float32)
    # Place events near both start (20s) and late scan (430s) to verify zero cumulative phase drift
    for on in (20.0, 75.0, 140.0, 230.0, 310.0, 410.0, 445.0):
        sched[(t_b >= on) & (t_b < on + 1.5)] = 0
        c_evt[(t_h >= on) & (t_h < on + 1.5)] = 1.0
    hrf = spm_hrf_np(dt_b)
    X_glm = np.array(onp.convolve(c_evt, hrf)[:9432][::36][:, None])
    F_dct = np.array(make_dct_filter_matrix(n_vols, tr_s, hp_hz=0.0039))
    maps = build_schaefer100_mappings()

    cond_d = np.zeros((1, 76), dtype=np.float32).at[0, 18].set(0.85).at[0, 56].set(0.85)  # bilateral PFCDL driven cleanly
    rest_d = np.full((76,), 0.05, dtype=np.float32)
    out = simulate_continuous_run_bold(
        cond_d, np.array(sched), rest_d, None, dt_b, tr_s, maps["P_homol_jax"], F_filter=F_dct, X_glm=X_glm, warmup_steps=80
    )
    betas = onp.asarray(out["glm_betas_100"][:, 0])
    pfc_l_idx = maps["groups"]["pfcl"]
    assert float(onp.mean(betas[pfc_l_idx])) > 0.40


def test_ds000148_luminance_matched_figures_and_2back_stream():
    # All 8 geometric figures must have strictly identical luminance pixel-sum energy
    sums = onp.sum(FIGURES_8_EQUATED, axis=(1, 2))
    assert FIGURES_8_EQUATED.shape == (8, 20, 20)
    assert float(onp.max(sums) - onp.min(sums)) < 1e-4

    rng = onp.random.default_rng(42)
    b148 = make_ds000148_stream_batch(rng, 8, seq_len=16, base_rate_mode="balanced_train", slot_mode="pfc_2slot")
    imgs = onp.asarray(b148["images_seq"])
    tts = b148["trial_types"]
    fids = b148["fig_ids"]
    lbls = b148["labels"]
    tids = onp.asarray(b148["task_ids_seq"])

    trial_lums = onp.sum(imgs, axis=(2, 3, 4))
    assert float(onp.max(trial_lums) - onp.min(trial_lums)) < 1e-3
    # Verify alternating slot tag and strict 2-back vs 1-back definition
    assert onp.array_equal(tids[0], onp.arange(16) % 2)
    for b in range(8):
        for t in range(2, 16):
            if tts[b, t] == 1:
                assert fids[b, t] == fids[b, t - 2] and fids[b, t] != fids[b, t - 1]
                assert lbls[b, t] == 1
            elif tts[b, t] == 2:
                assert fids[b, t] == fids[b, t - 1] and fids[b, t] != fids[b, t - 2]
                assert lbls[b, t] == 0
            else:
                assert fids[b, t] != fids[b, t - 1] and fids[b, t] != fids[b, t - 2]
                assert lbls[b, t] == 0

    # Also check ds000116 canonical vs size_equated oddball batches
    b116_eq = make_ds000116_stream_batch(rng, 6, seq_len=16, p_target=0.20, stim_mode="size_equated", force_min_targets=1)
    assert onp.all(b116_eq["labels"][:, :2] == 0)
    assert onp.all(onp.sum(b116_eq["labels"][:, 2:], axis=1) >= 1)
    eq_imgs = onp.asarray(b116_eq["images_seq"])
    assert float(onp.max(onp.sum(eq_imgs, axis=(2, 3, 4))) - onp.min(onp.sum(eq_imgs, axis=(2, 3, 4)))) < 6.0
