"""Unit tests for Track 3/2/1 extensions: radial periphery, absent trials, forward EEG/BOLD,
hierarchical timescales, transient pre-cue WM, virtual lesions, and 76-region bilateral mode.
"""

import os
import jax
import jax.numpy as np
import numpy as onp

from vbjax.app.visual_search.data import (
    CELL_SIZE,
    IMAGE_SIZE,
    _render_cell_tile,
    generate_batch,
)
from vbjax.app.visual_search.forward_monitors import (
    compute_bold_drive,
    compute_laminar_dipole,
    compute_neuro_homotopy_losses,
    integrate_bold_and_fc,
    load_cortical_forward_geometry,
    monitor_eeg_window,
    project_eeg,
)
from vbjax.app.visual_search.model import (
    IDX_R_PFC,
    IDX_R_V1,
    agent_step,
    default_visual_search_hp,
    extract_patches,
    init_visual_search,
    load_checkpoint,
    load_right_connectome,
    make_cortical_timescale_vectors,
    make_fresh_state,
    periph_forward,
    sample_connectome,
)
from vbjax.app.visual_search.train import make_rollout


def _single_cell_image(color_idx: int, shape_id: int, bar_label: int, jx: int, jy: int) -> jax.Array:
    tile = _render_cell_tile(
        np.int32(color_idx), np.int32(shape_id), np.int32(bar_label), np.int32(jx), np.int32(jy)
    )
    grid = np.zeros((8, 8, CELL_SIZE, CELL_SIZE, 3), dtype=np.float32).at[1, 2].set(tile)
    return grid.transpose(0, 2, 1, 3, 4).reshape(1, IMAGE_SIZE, IMAGE_SIZE, 3)


def test_periph_radial_zero_orientation_leak_and_ring_square_separation():
    hp = default_visual_search_hp(steps_per_token=3, use_periph_radial=True, use_topdown_gain=True)
    c_anat, lengths, _ = load_right_connectome(38)
    params, _, _ = init_visual_search(hp, jax.random.PRNGKey(10), c_anat, lengths)
    pos0 = np.zeros((1, 2), dtype=np.float32)
    vis = np.zeros((1, 8, 8, 1), dtype=np.float32)
    tf = params.task_embed[np.array([0], dtype=np.int32)]

    for jx, jy in ((0, 0), (1, -1)):
        for shape_id in (0, 1):
            img_h = _single_cell_image(0, shape_id, 0, jx, jy)
            img_v = _single_cell_image(0, shape_id, 1, jx, jy)
            out_h = periph_forward(
                params, img_h, pos0, visited_mask=vis, task_feat=tf, use_topdown_gain=True, use_periph_radial=True
            )
            out_v = periph_forward(
                params, img_v, pos0, visited_mask=vis, task_feat=tf, use_topdown_gain=True, use_periph_radial=True
            )
            assert bool(np.array_equal(out_h, out_v)), f"Orientation leak detected at shape={shape_id}, j=({jx},{jy})"

    img_ring = _single_cell_image(0, 0, 0, 0, 0)
    img_sq = _single_cell_image(0, 1, 0, 0, 0)
    out_ring = periph_forward(params, img_ring, pos0, use_periph_radial=True)
    out_sq = periph_forward(params, img_sq, pos0, use_periph_radial=True)
    assert float(np.linalg.norm(out_ring - out_sq)) > 1e-2


def test_target_absent_3class_generator():
    batch = generate_batch(
        jax.random.PRNGKey(20), batch_size=128, n_objects=4, search_mode="conjunction", target_present_prob=0.5
    )
    lbls = onp.asarray(batch.labels)
    assert set(onp.unique(lbls).tolist()).issubset({0, 1, 2})
    absent = lbls == 2
    assert 35 < int(onp.sum(absent)) < 95
    assert onp.allclose(onp.asarray(batch.target_coords)[absent], -2.0)

    # Present-only backwards compatibility
    b_old = generate_batch(jax.random.PRNGKey(21), batch_size=16, n_objects=4, search_mode="feature")
    assert onp.all(onp.asarray(b_old.labels) < 2)


def test_forward_monitors_eeg_bold_and_differentiable_grads():
    geom = load_cortical_forward_geometry(38)
    assert geom["gain"].shape == (12, 38)
    assert float(onp.max(onp.abs(geom["gain"][:, 37]))) == 0.0  # rCC has area=0

    c_anat, lengths, _ = load_right_connectome(38)
    hp = default_visual_search_hp(steps_per_token=4)
    params, state_proto, lags = init_visual_search(hp, jax.random.PRNGKey(30), c_anat, lengths)
    state = make_fresh_state(state_proto, batch_size=4)
    batch = generate_batch(jax.random.PRNGKey(31), batch_size=4, n_objects=4)

    rollout_tr = make_rollout(hp, n_saccades=2, deterministic=True, return_traces=True)
    out = rollout_tr(params, state, lags, batch.images, batch.task_ids, None)
    assert len(out) == 10
    surp_all, x_all, y_all = out[6], out[8], out[9]
    assert x_all.shape == (4, 3, 4, 38, 64)
    assert y_all.shape == (4, 3, 4, 38, 64)

    gain = geom["gain_jax"]
    eeg_tr = project_eeg(gain, x_all, y_all, surp_all)
    assert eeg_tr.shape == (4, 3, 4, 12)
    dip_avg = monitor_eeg_window(gain, compute_laminar_dipole(x_all[0, 1], y_all[0, 1], surp_all[0, 1]))
    assert dip_avg.shape == (12,)

    # BOLD + Welford FC over synthetic multi-step stream
    x_seq = np.concatenate([x_all[b].reshape(-1, 38, 64) for b in range(4)], axis=0)
    y_seq = np.concatenate([y_all[b].reshape(-1, 38, 64) for b in range(4)], axis=0)
    s_seq = np.concatenate([surp_all[b].reshape(-1, 38, 2) for b in range(4)], axis=0)
    x_long = np.tile(x_seq, (6, 1, 1))
    y_long = np.tile(y_seq, (6, 1, 1))
    s_long = np.tile(s_seq, (6, 1, 1))
    drive = compute_bold_drive(x_long, y_long, s_long, mode="metabolic")
    bold_res = integrate_bold_and_fc(
        drive, dt_ms=5.0, warmup_steps=40, subsample_steps=4, active_mask=geom["active_mask"], c_anat=onp.asarray(c_anat)
    )
    assert not bold_res["has_nan"]
    assert bold_res["r1_frac"] < 0.95
    assert bold_res["eff_rank"] > 1.5

    c_sym = jax.device_put(0.5 * (onp.asarray(c_anat) + onp.asarray(c_anat).T))
    active_jax = jax.device_put(geom["active_mask"].astype(onp.float32))

    def neuro_obj(p):
        r = rollout_tr(p, state, lags, batch.images, batch.task_ids, None)
        met_l, n_l, _ = compute_neuro_homotopy_losses(gain, c_sym, active_jax, r[8], r[9], r[6])
        return met_l + n_l

    grads = jax.grad(neuro_obj)(params)
    assert float(np.linalg.norm(grads.core.W_Q)) > 1e-6
    assert float(np.linalg.norm(grads.conn_mu)) > 1e-6


def test_timescale_hierarchy_precue_lesion_and_bilateral_76():
    # 1. Hierarchical timescales
    hp_h = default_visual_search_hp(steps_per_token=3, timescale_mode="hierarchical", cue_mode="transient_precue")
    u_vec, leak_vec = make_cortical_timescale_vectors(hp_h)
    assert float(leak_vec[IDX_R_V1]) > 0.15
    assert float(leak_vec[IDX_R_PFC]) < 0.02

    c_anat, lengths, _ = load_right_connectome(38)
    params, state_proto, lags = init_visual_search(hp_h, jax.random.PRNGKey(40), c_anat, lengths)
    state = make_fresh_state(state_proto, batch_size=2)
    batch = generate_batch(jax.random.PRNGKey(41), batch_size=2, n_objects=2)

    # Pre-cue WM: gradients flow back to task_embed even when task_feat=0 during search
    rollout_pre = make_rollout(hp_h, n_saccades=2, deterministic=True)
    def cue_loss(p):
        lg = rollout_pre(p, state, lags, batch.images, batch.task_ids, None)[0]
        return np.mean(lg[:, -1, :] ** 2)
    g_pre = jax.grad(cue_loss)(params)
    assert float(np.linalg.norm(g_pre.task_embed)) > 1e-6

    # 2. Virtual lesion zeros node activity completely
    lesion = onp.ones((38,), dtype=onp.float32)
    lesion[IDX_R_V1] = 0.0
    rollout_les = make_rollout(hp_h, n_saccades=1, deterministic=True, lesion_mask=np.array(lesion), return_traces=True)
    res_les = rollout_les(params, state, lags, batch.images, batch.task_ids, None)
    assert float(np.max(np.abs(res_les[9][:, :, :, IDX_R_V1, :]))) == 0.0

    # 3. 76-region bilateral mode & empty hemifield silence
    c76, l76, names76 = load_right_connectome(76)
    assert len(names76) == 76 and c76.shape == (76, 76)
    hp_bi = default_visual_search_hp(n_regions=76, steps_per_token=3, bilateral_mode=True)
    p76, st76_proto, lags76 = init_visual_search(hp_bi, jax.random.PRNGKey(50), c76, l76)
    st76 = make_fresh_state(st76_proto, batch_size=2)
    c_b, _ = sample_connectome(p76, hp_bi, None, 2, deterministic=True)
    img_left_only = _single_cell_image(0, 0, 0, 0, 0)  # cell (2, 1) -> gx < 0
    pos0 = np.zeros((1, 2), dtype=np.float32)
    assert float(np.max(np.abs(periph_forward(p76, img_left_only, pos0, hemifield_filter="right")))) == 0.0
    patches = extract_patches(batch.images, np.zeros((2, 2), dtype=np.float32), hp_bi.patch_size)
    _, out76 = agent_step(p76, st76, batch.images, patches, np.zeros((2, 2), dtype=np.float32), batch.task_ids, c_b, lags76, hp_bi)
    assert out76[0].shape == (2, 2) and out76[1].shape == (2, 2)


def test_legacy_checkpoint_loading():
    ckpt = "runs/ablation_suite/vsearch_feature_v2/checkpoint.pkl"
    if os.path.exists(ckpt):
        params, hp, lags, _ = load_checkpoint(ckpt)
        assert hp.use_periph_radial is False
        assert hp.bilateral_mode is False
        assert params.core.C.shape == (38, 38)
