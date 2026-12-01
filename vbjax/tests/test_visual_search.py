"""Unit & regression tests for the restarted CT-MHSA visual search agent."""

import tempfile
import os
import jax
import jax.numpy as np
import numpy as onp
import optax

from vbjax.app.visual_search.data import (
    CELL_SIZE,
    IMAGE_SIZE,
    _render_cell_tile,
    generate_batch,
)
from vbjax.app.visual_search.model import (
    agent_step,
    default_visual_search_hp,
    extract_patches,
    fovea_forward,
    init_visual_search,
    load_checkpoint,
    load_right_connectome,
    make_fresh_state,
    make_optimizer,
    periph_forward,
    sample_connectome,
    save_checkpoint,
)
from vbjax.app.visual_search.train import (
    TrainConfig,
    make_loss_fn,
    make_passive_rollout,
    make_rollout,
)


def test_zero_step0_fovea_and_zero_peripheral_leakage():
    batch = generate_batch(jax.random.PRNGKey(0), batch_size=64, n_objects=8, search_mode="feature")
    pos0 = np.zeros((64, 2), dtype=np.float32)
    fovea0 = extract_patches(batch.images, pos0, patch_size=24)
    assert float(np.max(np.abs(fovea0))) == 0.0

    # Counterfactual check: flipping bar orientation (0 vs 1) leaves 8x8 pooled periphery bit-identical
    tile_h = _render_cell_tile(np.int32(2), np.int32(0), np.int32(0), np.int32(1), np.int32(-1))
    tile_v = _render_cell_tile(np.int32(2), np.int32(0), np.int32(1), np.int32(1), np.int32(-1))
    grid_h = np.zeros((8, 8, CELL_SIZE, CELL_SIZE, 3), dtype=np.float32).at[2, 5].set(tile_h)
    grid_v = np.zeros((8, 8, CELL_SIZE, CELL_SIZE, 3), dtype=np.float32).at[2, 5].set(tile_v)
    img_h = grid_h.transpose(0, 2, 1, 3, 4).reshape(1, IMAGE_SIZE, IMAGE_SIZE, 3)
    img_v = grid_v.transpose(0, 2, 1, 3, 4).reshape(1, IMAGE_SIZE, IMAGE_SIZE, 3)
    periph_h = img_h.reshape(1, 8, 16, 8, 16, 3).mean(axis=(2, 4))
    periph_v = img_v.reshape(1, 8, 16, 8, 16, 3).mean(axis=(2, 4))
    assert float(np.max(np.abs(periph_h - periph_v))) == 0.0

    # Verify encoder outputs: empty fovea produces exact 0.0, peripheral encoder is bit-identical
    c_anat, lengths, _ = load_right_connectome(38)
    hp = default_visual_search_hp(steps_per_token=4)
    params, _, _ = init_visual_search(hp, jax.random.PRNGKey(12), c_anat, lengths)
    assert bool(np.all(fovea_forward(params, fovea0) == 0.0))
    assert bool(np.array_equal(periph_forward(params, img_h, pos0[:1]), periph_forward(params, img_v, pos0[:1])))
    dummy_vis = np.ones((1, 8, 8, 1), dtype=np.float32) * 0.5
    assert bool(np.array_equal(
        periph_forward(params, img_h, pos0[:1], visited_mask=dummy_vis),
        periph_forward(params, img_v, pos0[:1], visited_mask=dummy_vis),
    ))
    tf = params.task_embed[np.array([2], dtype=np.int32)]
    assert bool(np.array_equal(
        periph_forward(params, img_h, pos0[:1], visited_mask=dummy_vis, task_feat=tf, use_topdown_gain=True),
        periph_forward(params, img_v, pos0[:1], visited_mask=dummy_vis, task_feat=tf, use_topdown_gain=True),
    ))


def test_target_coordinate_alignment():
    batch = generate_batch(jax.random.PRNGKey(1), batch_size=16, n_objects=4, search_mode="conjunction")
    patches = extract_patches(batch.images, batch.target_coords, patch_size=24)
    # Center 5x5 region of each 24x24 crop [10:15, 10:15] must contain the 5 bar pixels
    center_sums = np.sum(patches[:, 10:15, 10:15, :], axis=(1, 2, 3))
    assert np.all(center_sums == 5.0)


def test_nonzero_policy_gradient_and_frozen_paper_core():
    c_anat, lengths, _ = load_right_connectome(38)
    hp = default_visual_search_hp(steps_per_token=4)
    params, state_proto, lags = init_visual_search(hp, jax.random.PRNGKey(2), c_anat, lengths)
    state = make_fresh_state(state_proto, batch_size=8)
    batch = generate_batch(jax.random.PRNGKey(3), batch_size=8, n_objects=2, search_mode="feature")

    rollout = make_rollout(hp, n_saccades=3, deterministic=False)
    cfg = TrainConfig(kl_beta=1e-4)
    loss_fn = make_loss_fn(rollout, hp, cfg)

    # Specifically test policy_loss gradient w.r.t. head_saccade_w (regression test for Bug 1)
    def policy_only_loss(p):
        _, aux = loss_fn(p, state, lags, batch.images, batch.task_ids, batch.labels, jax.random.PRNGKey(4), np.array(1.0))
        return aux["policy_loss"]

    pol_grads = jax.grad(policy_only_loss)(params)
    assert float(np.linalg.norm(pol_grads.head_saccade_w)) > 1e-6

    # Test full step freezes core.W_K, core.W_V, core.C, core.A
    (_, _aux), full_grads = jax.value_and_grad(loss_fn, has_aux=True)(
        params, state, lags, batch.images, batch.task_ids, batch.labels, jax.random.PRNGKey(4), np.array(1.0)
    )
    assert float(np.linalg.norm(full_grads.conn_mu)) > 0.0
    assert float(np.linalg.norm(full_grads.core.W_Q)) > 0.0

    opt = make_optimizer(params, 1e-2)
    opt_state = opt.init(params)
    updates, _ = opt.update(full_grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)

    assert np.array_equal(new_params.core.W_K, params.core.W_K)
    assert np.array_equal(new_params.core.W_V, params.core.W_V)
    assert np.array_equal(new_params.core.C, params.core.C)
    assert np.array_equal(new_params.core.A, params.core.A)
    assert not np.allclose(new_params.core.W_Q, params.core.W_Q)
    assert not np.allclose(new_params.core.W_Y, params.core.W_Y)


def test_variational_connectome_positivity_kl_and_ring_buffer():
    c_anat, lengths, _ = load_right_connectome(38)
    hp = default_visual_search_hp(steps_per_token=6)
    params, state_proto, lags = init_visual_search(hp, jax.random.PRNGKey(5), c_anat, lengths)

    # Zero-KL check when posterior == prior
    m_anat = (params.core.C > 0).astype(np.float32)
    m_new = (1.0 - np.eye(38, dtype=np.float32)) * (1.0 - m_anat)
    prior_var = (
        m_anat * (hp.prior_anat_std ** 2)
        + m_new * (hp.prior_new_std ** 2)
        + (1.0 - m_anat - m_new) * 1.0
    )
    params_prior = params._replace(conn_logvar=np.log(prior_var))
    c_batch, kl = sample_connectome(params_prior, hp, jax.random.PRNGKey(6), batch_size=4, deterministic=False)
    assert float(np.min(c_batch)) >= 0.0
    assert float(kl) >= 0.0 and float(kl) < 1e-4

    # Non-negative sampled connectome & KL with real params
    c_batch2, kl2 = sample_connectome(params, hp, jax.random.PRNGKey(7), batch_size=4, deterministic=False)
    assert c_batch2.shape == (4, 38, 38)
    assert float(np.min(c_batch2)) >= 0.0
    assert float(kl2) > 0.0

    # Ring buffer continuity across fixations (no dropped y_prev or zeroed slots)
    batch = generate_batch(jax.random.PRNGKey(8), batch_size=4, n_objects=2)
    state = make_fresh_state(state_proto, 4)
    pos = batch.target_coords
    patches = extract_patches(batch.images, pos, hp.patch_size)
    st1, _ = agent_step(params, state, batch.images, patches, pos, batch.task_ids, c_batch2, lags, hp)
    assert int(st1.step) == 6
    assert float(np.linalg.norm(st1.y_prev)) > 0.0
    # At steps_per_token=6 and L_max=4, all 4 slots of ring buffer must be populated (non-zero!)
    slot_norms = np.sqrt(np.sum(st1.history ** 2, axis=(1, 2, 3)))
    assert np.all(slot_norms > 0.0), f"Expected all ring buffer slots non-zero, got {slot_norms}"

    st2, _ = agent_step(params, st1, batch.images, patches, pos, batch.task_ids, c_batch2, lags, hp)
    assert int(st2.step) == 12
    assert np.all(np.sqrt(np.sum(st2.history ** 2, axis=(1, 2, 3))) > 0.0)


def test_checkpoint_roundtrip():
    c_anat, lengths, _ = load_right_connectome(38)
    hp = default_visual_search_hp(steps_per_token=4)
    params, _, lags = init_visual_search(hp, jax.random.PRNGKey(9), c_anat, lengths)
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "ckpt.pkl")
        save_checkpoint(path, params, hp, lags, extra={"tag": "test"})
        p2, hp2, l2, extra = load_checkpoint(path)
        assert hp2 == hp
        assert np.array_equal(l2, lags)
        assert np.allclose(p2.conn_mu, params.conn_mu)
        assert extra["tag"] == "test"


def test_ablation_action_modes_topdown_and_passive_rollout():
    c_anat, lengths, _ = load_right_connectome(38)
    batch = generate_batch(jax.random.PRNGKey(10), batch_size=4, n_objects=4, search_mode="conjunction")

    # 1. tanh_abs and grid64 action modes + top-down gain produce valid non-zero policy grads
    for mode in ("tanh_abs", "grid64"):
        hp_m = default_visual_search_hp(steps_per_token=3, action_mode=mode, use_topdown_gain=True)
        params_m, state_proto, lags = init_visual_search(hp_m, jax.random.PRNGKey(11), c_anat, lengths)
        state = make_fresh_state(state_proto, batch_size=4)
        rollout = make_rollout(hp_m, n_saccades=3, deterministic=False)
        loss_fn = make_loss_fn(rollout, hp_m, TrainConfig(ent_coef=0.02))

        def pol_loss(p):
            _, aux = loss_fn(p, state, lags, batch.images, batch.task_ids, batch.labels, jax.random.PRNGKey(12), np.array(1.0))
            return aux["policy_loss"] - 0.02 * aux["entropy"]

        grads = jax.grad(pol_loss)(params_m)
        if mode == "tanh_abs":
            assert float(np.linalg.norm(grads.head_saccade_w)) > 1e-6
        else:
            assert float(np.linalg.norm(grads.head_priority_w)) > 1e-6

        opt = make_optimizer(params_m, 1e-2, hp=hp_m)
        ost = opt.init(params_m)
        full_grads = jax.grad(lambda p: loss_fn(p, state, lags, batch.images, batch.task_ids, batch.labels, jax.random.PRNGKey(13), np.array(1.0))[0])(params_m)
        upd, _ = opt.update(full_grads, ost, params_m)
        new_p = optax.apply_updates(params_m, upd)
        assert np.array_equal(new_p.core.W_K, params_m.core.W_K)
        assert not np.allclose(new_p.cue_periph_w, params_m.cue_periph_w)

    # 2. Passive rollout matches shape (B, T+1, 2) and yields clean classification gradients
    hp_p = default_visual_search_hp(steps_per_token=3, use_topdown_gain=True)
    params_p, state_proto, lags = init_visual_search(hp_p, jax.random.PRNGKey(14), c_anat, lengths)
    state = make_fresh_state(state_proto, batch_size=4)
    passive_rollout = make_passive_rollout(hp_p)
    pos0 = np.zeros((4, 1, 2), dtype=np.float32)
    scanpaths = np.concatenate([pos0, batch.object_coords, pos0], axis=1)  # (4, 6, 2)
    logits_all, kl = jax.jit(passive_rollout)(
        params_p, state, lags, batch.images, batch.task_ids, scanpaths, jax.random.PRNGKey(15)
    )
    assert logits_all.shape == (4, 6, 2)
    assert float(kl) > 0.0
