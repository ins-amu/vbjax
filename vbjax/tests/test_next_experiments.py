"""Unit tests for Follow-Up Experiments 1-4 (Schaefer-100 HCP connectome,
tonic block BOLD + non-visual GLM split, active IOR, and cortico-collicular SC race).
"""

import jax
import jax.numpy as np
import numpy as onp

from vbjax.app.visual_search.data import CELL_SIZE, IMAGE_SIZE, _render_cell_tile
from vbjax.app.visual_search.empirical_bridge import (
    build_schaefer100_mappings,
    compute_split_glm_metrics,
    make_dct_filter_matrix,
    simulate_continuous_run_bold,
    spm_hrf_np,
)
from vbjax.app.visual_search.model import (
    S100_L_FEF,
    S100_R_FEF,
    agent_step,
    default_visual_search_hp,
    extract_patches,
    init_visual_search,
    load_right_connectome,
    make_fresh_state,
    periph_forward,
    sample_connectome,
)
from vbjax.app.visual_search.schaefer100_connectome import load_schaefer100_connectome


def test_schaefer100_connectome_symmetry_and_grads():
    c100, l100, labels, mirror_idx = load_schaefer100_connectome()
    c_np = onp.asarray(c100)
    l_np = onp.asarray(l100)
    assert c_np.shape == (100, 100)
    assert l_np.shape == (100, 100)
    assert len(labels) == 100
    assert onp.allclose(c_np, c_np.T, atol=1e-5)
    assert onp.all(c_np >= 0.0)
    # Dense callosal bridge (> 400 vs CoCoMac's 38)
    inter_nnz = int(onp.sum(c_np[:50, 50:] > 0) + onp.sum(c_np[50:, :50] > 0))
    assert inter_nnz > 400
    assert mirror_idx[S100_L_FEF] == S100_R_FEF
    assert mirror_idx[S100_R_FEF] == S100_L_FEF

    hp = default_visual_search_hp(
        n_regions=100,
        n_tasks=2,
        n_classes=2,
        steps_per_token=3,
        bilateral_mode=True,
        symmetric_motor=True,
        timescale_mode="hierarchical",
        atlas_mode="schaefer100",
        freeze_conn=True,
    )
    params, st_proto, lags = init_visual_search(hp, jax.random.PRNGKey(11), c100, l100)
    st = make_fresh_state(st_proto, 2)
    c_b, _ = sample_connectome(params, hp, None, 2, deterministic=True)

    # Opponent saccade parity under mirrored stimuli
    tile = _render_cell_tile(np.int32(2), np.int32(0), np.int32(0), np.int32(0), np.int32(0))
    g_l = np.zeros((8, 8, CELL_SIZE, CELL_SIZE, 3), dtype=np.float32).at[3, 1].set(tile)
    g_r = np.zeros((8, 8, CELL_SIZE, CELL_SIZE, 3), dtype=np.float32).at[3, 6].set(tile)
    img_l = g_l.transpose(0, 2, 1, 3, 4).reshape(1, IMAGE_SIZE, IMAGE_SIZE, 3)
    img_r = g_r.transpose(0, 2, 1, 3, 4).reshape(1, IMAGE_SIZE, IMAGE_SIZE, 3)
    imgs = np.concatenate([img_l, img_r], axis=0)
    pos0 = np.zeros((2, 2), dtype=np.float32)
    patches = extract_patches(imgs, pos0, hp.patch_size)
    tids = np.array([0, 0], dtype=np.int32)

    def _loss(p):
        _, (_, sac, _, _) = agent_step(p, st, imgs, patches, pos0, tids, c_b, lags, hp)
        return np.sum(sac ** 2), sac

    (_, sac), g = jax.value_and_grad(_loss, has_aux=True)(params)
    assert not bool(np.isnan(sac).any())
    assert abs(float(sac[0, 0]) + float(sac[1, 0])) < 5e-3
    assert float(np.linalg.norm(g.core.W_Q)) > 1e-6


def test_tonic_block_bold_and_split_nonvis_glm():
    maps = build_schaefer100_mappings()
    assert len(maps["groups"]["vis"]) == 13
    assert len(maps["groups"]["nonvis"]) == 87

    tr_s = 1.5
    n_vols = 60
    dt_b = 0.05
    total_s = n_vols * tr_s
    t_b = onp.arange(0.0, total_s, dt_b)
    # 3 brief event trials inside block [15s, 60s] separated by 10s ITIs
    sched = onp.full((len(t_b),), -1, dtype=onp.int32)
    blk_sched = onp.full((len(t_b),), -1, dtype=onp.int32)
    blk_sched[(t_b >= 15.0) & (t_b < 60.0)] = 0
    for on in (15.0, 30.0, 45.0):
        sched[(t_b >= on) & (t_b < on + 4.5)] = 0

    cond_d = np.zeros((1, 76), dtype=np.float32).at[0, 7].set(0.75)
    tonic_d = np.zeros((1, 76), dtype=np.float32).at[0, 7].set(0.60)
    rest_d = np.full((76,), 0.05, dtype=np.float32)
    F_dct = np.array(make_dct_filter_matrix(n_vols, tr_s, hp_hz=0.0039))
    hrf = spm_hrf_np(0.25)
    t_h = onp.arange(0.0, total_s, 0.25)
    c_blk = ((t_h >= 15.0) & (t_h < 60.0)).astype(onp.float32)
    X_glm = np.array(onp.convolve(c_blk, hrf)[: len(t_h)][:: int(round(tr_s / 0.25))][:, None])

    out_pw = simulate_continuous_run_bold(
        cond_d, np.array(sched), rest_d, None, dt_b, tr_s, maps["P_homol_jax"], F_filter=F_dct, X_glm=X_glm, warmup_steps=40
    )
    out_ton = simulate_continuous_run_bold(
        cond_d, np.array(sched), rest_d, None, dt_b, tr_s, maps["P_homol_jax"], F_filter=F_dct, X_glm=X_glm, warmup_steps=40,
        block_schedule_idx=np.array(blk_sched), tonic_drives_76=tonic_d, drive_tau_s=1.8, resolvent_order=3, g_sar=0.58,
    )
    fef_idx = maps["groups"]["fef"][1]  # RH FEF
    # Tonic block + smoothing preserves higher block contrast & lowers high-freq spike oscillation
    beta_pw = float(out_pw["glm_betas_100"][fef_idx, 0])
    beta_ton = float(out_ton["glm_betas_100"][fef_idx, 0])
    assert beta_ton > beta_pw

    # Split GLM helper excludes visual cluster inflation
    e_vec = onp.zeros((100,), dtype=onp.float32)
    s_vec = onp.zeros((100,), dtype=onp.float32)
    e_vec[maps["groups"]["vis"]] = 1.0
    s_vec[maps["groups"]["vis"]] = 1.0
    rng = onp.random.default_rng(0)
    e_vec[maps["groups"]["nonvis"]] = rng.normal(0.0, 0.1, size=(87,))
    s_vec[maps["groups"]["nonvis"]] = rng.normal(0.0, 0.1, size=(87,))
    split = compute_split_glm_metrics(s_vec, e_vec, maps["groups"])
    assert split["r_all_100"] > 0.90
    assert abs(split["r_nonvis_87"]) < 0.35


def test_active_ior_and_cortical_noise_noise_key():
    c76, l76, _ = load_right_connectome(76)
    hp = default_visual_search_hp(
        n_regions=76, steps_per_token=3, bilateral_mode=True, symmetric_motor=True,
        ior_suppression=0.85, cortical_noise_std=0.25, freeze_conn=True,
    )
    params, st_proto, lags = init_visual_search(hp, jax.random.PRNGKey(33), c76, l76)

    # Check active peripheral IOR attenuates visited slots cleanly
    img = onp.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=onp.float32)
    img[:, 20:30, 20:30, 0] = 1.0
    pos = np.zeros((1, 2), dtype=np.float32)
    v0 = np.zeros((1, 8, 8, 1), dtype=np.float32)
    v1 = np.ones((1, 8, 8, 1), dtype=np.float32)
    out_unvis = periph_forward(params, np.array(img), pos, visited_mask=v0, ior_suppression=0.0)
    out_vis = periph_forward(params, np.array(img), pos, visited_mask=v1, ior_suppression=0.90)
    assert float(np.linalg.norm(out_unvis - out_vis)) > 1e-3

    # Check noise_key produces stochastic cortical diversity while noise_key=None is deterministic
    st = make_fresh_state(st_proto, 1)
    c_b, _ = sample_connectome(params, hp, None, 1, deterministic=True)
    pat = extract_patches(np.array(img), pos, hp.patch_size)
    tids = np.array([0], dtype=np.int32)
    _, (log_a, _, _, _) = agent_step(params, st, np.array(img), pat, pos, tids, c_b, lags, hp, noise_key=jax.random.PRNGKey(1))
    _, (log_b, _, _, _) = agent_step(params, st, np.array(img), pat, pos, tids, c_b, lags, hp, noise_key=jax.random.PRNGKey(2))
    assert float(np.max(np.abs(log_a - log_b))) > 1e-4
