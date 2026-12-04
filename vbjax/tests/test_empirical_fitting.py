"""Unit tests for empirical fMRI fitting bridge, parcellation mapping, and symmetric motor wiring."""

import jax
import jax.numpy as np
import numpy as onp

from vbjax.app.visual_search.data import CELL_SIZE, IMAGE_SIZE, _render_cell_tile
from vbjax.app.visual_search.empirical_bridge import (
    build_schaefer100_mappings,
    make_dct_filter_matrix,
    predict_differentiable_rt,
    simulate_continuous_run_bold,
    spm_hrf_np,
)
from vbjax.app.visual_search.forward_monitors import compute_bold_drive
from vbjax.app.visual_search.model import (
    agent_step,
    default_visual_search_hp,
    extract_patches,
    init_visual_search,
    load_right_connectome,
    make_fresh_state,
    sample_connectome,
)


def test_schaefer100_homologous_vs_euclidean_mapping():
    maps = build_schaefer100_mappings()
    p_hom = maps["P_homol"]
    p_euc = maps["P_euclid"]
    labels = maps["roi_labels_100"]

    assert p_hom.shape == (100, 76)
    assert p_euc.shape == (100, 76)
    assert onp.allclose(onp.sum(p_hom, axis=1), 1.0, atol=1e-5)
    assert onp.allclose(onp.sum(p_euc, axis=1), 1.0, atol=1e-5)

    # Strict intra-hemispheric separation (LH indices 0..49 -> L 38..75; RH indices 50..99 -> R 0..37)
    assert float(onp.max(onp.abs(p_hom[:50, :38]))) == 0.0
    assert float(onp.max(onp.abs(p_hom[50:, 38:]))) == 0.0

    # Key functional parcels map to homologous TVB ROIs rather than DMN
    idx_rh_fef = labels.index("17Networks_RH_DorsAttnB_FEF_1")
    idx_rh_ips = labels.index("17Networks_RH_ContA_IPS_1")
    idx_rh_frmed = labels.index("17Networks_RH_SalVentAttnA_FrMed_1")
    assert p_hom[idx_rh_fef, 7] > 0.5       # rFEF [7]
    assert p_hom[idx_rh_ips, 14] > 0.5      # rPCIP [14]
    assert p_hom[idx_rh_frmed, 3] > 0.4     # rCCA [3]


def test_continuous_bold_timestep_fidelity_and_autodiff_grads():
    maps = build_schaefer100_mappings()
    p_jax = maps["P_homol_jax"]
    tr_s = 3.0
    n_vols = 30
    total_s = tr_s * n_vols  # 90 s

    F_dct = np.array(make_dct_filter_matrix(n_vols, tr_s, hp_hz=0.0039))
    dt_hrf = 0.25
    t_hr = onp.arange(0.0, total_s, dt_hrf)
    block = ((t_hr >= 15.0) & (t_hr < 45.0)) | ((t_hr >= 60.0) & (t_hr < 90.0))
    hrf = spm_hrf_np(dt_hrf)
    x_blk = onp.convolve(block.astype(onp.float32), hrf)[: len(t_hr)][:: int(round(tr_s / dt_hrf))]
    X_glm = np.array(x_blk[:, None])

    c76, l76, _ = load_right_connectome(76)
    hp = default_visual_search_hp(n_regions=76, steps_per_token=3, bilateral_mode=True)
    params, st_proto, lags = init_visual_search(hp, jax.random.PRNGKey(10), c76, l76)
    st = make_fresh_state(st_proto, 2)

    t0 = onp.arange(0.0, total_s, 0.05)
    sched_05 = np.array(onp.where(((t0 >= 15.0) & (t0 < 45.0)) | ((t0 >= 60.0) & (t0 < 90.0)), 0, -1), dtype=np.int32)
    t0_fine = onp.arange(0.0, total_s, 0.005)
    sched_005 = np.array(onp.where(((t0_fine >= 15.0) & (t0_fine < 45.0)) | ((t0_fine >= 60.0) & (t0_fine < 90.0)), 0, -1), dtype=np.int32)

    img = np.ones((2, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32) * 0.2
    patches = extract_patches(img, np.zeros((2, 2), dtype=np.float32), hp.patch_size)
    rest_d = np.full((76,), 0.05, dtype=np.float32)

    def _run_bold(p, dt_b, sched, warm):
        c_b_p, _ = sample_connectome(p, hp, None, 2, deterministic=True)
        _, (_, _, _, surp), (xt, yt) = agent_step(
            p, st, img, patches, np.zeros((2, 2), dtype=np.float32),
            np.array([0, 1], dtype=np.int32), c_b_p, lags, hp, return_traces=True
        )
        d = compute_bold_drive(xt.reshape(-1, 76, 64), yt.reshape(-1, 76, 64), surp.reshape(-1, 76, 2), mode="metabolic")
        cond_d = np.mean(d, axis=0, keepdims=True)
        return simulate_continuous_run_bold(
            cond_d, sched, rest_d, None, dt_b, tr_s, p_jax, F_filter=F_dct, X_glm=X_glm, warmup_steps=warm
        )

    out_05 = _run_bold(params, 0.05, sched_05, 100)
    out_005 = _run_bold(params, 0.005, sched_005, 1000)
    assert not bool(np.isnan(out_05["bold_100_filt"]).any())
    assert not bool(np.isnan(out_05["fc_100"]).any())

    r_ts = float(onp.corrcoef(onp.asarray(out_05["bold_100_filt"]).ravel(), onp.asarray(out_005["bold_100_filt"]).ravel())[0, 1])
    assert r_ts > 0.995, f"dt=0.05s drifted from dt=0.005s: r={r_ts}"

    # Finite gradients back into CT-MHSA & conn_mu
    def loss_fn(p):
        r = _run_bold(p, 0.05, sched_05, 50)
        return np.mean(r["glm_betas_100"] ** 2) + np.mean(r["fc_100"] ** 2)

    g = jax.grad(loss_fn)(params)
    assert float(np.linalg.norm(g.core.W_Q)) > 1e-6
    assert float(np.linalg.norm(g.conn_mu)) > 1e-6


def test_symmetric_bilateral_motor_and_differentiable_rt():
    c76, l76, _ = load_right_connectome(76)
    c76_sym = np.array(0.5 * (onp.asarray(c76) + onp.asarray(c76).T))
    # Symmetric tract lags test exact mirror-antisymmetry
    hp = default_visual_search_hp(
        n_regions=76, steps_per_token=4, bilateral_mode=True, symmetric_motor=True, freeze_conn=True, v_c=1000.0
    )
    params, st_proto, lags = init_visual_search(hp, jax.random.PRNGKey(77), c76_sym, l76)
    st = make_fresh_state(st_proto, 2)
    c_b, _ = sample_connectome(params, hp, None, 2, deterministic=True)

    # Mirror peripheral bars at cell (3, 1) left vs cell (3, 6) right
    tile = _render_cell_tile(np.int32(2), np.int32(0), np.int32(0), np.int32(0), np.int32(0))
    g_l = np.zeros((8, 8, CELL_SIZE, CELL_SIZE, 3), dtype=np.float32).at[3, 1].set(tile)
    g_r = np.zeros((8, 8, CELL_SIZE, CELL_SIZE, 3), dtype=np.float32).at[3, 6].set(tile)
    img_l = g_l.transpose(0, 2, 1, 3, 4).reshape(1, IMAGE_SIZE, IMAGE_SIZE, 3)
    img_r = g_r.transpose(0, 2, 1, 3, 4).reshape(1, IMAGE_SIZE, IMAGE_SIZE, 3)
    imgs = np.concatenate([img_l, img_r], axis=0)
    pos0 = np.zeros((2, 2), dtype=np.float32)
    patches = extract_patches(imgs, pos0, hp.patch_size)
    tids = np.array([0, 0], dtype=np.int32)

    _, (_, sac, _, _) = agent_step(params, st, imgs, patches, pos0, tids, c_b, lags, hp)
    dx_left, dx_right = float(sac[0, 0]), float(sac[1, 0])
    assert dx_left < -0.005 and dx_right > 0.005, f"Expected opponent push-pull: {dx_left}, {dx_right}"
    assert abs(dx_left + dx_right) < 2e-3, f"Mirror asymmetry {dx_left} vs {dx_right}"

    # Monotonic differentiable RT wrt confidence buildup
    p_fast = np.array([[[0.95, 0.05], [0.95, 0.05], [0.95, 0.05], [0.95, 0.05]]], dtype=np.float32)
    p_slow = np.array([[[0.52, 0.48], [0.55, 0.45], [0.60, 0.40], [0.92, 0.08]]], dtype=np.float32)
    rt_fast = float(predict_differentiable_rt(p_fast)[0])
    rt_slow = float(predict_differentiable_rt(p_slow)[0])
    assert rt_slow > rt_fast + 0.25
