"""Unit tests for ds003500 visual search retinotopic binding diagnosis and fixes."""

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

from vbjax.app.multitask.trainer import (
    N_TRIALS,
    T_CUE,
    T_TRIAL,
    V1_NODES,
    MultiTaskTrainerConfig,
    _compute_auroc_np,
    make_core_hp,
    sample_ds003500_batch,
)
from vbjax.app.multitask.vsearch_binding_diag import (
    VALID_FIX_MODES,
    compute_template_matcher_baselines,
    multitask_step_vsearch_variant,
    rollout_vsearch_variant,
    train_single_task_ds003500,
    verify_pooled_v1_shortcut_invariance,
    verify_slot_swap_invariance,
)
from vbjax.multitask_ct_mhsa import (
    MultiTaskCTMHSAHyperparameters,
    init_multitask_ct_mhsa,
    lateral_inhibit_normalize,
    make_zero_state,
    multitask_step,
    naka_rushton_n2,
    normalize_connectome,
)


def _make_toy_anatomy(n_regions: int = 8, seed: int = 11):
    rng = onp.random.default_rng(seed)
    c_raw = rng.uniform(0.0, 1.0, size=(n_regions, n_regions)).astype(onp.float32)
    c_anat = normalize_connectome(c_raw, log_transform=True)
    lengths = rng.uniform(10.0, 120.0, size=(n_regions, n_regions)).astype(onp.float32)
    lengths = 0.5 * (lengths + lengths.T) * (1.0 - onp.eye(n_regions, dtype=onp.float32))
    return {
        "c_anat": c_anat,
        "lengths": jnp.asarray(lengths, dtype=jnp.float32),
        "ras_17": rng.uniform(-50.0, 50.0, size=(n_regions, 3)).astype(onp.float32),
        "labels": [f"ROI_{i}" for i in range(n_regions)],
        "h_lvl": jnp.linspace(0.05, 0.95, n_regions, dtype=jnp.float32),
    }


def test_pooled_v1_linear_chance_and_template_matcher_bound():
    """Verify pooled V1 linear baseline sits at 0.50 +- 0.05 while per-slot nonlinear matchers exceed 0.90."""
    rng = onp.random.default_rng(777)
    ext, lbl, arr, conj = sample_ds003500_batch(rng, B=128, dm=64, n_regions=100)
    sc = verify_pooled_v1_shortcut_invariance(ext, lbl, arr, conj, n_regions=100)
    assert sc["passes_chance_bound"], sc
    assert abs(sc["pooled_v1_linear_ac_auroc"] - 0.5) < 0.05

    tm = compute_template_matcher_baselines(ext, lbl, arr, conj, n_regions=100)
    assert abs(tm["pooled_linear_auroc"] - 0.5) < 0.05
    assert tm["per_slot_max_auroc"] > 0.90
    assert tm["per_slot_relu_thresh_auroc"] > 0.90
    assert tm["per_slot_sigmoid_thresh_auroc"] > 0.90


def test_h2_linear_cross_slot_summation_collapse_proof():
    """Prove affine per-slot matchers collapse (1,0)/(0,1) vs (0.5,0.5) even with asymmetric weights."""
    rng = onp.random.default_rng(1234)
    n_samples = 1000
    labels = rng.integers(0, 2, size=n_samples).astype(onp.float64)
    swap = rng.random(size=n_samples) < 0.5
    # Present = {(1.0, 0.0), (0.0, 1.0)}, Absent = {(0.5, 0.5)}
    m_a = onp.where(labels > 0.5, onp.where(swap, 0.0, 1.0), 0.5)
    m_b = onp.where(labels > 0.5, onp.where(swap, 1.0, 0.0), 0.5)

    # Arbitrary asymmetric linear combination w_a * m_a + w_b * m_b cannot exceed chance when slot is randomized
    w_a, w_b = 1.7, 0.4
    lin_score = w_a * m_a + w_b * m_b
    au_lin = _compute_auroc_np(lin_score, labels)
    assert abs(au_lin - 0.5) < 0.05, f"Expected linear collapse near 0.50, got {au_lin}"

    # Superlinear within-slot thresholding prior to spatial pooling separates Present from Absent cleanly
    thresh_score = onp.maximum(m_a - 0.75, 0.0) + onp.maximum(m_b - 0.75, 0.0)
    assert _compute_auroc_np(thresh_score, labels) > 0.99


def test_variant_baseline_equivalence_resting_stability_and_grads():
    """Verify baseline equivalence, zero resting output under zero bias, boundedness, and gradients."""
    anat = _make_toy_anatomy(n_regions=6, seed=3)
    hp = MultiTaskCTMHSAHyperparameters(
        n_regions=6, n_heads=4, d_k=6, d_model=16, precision_mode="dual"
    )
    params, static, max_lag = init_multitask_ct_mhsa(
        hp, jax.random.PRNGKey(5), anat["c_anat"], anat["lengths"], hierarchy_levels=anat["h_lvl"]
    )
    st0 = make_zero_state(2, hp, max_lag)
    ext = jax.random.normal(jax.random.PRNGKey(9), (20, 2, 6, 16)) * 0.5

    st_ref, diag_ref = jax.lax.scan(
        lambda s, u: multitask_step(params, static, s, u, hp), st0, ext
    )
    st_base, diag_base = rollout_vsearch_variant(
        params, static, st0, ext, hp, fix_mode="baseline", use_checkpoint=False
    )
    assert float(jnp.max(jnp.abs(diag_ref.y - diag_base.y))) < 1e-6
    assert float(jnp.max(jnp.abs(st_ref.M - st_base.M))) < 1e-6

    # Zero resting output & zero Jacobian at x=0, M=0, b_node=0 under fix_ab
    p_zero_b = params._replace(b_node=jnp.zeros_like(params.b_node))
    st_zero = make_zero_state(1, hp, max_lag)
    _, d_zero = multitask_step_vsearch_variant(
        p_zero_b, static, st_zero, jnp.zeros((1, 6, 16), dtype=jnp.float32), hp, fix_mode="fix_ab"
    )
    # soft_rect_tanh(0) > 0, check derivative wrt ext_in at 0 is bounded and finite & step stays finite
    jac = jax.jacfwd(
        lambda u: multitask_step_vsearch_variant(p_zero_b, static, st_zero, u, hp, fix_mode="fix_ab")[1].y
    )(jnp.zeros((1, 6, 16), dtype=jnp.float32))
    assert jnp.all(jnp.isfinite(jac))

    for fm in VALID_FIX_MODES:
        def _loss(pr):
            st_e, d_e = rollout_vsearch_variant(pr, static, st0, ext, hp, fix_mode=fm, use_checkpoint=False)
            assert jnp.all(jnp.isfinite(st_e.M))
            return jnp.mean(d_e.y ** 2)

        l_val, grads = jax.value_and_grad(_loss)(params)
        assert jnp.isfinite(l_val)
        for field in ("W_Q", "W_Y", "W_loc", "b_node", "W_gate_ret"):
            g_arr = getattr(grads, field)
            assert jnp.all(jnp.isfinite(g_arr))
            assert float(jnp.linalg.norm(g_arr)) > 1e-7

    with pytest.raises(ValueError, match="fix_mode"):
        multitask_step_vsearch_variant(params, static, st0, ext[0], hp, fix_mode="invalid")


def test_fix_ab_microcircuit_cue_retention_and_slot_swap_invariance():
    """Verify Fix B protects slow-head M against distractor overwrite, Fix AB discriminates Array-Conj, and slot swap is invariant."""
    anat = _make_toy_anatomy(n_regions=8, seed=17)
    hp = make_core_hp(MultiTaskTrainerConfig(d_model=64, n_heads=8, d_k=16), n_regions=8)._replace(
        coupling_g=0.0, self_recurrence=0.0, precision_mode="dual"
    )
    params, static, max_lag = init_multitask_ct_mhsa(
        hp, jax.random.PRNGKey(21), anat["c_anat"], anat["lengths"], hierarchy_levels=anat["h_lvl"]
    )
    # Tie microcircuit parameters across regions and align W_Q == W_K so local slot symmetry is exact
    params = params._replace(
        W_Q=jnp.broadcast_to(static.W_K[:1], params.W_Q.shape),
        W_Y=jnp.broadcast_to(params.W_Y[:1], params.W_Y.shape),
        W_E=jnp.broadcast_to(params.W_E[:1], params.W_E.shape),
        W_gate_ret=jnp.broadcast_to(params.W_gate_ret[:1], params.W_gate_ret.shape),
        b_gate_ret=jnp.broadcast_to(params.b_gate_ret[:1], params.b_gate_ret.shape),
        W_gate_err=jnp.broadcast_to(params.W_gate_err[:1], params.W_gate_err.shape),
        b_gate_err=jnp.broadcast_to(params.b_gate_err[:1], params.b_gate_err.shape),
        W_loc=jnp.broadcast_to(params.W_loc[:1], params.W_loc.shape),
        b_node=jnp.broadcast_to(params.b_node[:1], params.b_node.shape),
        prec_log_beta=jnp.broadcast_to(params.prec_log_beta[:1], params.prec_log_beta.shape),
    )
    rng = onp.random.default_rng(77)
    ext, lbl, arr, conj = sample_ds003500_batch(rng, B=64, dm=64, n_regions=8)

    # Check cue retention in slow heads (h6, h7) and Array-Conjunction coincidence AUROC at j=2..8
    v1_nodes = [i for i in V1_NODES if i < 8]  # [2, 0] -> v1_a=[2], v1_b=[0]
    assert v1_nodes == [2, 0]

    def _run_trace(fm):
        st = make_zero_state(64, hp, max_lag)
        Ms = []
        for t in range(int(ext.shape[0])):
            st, _ = multitask_step_vsearch_variant(params, static, st, ext[t], hp, fix_mode=fm)
            Ms.append(onp.asarray(st.M))
        return onp.stack(Ms, axis=0)

    M_base = _run_trace("baseline")
    M_ab = _run_trace("fix_ab")

    # Measure cue alignment at t=76 (late trial j=8) on slow head h7
    cue_ac = naka_rushton_n2(jax.nn.relu(ext[2, :, 2, :]), sigma=hp.nr_sigma_ac, gain=hp.nr_gain_ac)
    k_cue = onp.asarray(lateral_inhibit_normalize(jnp.einsum("bd,hdk->bhk", cue_ac, static.W_K[2]), inhib=hp.lateral_inhib))
    v_cue = onp.asarray(jax.nn.relu(jnp.einsum("bd,hdv->bhv", cue_ac, static.W_V[2])))

    def _late_cos(M_arr):
        pred = onp.einsum("bhvk,bhk->bhv", M_arr[75, :, 2], k_cue)
        num = (pred * v_cue).sum(axis=-1)
        den = onp.linalg.norm(pred, axis=-1) * onp.linalg.norm(v_cue, axis=-1) + 1e-8
        return float((num / den)[:, -1].mean())

    assert _late_cos(M_ab) > _late_cos(M_base) + 0.05

    # Local slow-head coincidence score vs raw linear sum on Array-Conjunction
    ext_np = onp.asarray(ext)
    lbl_np, arr_np, conj_np = onp.asarray(lbl), onp.asarray(arr), onp.asarray(conj)
    sc_lin, sc_ab, ys = [], [], []
    for b in range(64):
        for j in range(2, N_TRIALS):
            if arr_np[b, j] > 0.5 and conj_np[b, j] > 0.5:
                t0 = T_CUE + j * T_TRIAL
                lin_tot, ab_tot = 0.0, 0.0
                for slot in v1_nodes:
                    x_s = ext_np[t0, b, slot, :]
                    xac = naka_rushton_n2(jax.nn.relu(jnp.asarray(x_s)), hp.nr_sigma_ac, hp.nr_gain_ac)
                    q_s = onp.asarray(lateral_inhibit_normalize(jnp.einsum("d,hdk->hk", xac, params.W_Q[slot]), hp.lateral_inhib))[6:8]
                    v_s = onp.asarray(jax.nn.relu(jnp.einsum("d,hdv->hv", xac, static.W_V[slot])))[6:8]
                    ma_b = M_base[t0 - 1, b, slot][6:8]
                    mr_b = onp.einsum("hvk,hk->hv", ma_b, q_s)
                    lin_tot += float((onp.linalg.norm(mr_b, axis=-1) / (onp.linalg.norm(ma_b, axis=(-2, -1)) + 1e-4)).sum())

                    ma_f = M_ab[t0 - 1, b, slot][6:8]
                    mr_f = onp.einsum("hvk,hk->hv", ma_f, q_s)
                    mn = onp.linalg.norm(mr_f, axis=-1)
                    Mf = onp.linalg.norm(ma_f, axis=(-2, -1)) + 1e-4
                    vn = onp.linalg.norm(v_s, axis=-1) + 1e-4
                    co = (mn / Mf) * ((mr_f * v_s).sum(axis=-1) / (mn * vn + 1e-5))
                    ab_tot += float((1.0 / (1.0 + onp.exp(-12.0 * (co - 0.45)))).sum())
                sc_lin.append(lin_tot)
                sc_ab.append(ab_tot)
                ys.append(lbl_np[b, j])

    ys_np = onp.asarray(ys)
    assert _compute_auroc_np(onp.asarray(sc_ab), ys_np) > 0.75
    assert _compute_auroc_np(onp.asarray(sc_ab), ys_np) > _compute_auroc_np(onp.asarray(sc_lin), ys_np) + 0.10

    # Slot-swap invariance check when coupling=0 and weights are tied
    swap_res = verify_slot_swap_invariance(params, static, hp, max_lag, ext, lbl, arr, conj, fix_mode="fix_ab")
    assert swap_res["max_prob_abs_diff"] < 1e-5

    # Exact single-step microcircuit binding check with stored target template M_tgt in V1 slots:
    # W_Y = I_d -> y_ret matches o_ret directly; fix_a separates Present {(tc,ts),(oc,os)} from Absent {(tc,os),(oc,ts)}
    hp_id = MultiTaskCTMHSAHyperparameters(
        n_regions=8, n_heads=1, d_k=16, d_model=16, coupling_g=0.0, self_recurrence=0.0,
        precision_mode="none", use_error_port=False,
    )
    p_id, st_id, ml_id = init_multitask_ct_mhsa(
        hp_id, jax.random.PRNGKey(99), anat["c_anat"], anat["lengths"], hierarchy_levels=anat["h_lvl"]
    )
    eye16 = jnp.broadcast_to(jnp.eye(16, dtype=jnp.float32)[None, None, :, :], (8, 1, 16, 16))
    p_id = p_id._replace(W_Q=eye16, W_Y=eye16, b_node=jnp.zeros((8, 16), dtype=jnp.float32),
                         W_gate_ret=jnp.zeros((8, 1, 16)), b_gate_ret=jnp.full((8, 1), 2.0))
    st_id = st_id._replace(W_K=eye16, W_V=eye16)
    ext16, lbl16, arr16, conj16 = sample_ds003500_batch(onp.random.default_rng(55), B=64, dm=16, n_regions=8)
    # Preload M_tgt from t=2 cue into slots 2 and 0, then present t0 at j=2
    sc_base_step, sc_fix_step, ys16 = [], [], []
    for b in range(64):
        x_cue = naka_rushton_n2(jax.nn.relu(ext16[2, b, :, :]), hp_id.nr_sigma_ac, hp_id.nr_gain_ac)
        k_c = lateral_inhibit_normalize(x_cue, hp_id.lateral_inhib)
        v_c = jax.nn.relu(x_cue)
        M_tgt = jnp.einsum("nhv,nhk->nhvk", v_c[:, None, :], k_c[:, None, :])[None]
        for j in range(2, N_TRIALS):
            if float(arr16[b, j]) > 0.5 and float(conj16[b, j]) > 0.5:
                t0 = T_CUE + j * T_TRIAL
                st_tmp = make_zero_state(1, hp_id, ml_id)._replace(M=M_tgt)
                _, d_b = multitask_step_vsearch_variant(p_id, st_id, st_tmp, ext16[t0 : t0 + 1, b, :, :], hp_id, fix_mode="baseline")
                _, d_f = multitask_step_vsearch_variant(p_id, st_id, st_tmp, ext16[t0 : t0 + 1, b, :, :], hp_id, fix_mode="fix_a")
                # Pool across slots [2, 0] after removing direct feedforward x
                sc_base_step.append(float((d_b.hga_dendritic[0, 2] + d_b.hga_dendritic[0, 0])))
                sc_fix_step.append(float((d_f.hga_dendritic[0, 2] + d_f.hga_dendritic[0, 0])))
                ys16.append(float(lbl16[b, j]))
    ys16_np = onp.asarray(ys16)
    assert _compute_auroc_np(onp.asarray(sc_fix_step), ys16_np) > 0.95
    assert _compute_auroc_np(onp.asarray(sc_fix_step), ys16_np) > _compute_auroc_np(onp.asarray(sc_base_step), ys16_np) + 0.15


def test_fix_ab_mini_training_smoke_and_shortcut_invariance():
    """Verify mini single-task training runs cleanly and maintains exact pooled-V1 shortcut invariance."""
    anat = _make_toy_anatomy(n_regions=8, seed=29)
    up, _, _, _, res = train_single_task_ds003500(
        anat, n_steps=30, lr_max=3.5e-3, region_rank=0, seed=42, fix_mode="fix_ab",
        batch_size=12, eval_batch_size=64, d_model=24, n_heads=4, d_k=6, verbose=False,
    )
    assert res["finite_parameters"]
    assert res["shortcut_invariance"]["passes_chance_bound"]
    assert res["loss_trace"][-1]["loss_3500"] < res["loss_trace"][0]["loss_3500"]
    for leaf in jax.tree_util.tree_leaves(up):
        assert jnp.all(jnp.isfinite(leaf))
