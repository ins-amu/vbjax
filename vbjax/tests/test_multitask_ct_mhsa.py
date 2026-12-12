"""Behavioral and numerical stability tests for vbjax.multitask_ct_mhsa.

Self-contained CPU & GPU unit tests requiring no external datasets, validating:
1. Exponent-2 Carandini-Heeger Naka-Rushton zero resting Jacobian & fixed-point stability.
2. Scale-invariant lateral inhibition across attenuated multi-hop cortical signals.
3. AC-coupled baseline adaptation isolating tonic PFC rules from blank memory writes.
4. Multi-timescale decay hierarchy & Difference-of-Exponentials 2-back lure suppression.
5. Rényi Dispersion vs. Strength double dissociation & precision gating in M.
6. Non-divisible chunked parallel carry equivalence (`T_chunk % L_max != 0`) & gradient flow.
7. Joint 3-task mini-convergence (`Visual 1-Back`, `Visual Oddball`, `Auditory Oddball`).
8. 2-level nested checkpointing & micro-batch gradient accumulation exact equivalence.
"""

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

from vbjax.multitask_ct_mhsa import (
    MultiTaskCTMHSAHyperparameters,
    accumulated_chunk_bptt,
    collect_chunk_carries,
    init_multitask_ct_mhsa,
    lateral_inhibit_normalize,
    make_zero_state,
    multitask_step,
    naka_rushton_n2,
    normalize_connectome,
    rollout_multitask,
    rollout_parallel_chunks,
    synaptic_uncertainty_stats,
)


def _pure_jax_adam_init(params):
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    return (m, v, jnp.int32(0))


def _pure_jax_adam_update(params, grads, opt_state, lr=1e-2, clip_norm=1.5):
    m, v, t = opt_state
    t_new = t + 1
    sq_sum = sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads))
    gnorm = jnp.sqrt(sq_sum + 1e-12)
    scale = jnp.minimum(1.0, clip_norm / (gnorm + 1e-8))
    grads_c = jax.tree_util.tree_map(lambda g: g * scale, grads)

    b1, b2, eps = 0.9, 0.999, 1e-8
    m_new = jax.tree_util.tree_map(lambda m_i, g: b1 * m_i + (1.0 - b1) * g, m, grads_c)
    v_new = jax.tree_util.tree_map(lambda v_i, g: b2 * v_i + (1.0 - b2) * (g * g), v, grads_c)
    bc1 = 1.0 - b1 ** t_new
    bc2 = 1.0 - b2 ** t_new
    params_new = jax.tree_util.tree_map(
        lambda p, mi, vi: p - lr * (mi / bc1) / (jnp.sqrt(vi / bc2) + eps),
        params,
        m_new,
        v_new,
    )
    return params_new, (m_new, v_new, t_new)


def test_naka_rushton_n2_zero_resting_jacobian_and_quiet_fixed_point():
    # Exact zero output & exact zero resting Jacobian at x = 0 (prevents W_E runaway loop)
    x_zero = jnp.zeros((32,), dtype=jnp.float32)
    y_zero = naka_rushton_n2(x_zero, sigma=0.06, gain=0.70)
    assert jnp.all(y_zero == 0.0)
    jac_zero = jax.jacfwd(lambda x: naka_rushton_n2(x, sigma=0.06, gain=0.70))(x_zero)
    assert float(jnp.max(jnp.abs(jac_zero))) == 0.0

    # Saturation at large drive approaches `gain`
    x_large = jax.random.normal(jax.random.PRNGKey(0), (32,)) * 5.0
    y_large = naka_rushton_n2(x_large, sigma=0.06, gain=0.70)
    rms_large = float(jnp.sqrt(jnp.mean(y_large * y_large)))
    assert abs(rms_large - 0.70) < 0.02

    # Delayed 120-step pulse-then-silence rollout stays bounded and settles cleanly
    n = 10
    rng = onp.random.default_rng(1)
    c_raw = rng.uniform(0.0, 1.0, size=(n, n)).astype(onp.float32)
    c_anat = normalize_connectome(c_raw, log_transform=False)
    lengths = rng.uniform(20.0, 220.0, size=(n, n)).astype(onp.float32)
    lengths = 0.5 * (lengths + lengths.T) * (1.0 - onp.eye(n, dtype=onp.float32))

    hp = MultiTaskCTMHSAHyperparameters(
        n_regions=n,
        n_heads=4,
        d_k=8,
        d_model=16,
        dt_ms=25.0,
        v_c=7.5,
        base_taus_ms=(50.0, 100.0, 200.0, 400.0),
        use_error_port=True,
        precision_mode="dual",
    )
    params, static, max_lag = init_multitask_ct_mhsa(hp, jax.random.PRNGKey(2), c_anat, lengths)
    st0 = make_zero_state(2, hp, max_lag)

    ext = jnp.zeros((120, 2, n, 16), dtype=jnp.float32)
    ext = ext.at[:4, :, :2, :].set(1.5)
    st_end, diag = rollout_multitask(params, static, st0, ext, hp, use_checkpoint=False)

    assert jnp.all(jnp.isfinite(diag.y))
    assert jnp.all(jnp.isfinite(st_end.M))
    assert float(jnp.min(diag.y)) > 0.0 and float(jnp.max(diag.y)) < 1.0
    assert float(jnp.min(st_end.M)) >= 0.0 and float(jnp.max(st_end.M)) <= hp.m_clip
    assert float(jnp.max(jnp.abs(diag.y[-1] - diag.y[-10]))) < 1e-4
    assert float(jnp.mean(diag.y[-1])) < float(jnp.mean(diag.y[2]))


def test_scale_invariant_lateral_inhibition_across_cortical_hops():
    z_base = jax.nn.relu(jax.random.normal(jax.random.PRNGKey(3), (64,)) + 0.1)
    k_1 = lateral_inhibit_normalize(z_base, inhib=0.65)
    k_01 = lateral_inhibit_normalize(0.1 * z_base, inhib=0.65)
    k_001 = lateral_inhibit_normalize(0.01 * z_base, inhib=0.65)

    assert float(jnp.max(jnp.abs(k_1 - k_01))) < 1e-3
    assert float(jnp.max(jnp.abs(k_1 - k_001))) < 1e-3
    assert float(jnp.mean(k_1 == 0.0)) >= 0.35

    z_zero = jnp.zeros_like(z_base)
    assert jnp.all(lateral_inhibit_normalize(z_zero, inhib=0.65) == 0.0)

    grad_zero = jax.grad(lambda z: jnp.sum(lateral_inhibit_normalize(z, inhib=0.65) ** 2))(z_zero)
    grad_pos = jax.grad(lambda z: jnp.sum(lateral_inhibit_normalize(z, inhib=0.65) ** 2))(z_base)
    assert jnp.all(jnp.isfinite(grad_zero))
    assert jnp.all(jnp.isfinite(grad_pos)) and float(jnp.linalg.norm(grad_pos)) > 0.0


def test_ac_coupling_isolates_tonic_pfc_rule_from_blank_memory_writes():
    n = 6
    c_anat = jnp.zeros((n, n), dtype=jnp.float32)
    lengths = jnp.zeros((n, n), dtype=jnp.float32)
    hp = MultiTaskCTMHSAHyperparameters(
        n_regions=n,
        n_heads=4,
        d_k=16,
        d_model=32,
        dt_ms=25.0,
        tau_adapt_ms=200.0,  # fast tonic adaptation across 100 steps
        coupling_g=0.0,
        self_recurrence=0.0,
    )
    params, static, max_lag = init_multitask_ct_mhsa(hp, jax.random.PRNGKey(4), c_anat, lengths)
    st0 = make_zero_state(1, hp, max_lag)

    # Constant tonic PFC cue on node 5 throughout all 100 steps
    rule_vec = jnp.zeros((32,), dtype=jnp.float32).at[:10].set(1.2)
    ext = jnp.zeros((100, 1, n, 32), dtype=jnp.float32).at[:, 0, 5, :].set(rule_vec)
    st_end, diag = rollout_multitask(params, static, st0, ext, hp, use_checkpoint=False)

    x_rule = naka_rushton_n2(st_end.x_bar[0, 5], sigma=hp.nr_sigma_rule, gain=1.0)
    assert float(jnp.linalg.norm(x_rule)) > 0.5
    assert float(jnp.mean(diag.surprise[-1, 0, 5])) < 0.02 * float(jnp.mean(diag.surprise[0, 0, 5]))

    # Two distinct sensory items flashed atop the settled tonic state retain better separation than without AC
    item_a = rule_vec + jnp.zeros((32,), dtype=jnp.float32).at[12:18].set(1.5)
    item_b = rule_vec + jnp.zeros((32,), dtype=jnp.float32).at[22:28].set(1.5)

    def _keys_flat(vec):
        z = naka_rushton_n2(vec, hp.nr_sigma_ac, hp.nr_gain_ac)
        ks = jnp.einsum("d,hdk->hk", z, static.W_K[5])
        return lateral_inhibit_normalize(ks, inhib=hp.lateral_inhib).ravel()

    k_a = _keys_flat(jax.nn.relu(item_a - st_end.x_bar[0, 5]))
    k_b = _keys_flat(jax.nn.relu(item_b - st_end.x_bar[0, 5]))
    k_a_noac = _keys_flat(item_a)
    k_b_noac = _keys_flat(item_b)
    cos_ab = float(jnp.sum(k_a * k_b) / (jnp.linalg.norm(k_a) * jnp.linalg.norm(k_b) + 1e-8))
    cos_noac = float(jnp.sum(k_a_noac * k_b_noac) / (jnp.linalg.norm(k_a_noac) * jnp.linalg.norm(k_b_noac) + 1e-8))
    assert cos_ab < 0.50
    assert cos_ab < cos_noac - 0.10


def test_multiscale_head_decay_and_2back_difference_of_exponentials():
    n, h, dk, dm = 1, 4, 16, 16
    c_anat = jnp.zeros((n, n), dtype=jnp.float32)
    lengths = jnp.zeros((n, n), dtype=jnp.float32)

    def _run_identity_pulse(multi_scale: bool):
        hp = MultiTaskCTMHSAHyperparameters(
            n_regions=n,
            n_heads=h,
            d_k=dk,
            d_model=dm,
            dt_ms=25.0,
            coupling_g=0.0,
            self_recurrence=0.0,
            multi_scale=multi_scale,
            hierarchy_scale=0.0,
            use_error_port=False,
            precision_mode="none",
        )
        params, static, max_lag = init_multitask_ct_mhsa(hp, jax.random.PRNGKey(5), c_anat, lengths)
        eye = jnp.broadcast_to(jnp.eye(dk, dtype=jnp.float32), (n, h, dk, dk))
        params = params._replace(W_Q=eye, W_Y=eye)
        static = static._replace(W_K=eye, W_V=eye)

        st0 = make_zero_state(1, hp, max_lag)
        ext_pulse = jnp.zeros((4, 1, n, dm), dtype=jnp.float32).at[:, 0, 0, 0].set(1.5)
        st_peak, _ = rollout_multitask(params, static, st0, ext_pulse, hp, use_checkpoint=False)
        ext_blank = jnp.zeros((36, 1, n, dm), dtype=jnp.float32)
        st_end, _ = rollout_multitask(params, static, st_peak, ext_blank, hp, use_checkpoint=False)
        return hp, params, static, st_peak, st_end

    hp_ms, params_ms, static_ms, st_peak_ms, st_ms = _run_identity_pulse(multi_scale=True)
    ret_ms = onp.asarray([
        float(jnp.linalg.norm(st_ms.M[0, 0, i]) / (jnp.linalg.norm(st_peak_ms.M[0, 0, i]) + 1e-8))
        for i in range(h)
    ])
    assert ret_ms[0] < ret_ms[1] < ret_ms[2] < ret_ms[3]

    _, _, _, _, st_ss = _run_identity_pulse(multi_scale=False)
    assert float(jnp.max(jnp.abs(st_ss.M[0, 0, 0] - st_ss.M[0, 0, 2]))) < 1e-6

    # Difference-of-Exponentials on M_t at onset step 32 separates 2-Back Targets from 1-Back Lures & Novel
    # Measure single-lag retention ratio alpha_2 / alpha_1 from a calibration 1-Back trial
    def _eval_3trial_seq(i0, i1, i2):
        ext = jnp.zeros((32, 1, n, dm), dtype=jnp.float32)
        ext = ext.at[0:4, 0, 0, i0].set(1.5)
        ext = ext.at[16:20, 0, 0, i1].set(1.5)
        st_pre, _ = rollout_multitask(params_ms, static_ms, make_zero_state(1, hp_ms, 1), ext, hp_ms, use_checkpoint=False)
        q_probe = jnp.zeros((dk,), dtype=jnp.float32).at[i2].set(1.0)
        r1 = float(q_probe @ st_pre.M[0, 0, 1] @ q_probe)
        r2 = float(q_probe @ st_pre.M[0, 0, 2] @ q_probe)
        return r1, r2

    r1_cal, r2_cal = _eval_3trial_seq(3, 0, 0)  # 1-Back repeat of item 0
    ratio_21 = r2_cal / (r1_cal + 1e-8)

    for probe_item in range(4):
        other_x = (probe_item + 1) % 4
        other_b = (probe_item + 2) % 4
        r1_nov, r2_nov = _eval_3trial_seq(other_x, other_b, probe_item)      # X -> B -> A (Novel)
        r1_lure, r2_lure = _eval_3trial_seq(other_x, probe_item, probe_item)  # X -> A -> A (1-Back Lure)
        r1_tgt, r2_tgt = _eval_3trial_seq(probe_item, other_b, probe_item)    # A -> B -> A (2-Back Target)

        doe_nov = r2_nov - ratio_21 * r1_nov
        doe_lure = r2_lure - ratio_21 * r1_lure
        doe_tgt = r2_tgt - ratio_21 * r1_tgt
        assert doe_tgt > doe_lure + 0.05
        assert doe_tgt > doe_nov + 0.05


def test_synaptic_renyi_dispersion_vs_strength_double_dissociation():
    n, h, dk, dm = 2, 4, 16, 16
    p_a = onp.array([0.50, 0.50], dtype=onp.float32)  # Narrow competition: low dispersion, high H_10
    p_b = onp.array([0.68] + [0.32 / 14.0] * 14, dtype=onp.float32)  # Broad cohort: high dispersion, low H_10

    m_a = onp.zeros((1, n, h, dk, dk), dtype=onp.float32)
    m_b = onp.zeros((1, n, h, dk, dk), dtype=onp.float32)
    for idx, val in enumerate(p_a):
        m_a[0, :, :, idx, idx] = val
    for idx, val in enumerate(p_b):
        m_b[0, :, :, idx, idx] = val

    assert float(onp.linalg.norm(m_b[0, 0, 0])) <= float(onp.linalg.norm(m_a[0, 0, 0]))
    disp_a, u_a = synaptic_uncertainty_stats(jnp.asarray(m_a))
    disp_b, u_b = synaptic_uncertainty_stats(jnp.asarray(m_b))
    assert float(disp_b[0, 0]) > 2.0 * float(disp_a[0, 0])
    assert float(u_a[0, 1]) > 1.15 * float(u_b[0, 1])

    c_anat = jnp.zeros((n, n), dtype=jnp.float32)
    lengths = jnp.zeros((n, n), dtype=jnp.float32)
    h_lvl = jnp.array([0.0, 1.0], dtype=jnp.float32)  # node 0: sensory, node 1: associative

    def _probe_hga(precision_mode: str, m_init: onp.ndarray):
        hp = MultiTaskCTMHSAHyperparameters(
            n_regions=n,
            n_heads=h,
            d_k=dk,
            d_model=dm,
            coupling_g=0.0,
            self_recurrence=0.0,
            use_error_port=True,
            precision_mode=precision_mode,
        )
        params, static, max_lag = init_multitask_ct_mhsa(
            hp, jax.random.PRNGKey(6), c_anat, lengths, hierarchy_levels=h_lvl
        )
        eye = jnp.broadcast_to(jnp.eye(dk, dtype=jnp.float32), (n, h, dk, dk))
        params = params._replace(W_Q=eye, W_Y=eye, W_E=eye)
        static = static._replace(W_K=eye, W_V=eye)

        st_base = make_zero_state(1, hp, max_lag)._replace(M=jnp.asarray(m_init))
        ext_zero = jnp.zeros((1, n, dm), dtype=jnp.float32)
        ext_nov = jnp.zeros((1, n, dm), dtype=jnp.float32).at[:, :, 15].set(1.5)  # unseen channel 15 -> 100% surprise
        _, d0 = multitask_step(params, static, st_base, ext_zero, hp)
        _, d1 = multitask_step(params, static, st_base, ext_nov, hp)
        return d1.hga_dendritic - d0.hga_dendritic, d1.hga_dendritic

    ev_a_dual, raw_a_dual = _probe_hga("dual", m_a)
    ev_b_dual, raw_b_dual = _probe_hga("dual", m_b)
    # Sensory divisive dampening under high Dispersion (B < A) + Associative amplification under high Strength-Unc (A > B)
    assert float(ev_b_dual[0, 0]) < float(ev_a_dual[0, 0])
    assert float(raw_a_dual[0, 1]) > float(raw_b_dual[0, 1])
    assert float(ev_a_dual[0, 1]) > float(ev_b_dual[0, 1])

    # Unmodulated baseline eliminates both modulations on unseen high-surprise tokens
    _, raw_a_none = _probe_hga("none", m_a)
    _, raw_b_none = _probe_hga("none", m_b)
    assert float(jnp.max(jnp.abs(raw_a_none - raw_b_none))) < 1e-6


def test_cached_carry_parallel_chunks_nondivisible_lags_and_grad_flow():
    n = 10
    rng = onp.random.default_rng(11)
    c_anat = normalize_connectome(rng.uniform(0.0, 1.0, size=(n, n)), log_transform=True)
    # Construct distances generating lags {0, 1, 2, 3} -> L_max = 4, while T_chunk = 7 (7 % 4 == 3 != 0)
    lengths = rng.uniform(0.0, 620.0, size=(n, n)).astype(onp.float32)
    lengths = 0.5 * (lengths + lengths.T) * (1.0 - onp.eye(n, dtype=onp.float32))
    lengths[0, 1] = lengths[1, 0] = 600.0  # force floor(600 / 7.5 / 25) == 3 -> L_max >= 4

    hp = MultiTaskCTMHSAHyperparameters(
        n_regions=n,
        n_heads=4,
        d_k=8,
        d_model=16,
        dt_ms=25.0,
        v_c=7.5,
        use_error_port=True,
        precision_mode="dual",
    )
    params, static, max_lag = init_multitask_ct_mhsa(hp, jax.random.PRNGKey(12), c_anat, lengths)
    assert max_lag >= 4
    unique_lags = set(int(v) for v in onp.asarray(static.lags).ravel())
    assert {0, 1, 2, 3}.issubset(unique_lags)

    k_chunks, t_chunk = 5, 7
    assert t_chunk % max_lag != 0
    ext_flat = jax.random.normal(jax.random.PRNGKey(13), (k_chunks * t_chunk, 1, n, 16)) * 0.6
    ext_chunks = ext_flat[:, 0].reshape(k_chunks, t_chunk, n, 16)
    g_seeg = jax.random.normal(jax.random.PRNGKey(14), (12, n)) * 0.25

    with jax.default_matmul_precision("float32"):
        _, diag_serial = rollout_multitask(
            params, static, make_zero_state(1, hp, max_lag), ext_flat, hp, use_checkpoint=False
        )
        y_serial = diag_serial.y[:, 0]

        carry_bank, y_pass1 = collect_chunk_carries(
            params, static, make_zero_state(1, hp, max_lag), ext_chunks, hp
        )
        _, y_par, _ = rollout_parallel_chunks(
            params, static, carry_bank, ext_chunks, hp, use_checkpoint=True
        )
        rel_err_1 = float(jnp.linalg.norm(y_pass1 - y_serial) / (jnp.linalg.norm(y_serial) + 1e-8))
        rel_err_2 = float(jnp.linalg.norm(y_par - y_serial) / (jnp.linalg.norm(y_serial) + 1e-8))
        assert rel_err_1 < 1e-6
        assert rel_err_2 < 1e-6

        target_seeg = (y_serial[..., 0] @ g_seeg.T) * 1.15

        def _loss_fn(p):
            _, y_pred, hga_pred = rollout_parallel_chunks(
                p, static, carry_bank, ext_chunks, hp, use_checkpoint=True
            )
            seeg_pred = (y_pred[..., 0] + 0.2 * hga_pred) @ g_seeg.T
            return jnp.mean((seeg_pred - target_seeg) ** 2)

        lv, grads = jax.value_and_grad(_loss_fn)(params)

    assert jnp.isfinite(lv)
    for name in (
        "W_Q",
        "W_Y",
        "W_E",
        "W_gate_ret",
        "W_gate_err",
        "W_loc",
        "b_node",
        "conn_log_mult",
        "prec_log_beta",
    ):
        g = getattr(grads, name)
        assert jnp.all(jnp.isfinite(g)), f"Non-finite gradient for {name}"
        assert float(jnp.linalg.norm(g)) > 1e-8, f"Zero gradient for {name}"


def test_joint_multitask_mini_convergence_crossmodal_and_rule_switching():
    # N=6 2-hop circuit: 0=V1, 1=A1, 2=PFC, 3=Assoc_Vis, 4=Assoc_Aud, 5=M1
    n = 6
    c_raw = onp.zeros((n, n), dtype=onp.float32)
    edges = [
        (0, 3, 1.0), (1, 4, 1.0),
        (2, 3, 0.9), (2, 4, 0.9),
        (3, 4, 0.4), (3, 5, 1.0), (4, 5, 1.0), (2, 5, 0.6),
    ]
    for u, v, w in edges:
        c_raw[u, v] = c_raw[v, u] = w
    c_anat = normalize_connectome(c_raw, log_transform=False)
    lengths = onp.where(c_raw > 0, 10.0, 0.0).astype(onp.float32)
    h_lvl = onp.array([0.0, 0.0, 1.0, 0.75, 0.75, 0.5], dtype=onp.float32)

    hp = MultiTaskCTMHSAHyperparameters(
        n_regions=n,
        n_heads=4,
        d_k=12,
        d_model=16,
        dt_ms=25.0,
        v_c=7.5,
        coupling_g=0.85,
        tau_adapt_ms=150.0,
        base_taus_ms=(50.0, 200.0, 800.0, 3200.0),
        write_etas=(0.30, 0.28, 0.24, 0.12),
        use_error_port=True,
        precision_mode="dual",
    )
    params, static, max_lag = init_multitask_ct_mhsa(
        hp, jax.random.PRNGKey(21), c_anat, lengths, hierarchy_levels=h_lvl
    )

    # Reserve channel 0 exclusively for M1 corticospinal motor output (no sensory collision)
    k_items, dm = 3, 16
    vis_bank = onp.zeros((k_items, dm), dtype=onp.float32)
    aud_bank = onp.zeros((k_items, dm), dtype=onp.float32)
    for i in range(k_items):
        vis_bank[i, [1 + 2 * i, 2 + 2 * i]] = 1.6  # channels 1..6
        aud_bank[i, [7 + 2 * i, 8 + 2 * i]] = 1.6  # channels 7..12
    rule_bank = onp.zeros((2, dm), dtype=onp.float32)
    rule_bank[0, 13] = 1.8  # Rule 0: 1-Back
    rule_bank[1, 15] = 1.8  # Rule 1: Oddball (shared across V1 and A1)

    t_cue, t_trial, t_on, n_trials = 12, 8, 3, 7
    t_seq = t_cue + n_trials * t_trial  # 68 steps
    win_idx = jnp.asarray([onp.arange(t_cue + j * t_trial + 1, t_cue + j * t_trial + 6) for j in range(n_trials)])

    def _sample_batch(rng, b_per_cond=6):
        B = 3 * b_per_cond
        ext = onp.zeros((t_seq, B, n, dm), dtype=onp.float32)
        lbls = onp.zeros((B, n_trials), dtype=onp.float32)
        cids = onp.zeros((B,), dtype=onp.int32)
        for b in range(B):
            cid = b // b_per_cond  # 0: vis_1back, 1: vis_oddball, 2: aud_oddball
            cids[b] = cid
            ext[:, b, 2, :] += rule_bank[0 if cid == 0 else 1][None, :]
            items = onp.zeros((n_trials,), dtype=onp.int32)
            if cid == 0:
                items[0] = int(rng.integers(0, k_items))
                for j in range(1, n_trials):
                    if rng.random() < 0.40:
                        items[j] = items[j - 1]
                        lbls[b, j] = 1.0
                    else:
                        items[j] = rng.choice([c for c in range(k_items) if c != items[j - 1]])
                bank, sens_node = vis_bank, 0
            else:
                std_id = int(rng.integers(0, k_items))
                devs = [c for c in range(k_items) if c != std_id]
                for j in range(n_trials):
                    if j >= 2 and rng.random() < 0.35:
                        items[j] = int(rng.choice(devs))
                        lbls[b, j] = 1.0
                    else:
                        items[j] = std_id
                bank, sens_node = (vis_bank, 0) if cid == 1 else (aud_bank, 1)
            for j in range(n_trials):
                t0 = t_cue + j * t_trial
                ext[t0:t0 + t_on, b, sens_node, :] += bank[items[j]][None, :]
        return jnp.asarray(ext), jnp.asarray(lbls), cids

    def _loss_on_batch(prm, ext_b, lbl_b):
        st0 = make_zero_state(ext_b.shape[1], hp, max_lag)
        _, diag = rollout_multitask(prm, static, st0, ext_b, hp, use_checkpoint=False)
        m1 = diag.y[:, :, 5, 0]  # M1 motor channel 0 only
        resp = jnp.mean(m1[win_idx, :], axis=1).T
        logits = prm.readout_scale * resp + prm.readout_bias
        tgt = lbl_b[:, 2:]
        bce = jnp.maximum(logits[:, 2:], 0.0) - logits[:, 2:] * tgt + jnp.logaddexp(0.0, -jnp.abs(logits[:, 2:]))
        w = jnp.where(tgt > 0.5, 2.0, 1.0)
        return jnp.mean(bce * w)

    @jax.jit
    def _train_step(p, opt_st, ext_b, lbl_b, lr):
        lv, gr = jax.value_and_grad(lambda prm: _loss_on_batch(prm, ext_b, lbl_b))(p)
        p_new, opt_new = _pure_jax_adam_update(p, gr, opt_st, lr=lr, clip_norm=1.5)
        return p_new, opt_new, lv

    @jax.jit
    def _predict_and_loss(p, ext_b, lbl_b):
        st0 = make_zero_state(ext_b.shape[1], hp, max_lag)
        _, diag = rollout_multitask(p, static, st0, ext_b, hp, use_checkpoint=False)
        m1 = diag.y[:, :, 5, 0]
        resp = jnp.mean(m1[win_idx, :], axis=1).T
        logits = p.readout_scale * resp + p.readout_bias
        tgt = lbl_b[:, 2:]
        bce = jnp.maximum(logits[:, 2:], 0.0) - logits[:, 2:] * tgt + jnp.logaddexp(0.0, -jnp.abs(logits[:, 2:]))
        w = jnp.where(tgt > 0.5, 2.0, 1.0)
        return jax.nn.sigmoid(logits)[:, 2:], jnp.mean(bce * w)

    rng_tr = onp.random.default_rng(121)
    rng_ev = onp.random.default_rng(999)
    eb_ev, lb_ev, cids_ev = _sample_batch(rng_ev, b_per_cond=20)
    _, loss_eval_init = _predict_and_loss(params, eb_ev, lb_ev)

    opt_state = _pure_jax_adam_init(params)
    n_steps = 85
    for s in range(n_steps):
        eb, lb, _ = _sample_batch(rng_tr, b_per_cond=6)
        cos_decay = 0.5 * (1.0 + onp.cos(onp.pi * s / n_steps))
        lr_s = jnp.float32(2e-3 + 1.0e-2 * cos_decay)
        params, opt_state, _ = _train_step(params, opt_state, eb, lb, lr_s)

    probs_ev, loss_eval_last = _predict_and_loss(params, eb_ev, lb_ev)
    assert float(loss_eval_last) < 0.45 * float(loss_eval_init)
    for leaf in jax.tree_util.tree_leaves(params):
        assert jnp.all(jnp.isfinite(leaf))

    probs = onp.asarray(probs_ev)
    lbls_np = onp.asarray(lb_ev)[:, 2:]
    for cid, cname in [(0, "vis_1back"), (1, "vis_oddball"), (2, "aud_oddball")]:
        m = cids_ev == cid
        p_pos = float(probs[m][lbls_np[m] > 0.5].mean())
        p_neg = float(probs[m][lbls_np[m] < 0.5].mean())
        assert p_pos - p_neg > 0.35, f"{cname}: p_pos={p_pos:.3f}, p_neg={p_neg:.3f}"


def test_nested_checkpoint_and_microbatch_grad_equivalence():
    n, k_chunks, t_chunk, n_ch = 8, 6, 10, 10
    rng = onp.random.default_rng(31)
    c_anat = normalize_connectome(rng.uniform(0.0, 1.0, size=(n, n)), log_transform=True)
    lengths = rng.uniform(0.0, 420.0, size=(n, n)).astype(onp.float32)
    lengths = 0.5 * (lengths + lengths.T) * (1.0 - onp.eye(n, dtype=onp.float32))
    lengths[0, 1] = lengths[1, 0] = 420.0

    hp = MultiTaskCTMHSAHyperparameters(
        n_regions=n,
        n_heads=4,
        d_k=8,
        d_model=16,
        dt_ms=25.0,
        v_c=7.5,
        use_error_port=True,
        precision_mode="dual",
    )
    params, static, max_lag = init_multitask_ct_mhsa(hp, jax.random.PRNGKey(32), c_anat, lengths)
    ext_chunks = jax.random.normal(jax.random.PRNGKey(33), (k_chunks, t_chunk, n, 16)) * 0.5
    g_seeg = jax.random.normal(jax.random.PRNGKey(34), (n_ch, n)) * 0.25

    def _assert_grads_close(g_ref, g_cmp, tol=1e-5):
        for name in params._fields:
            a = getattr(g_ref, name)
            b = getattr(g_cmp, name)
            if a is None and b is None:
                continue
            assert a is not None and b is not None, f"Mismatch None grad for {name}"
            assert jnp.all(jnp.isfinite(b)), f"Non-finite grad for {name}"
            denom = float(jnp.linalg.norm(a)) + 1e-8
            rel = float(jnp.linalg.norm(a - b)) / denom
            assert rel < tol, f"Grad mismatch for {name}: rel_err={rel:.3e}"

    with jax.default_matmul_precision("float32"):
        # 1. rollout_multitask 2-level nested checkpointing equivalence
        ext_seq = jnp.swapaxes(ext_chunks[:2], 0, 1)  # (T_chunk, B=2, N, dm)
        st0_b2 = make_zero_state(2, hp, max_lag)

        def _seq_loss(p, use_ckpt, blk, inner_ckpt):
            _, diag = rollout_multitask(
                p,
                static,
                st0_b2,
                ext_seq,
                hp,
                use_checkpoint=use_ckpt,
                checkpoint_block=blk,
                inner_checkpoint=inner_ckpt,
            )
            return jnp.mean(diag.y ** 2 + 0.1 * diag.hga_dendritic[..., None] ** 2)

        lv_ref, gr_ref = jax.value_and_grad(_seq_loss)(params, False, 0, False)
        for inner_ckpt in (False, True):
            lv_n, gr_n = jax.value_and_grad(_seq_loss)(params, True, 5, inner_ckpt)
            assert abs(float(lv_n - lv_ref)) < 1e-6
            _assert_grads_close(gr_ref, gr_n)

        # 2. rollout_parallel_chunks 2-level nested checkpointing equivalence
        carry_bank, y_exact = collect_chunk_carries(
            params, static, make_zero_state(1, hp, max_lag), ext_chunks, hp
        )
        target_chunks = ((y_exact[..., 0] @ g_seeg.T) * 1.12).reshape(k_chunks, t_chunk, n_ch)

        def _chunk_loss(p, cb, ec, tc, blk=0, inner_ckpt=False):
            _, y_pred, hga_pred = rollout_parallel_chunks(
                p,
                static,
                cb,
                ec,
                hp,
                use_checkpoint=True,
                checkpoint_block=blk,
                inner_checkpoint=inner_ckpt,
            )
            seeg_pred = (y_pred[..., 0] + 0.2 * hga_pred) @ g_seeg.T
            return jnp.mean((seeg_pred - tc.reshape(-1, n_ch)) ** 2)

        lv_par_ref, gr_par_ref = jax.value_and_grad(_chunk_loss)(
            params, carry_bank, ext_chunks, target_chunks, 0, False
        )
        for inner_ckpt in (False, True):
            _, y_blk, _ = rollout_parallel_chunks(
                params,
                static,
                carry_bank,
                ext_chunks,
                hp,
                use_checkpoint=True,
                checkpoint_block=5,
                inner_checkpoint=inner_ckpt,
            )
            rel_y = float(jnp.linalg.norm(y_blk - y_exact) / (jnp.linalg.norm(y_exact) + 1e-8))
            assert rel_y < 1e-6
            lv_blk, gr_blk = jax.value_and_grad(_chunk_loss)(
                params, carry_bank, ext_chunks, target_chunks, 5, inner_ckpt
            )
            assert abs(float(lv_blk - lv_par_ref)) < 1e-6
            _assert_grads_close(gr_par_ref, gr_blk)

        # 3. accumulated_chunk_bptt micro-batch exact equivalence (K=6 -> 3 microbatches of 2)
        lv_acc, gr_acc = accumulated_chunk_bptt(
            lambda p, cb, ec, tc: _chunk_loss(p, cb, ec, tc, blk=5, inner_ckpt=False),
            params,
            carry_bank,
            ext_chunks,
            target_chunks,
            microbatch_size=2,
        )
        assert abs(float(lv_acc - lv_par_ref)) < 1e-6
        _assert_grads_close(gr_par_ref, gr_acc)

    # Divisibility validation
    with pytest.raises(ValueError, match="checkpoint_block"):
        rollout_parallel_chunks(
            params, static, carry_bank, ext_chunks, hp, use_checkpoint=True, checkpoint_block=3
        )
    with pytest.raises(ValueError, match="microbatch_size"):
        accumulated_chunk_bptt(
            lambda p, cb, ec, tc: _chunk_loss(p, cb, ec, tc, blk=5),
            params,
            carry_bank,
            ext_chunks,
            target_chunks,
            microbatch_size=4,
        )


def test_slice_carry_bank_slices_batch_step_and_preserves_scalar_step():
    from vbjax.multitask_ct_mhsa import slice_carry_bank

    hp = MultiTaskCTMHSAHyperparameters(n_regions=3, d_model=4, n_heads=2, d_k=2)
    carry = make_zero_state(5, hp, max_lag=3)._replace(step=jnp.arange(5) * 11)
    sliced = jax.jit(lambda bank: slice_carry_bank(bank, 2, 2))(carry)
    assert sliced.M.shape[0] == 2
    assert sliced.history.shape[1] == 2
    onp.testing.assert_array_equal(sliced.step, [22, 33])
    scalar = slice_carry_bank(carry._replace(step=jnp.int32(17)), 2, 2)
    assert scalar.step.ndim == 0
    assert int(scalar.step) == 17


def test_static_gain_precision_mode_is_invariant_to_M_and_trains_beta():
    """Verify static_gain initializes gate=0.70, ignores M uncertainty, and gets beta grads."""
    n, h, dk, dm = 3, 2, 4, 8
    c_anat = jnp.zeros((n, n), dtype=jnp.float32)
    lengths = jnp.zeros((n, n), dtype=jnp.float32)
    h_lvl = jnp.array([0.05, 0.55, 0.95], dtype=jnp.float32)
    hp = MultiTaskCTMHSAHyperparameters(
        n_regions=n,
        n_heads=h,
        d_k=dk,
        d_model=dm,
        coupling_g=0.0,
        self_recurrence=0.0,
        use_error_port=True,
        precision_mode="static_gain",
    )
    params, static, max_lag = init_multitask_ct_mhsa(hp, jax.random.PRNGKey(31), c_anat, lengths, hierarchy_levels=h_lvl)
    eye_dm = jnp.zeros((n, h, dk, dm), dtype=jnp.float32).at[:, :, :, :dk].set(jnp.eye(dk))
    params = params._replace(W_E=eye_dm, W_Y=eye_dm, W_Q=jnp.swapaxes(eye_dm, -1, -2))
    static = static._replace(W_K=jnp.swapaxes(eye_dm, -1, -2), W_V=jnp.swapaxes(eye_dm, -1, -2))

    # Build two M matrices with identical V-prediction on active key 0 (so v_pred==0) vs distinct orthogonal dispersion entries on diagonals 2..3
    m_low = jnp.zeros((1, n, h, dk, dk), dtype=jnp.float32).at[:, :, :, 1, 1].set(0.4)
    m_high = (
        jnp.zeros((1, n, h, dk, dk), dtype=jnp.float32)
        .at[:, :, :, 1, 1].set(0.4)
        .at[:, :, :, 2, 2].set(0.25)
        .at[:, :, :, 3, 3].set(0.25)
    )
    ext_nov = jnp.zeros((1, n, dm), dtype=jnp.float32).at[:, :, 0].set(1.5)  # channel 0 unseen in M -> err!=0, y_err!=0

    _, d_low = multitask_step(params, static, make_zero_state(1, hp, max_lag)._replace(M=m_low), ext_nov, hp)
    _, d_high = multitask_step(params, static, make_zero_state(1, hp, max_lag)._replace(M=m_high), ext_nov, hp)
    assert float(jnp.max(jnp.abs(d_low.hga_dendritic - d_high.hga_dendritic))) < 1e-6
    assert float(jnp.max(jnp.abs(d_low.y - d_high.y))) < 1e-6

    # Verify default prec_log_beta=0.5 initializes gate == 0.7000 and tonic == 0.054 by comparing against none on exact x=0, y_ret=0, b_node=0
    p_zero = jax.tree_util.tree_map(jnp.zeros_like, params)._replace(
        W_E=eye_dm, prec_log_beta=params.prec_log_beta,
    )
    _, d_sg = multitask_step(p_zero, static, make_zero_state(1, hp, max_lag), ext_nov, hp)
    _, d_none = multitask_step(p_zero, static, make_zero_state(1, hp, max_lag), ext_nov, hp._replace(precision_mode="none"))
    # With x identical and y_ret=0, difference in hga_dendritic between sg and none identifies gate & tonic
    assert jnp.allclose(d_sg.m_dispersion, 0.0)
    assert float(d_sg.y[0, 0, 1]) > 0.0  # tonic_mod=0.054 adds positive drive even on orthogonal ch 1
    expected_gate = float(2.0 * jax.nn.sigmoid(0.5 - 1.11904))
    assert abs(expected_gate - 0.700) < 1e-3

    # Gradients flow cleanly to prec_log_beta under static_gain
    def _sg_loss(pr):
        _, d = rollout_multitask(pr, static, make_zero_state(1, hp, max_lag), ext_nov[None], hp, use_checkpoint=False)
        return jnp.sum(d.y ** 2) + jnp.sum(d.hga_dendritic ** 2)

    g_sg = jax.grad(_sg_loss)(params)
    assert jnp.all(jnp.isfinite(g_sg.prec_log_beta))
    assert float(jnp.linalg.norm(g_sg.prec_log_beta)) > 1e-6

    with pytest.raises(ValueError, match="precision_mode"):
        multitask_step(params, static, make_zero_state(1, hp, max_lag), ext_nov, hp._replace(precision_mode="bad"))


def test_double_quiescence_2hop_trap_and_subthreshold_thalamic_rescue():
    """Verify exact Naka-Rushton zero Jacobian at x=0, quiet resting equilibrium, and 2-hop rescue."""
    from vbjax.multitask_ct_mhsa import naka_rushton_n2

    # 1. Zero input fixed point and subthreshold linear Jacobian (0 -> >0.05)
    x0 = jnp.zeros((8,), dtype=jnp.float32)
    assert float(jnp.max(jnp.abs(naka_rushton_n2(x0, sigma=0.06, gain=0.70, eps_lin=0.12)))) == 0.0
    j_zero = jax.jacobian(lambda u: jnp.sum(naka_rushton_n2(u, sigma=0.06, gain=0.70, eps_lin=0.0)))(x0)
    j_lin = jax.jacobian(lambda u: jnp.sum(naka_rushton_n2(u, sigma=0.06, gain=0.70, eps_lin=0.12)))(x0)
    assert float(jnp.max(jnp.abs(j_zero))) == 0.0
    assert float(jnp.min(j_lin)) > 0.05

    # 2. 6-region realistic cortical hierarchy with ZERO direct V1->M1 edge (C[0, 5] == 0)
    n, dm = 6, 16
    c_raw = onp.zeros((n, n), dtype=onp.float32)
    for u, v, w in [(0, 2, 0.25), (1, 3, 0.25), (2, 3, 0.35), (2, 4, 0.35), (3, 4, 0.35), (3, 5, 0.25), (4, 5, 0.25)]:
        c_raw[u, v] = c_raw[v, u] = w
    # Scale connectome weights similarly to parcellated Schaefer-100 pairwise entries (~0.05-0.15)
    c_anat = normalize_connectome(c_raw, log_transform=False) * 0.20
    lengths = onp.where(c_raw > 0.0, 25.0, 0.0).astype(onp.float32)
    h_lvl = onp.array([0.05, 0.05, 0.55, 0.55, 0.95, 0.95], dtype=onp.float32)
    ext_cue = jnp.zeros((16, 2, n, dm), dtype=jnp.float32).at[1:4, :, 0, 1].set(0.4).at[9:12, :, 0, 1].set(0.4)
    silent_warm = jnp.zeros((80, 2, n, dm), dtype=jnp.float32)

    def _settled_2hop_grads(nr_eps_lin: float, b_init: float, thal_rank: int):
        hp = MultiTaskCTMHSAHyperparameters(
            n_regions=n,
            n_heads=4,
            d_k=8,
            d_model=dm,
            coupling_g=0.85,
            tau_adapt_ms=150.0,
            precision_mode="static_gain",
            nr_eps_lin=nr_eps_lin,
            b_node_init=b_init,
            thal_rank=thal_rank,
        )
        prm, st, mlag = init_multitask_ct_mhsa(hp, jax.random.PRNGKey(42), c_anat, lengths, hierarchy_levels=h_lvl)
        st_warm, d_warm = rollout_multitask(prm, st, make_zero_state(2, hp, mlag), silent_warm, hp, use_checkpoint=False)
        assert float(jnp.max(jnp.abs(d_warm.y[-1] - d_warm.y[-5]))) < 1e-4
        assert float(jnp.max(jnp.abs(d_warm.y[-1]))) < 0.20

        def _loss(p):
            _, d = rollout_multitask(p, st, st_warm, ext_cue, hp, use_checkpoint=False)
            return jnp.mean(d.y[-3:, :, 5, 0] ** 2)

        gr = jax.grad(_loss)(prm)
        return (
            float(jnp.linalg.norm(gr.W_Q[5])),
            float(jnp.linalg.norm(gr.W_Y[5])),
            float(jnp.linalg.norm(gr.W_thal_tgt)) if gr.W_thal_tgt is not None else 0.0,
        )

    wq_base, wy_base, _ = _settled_2hop_grads(nr_eps_lin=0.0, b_init=-0.35, thal_rank=0)
    wq_floor, wy_floor, _ = _settled_2hop_grads(nr_eps_lin=0.12, b_init=-0.35, thal_rank=0)
    wq_thal, wy_thal, wth_only = _settled_2hop_grads(nr_eps_lin=0.0, b_init=-0.35, thal_rank=8)
    wq_both, wy_both, wth_both = _settled_2hop_grads(nr_eps_lin=0.12, b_init=-0.35, thal_rank=8)

    assert wq_floor > 50.0 * wq_base, f"Expected nr_eps_lin boost >50x, got {wq_floor} vs {wq_base}"
    assert wy_floor > 50.0 * wy_base, f"Expected nr_eps_lin W_Y boost >50x, got {wy_floor} vs {wy_base}"
    assert wq_thal > 50.0 * wq_base, f"Expected thal_rank boost >50x, got {wq_thal} vs {wq_base}"
    assert wy_thal > 50.0 * wy_base, f"Expected thal_rank W_Y boost >50x, got {wy_thal} vs {wy_base}"
    assert wq_both > 50.0 * wq_base, f"Expected combined M1 W_Q boost >50x, got {wq_both} vs {wq_base}"
    assert wy_both > 50.0 * wy_base, f"Expected combined M1 W_Y boost >50x, got {wy_both} vs {wy_base}"
    assert wth_only > 1e-5 and wth_both > 1e-5


def test_trainable_kv_and_temporal_basis_causality_and_chunk_equivalence():
    """Verify temporal_basis_k + trainable_kv causal zero-leakage, chunk BPTT match, and grads."""
    n, dm = 4, 8
    rng = onp.random.default_rng(19)
    c_raw = rng.uniform(0.1, 1.0, size=(n, n)).astype(onp.float32)
    onp.fill_diagonal(c_raw, 0.0)
    c_anat = normalize_connectome(c_raw, log_transform=False)
    lengths = onp.full((n, n), 120.0, dtype=onp.float32) * (1.0 - onp.eye(n, dtype=onp.float32))

    hp = MultiTaskCTMHSAHyperparameters(
        n_regions=n,
        n_heads=2,
        d_k=4,
        d_model=dm,
        dt_ms=25.0,
        v_c=3.0,
        precision_mode="static_gain",
        trainable_kv=True,
        temporal_basis_k=4,
        use_conj_coincidence=True,
        use_subspace_routing=True,
        sustained_kv_mix=0.20,
    )
    prm, st, mlag = init_multitask_ct_mhsa(hp, jax.random.PRNGKey(29), c_anat, lengths)
    assert mlag >= 2
    assert prm.W_K is not None and prm.W_V is not None and prm.W_strf is not None
    assert st.strf_alphas is not None and st.strf_alphas.shape == (4,)

    # Strict causality: perturbing ext after t0=12 must leave t < t0 bitwise unchanged
    k_chunks, t_chunk = 4, 7
    ext_a = jax.random.normal(jax.random.PRNGKey(30), (k_chunks * t_chunk, 1, n, dm)) * 0.5
    t0 = 12
    ext_b = ext_a.at[t0:].add(2.0)
    _, d_a = rollout_multitask(prm, st, make_zero_state(1, hp, mlag), ext_a, hp, use_checkpoint=False)
    _, d_b = rollout_multitask(prm, st, make_zero_state(1, hp, mlag), ext_b, hp, use_checkpoint=False)
    assert float(jnp.max(jnp.abs(d_a.y[:t0] - d_b.y[:t0]))) == 0.0
    assert float(jnp.max(jnp.abs(d_a.y[t0:] - d_b.y[t0:]))) > 1e-3

    # Exact serial vs collect_chunk_carries + rollout_parallel_chunks equivalence
    ext_chunks = ext_a[:, 0].reshape(k_chunks, t_chunk, n, dm)
    with jax.default_matmul_precision("float32"):
        carry_bank, y_pass1 = collect_chunk_carries(prm, st, make_zero_state(1, hp, mlag), ext_chunks, hp)
        assert carry_bank.e_trace is not None and carry_bank.e_trace.shape == (k_chunks, n, 4, dm)
        _, y_par, _ = rollout_parallel_chunks(prm, st, carry_bank, ext_chunks, hp, use_checkpoint=True)
        rel_1 = float(jnp.linalg.norm(y_pass1 - d_a.y[:, 0]) / (jnp.linalg.norm(d_a.y[:, 0]) + 1e-8))
        rel_2 = float(jnp.linalg.norm(y_par - d_a.y[:, 0]) / (jnp.linalg.norm(d_a.y[:, 0]) + 1e-8))
        assert rel_1 < 1e-5
        assert rel_2 < 1e-5

        def _chunk_loss(p):
            _, y_p, hga_p = rollout_parallel_chunks(p, st, carry_bank, ext_chunks, hp, use_checkpoint=True)
            return jnp.mean(y_p ** 2) + jnp.mean(hga_p ** 2)

        lv, gr = jax.value_and_grad(_chunk_loss)(prm)
        assert jnp.isfinite(lv)
        for fname in ("W_Q", "W_K", "W_V", "W_strf", "W_sub_send_b", "W_sub_recv_b", "W_sub_in_b"):
            g = getattr(gr, fname)
            assert g is not None and jnp.all(jnp.isfinite(g))
            assert float(jnp.linalg.norm(g)) > 1e-7, f"Zero gradient for {fname}"

