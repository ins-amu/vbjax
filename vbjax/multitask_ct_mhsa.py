"""Task-general, stabilized multi-port Cortico-Thalamic MHSA microcircuit.

Designed as an invariant whole-brain microcircuit (tested across 1-back, 2-back
with lures, cross-modal V1/A1 oddball, and continuous natural-speech sEEG):

1. Exponent-2 Carandini-Heeger Naka-Rushton contrast normalization (`r^2 / (r^2 + sigma^2)`):
   exact zero resting Jacobian (`f(0)=0`, `J(0)=0`) with O(1) multi-hop gain.
2. Scale-invariant lateral key inhibition (`relu(z - inhib * mean(z)) / norm`) across
   sparse patterns at varying downstream cortical amplitudes.
3. AC-coupled bottom-up transient state (`x_ac = relu(x - x_bar)`) feeding `(Q, K, V)`
   separately from tonic context (`x_bar`) feeding signed E/I (`tanh`) head gates.
4. Decoupled multi-timescale forgetting & encoding (`gamma_nh`, `eta_h`) across heads,
   with Difference-of-Exponentials lure suppression and Rényi Dispersion vs. Strength
   synaptic precision gating (`precision_mode="dual"` vs `"none"`).
5. Canonical shift-register delay history (`history[0] = y_{t-1}, ...`) supporting
   exact parallel cached-carry chunked BPTT for arbitrary `(T_chunk, L_max)`.
"""

from typing import NamedTuple, Optional, Tuple
import jax
import jax.numpy as jnp
import numpy as onp

from .coupling import make_delay_helper


class MultiTaskCTMHSAHyperparameters(NamedTuple):
    n_regions: int = 150
    n_heads: int = 4
    d_k: int = 16
    d_model: int = 32
    dt_ms: float = 25.0
    v_c: float = 7.5
    coupling_g: float = 0.65
    self_recurrence: float = 0.25
    base_taus_ms: Tuple[float, ...] = (120.0, 480.0, 1920.0, 7680.0)
    write_etas: Tuple[float, ...] = (0.24, 0.22, 0.20, 0.08)
    hierarchy_scale: float = 0.5
    tau_adapt_ms: float = 400.0
    nr_sigma_ac: float = 0.06
    nr_gain_ac: float = 0.70
    nr_sigma_rule: float = 0.03
    lateral_inhib: float = 0.65
    m_clip: float = 4.0
    disp_eps: float = 0.003
    multi_scale: bool = True
    use_error_port: bool = True
    precision_mode: str = "dual"
    shared_kv_basis: bool = True
    nr_eps_lin: float = 0.0
    b_node_init: float = -0.35
    thal_rank: int = 0
    thal_scale: float = 0.35
    use_conj_coincidence: bool = False
    trainable_kv: bool = False
    temporal_basis_k: int = 0
    use_subspace_routing: bool = False
    sustained_kv_mix: float = 0.0


class MultiTaskParams(NamedTuple):
    W_Q: jax.Array
    W_Y: jax.Array
    W_E: jax.Array
    W_gate_ret: jax.Array
    b_gate_ret: jax.Array
    W_gate_err: jax.Array
    b_gate_err: jax.Array
    W_loc: jax.Array
    b_node: jax.Array
    conn_log_mult: jax.Array
    prec_log_beta: jax.Array
    readout_scale: jax.Array
    readout_bias: jax.Array
    W_K: Optional[jax.Array] = None
    W_V: Optional[jax.Array] = None
    U_thal_send: Optional[jax.Array] = None
    U_thal_recv: Optional[jax.Array] = None
    W_thal_drv: Optional[jax.Array] = None
    W_thal_tgt: Optional[jax.Array] = None
    W_thal_gate: Optional[jax.Array] = None
    b_thal_gate: Optional[jax.Array] = None
    W_strf: Optional[jax.Array] = None
    W_sub_send_a: Optional[jax.Array] = None
    W_sub_send_b: Optional[jax.Array] = None
    W_sub_recv_a: Optional[jax.Array] = None
    W_sub_recv_b: Optional[jax.Array] = None
    W_sub_in_a: Optional[jax.Array] = None
    W_sub_in_b: Optional[jax.Array] = None


class MultiTaskStatic(NamedTuple):
    W_K: jax.Array
    W_V: jax.Array
    C_anat: jax.Array
    lags: jax.Array
    gamma_nh: jax.Array
    eta_h: jax.Array
    h_lvl: jax.Array
    thal_basis: Optional[jax.Array] = None
    strf_alphas: Optional[jax.Array] = None


class MultiTaskState(NamedTuple):
    M: jax.Array          # (B, N, H, d_k, d_k)
    history: jax.Array    # (L_max, B, N, d_model), history[0] == y_{t-2}; hist_curr[0] == y_prev == y_{t-1}
    y_prev: jax.Array     # (B, N, d_model), y_{t-1}
    x_bar: jax.Array      # (B, N, d_model)
    step: jax.Array       # int32 scalar/array
    e_trace: Optional[jax.Array] = None  # (B, N, K_t, d_model) when temporal_basis_k > 0


class StepDiagnostics(NamedTuple):
    y: jax.Array               # (B, N, d_model)
    hga_dendritic: jax.Array   # (B, N)
    surprise: jax.Array        # (B, N, H)
    m_dispersion: jax.Array    # (B, N)
    u_strength: jax.Array      # (B, N)
    rel_surprise: jax.Array    # (B, N)


def normalize_connectome(weights: jax.Array, log_transform: bool = True) -> jax.Array:
    """Zero-diagonal symmetrized structural connectome scaled by spectral radius."""
    w = onp.asarray(weights, dtype=onp.float32)
    n = w.shape[0]
    w = 0.5 * (w + w.T) * (1.0 - onp.eye(n, dtype=onp.float32))
    if log_transform:
        w = onp.log1p(onp.maximum(w, 0.0))
    rho = float(onp.max(onp.abs(onp.linalg.eigvals(w))))
    return jnp.asarray(w / (rho + 1e-8), dtype=jnp.float32)


def naka_rushton_n2(
    x: jax.Array, sigma: float, gain: float = 1.0, eps: float = 1e-5, eps_lin: float = 0.0
) -> jax.Array:
    """Exponent-2 Carandini-Heeger normalization with exact zero fixed point at x=0 and optional linear floor."""
    r2 = jnp.mean(x * x, axis=-1, keepdims=True)
    nr_gain = gain * (r2 / (r2 + sigma * sigma))
    denom = jnp.sqrt(r2 + eps * eps)
    out = nr_gain * (x / denom)
    if eps_lin > 0.0:
        sig = jnp.maximum(jnp.asarray(sigma, dtype=x.dtype), jnp.asarray(1e-3, dtype=x.dtype))
        out = out + (gain * eps_lin) * sig * jnp.tanh(x / sig)
    return out


def lateral_inhibit_normalize(
    z_pre: jax.Array, inhib: float = 0.65, eps: float = 1e-4
) -> jax.Array:
    """Scale-invariant lateral inhibition and L2 normalization with smooth zero behavior."""
    z_pos = jax.nn.relu(z_pre)
    z_mean = jnp.mean(z_pos, axis=-1, keepdims=True)
    z_raw = jax.nn.relu(z_pos - inhib * z_mean)
    norm = jnp.sqrt(jnp.sum(z_raw * z_raw, axis=-1, keepdims=True) + 1e-12)
    denom = norm + eps * jnp.maximum(z_mean, 1e-4)
    return z_raw / denom


def soft_rect_tanh(u: jax.Array, sharpness: float = 4.0) -> jax.Array:
    """Smooth bounded firing-rate nonlinearity in (0, 1)."""
    return jnp.tanh(jax.nn.softplus(sharpness * u) / sharpness)


def synaptic_uncertainty_stats(
    M: jax.Array, disp_eps: float = 0.003
) -> Tuple[jax.Array, jax.Array]:
    """Compute active synaptic dispersion and cohort-gated slow peak strength uncertainty."""
    m_pos = jax.nn.relu(M)
    m_disp = jnp.mean(m_pos / (m_pos + disp_eps), axis=(-3, -2, -1))
    slow_start = M.shape[2] // 2
    m_slow = m_pos[:, :, slow_start:, :, :]
    m_max_slow = jnp.mean(jnp.max(m_slow, axis=(-2, -1)), axis=-1)
    # Vanishes O(m_max_slow^2) when M -> 0 so resting decay never self-amplifies
    cohort_gate = (m_max_slow * m_max_slow) / (m_max_slow * m_max_slow + 0.08 * 0.08)
    u_strength = cohort_gate / (0.30 + 4.0 * m_max_slow)
    return m_disp, u_strength


def init_multitask_ct_mhsa(
    hp: MultiTaskCTMHSAHyperparameters,
    key: jax.Array,
    c_anat: jax.Array,
    lengths_mm: jax.Array,
    hierarchy_levels: Optional[jax.Array] = None,
    thal_basis: Optional[jax.Array] = None,
) -> Tuple[MultiTaskParams, MultiTaskStatic, int]:
    """Initialize trainable parameters, frozen cortical priors, and delay buffer size."""
    n, h, dk, dm = hp.n_regions, hp.n_heads, hp.d_k, hp.d_model
    keys = jax.random.split(key, 16)
    s_qk = float(onp.sqrt(2.0 / (dm + dk)))
    s_out = float(onp.sqrt(2.0 / (h * dk + dm)))

    if hp.shared_kv_basis:
        W_K_base = jax.random.normal(keys[1], (1, h, dm, dk)) * s_qk
        W_V_base = jax.random.normal(keys[2], (1, h, dm, dk)) * s_qk
        W_K = jnp.broadcast_to(W_K_base, (n, h, dm, dk))
        W_V = jnp.broadcast_to(W_V_base, (n, h, dm, dk))
        W_Q = W_K + jax.random.normal(keys[0], (n, h, dm, dk)) * (0.15 * s_qk)
    else:
        W_Q = jax.random.normal(keys[0], (n, h, dm, dk)) * s_qk
        W_K = jax.random.normal(keys[1], (n, h, dm, dk)) * s_qk
        W_V = jax.random.normal(keys[2], (n, h, dm, dk)) * s_qk

    W_Y = jax.random.normal(keys[3], (n, h, dk, dm)) * s_out
    e_scale = 0.15 * s_out if hp.use_error_port else 0.0
    W_E = jax.random.normal(keys[4], (n, h, dk, dm)) * e_scale

    W_gate_ret = jax.random.normal(keys[5], (n, h, dm)) * (1.0 / onp.sqrt(dm))
    b_gate_ret = jnp.full((n, h), 0.20, dtype=jnp.float32)
    W_gate_err = jax.random.normal(keys[6], (n, h, dm)) * (1.0 / onp.sqrt(dm))
    b_gate_err = jnp.full((n, h), 0.20, dtype=jnp.float32)

    W_loc = jnp.broadcast_to(jnp.eye(dm, dtype=jnp.float32), (n, dm, dm)) + (
        jax.random.normal(keys[7], (n, dm, dm)) * (0.35 / onp.sqrt(dm))
    )
    b_node = jnp.full((n, dm), hp.b_node_init, dtype=jnp.float32)

    if hierarchy_levels is None:
        h_lvl = jnp.linspace(0.0, 1.0, n, dtype=jnp.float32)
    else:
        h_lvl = jnp.asarray(hierarchy_levels, dtype=jnp.float32)

    dh = make_delay_helper(jnp.zeros((n, n), dtype=jnp.float32), jnp.asarray(lengths_mm, dtype=jnp.float32), hp.dt_ms, hp.v_c)
    lags = jnp.asarray(dh.lags, dtype=jnp.int32)
    max_lag = max(int(dh.max_lag), 1)

    if len(hp.base_taus_ms) < h or len(hp.write_etas) < h:
        raise ValueError("base_taus_ms and write_etas must have length >= hp.n_heads")

    if hp.multi_scale:
        base_taus = jnp.asarray(hp.base_taus_ms[:h], dtype=jnp.float32)[None, :]
        eta_h = jnp.asarray(hp.write_etas[:h], dtype=jnp.float32)[None, :]
    else:
        ref_idx = min(1, h - 1)
        base_taus = jnp.full((1, h), hp.base_taus_ms[ref_idx], dtype=jnp.float32)
        eta_h = jnp.full((1, h), hp.write_etas[ref_idx], dtype=jnp.float32)

    tau_nh = base_taus * (1.0 + hp.hierarchy_scale * h_lvl[:, None])
    gamma_nh = jnp.clip(hp.dt_ms / tau_nh, 1e-3, 0.55)

    W_K_p = jnp.array(W_K, copy=True) if hp.trainable_kv else None
    W_V_p = jnp.array(W_V, copy=True) if hp.trainable_kv else None

    thal_basis_st: Optional[jax.Array] = None
    U_thal_send = U_thal_recv = W_thal_drv = W_thal_tgt = W_thal_gate = b_thal_gate = None
    if hp.thal_rank > 0:
        r_t = int(hp.thal_rank)
        thal_basis_st = (
            jnp.eye(n, dtype=jnp.float32)
            if thal_basis is None
            else jnp.asarray(thal_basis, dtype=jnp.float32)
        )
        b_t = int(thal_basis_st.shape[1])
        s_th = float(onp.sqrt(2.0 / (dm + r_t)))
        U_thal_send = jax.random.normal(keys[8], (b_t, r_t)) * float(1.0 / onp.sqrt(max(b_t, 1)))
        U_thal_recv = jax.random.normal(keys[9], (b_t, r_t)) * float(0.08 / onp.sqrt(max(b_t, 1)))
        W_thal_drv = jax.random.normal(keys[10], (dm, r_t)) * s_th
        W_thal_tgt = jax.random.normal(keys[11], (r_t, dm)) * s_th
        W_thal_gate = jax.random.normal(keys[12], (dm, r_t)) * s_th
        b_thal_gate = jnp.zeros((r_t,), dtype=jnp.float32)

    strf_alphas_st: Optional[jax.Array] = None
    W_strf = None
    if hp.temporal_basis_k > 0:
        kt = int(hp.temporal_basis_k)
        strf_taus = onp.geomspace(50.0, 400.0, kt).astype(onp.float32)
        strf_alphas_st = jnp.asarray(onp.clip(hp.dt_ms / strf_taus, 1e-3, 1.0), dtype=jnp.float32)
        W_strf = jnp.zeros((n, h, kt + 1, dm), dtype=jnp.float32).at[:, :, 0, :].set(1.0)

    W_sub_send_a = W_sub_send_b = W_sub_recv_a = W_sub_recv_b = W_sub_in_a = W_sub_in_b = None
    if hp.use_subspace_routing:
        s_sub = float(0.15 / onp.sqrt(dm))
        k_s, k_r, k_i = jax.random.split(keys[13], 3)
        W_sub_send_a = jax.random.normal(k_s, (n, dm, dk)) * s_sub
        W_sub_send_b = jnp.zeros((n, dk, dm), dtype=jnp.float32)
        W_sub_recv_a = jax.random.normal(k_r, (n, dm, dk)) * s_sub
        W_sub_recv_b = jnp.zeros((n, dk, dm), dtype=jnp.float32)
        W_sub_in_a = jax.random.normal(k_i, (n, dm, dk)) * s_sub
        W_sub_in_b = jnp.zeros((n, dk, dm), dtype=jnp.float32)

    params = MultiTaskParams(
        W_Q=W_Q,
        W_Y=W_Y,
        W_E=W_E,
        W_gate_ret=W_gate_ret,
        b_gate_ret=b_gate_ret,
        W_gate_err=W_gate_err,
        b_gate_err=b_gate_err,
        W_loc=W_loc,
        b_node=b_node,
        conn_log_mult=jnp.zeros((n, n), dtype=jnp.float32),
        prec_log_beta=jnp.full((n,), 0.5, dtype=jnp.float32),
        readout_scale=jnp.array(8.0, dtype=jnp.float32),
        readout_bias=jnp.array(-2.5, dtype=jnp.float32),
        W_K=W_K_p,
        W_V=W_V_p,
        U_thal_send=U_thal_send,
        U_thal_recv=U_thal_recv,
        W_thal_drv=W_thal_drv,
        W_thal_tgt=W_thal_tgt,
        W_thal_gate=W_thal_gate,
        b_thal_gate=b_thal_gate,
        W_strf=W_strf,
        W_sub_send_a=W_sub_send_a,
        W_sub_send_b=W_sub_send_b,
        W_sub_recv_a=W_sub_recv_a,
        W_sub_recv_b=W_sub_recv_b,
        W_sub_in_a=W_sub_in_a,
        W_sub_in_b=W_sub_in_b,
    )
    static = MultiTaskStatic(
        W_K=W_K,
        W_V=W_V,
        C_anat=jnp.asarray(c_anat, dtype=jnp.float32),
        lags=lags,
        gamma_nh=gamma_nh,
        eta_h=eta_h,
        h_lvl=h_lvl,
        thal_basis=thal_basis_st,
        strf_alphas=strf_alphas_st,
    )
    return params, static, max_lag


def make_zero_state(
    batch_size: int, hp: MultiTaskCTMHSAHyperparameters, max_lag: int
) -> MultiTaskState:
    """Allocate zero-initialized shift-register state of batch size B."""
    n, h, dk, dm = hp.n_regions, hp.n_heads, hp.d_k, hp.d_model
    e_trace = (
        jnp.zeros((batch_size, n, int(hp.temporal_basis_k), dm), dtype=jnp.float32)
        if hp.temporal_basis_k > 0
        else None
    )
    return MultiTaskState(
        M=jnp.zeros((batch_size, n, h, dk, dk), dtype=jnp.float32),
        history=jnp.zeros((max_lag, batch_size, n, dm), dtype=jnp.float32),
        y_prev=jnp.zeros((batch_size, n, dm), dtype=jnp.float32),
        x_bar=jnp.zeros((batch_size, n, dm), dtype=jnp.float32),
        step=jnp.int32(0),
        e_trace=e_trace,
    )


def _subspace_gate(x_rule: jax.Array, Wa: jax.Array, Wb: jax.Array) -> jax.Array:
    """Zero-initialized rule-conditioned channel gate centered at 1.0."""
    z = jnp.tanh(jnp.einsum("bnd,ndk->bnk", x_rule, Wa))
    return 2.0 * jax.nn.sigmoid(jnp.einsum("bnk,nkd->bnd", z, Wb))


def multitask_step(
    params: MultiTaskParams,
    static: MultiTaskStatic,
    state: MultiTaskState,
    ext_in: jax.Array,
    hp: MultiTaskCTMHSAHyperparameters,
) -> Tuple[MultiTaskState, StepDiagnostics]:
    """Advance one integration step of the stabilized multi-port CT-MHSA circuit."""
    L_max = state.history.shape[0]
    hist_curr = (
        jnp.concatenate([state.y_prev[None], state.history[:-1]], axis=0)
        if L_max > 1
        else state.y_prev[None]
    )

    x_rule = naka_rushton_n2(state.x_bar, sigma=hp.nr_sigma_rule, gain=1.0)
    use_sub = hp.use_subspace_routing and (params.W_sub_send_a is not None)
    if use_sub:
        g_send = _subspace_gate(x_rule, params.W_sub_send_a, params.W_sub_send_b)
        g_recv = _subspace_gate(x_rule, params.W_sub_recv_a, params.W_sub_recv_b)
        g_in = _subspace_gate(x_rule, params.W_sub_in_a, params.W_sub_in_b)
        hist_send = hist_curr * g_send[None, :, :, :]
        ext_in_eff = g_in * ext_in
    else:
        g_recv = None
        hist_send = hist_curr
        ext_in_eff = ext_in

    C_eff = static.C_anat * jnp.exp(jnp.clip(params.conn_log_mult, -1.5, 1.5))
    net_in = jnp.zeros_like(state.y_prev)
    for lag_val in range(L_max):
        mask_l = jnp.where(static.lags == lag_val, C_eff, 0.0)
        net_in = net_in + jnp.einsum("ts,bsd->btd", mask_l, hist_send[lag_val])

    dend_in = jnp.einsum("ndm,bnm->bnd", params.W_loc, hp.coupling_g * net_in)
    if g_recv is not None:
        dend_in = g_recv * dend_in

    if hp.thal_rank > 0 and params.U_thal_send is not None:
        basis = (
            jnp.eye(hp.n_regions, dtype=jnp.float32)
            if static.thal_basis is None
            else static.thal_basis
        )
        U_send = basis @ params.U_thal_send
        U_recv = basis @ params.U_thal_recv
        t_drv = jnp.tanh(jnp.einsum("nr,bnd,dr->br", U_send, state.y_prev, params.W_thal_drv))
        g_trn = jax.nn.sigmoid(
            jnp.einsum("nr,bnd,dr->br", U_send, x_rule, params.W_thal_gate)
            + params.b_thal_gate[None, :]
        )
        thal_in = hp.thal_scale * jnp.einsum(
            "nr,br,rd->bnd", U_recv, g_trn * t_drv, params.W_thal_tgt
        )
    else:
        thal_in = 0.0

    x = hp.self_recurrence * state.y_prev + dend_in + thal_in + ext_in_eff

    alpha_base = float(min(max(hp.dt_ms / hp.tau_adapt_ms, 1e-4), 1.0))
    x_ac_raw = jax.nn.relu(x - state.x_bar)
    x_bar_new = (1.0 - alpha_base) * state.x_bar + alpha_base * x
    x_ac = naka_rushton_n2(
        x_ac_raw, sigma=hp.nr_sigma_ac, gain=hp.nr_gain_ac, eps_lin=hp.nr_eps_lin
    )

    gate_ret = jnp.tanh(
        jnp.einsum("bnd,nhd->bnh", x_rule, params.W_gate_ret) + params.b_gate_ret[None, :, :]
    )[:, :, :, None]
    gate_err = jnp.tanh(
        jnp.einsum("bnd,nhd->bnh", x_rule, params.W_gate_err) + params.b_gate_err[None, :, :]
    )[:, :, :, None]

    if hp.temporal_basis_k > 0 and state.e_trace is not None and params.W_strf is not None:
        alphas = static.strf_alphas[None, None, :, None]
        e_new: Optional[jax.Array] = (1.0 - alphas) * state.e_trace + alphas * x_ac[:, :, None, :]
        x_bank = jnp.concatenate([x_ac[:, :, None, :], e_new], axis=2)  # (B, N, K_t + 1, dm)
        x_kv = jnp.einsum("bnmd,nhmd->bnhd", x_bank, params.W_strf)
    else:
        e_new = None
        x_kv = jnp.broadcast_to(
            x_ac[:, :, None, :], (x_ac.shape[0], hp.n_regions, hp.n_heads, hp.d_model)
        )

    if hp.sustained_kv_mix > 0.0:
        h_slow_mask = (jnp.arange(hp.n_heads) >= (hp.n_heads // 2))[None, None, :, None].astype(jnp.float32)
        x_kv = x_kv + (hp.sustained_kv_mix * h_slow_mask) * x_rule[:, :, None, :]

    W_K_eff = params.W_K if (hp.trainable_kv and params.W_K is not None) else static.W_K
    W_V_eff = params.W_V if (hp.trainable_kv and params.W_V is not None) else static.W_V
    q_pre = jnp.einsum("bnhd,nhdk->bnhk", x_kv, params.W_Q)
    k_pre = jnp.einsum("bnhd,nhdk->bnhk", x_kv, W_K_eff)
    q = lateral_inhibit_normalize(q_pre, inhib=hp.lateral_inhib)
    k = lateral_inhibit_normalize(k_pre, inhib=hp.lateral_inhib)
    v = jax.nn.relu(jnp.einsum("bnhd,nhdv->bnhv", x_kv, W_V_eff))

    m_ret = jnp.einsum("bnhvk,bnhk->bnhv", state.M, q)
    if hp.use_conj_coincidence:
        m_norm = jnp.sqrt(jnp.sum(m_ret * m_ret, axis=-1, keepdims=True) + 1e-12)
        M_norm = jnp.sqrt(jnp.sum(state.M * state.M, axis=(-2, -1)) + 1e-6)[..., None]
        v_norm_h = jnp.sqrt(jnp.sum(v * v, axis=-1, keepdims=True) + 1e-12)
        r_m = m_norm / (M_norm + 1e-3)
        cos_mv = jnp.sum(m_ret * v, axis=-1, keepdims=True) / (m_norm * v_norm_h + 1e-4)
        coinc = jnp.clip(r_m * cos_mv, 0.0, 1.0)
        o_ret = gate_ret * m_ret * (coinc * coinc)
    else:
        o_ret = gate_ret * m_ret
    v_pred = jnp.einsum("bnhvk,bnhk->bnhv", state.M, k)
    err = jax.nn.relu(v - v_pred)

    gamma = static.gamma_nh[None, :, :, None, None]
    eta = static.eta_h[None, :, :, None, None]
    delta_write = eta * jnp.einsum("bnhv,bnhk->bnhvk", v - v_pred, k)
    M_new = jnp.clip((1.0 - gamma) * state.M + delta_write, 0.0, hp.m_clip)

    y_ret = jnp.einsum("bnhv,nhvd->bnd", o_ret, params.W_Y)
    if hp.use_error_port:
        y_err = jnp.einsum("bnhv,nhvd->bnd", gate_err * err, params.W_E)
    else:
        y_err = jnp.zeros_like(x)

    m_disp, u_strength = synaptic_uncertainty_stats(state.M, disp_eps=hp.disp_eps)
    disp_col = m_disp[:, :, None]
    u_str_col = u_strength[:, :, None]
    err_mag = jnp.sqrt(jnp.mean(err * err, axis=(-2, -1)) + 1e-12)[:, :, None]
    v_norm = jnp.sqrt(jnp.mean(v * v, axis=(-2, -1)) + 1e-12)[:, :, None]
    rel_surp = jnp.where(v_norm > 1e-4, jnp.minimum(err_mag / (v_norm + 1e-5), 1.0), 0.0)

    if hp.precision_mode == "dual":
        beta = jax.nn.softplus(jnp.clip(params.prec_log_beta, -3.0, 2.5))[None, :, None]
        h_l = static.h_lvl[None, :, None]
        sens_tonic = 0.10 * (1.0 - h_l) * disp_col
        sens_gate = 1.0 / (1.0 + 8.0 * beta * disp_col)
        assoc_tonic = 0.10 * h_l * u_str_col
        assoc_gate = 0.5 + 1.5 * jax.nn.sigmoid(6.0 * (rel_surp - 0.55)) * jnp.tanh(
            0.25 + 0.8 * beta * u_str_col
        )
        gate = (1.0 - h_l) * sens_gate + h_l * assoc_gate
        tonic_mod = sens_tonic + assoc_tonic
    elif hp.precision_mode == "static_gain":
        # Trainable static per-parcel error-port gain (0..2), zero online dependence on M(t) or rel_surp(t).
        # Offset -1.11904 so default init prec_log_beta=0.5 gives gate = 2 * sigmoid(-0.61904) == 0.7000
        # and constant tonic_mod = 0.054 (matching Stage 2B's train-calibrated static operating point).
        gate = (2.0 * jax.nn.sigmoid(jnp.clip(params.prec_log_beta, -3.0, 3.0) - 1.11904))[None, :, None]
        tonic_mod = jnp.full_like(gate, 0.054)
    elif hp.precision_mode == "none":
        gate = 1.0
        tonic_mod = 0.0
    else:
        raise ValueError(f"Unknown precision_mode={hp.precision_mode!r}")

    y_err_mod = gate * y_err
    y_new = soft_rect_tanh(x + y_ret + y_err_mod + tonic_mod + params.b_node[None, :, :])
    hga_dendritic = jnp.mean(
        0.25 * jnp.abs(y_ret) + jnp.abs(y_err_mod) + jnp.abs(tonic_mod), axis=-1
    )
    surprise = jnp.sqrt(jnp.sum(delta_write * delta_write, axis=(-2, -1)) + 1e-12)

    state_new = MultiTaskState(
        M=M_new,
        history=hist_curr,
        y_prev=y_new,
        x_bar=x_bar_new,
        step=state.step + 1,
        e_trace=e_new,
    )
    diag = StepDiagnostics(
        y=y_new,
        hga_dendritic=hga_dendritic,
        surprise=surprise,
        m_dispersion=m_disp,
        u_strength=u_strength,
        rel_surprise=rel_surp[..., 0],
    )
    return state_new, diag


def rollout_multitask(
    params: MultiTaskParams,
    static: MultiTaskStatic,
    init_state: MultiTaskState,
    ext_seq: jax.Array,
    hp: MultiTaskCTMHSAHyperparameters,
    use_checkpoint: bool = True,
    checkpoint_block: int = 0,
    inner_checkpoint: bool = True,
) -> Tuple[MultiTaskState, StepDiagnostics]:
    """Scan `(T, B, N, d_model)` external drive with optional 1- or 2-level rematerialization.

    When `use_checkpoint=True` and `checkpoint_block > 1`, splits `T` into
    `(T // checkpoint_block, checkpoint_block)` outer checkpointed blocks so the
    saved carry tape shrinks from `O(T)` to `O(T / checkpoint_block + checkpoint_block)`.
    """
    def body(st, u_t):
        return multitask_step(params, static, st, u_t, hp)

    if use_checkpoint and checkpoint_block > 1:
        t_total = ext_seq.shape[0]
        if t_total % checkpoint_block != 0:
            raise ValueError(
                f"T={t_total} must be divisible by checkpoint_block={checkpoint_block}"
            )
        n_blocks = t_total // checkpoint_block
        ext_blocks = ext_seq.reshape((n_blocks, checkpoint_block) + ext_seq.shape[1:])
        inner_fn = jax.checkpoint(body) if inner_checkpoint else body

        @jax.checkpoint
        def outer_block(st_b, u_blk):
            return jax.lax.scan(inner_fn, st_b, u_blk)

        st_end, diag_blocks = jax.lax.scan(outer_block, init_state, ext_blocks)
        diag_flat = jax.tree_util.tree_map(
            lambda a: a.reshape((t_total,) + a.shape[2:]), diag_blocks
        )
        return st_end, diag_flat

    step_fn = jax.checkpoint(body) if use_checkpoint else body
    return jax.lax.scan(step_fn, init_state, ext_seq)


def collect_chunk_carries(
    params: MultiTaskParams,
    static: MultiTaskStatic,
    init_state: MultiTaskState,
    ext_chunks: jax.Array,
    hp: MultiTaskCTMHSAHyperparameters,
) -> Tuple[MultiTaskState, jax.Array]:
    """Pass 1: unbroken forward scan over `(K, T_c, N, d_model)` saving chunk carries."""
    K, T_c, n, dm = ext_chunks.shape

    def outer_chunk(st_c, chunk_in):
        st_snap = st_c

        def inner(st, u_t):
            st_n, diag = multitask_step(params, static, st, u_t[None, :, :], hp)
            return st_n, diag.y[0]

        st_end, y_c = jax.lax.scan(inner, st_c, chunk_in)
        return st_end, (st_snap, y_c)

    _, (snaps, y_chunks) = jax.lax.scan(outer_chunk, init_state, ext_chunks)
    carry_bank = MultiTaskState(
        M=snaps.M[:, 0],
        history=jnp.swapaxes(snaps.history[:, :, 0], 0, 1),
        y_prev=snaps.y_prev[:, 0],
        x_bar=snaps.x_bar[:, 0],
        step=snaps.step,
        e_trace=snaps.e_trace[:, 0] if snaps.e_trace is not None else None,
    )
    return carry_bank, y_chunks.reshape(K * T_c, n, dm)


def rollout_parallel_chunks(
    params: MultiTaskParams,
    static: MultiTaskStatic,
    carry_bank: MultiTaskState,
    ext_chunks: jax.Array,
    hp: MultiTaskCTMHSAHyperparameters,
    use_checkpoint: bool = True,
    checkpoint_block: int = 0,
    inner_checkpoint: bool = True,
) -> Tuple[MultiTaskState, jax.Array, jax.Array]:
    """Pass 2: parallel cached-carry BPTT across `K` batched chunks of length `T_c`.

    Setting `checkpoint_block > 1` (e.g., `20` or `25` for `T_c = 500`) uses a 2-level
    nested checkpointed scan that reduces peak carry VRAM from `O(K * T_c)` to
    `O(K * (T_c / checkpoint_block + checkpoint_block))`.
    """
    K, T_c, n, dm = ext_chunks.shape
    c_in = jnp.swapaxes(ext_chunks, 0, 1)  # (T_c, K, N, d_model)

    def body(st, u_b):
        st_n, diag = multitask_step(params, static, st, u_b, hp)
        return st_n, (diag.y, diag.hga_dendritic)

    if use_checkpoint and checkpoint_block > 1:
        if T_c % checkpoint_block != 0:
            raise ValueError(
                f"T_c={T_c} must be divisible by checkpoint_block={checkpoint_block}"
            )
        n_blocks = T_c // checkpoint_block
        c_blocks = c_in.reshape(n_blocks, checkpoint_block, K, n, dm)
        inner_fn = jax.checkpoint(body) if inner_checkpoint else body

        @jax.checkpoint
        def outer_block(st_b, u_blk):
            return jax.lax.scan(inner_fn, st_b, u_blk)

        end_states, (y_blk, hga_blk) = jax.lax.scan(outer_block, carry_bank, c_blocks)
        y_tb = y_blk.reshape(T_c, K, n, dm)
        hga_tb = hga_blk.reshape(T_c, K, n)
    else:
        step_fn = jax.checkpoint(body) if use_checkpoint else body
        end_states, (y_tb, hga_tb) = jax.lax.scan(step_fn, carry_bank, c_in)

    y_flat = jnp.swapaxes(y_tb, 0, 1).reshape(K * T_c, n, dm)
    hga_flat = jnp.swapaxes(hga_tb, 0, 1).reshape(K * T_c, n)
    return end_states, y_flat, hga_flat


def slice_carry_bank(carry_bank: MultiTaskState, start: int, count: int) -> MultiTaskState:
    """Slice a contiguous chunk micro-batch `[start : start + count]` from a carry bank."""
    return MultiTaskState(
        M=jax.lax.dynamic_slice_in_dim(carry_bank.M, start, count, axis=0),
        history=jax.lax.dynamic_slice_in_dim(carry_bank.history, start, count, axis=1),
        y_prev=jax.lax.dynamic_slice_in_dim(carry_bank.y_prev, start, count, axis=0),
        x_bar=jax.lax.dynamic_slice_in_dim(carry_bank.x_bar, start, count, axis=0),
        step=(jax.lax.dynamic_slice_in_dim(carry_bank.step, start, count, axis=0)
              if carry_bank.step.ndim else carry_bank.step),
        e_trace=(jax.lax.dynamic_slice_in_dim(carry_bank.e_trace, start, count, axis=0)
                 if carry_bank.e_trace is not None else None),
    )


def accumulated_chunk_bptt(
    chunk_loss_fn,
    params: MultiTaskParams,
    carry_bank: MultiTaskState,
    ext_chunks: jax.Array,
    target_chunks: jax.Array,
    microbatch_size: int,
) -> Tuple[jax.Array, MultiTaskParams]:
    """Compute exact mean loss and gradients over `K` chunks in `O(microbatch_size)` VRAM.

    `chunk_loss_fn(params, carry_mb, ext_mb, target_mb)` must return a scalar mean loss
    over a micro-batch of `microbatch_size` chunks. `K` must be divisible by `microbatch_size`.
    """
    K = ext_chunks.shape[0]
    if K % microbatch_size != 0:
        raise ValueError(
            f"K_chunks={K} must be divisible by microbatch_size={microbatch_size}"
        )
    n_mb = K // microbatch_size
    ext_mbs = ext_chunks.reshape((n_mb, microbatch_size) + ext_chunks.shape[1:])
    tgt_mbs = target_chunks.reshape((n_mb, microbatch_size) + target_chunks.shape[1:])
    starts = jnp.arange(n_mb, dtype=jnp.int32) * microbatch_size

    val_and_grad = jax.value_and_grad(chunk_loss_fn)

    def acc_body(acc, item):
        loss_acc, grad_acc = acc
        s_idx, ext_mb, tgt_mb = item
        cb_mb = slice_carry_bank(carry_bank, s_idx, microbatch_size)
        lv, gr = val_and_grad(params, cb_mb, ext_mb, tgt_mb)
        grad_new = jax.tree_util.tree_map(lambda a, b: a + b, grad_acc, gr)
        return (loss_acc + lv, grad_new), None

    zero_grads = jax.tree_util.tree_map(jnp.zeros_like, params)
    (loss_sum, grad_sum), _ = jax.lax.scan(
        acc_body, (jnp.float32(0.0), zero_grads), (starts, ext_mbs, tgt_mbs)
    )
    inv_n = jnp.float32(1.0 / n_mb)
    return loss_sum * inv_n, jax.tree_util.tree_map(lambda g: g * inv_n, grad_sum)
