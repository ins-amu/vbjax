"""Differentiable EEG/MEG & Balloon-Windkessel BOLD/FC forward monitors for CT-MHSA.

Connects cortical micro-step trajectories (x_t, y_t, delta_M surprise) emitted by the
whole-brain CT-MHSA visual search agent to biophysical observables using cortical surface
geometry (centres, surface normals, areas) and vbjax's native monitor primitives
(make_gain, make_bold, make_cov, bold_dfun).
"""

import os
from typing import Any, Dict, List, Optional, Tuple
import jax
import jax.numpy as np
import numpy as onp

from vbjax.app.visual_search.model import (
    VisualSearchHyperparameters,
    VisualSearchParams,
    extract_patches,
)
from vbjax.monitor import make_bold, make_cov, make_gain, make_offline
from vbjax.neural_mass import bold_default_theta


# 12 canonical 10-20 EEG electrodes in connectivity_76 ALS coordinates
# (X: Posterior(-)->Anterior(+), Y: Right(-)->Left(+), Z: Inferior(-)->Superior(+))
EEG_SENSOR_SPECS: List[Tuple[str, Tuple[float, float, float]]] = [
    ("Oz", (-92.0, 0.0, -10.0)),
    ("O2", (-88.0, -28.0, -10.0)),
    ("O1", (-88.0, 28.0, -10.0)),
    ("PO8", (-68.0, -56.0, 18.0)),
    ("PO7", (-68.0, 56.0, 18.0)),
    ("P4", (-48.0, -52.0, 56.0)),
    ("Pz", (-48.0, 0.0, 78.0)),
    ("CPz", (-18.0, 0.0, 92.0)),
    ("Cz", (8.0, 0.0, 95.0)),
    ("FCz", (38.0, 0.0, 86.0)),
    ("F4", (58.0, -45.0, 55.0)),
    ("Fz", (68.0, 0.0, 65.0)),
]
EEG_SENSOR_NAMES: List[str] = [s[0] for s in EEG_SENSOR_SPECS]


def load_cortical_forward_geometry(n_regions: int = 38) -> Dict[str, Any]:
    """Load TVB cortical geometry and build quasi-static dipole lead-field matrix G."""
    base_dir = os.path.dirname(__file__)
    names: List[str] = []
    centres: List[List[float]] = []
    with open(os.path.join(base_dir, "centres.txt"), "r") as f:
        for line in f.readlines()[:n_regions]:
            parts = line.strip().split()
            names.append(parts[0])
            centres.append([float(parts[1]), float(parts[2]), float(parts[3])])
    centres_np = onp.asarray(centres, dtype=onp.float32)

    orient_np = onp.loadtxt(os.path.join(base_dir, "average_orientations.txt"), dtype=onp.float32)[
        :n_regions
    ]
    areas_np = onp.loadtxt(os.path.join(base_dir, "areas.txt"), dtype=onp.float32)[:n_regions]
    cortical_np = onp.loadtxt(os.path.join(base_dir, "cortical.txt"), dtype=onp.float32)[:n_regions]

    pos_areas = areas_np[areas_np > 0]
    mean_area = float(onp.mean(pos_areas)) if len(pos_areas) > 0 else 1.0
    area_norm = (areas_np / (mean_area + 1e-8)).astype(onp.float32)

    sensors_np = onp.asarray([s[1] for s in EEG_SENSOR_SPECS], dtype=onp.float32)  # (12, 3)
    diff = sensors_np[:, None, :] - centres_np[None, :, :]  # (12, N, 3)
    dist2 = onp.sum(diff ** 2, axis=-1)
    d0_cubed = 20.0 ** 3
    dist3 = (dist2 ** 1.5) + d0_cubed
    proj = onp.sum(diff * orient_np[None, :, :], axis=-1)
    raw_gain = cortical_np[None, :] * area_norm[None, :] * proj / dist3
    gain = (raw_gain / (onp.max(onp.abs(raw_gain)) + 1e-8)).astype(onp.float32)

    active_mask = (cortical_np > 0.5) & (areas_np > 0.0)
    return {
        "names": names,
        "centres": centres_np,
        "orientations": orient_np,
        "areas": areas_np,
        "area_norm": area_norm,
        "cortical": cortical_np,
        "active_mask": active_mask,
        "sensor_names": EEG_SENSOR_NAMES,
        "sensor_coords": sensors_np,
        "gain": gain,
        "gain_jax": jax.device_put(gain),
    }


def compute_laminar_dipole(
    x_trace: jax.Array, y_trace: jax.Array, surprise_trace: jax.Array
) -> jax.Array:
    """Compute signed two-compartment L2/3-basal vs L5-apical dipole current (..., N)."""
    d_inv_sqrt = 1.0 / np.sqrt(float(y_trace.shape[-1]))
    basal_drive = 0.35 * np.sqrt(np.sum(x_trace * x_trace, axis=-1) + 1e-8) * d_inv_sqrt
    apical_shift = np.sum(y_trace - x_trace, axis=-1) * d_inv_sqrt
    err_burst = 0.45 * np.sum(surprise_trace, axis=-1) * d_inv_sqrt
    return basal_drive + apical_shift - err_burst


def project_eeg(
    gain: jax.Array, x_trace: jax.Array, y_trace: jax.Array, surprise_trace: jax.Array
) -> jax.Array:
    """Project laminar dipole traces (..., N) through lead-field G (C_eeg, N) -> (..., C_eeg)."""
    dipoles = compute_laminar_dipole(x_trace, y_trace, surprise_trace)
    return np.einsum("cn,...n->...c", gain, dipoles)


def monitor_eeg_window(gain: jax.Array, dipole_seq: jax.Array) -> jax.Array:
    """Compute time-averaged scalp EEG over a micro-step window via vbjax.monitor.make_gain."""
    n_reg = gain.shape[1]
    buf, step_fn, sample_fn = make_gain(gain, shape=(n_reg,))
    offline_fn = make_offline(step_fn, sample_fn)
    _, eeg_avg = offline_fn(buf, dipole_seq)
    return eeg_avg


def compute_bold_drive(
    x_seq: jax.Array,
    y_seq: jax.Array,
    surprise_seq: jax.Array,
    mode: str = "metabolic",
) -> jax.Array:
    """Compute strictly non-negative bounded Balloon-Windkessel drive over (T_micro, N).

    Modes:
    - "metabolic": un-z-scored bounded synaptic turnover (x norm + |y - y_ema| + surprise).
    - "surprise_global": legacy 2026-09-18 standardized scalar surprise drive (softplus-bounded).
    """
    d_model = float(y_seq.shape[-1])
    d_inv_sqrt = 1.0 / np.sqrt(d_model)
    if mode == "metabolic":
        # 500ms sliding/EMA tonic baseline so phasic + tonic BOLD changes are preserved without z-score collapse
        y_mean = np.mean(y_seq, axis=0, keepdims=True)
        dx_term = 0.25 * np.sqrt(np.sum(x_seq * x_seq, axis=-1) + 1e-8) * d_inv_sqrt
        dy_term = 0.50 * np.sqrt(np.sum((y_seq - 0.5 * y_mean) ** 2, axis=-1) + 1e-8) * d_inv_sqrt
        ds_term = 0.25 * np.sum(surprise_seq, axis=-1) * d_inv_sqrt
        raw = dx_term + dy_term + ds_term
        return 1.2 * np.tanh(raw)
    elif mode == "surprise_global":
        s_scal = np.sum(surprise_seq, axis=-1)  # (T_micro, N)
        m = np.mean(s_scal, axis=0, keepdims=True)
        sd = np.sqrt(np.var(s_scal, axis=0, keepdims=True) + 1e-8)
        z_s = (s_scal - m) / sd
        return np.clip(0.45 * jax.nn.softplus(z_s), 0.0, 1.2)
    else:
        raise ValueError(f"Unknown BOLD drive mode: {mode!r}")


def integrate_bold_and_fc(
    bold_drive: jax.Array,
    dt_ms: float = 5.0,
    warmup_steps: int = 2000,
    subsample_steps: int = 10,
    active_mask: Optional[onp.ndarray] = None,
    c_anat: Optional[onp.ndarray] = None,
) -> Dict[str, Any]:
    """Integrate continuous Balloon-Windkessel BOLD via vbjax.monitor.make_bold & make_cov."""
    T_micro, N = bold_drive.shape
    dt_sec = float(dt_ms) * 1e-3  # CRITICAL: bold_dfun tau_s/f/o are in seconds
    sfvq_0, bold_step, bold_sample = make_bold((N,), dt_sec, bold_default_theta)

    @jax.jit
    def _run_bold(u_seq):
        def body(sfvq, u_t):
            sfvq_new = bold_step(sfvq, u_t)
            _, b_val = bold_sample(sfvq_new)
            return sfvq_new, b_val

        _, bold_all = jax.lax.scan(body, sfvq_0, u_seq)
        return bold_all

    bold_all = _run_bold(bold_drive)
    bold_post = bold_all[warmup_steps:]
    if subsample_steps > 1:
        bold_sub = bold_post[::subsample_steps]
    else:
        bold_sub = bold_post

    # Online Welford covariance via vbjax.monitor.make_cov with zero-variance guard
    cov_buf, cov_step, cov_sample = make_cov((N,))

    @jax.jit
    def _run_cov(b_seq):
        return make_offline(cov_step, cov_sample)(cov_buf, b_seq)[1]

    cov_mat = onp.asarray(_run_cov(bold_sub))
    cii = onp.diag(cov_mat)
    denom = onp.sqrt(onp.maximum(onp.outer(cii, cii), 1e-12))
    valid_nodes = cii > 1e-10
    fc_full = onp.where(valid_nodes[:, None] & valid_nodes[None, :], cov_mat / denom, 0.0)
    onp.fill_diagonal(fc_full, 1.0)

    if active_mask is None:
        idx = onp.where(valid_nodes)[0]
    else:
        idx = onp.where(onp.asarray(active_mask, dtype=bool) & valid_nodes)[0]

    fc_sub = fc_full[onp.ix_(idx, idx)]
    eigs = onp.sort(onp.maximum(onp.linalg.eigvalsh(fc_sub), 0.0))[::-1]
    eig_sum = float(onp.sum(eigs)) + 1e-12
    p_eig = eigs / eig_sum
    p_pos = p_eig[p_eig > 1e-12]
    eff_rank = float(onp.exp(-onp.sum(p_pos * onp.log(p_pos))))
    r1_frac = float(eigs[0] / eig_sum)

    corr_fc_anat = 0.0
    if c_anat is not None:
        c_sub = c_anat[onp.ix_(idx, idx)]
        c_sym = 0.5 * (c_sub + c_sub.T)
        tri = onp.triu_indices(len(idx), k=1)
        f_vec = fc_sub[tri]
        c_vec = c_sym[tri]
        if onp.std(f_vec) > 1e-8 and onp.std(c_vec) > 1e-8:
            corr_fc_anat = float(onp.corrcoef(f_vec, c_vec)[0, 1])

    bold_post_np = onp.asarray(bold_post)
    mean_bold = onp.mean(bold_post_np, axis=0)
    std_bold = onp.std(bold_post_np, axis=0)
    return {
        "bold_sub": onp.asarray(bold_sub),
        "mean_bold": mean_bold,
        "std_bold": std_bold,
        "fc_full": fc_full,
        "fc_sub": fc_sub,
        "eig_top5": eigs[:5].tolist(),
        "r1_frac": r1_frac,
        "eff_rank": eff_rank,
        "corr_fc_anat": corr_fc_anat,
        "n_active_nodes": int(len(idx)),
        "has_nan": bool(onp.isnan(bold_post_np).any() or onp.isnan(fc_full).any()),
    }


def extract_fixation_related_potentials(
    eeg_traces: onp.ndarray,
    pos_all: onp.ndarray,
    probs_all: onp.ndarray,
    labels: onp.ndarray,
    target_coords: onp.ndarray,
    object_coords: onp.ndarray,
    dt_ms: float = 5.0,
) -> Dict[str, Any]:
    """Extract fixation-locked FRP waveforms (Target-Hit vs Distractor vs Empty) from EEG traces.

    eeg_traces: (B, T_fix, K, C_eeg)
    pos_all:    (B, T_fix, 2)
    probs_all:  (B, T_fix, n_classes)
    """
    B, T_fix, K, C_eeg = eeg_traces.shape
    hit_thresh = 12.0 / 64.0

    linf_t = onp.max(onp.abs(pos_all - target_coords[:, None, :]), axis=-1)  # (B, T_fix)
    is_target = linf_t <= hit_thresh

    if object_coords.shape[1] > 1:
        dist_coords = object_coords[:, 1:, :]
        linf_d = onp.max(onp.abs(pos_all[:, :, None, :] - dist_coords[:, None, :, :]), axis=-1)
        is_dist = (~is_target) & onp.any(linf_d <= hit_thresh, axis=-1)
    else:
        is_dist = onp.zeros_like(is_target, dtype=bool)

    # Post-saccade fixations (t >= 1) plus Step-0 onset fixation (t == 0, Empty)
    hit_waves: List[onp.ndarray] = []
    dist_waves: List[onp.ndarray] = []
    empty_waves: List[onp.ndarray] = []
    belief_deltas: List[float] = []
    cpp_amps: List[float] = []

    cpz_idx = EEG_SENSOR_NAMES.index("CPz")
    for b in range(B):
        seen_t_already = False
        for t in range(1, T_fix):
            dp = float(probs_all[b, t, labels[b]] - probs_all[b, t - 1, labels[b]])
            if is_target[b, t] and not seen_t_already:
                hit_waves.append(eeg_traces[b, t])
                belief_deltas.append(dp)
                cpp_amps.append(float(onp.mean(eeg_traces[b, t, K // 2 :, cpz_idx])))
                seen_t_already = True
            elif is_dist[b, t]:
                dist_waves.append(eeg_traces[b, t])
                belief_deltas.append(dp)
                cpp_amps.append(float(onp.mean(eeg_traces[b, t, K // 2 :, cpz_idx])))
            elif (not is_target[b, t]) and (not is_dist[b, t]):
                empty_waves.append(eeg_traces[b, t])

    def _agg(waves: List[onp.ndarray]) -> Tuple[onp.ndarray, onp.ndarray, int]:
        if not waves:
            z = onp.zeros((K, C_eeg), dtype=onp.float32)
            return z, z, 0
        arr = onp.stack(waves, axis=0)
        mean = onp.mean(arr, axis=0)
        sem = onp.std(arr, axis=0) / onp.sqrt(max(1, len(waves)))
        return mean, sem, len(waves)

    hit_m, hit_s, n_hit = _agg(hit_waves)
    dist_m, dist_s, n_dist = _agg(dist_waves)
    empty_m, empty_s, n_empty = _agg(empty_waves)
    step0_m = onp.mean(eeg_traces[:, 0], axis=0)

    r_cpp_belief = 0.0
    if len(belief_deltas) >= 10 and onp.std(belief_deltas) > 1e-8 and onp.std(cpp_amps) > 1e-8:
        r_cpp_belief = float(onp.corrcoef(belief_deltas, cpp_amps)[0, 1])

    times_ms = (onp.arange(K, dtype=onp.float32) + 1.0) * float(dt_ms)
    o2_idx = EEG_SENSOR_NAMES.index("O2")
    po8_idx = EEG_SENSOR_NAMES.index("PO8")

    return {
        "times_ms": times_ms,
        "sensor_names": EEG_SENSOR_NAMES,
        "n_hit": n_hit,
        "n_dist": n_dist,
        "n_empty": n_empty,
        "hit_mean": hit_m,
        "hit_sem": hit_s,
        "dist_mean": dist_m,
        "dist_sem": dist_s,
        "empty_mean": empty_m,
        "empty_sem": empty_s,
        "step0_mean": step0_m,
        "o2_peak_abs_ms": float(times_ms[int(onp.argmax(onp.abs(hit_m[:, o2_idx])))]),
        "po8_diff_peak_ms": float(times_ms[int(onp.argmax(onp.abs(hit_m[:, po8_idx] - dist_m[:, po8_idx])))]),
        "cpz_diff_late_amp": float(onp.mean(hit_m[K // 2 :, cpz_idx] - dist_m[K // 2 :, cpz_idx])),
        "r_cpp_belief_delta": r_cpp_belief,
    }


def compute_neuro_homotopy_losses(
    gain: jax.Array,
    c_anat_sym: jax.Array,
    active_mask_jax: jax.Array,
    x_tr_all: jax.Array,
    y_tr_all: jax.Array,
    surp_all: jax.Array,
) -> Tuple[jax.Array, jax.Array, Dict[str, jax.Array]]:
    """Compute differentiable metabolic sparsity & biophysical forward regularizers (Stage 2A/2B)."""
    d_model = float(y_tr_all.shape[-1])
    metabolic_loss = np.mean(np.sqrt(y_tr_all * y_tr_all + 1e-8)) + 0.35 * np.mean(surp_all)

    # 1. Non-rank-1 regional co-activity diversity + structure-function coupling
    d_inv_sqrt = 1.0 / np.sqrt(d_model)
    syn_act = (
        0.35 * np.sqrt(np.sum(x_tr_all * x_tr_all, axis=-1) + 1e-8)
        + 0.50 * np.sqrt(np.sum(y_tr_all * y_tr_all, axis=-1) + 1e-8)
    ) * d_inv_sqrt  # (B, T, K, N)
    N = syn_act.shape[-1]
    flat = syn_act.reshape(-1, N)
    reg_std = np.sqrt(np.var(flat, axis=0, keepdims=True) + 1e-6)
    z = (flat - np.mean(flat, axis=0, keepdims=True)) / (reg_std + 1e-3)
    corr_mat = (z.T @ z) / float(flat.shape[0])

    pair_mask = (1.0 - np.eye(N, dtype=np.float32)) * (
        active_mask_jax[:, None] * active_mask_jax[None, :]
    )
    fc_div_loss = np.sum((corr_mat ** 2) * pair_mask) / (np.sum(pair_mask) + 1e-6)

    fc_vec = corr_mat * pair_mask
    c_vec = c_anat_sym * pair_mask
    fc_c = fc_vec - np.sum(fc_vec) / (np.sum(pair_mask) + 1e-6) * pair_mask
    c_c = c_vec - np.sum(c_vec) / (np.sum(pair_mask) + 1e-6) * pair_mask
    sf_corr = np.sum(fc_c * c_c) / (
        np.sqrt(np.sum(fc_c ** 2) * np.sum(c_c ** 2) + 1e-12) + 1e-6
    )

    # 2. Smooth physiological EEG micro-step spectrum & amplitude bound
    eeg_tr = project_eeg(gain, x_tr_all, y_tr_all, surp_all)  # (B, T, K, C_eeg)
    eeg_smooth = np.mean((eeg_tr[:, :, 1:, :] - eeg_tr[:, :, :-1, :]) ** 2)
    eeg_rms = np.sqrt(np.mean(eeg_tr ** 2, axis=(2, 3)) + 1e-6)
    eeg_amp_pen = np.mean(jax.nn.relu(eeg_rms - 0.50) ** 2)

    neuro_loss = fc_div_loss - 0.25 * sf_corr + 0.05 * eeg_smooth + 0.02 * eeg_amp_pen
    metrics = {
        "metabolic_loss": metabolic_loss,
        "neuro_loss": neuro_loss,
        "fc_div_loss": fc_div_loss,
        "sf_corr_syn": sf_corr,
        "eeg_smooth": eeg_smooth,
    }
    return metabolic_loss, neuro_loss, metrics


def build_custom_eeg_leadfield(
    sensor_xyz_mm: onp.ndarray,
    n_regions: int = 76,
    common_avg_ref: bool = True,
) -> Dict[str, Any]:
    """Build quasi-static dipole lead-field G (C_eeg, N) for arbitrary ALS sensor coords (mm)."""
    base_dir = os.path.dirname(__file__)
    names: List[str] = []
    centres: List[List[float]] = []
    with open(os.path.join(base_dir, "centres.txt"), "r") as f:
        for line in f.readlines()[:n_regions]:
            parts = line.strip().split()
            names.append(parts[0])
            centres.append([float(parts[1]), float(parts[2]), float(parts[3])])
    centres_np = onp.asarray(centres, dtype=onp.float32)
    orient_np = onp.loadtxt(os.path.join(base_dir, "average_orientations.txt"), dtype=onp.float32)[
        :n_regions
    ]
    areas_np = onp.loadtxt(os.path.join(base_dir, "areas.txt"), dtype=onp.float32)[:n_regions]
    cortical_np = onp.loadtxt(os.path.join(base_dir, "cortical.txt"), dtype=onp.float32)[:n_regions]

    pos_areas = areas_np[areas_np > 0]
    mean_area = float(onp.mean(pos_areas)) if len(pos_areas) > 0 else 1.0
    area_norm = (areas_np / (mean_area + 1e-8)).astype(onp.float32)

    radial = centres_np / (onp.linalg.norm(centres_np, axis=-1, keepdims=True) + 1e-8)
    orient_norm = orient_np / (onp.linalg.norm(orient_np, axis=-1, keepdims=True) + 1e-8)
    orient_out = onp.where(
        onp.sum(orient_norm * radial, axis=-1, keepdims=True) < 0.0, -orient_norm, orient_norm
    )
    eff_orient = 0.5 * orient_out + 0.5 * radial
    eff_orient = eff_orient / (onp.linalg.norm(eff_orient, axis=-1, keepdims=True) + 1e-8)

    sensors_np = onp.asarray(sensor_xyz_mm, dtype=onp.float32)
    diff = sensors_np[:, None, :] - centres_np[None, :, :]
    dist3 = (onp.sum(diff ** 2, axis=-1) ** 1.5) + (20.0 ** 3)
    proj = onp.sum(diff * eff_orient[None, :, :], axis=-1)
    raw_gain = cortical_np[None, :] * area_norm[None, :] * proj / dist3
    if common_avg_ref:
        raw_gain = raw_gain - onp.mean(raw_gain, axis=0, keepdims=True)
    gain = (raw_gain / (onp.max(onp.abs(raw_gain)) + 1e-8)).astype(onp.float32)

    active_mask = (cortical_np > 0.5) & (areas_np > 0.0)
    return {
        "names": names,
        "centres": centres_np,
        "active_mask": active_mask,
        "sensor_coords": sensors_np,
        "gain": gain,
        "gain_jax": jax.device_put(gain),
    }


def build_schaefer100_eeg_leadfield(
    sensor_xyz_mm: onp.ndarray,
    common_avg_ref: bool = True,
) -> Dict[str, Any]:
    """Build quasi-static 100-parcel Schaefer EEG lead-field converting RAS -> ALS coords."""
    from vbjax.app.visual_search.empirical_bridge import SCHAEFER100_17N_RAS

    names = [r[0] for r in SCHAEFER100_17N_RAS]
    ras = onp.asarray([r[1] for r in SCHAEFER100_17N_RAS], dtype=onp.float32)
    # RAS (Right+, Ant+, Sup+) -> ALS (Ant+, Left+, Sup+)
    centres_als = onp.stack([ras[:, 1], -ras[:, 0], ras[:, 2]], axis=-1)
    orient_als = centres_als / (onp.linalg.norm(centres_als, axis=-1, keepdims=True) + 1e-8)

    sensors_np = onp.asarray(sensor_xyz_mm, dtype=onp.float32)
    diff = sensors_np[:, None, :] - centres_als[None, :, :]
    dist3 = (onp.sum(diff ** 2, axis=-1) ** 1.5) + (20.0 ** 3)
    proj = onp.sum(diff * orient_als[None, :, :], axis=-1)
    if common_avg_ref:
        proj = proj / dist3
        proj = proj - onp.mean(proj, axis=0, keepdims=True)
    else:
        proj = proj / dist3
    gain = (proj / (onp.max(onp.abs(proj)) + 1e-8)).astype(onp.float32)
    return {
        "names": names,
        "centres": centres_als,
        "active_mask": onp.ones((100,), dtype=bool),
        "sensor_coords": sensors_np,
        "gain": gain,
        "gain_jax": jax.device_put(gain),
    }


def compute_erp_dipole(
    x_trace: jax.Array,
    y_trace: jax.Array,
    surprise_trace: jax.Array,
    surp_weight: float = 0.45,
    firing_weight: float = 0.55,
) -> jax.Array:
    """Outward cortical ERP current combining depolarization and Delta-M context updating."""
    d_inv_sqrt = 1.0 / np.sqrt(float(y_trace.shape[-1]))
    y_norm = np.sqrt(np.sum(y_trace * y_trace, axis=-1) + 1e-8) * d_inv_sqrt
    x_norm = np.sqrt(np.sum(x_trace * x_trace, axis=-1) + 1e-8) * d_inv_sqrt
    act_drive = y_norm - 0.35 * x_norm
    surp_drive = np.sum(surprise_trace, axis=-1) * d_inv_sqrt
    return firing_weight * act_drive + surp_weight * surp_drive
