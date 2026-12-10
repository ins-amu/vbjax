"""Virtual Electrophysiology utilities for comparing CT-MHSA against Guilleminot & Morillon (2025).

Implements exact bias-corrected Gaussian Copula Mutual Information (GCMI; Ince et al., 2017),
Gaussian-copula MMI Partial Information Decomposition (PID; Barrett, 2015),
Uncertainty x Surprisal Quadrant Additivity, prosodic pause/duration residualization,
and directed Feature-Specific Information Transfer (FIT; Celotto et al., 2023).
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple
import numpy as np
from scipy import stats as sp_stats
from scipy.special import psi


def copnorm(x: np.ndarray) -> np.ndarray:
    """Ince et al. (2017) Gaussian copula rank normalization along axis 0."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if x.ndim == 1:
        r = sp_stats.rankdata(x, method="average")
        return sp_stats.norm.ppf(r / (n + 1.0))
    out = np.empty_like(x)
    for idx in np.ndindex(x.shape[1:]):
        r = sp_stats.rankdata(x[(slice(None),) + idx], method="average")
        out[(slice(None),) + idx] = sp_stats.norm.ppf(r / (n + 1.0))
    return out


def _gc_bias_bits(n: int, d: int) -> float:
    ds = np.arange(1, d + 1, dtype=np.float64)
    return float(0.5 * (d * np.log(2.0 / (n - 1.0)) + np.sum(psi((n - ds) / 2.0))) / np.log(2.0))


def gcmi_1d_vec(cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
    """Exact bias-corrected GCMI (bits) between copnormed `cx` and `cy` along axis 0."""
    n = cx.shape[0]
    xc = cx - cx.mean(axis=0, keepdims=True)
    yc = cy - cy.mean(axis=0, keepdims=True)
    r = np.sum(xc * yc, axis=0) / (np.sqrt(np.sum(xc * xc, axis=0) * np.sum(yc * yc, axis=0)) + 1e-12)
    r2 = np.clip(r * r, 0.0, 1.0 - 1e-12)
    mi_raw = -0.5 * np.log(1.0 - r2) / np.log(2.0)
    b = 2.0 * _gc_bias_bits(n, 1) - _gc_bias_bits(n, 2)
    return np.maximum(mi_raw - b, 0.0)


def gcmi_2d_1d(cx1: np.ndarray, cx2: np.ndarray, cy: np.ndarray) -> float:
    """Bias-corrected GCMI I(X1, X2; Y) in bits for 1D copnormed arrays of length N."""
    n = len(cy)
    Z = np.column_stack([cx1, cx2, cy])
    C = np.cov(Z, rowvar=False, ddof=1)
    det_x = max(float(np.linalg.det(C[:2, :2])), 1e-15)
    det_y = max(float(C[2, 2]), 1e-15)
    det_xy = max(float(np.linalg.det(C)), 1e-15)
    mi_raw = 0.5 * np.log((det_x * det_y) / det_xy) / np.log(2.0)
    b = _gc_bias_bits(n, 2) + _gc_bias_bits(n, 1) - _gc_bias_bits(n, 3)
    return float(max(mi_raw - b, 0.0))


def cmi_1d(cx: np.ndarray, cy: np.ndarray, cz: np.ndarray) -> float:
    """Bias-corrected conditional GCMI I(X; Y | Z) in bits."""
    return max(0.0, gcmi_2d_1d(cy, cz, cx) - float(gcmi_1d_vec(cx, cz)))


def cmi_1d_given_2d(cx: np.ndarray, cy: np.ndarray, cz1: np.ndarray, cz2: np.ndarray) -> float:
    """Bias-corrected conditional GCMI I(X; Y | Z1, Z2) in bits."""
    n = len(cx)

    def _h_det(cols):
        C = np.cov(np.column_stack(cols), rowvar=False, ddof=1)
        sign, logdet = np.linalg.slogdet(C)
        if sign <= 0:
            return 0.0
        return 0.5 * logdet / np.log(2.0) - _gc_bias_bits(n, len(cols))

    val = _h_det([cx, cz1, cz2]) + _h_det([cy, cz1, cz2]) - _h_det([cz1, cz2]) - _h_det([cx, cy, cz1, cz2])
    return float(max(val, 0.0))


def unshuffle_speech_train_epochs(arr: np.ndarray, seed: int = 2026) -> np.ndarray:
    """Invert deterministic train-epoch shuffle from `data_prep.py` (speech is cond 0)."""
    inv_perm = np.argsort(np.random.default_rng(seed).permutation(arr.shape[0]))
    return arr[inv_perm]


def epoch_to_words(
    sig_tn: np.ndarray, word_steps: np.ndarray, pre_steps: int = 20, post_steps: int = 48
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract word-locked epochs `(N_valid, T_win, N_parcels)` around word onsets."""
    T = sig_tn.shape[0]
    valid = (word_steps >= pre_steps) & (word_steps + post_steps < T)
    ws = word_steps[valid]
    offs = np.arange(-pre_steps, post_steps + 1, dtype=np.int32)
    return sig_tn[ws[:, None] + offs[None, :]], valid


def run_gcmi_omega_profile(
    ep_wtn: np.ndarray,
    renyi_wo: np.ndarray,
    n_perm: int = 150,
    seed: int = 42,
    post_slice: slice = slice(20, 53),
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute GCMI `(Twin, N_parcels, N_omega)` and circular-shift p=0.05 threshold."""
    Nw, _, Np = ep_wtn.shape
    c_renyi = copnorm(renyi_wo)
    c_ep = copnorm(ep_wtn)

    c_ep_c = c_ep - c_ep.mean(axis=0, keepdims=True)
    c_ep_n = c_ep_c / (np.sqrt(np.sum(c_ep_c ** 2, axis=0, keepdims=True)) + 1e-12)
    c_r_c = c_renyi - c_renyi.mean(axis=0, keepdims=True)
    c_r_n = c_r_c / (np.sqrt(np.sum(c_r_c ** 2, axis=0, keepdims=True)) + 1e-12)

    r = np.einsum("wtn,wo->tno", c_ep_n, c_r_n)
    b = 2.0 * _gc_bias_bits(Nw, 1) - _gc_bias_bits(Nw, 2)
    mi = np.maximum(-0.5 * np.log(1.0 - np.clip(r * r, 0.0, 1.0 - 1e-12)) / np.log(2.0) - b, 0.0)

    rng = np.random.default_rng(seed)
    shifts = rng.integers(30, Nw - 30, size=(n_perm,))
    null_max = np.zeros((n_perm, Np), dtype=np.float64)
    for k, sh in enumerate(shifts):
        r_sh = np.einsum("wtn,wo->tno", c_ep_n[:, post_slice, :], np.roll(c_r_n[:, [0, -1]], int(sh), axis=0))
        mi_sh = np.maximum(-0.5 * np.log(1.0 - np.clip(r_sh * r_sh, 0.0, 1.0 - 1e-12)) / np.log(2.0) - b, 0.0)
        null_max[k] = mi_sh.max(axis=(0, 2))
    thr_p05 = np.percentile(null_max, 95, axis=0)
    return mi.astype(np.float32), thr_p05.astype(np.float32)


def run_quadrant_additivity(
    ep_wtn: np.ndarray,
    unc: np.ndarray,
    surp: np.ndarray,
    parcels: Sequence[int],
    t_win: Tuple[int, int] = (28, 40),
) -> Dict[str, Any]:
    """Orion Fig. 4E/F quadrant additivity test: Δ = Q_HH - (Q_HL + Q_LH - Q_LL)."""
    bl = ep_wtn[:, :16, :].mean(axis=1, keepdims=True)
    erp = ep_wtn - bl
    resp_wp = erp[:, t_win[0]:t_win[1], :][:, :, parcels].mean(axis=1)

    hi_u = unc >= np.median(unc)
    hi_s = surp >= np.median(surp)
    q_ll = resp_wp[(~hi_u) & (~hi_s)].mean(axis=0)
    q_hl = resp_wp[(hi_u) & (~hi_s)].mean(axis=0)
    q_lh = resp_wp[(~hi_u) & (hi_s)].mean(axis=0)
    q_hh = resp_wp[(hi_u) & (hi_s)].mean(axis=0)
    delta = q_hh - (q_hl + q_lh - q_ll)

    zu = (unc - unc.mean()) / (unc.std() + 1e-8)
    zs = (surp - surp.mean()) / (surp.std() + 1e-8)
    X = np.column_stack([np.ones_like(zu), zu, zs, zu * zs])
    beta, _, _, _ = np.linalg.lstsq(X, resp_wp, rcond=None)
    return {
        "delta_per_parcel": delta.tolist(),
        "delta_mean": float(delta.mean()),
        "delta_t": float(sp_stats.ttest_1samp(delta, 0.0).statistic) if len(delta) > 1 else 0.0,
        "delta_p": float(sp_stats.ttest_1samp(delta, 0.0).pvalue) if len(delta) > 1 else 1.0,
        "ols_interact_mean": float(beta[3].mean()),
    }


def run_pid_unc_surp(ep_wt: np.ndarray, unc: np.ndarray, surp: np.ndarray) -> Dict[str, np.ndarray]:
    """Gaussian-copula MMI-PID across time for Uncertainty & Surprisal -> Y(t)."""
    Twin = ep_wt.shape[1]
    cu, cs, cy = copnorm(unc), copnorm(surp), copnorm(ep_wt)
    u_unc = np.zeros(Twin, dtype=np.float32)
    u_sur = np.zeros(Twin, dtype=np.float32)
    red = np.zeros(Twin, dtype=np.float32)
    syn = np.zeros(Twin, dtype=np.float32)
    for t in range(Twin):
        iu = float(gcmi_1d_vec(cu, cy[:, t]))
        is_ = float(gcmi_1d_vec(cs, cy[:, t]))
        ij = gcmi_2d_1d(cu, cs, cy[:, t])
        r = min(iu, is_)
        red[t] = r
        u_unc[t] = max(0.0, iu - r)
        u_sur[t] = max(0.0, is_ - r)
        syn[t] = max(0.0, ij - max(iu, is_))
    return {"U_unc": u_unc, "U_surp": u_sur, "Red": red, "Syn": syn}


def run_fit_map(
    ep_x: np.ndarray,
    ep_y: np.ndarray,
    feat: np.ndarray,
    lags_steps: Sequence[int] = tuple(range(2, 25, 2)),
    dt_ms: float = 25.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Directed Feature-Specific Information Transfer (FIT) map (time x delay) for X <-> Y."""
    Twin = ep_x.shape[1]
    cx, cy, cs = copnorm(ep_x), copnorm(ep_y), copnorm(feat)
    lags = list(lags_steps)
    fit_xy = np.zeros((Twin, len(lags)), dtype=np.float32)
    fit_yx = np.zeros((Twin, len(lags)), dtype=np.float32)
    for li, tau in enumerate(lags):
        for t in range(tau, Twin):
            iy_s = cmi_1d(cy[:, t], cs, cy[:, t - tau])
            iy_s_x = cmi_1d_given_2d(cy[:, t], cs, cy[:, t - tau], cx[:, t - tau])
            te_xy = cmi_1d(cy[:, t], cx[:, t - tau], cy[:, t - tau])
            fit_xy[t, li] = max(0.0, min(iy_s - iy_s_x, te_xy, iy_s))

            ix_s = cmi_1d(cx[:, t], cs, cx[:, t - tau])
            ix_s_y = cmi_1d_given_2d(cx[:, t], cs, cx[:, t - tau], cy[:, t - tau])
            te_yx = cmi_1d(cx[:, t], cy[:, t - tau], cx[:, t - tau])
            fit_yx[t, li] = max(0.0, min(ix_s - ix_s_y, te_yx, ix_s))
    return fit_xy - fit_yx, fit_xy, fit_yx, np.array(lags, dtype=np.float32) * dt_ms
