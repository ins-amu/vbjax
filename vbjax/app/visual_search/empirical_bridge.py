"""Empirical fMRI & behavioral bridge for fitting CT-MHSA to Open-fMIND datasets.

Provides:
- Schaefer-100 (17-Network) <-> TVB-76 (Kotter-Stephan) cytoarchitectonic homologous
  projection (P_homol) and naive MNI/ALS Euclidean projection (P_euclid) diagnostic.
- Exact DCT temporal filtering & matched-filter OLS GLM regression so simulated and
  empirical timeseries experience identical spectral operators.
- Continuous scanner-length Balloon-Windkessel BOLD integration (dt_bold = 0.05 s)
  parameterized by differentiable condition-level CT-MHSA metabolic drives.
- Smooth hazard-based differentiable Reaction Time (RT) predictor.
"""

from typing import Any, Dict, List, Optional, Tuple
import jax
import jax.numpy as np
import numpy as onp
from scipy.stats import gamma as scipy_gamma

from vbjax.neural_mass import bold_default_theta, bold_dfun
from vbjax.app.visual_search.model import _CENTRES_76_NP, _REGION_NAMES_76

SCHAEFER100_17N_RAS: List[Tuple[str, Tuple[float, float, float]]] = [
    ("17Networks_LH_VisCent_ExStr_1", (-26.0, -76.0, -14.0)),
    ("17Networks_LH_VisCent_ExStr_2", (-26.0, -96.0, -4.0)),
    ("17Networks_LH_VisCent_Striate_1", (-6.0, -92.0, -2.0)),
    ("17Networks_LH_VisCent_ExStr_3", (-26.0, -88.0, 20.0)),
    ("17Networks_LH_VisPeri_ExStrInf_1", (-18.0, -60.0, -6.0)),
    ("17Networks_LH_VisPeri_StriCal_1", (-12.0, -66.0, 6.0)),
    ("17Networks_LH_VisPeri_ExStrSup_1", (-6.0, -82.0, 26.0)),
    ("17Networks_LH_SomMotA_1", (-40.0, -22.0, 58.0)),
    ("17Networks_LH_SomMotA_2", (-6.0, -28.0, 70.0)),
    ("17Networks_LH_SomMotB_Aud_1", (-54.0, -22.0, 8.0)),
    ("17Networks_LH_SomMotB_S2_1", (-36.0, -22.0, 16.0)),
    ("17Networks_LH_SomMotB_S2_2", (-54.0, -12.0, 14.0)),
    ("17Networks_LH_SomMotB_Cent_1", (-54.0, -8.0, 34.0)),
    ("17Networks_LH_DorsAttnA_TempOcc_1", (-46.0, -58.0, -12.0)),
    ("17Networks_LH_DorsAttnA_ParOcc_1", (-48.0, -70.0, 10.0)),
    ("17Networks_LH_DorsAttnA_SPL_1", (-24.0, -68.0, 50.0)),
    ("17Networks_LH_DorsAttnB_PostC_1", (-58.0, -24.0, 38.0)),
    ("17Networks_LH_DorsAttnB_PostC_2", (-42.0, -34.0, 48.0)),
    ("17Networks_LH_DorsAttnB_PostC_3", (-22.0, -50.0, 66.0)),
    ("17Networks_LH_DorsAttnB_FEF_1", (-26.0, -4.0, 60.0)),
    ("17Networks_LH_SalVentAttnA_ParOper_1", (-58.0, -38.0, 30.0)),
    ("17Networks_LH_SalVentAttnA_Ins_1", (-42.0, -2.0, -6.0)),
    ("17Networks_LH_SalVentAttnA_Ins_2", (-38.0, 12.0, 6.0)),
    ("17Networks_LH_SalVentAttnA_ParMed_1", (-12.0, -34.0, 46.0)),
    ("17Networks_LH_SalVentAttnA_FrMed_1", (-6.0, 4.0, 62.0)),
    ("17Networks_LH_SalVentAttnB_PFCl_1", (-30.0, 44.0, 30.0)),
    ("17Networks_LH_SalVentAttnB_PFCmp_1", (-6.0, 20.0, 34.0)),
    ("17Networks_LH_LimbicB_OFC_1", (-14.0, 32.0, -20.0)),
    ("17Networks_LH_LimbicA_TempPole_1", (-32.0, 2.0, -38.0)),
    ("17Networks_LH_LimbicA_TempPole_2", (-58.0, -32.0, -22.0)),
    ("17Networks_LH_ContA_IPS_1", (-38.0, -52.0, 46.0)),
    ("17Networks_LH_ContA_PFCl_1", (-44.0, 32.0, 20.0)),
    ("17Networks_LH_ContA_PFCl_2", (-48.0, 6.0, 28.0)),
    ("17Networks_LH_ContB_PFClv_1", (-24.0, 60.0, -2.0)),
    ("17Networks_LH_ContC_pCun_1", (-10.0, -74.0, 38.0)),
    ("17Networks_LH_ContC_pCun_2", (-6.0, -60.0, 56.0)),
    ("17Networks_LH_ContC_Cingp_1", (-4.0, -26.0, 34.0)),
    ("17Networks_LH_DefaultA_PFCd_1", (-26.0, 20.0, 52.0)),
    ("17Networks_LH_DefaultA_pCunPCC_1", (-6.0, -52.0, 34.0)),
    ("17Networks_LH_DefaultA_PFCm_1", (-6.0, 46.0, 0.0)),
    ("17Networks_LH_DefaultB_Temp_1", (-56.0, -4.0, -20.0)),
    ("17Networks_LH_DefaultB_Temp_2", (-58.0, -32.0, -2.0)),
    ("17Networks_LH_DefaultB_IPL_1", (-48.0, -64.0, 36.0)),
    ("17Networks_LH_DefaultB_PFCd_1", (-8.0, 48.0, 42.0)),
    ("17Networks_LH_DefaultB_PFCl_1", (-40.0, 14.0, 48.0)),
    ("17Networks_LH_DefaultB_PFCv_1", (-34.0, 22.0, -10.0)),
    ("17Networks_LH_DefaultB_PFCv_2", (-46.0, 34.0, -4.0)),
    ("17Networks_LH_DefaultC_Rsp_1", (-12.0, -56.0, 12.0)),
    ("17Networks_LH_DefaultC_PHC_1", (-26.0, -34.0, -18.0)),
    ("17Networks_LH_TempPar_1", (-58.0, -50.0, 12.0)),
    ("17Networks_RH_VisCent_ExStr_1", (28.0, -66.0, -12.0)),
    ("17Networks_RH_VisCent_ExStr_2", (22.0, -96.0, -4.0)),
    ("17Networks_RH_VisCent_ExStr_3", (36.0, -82.0, 16.0)),
    ("17Networks_RH_VisPeri_StriCal_1", (8.0, -76.0, 6.0)),
    ("17Networks_RH_VisPeri_ExStrInf_1", (18.0, -58.0, 6.0)),
    ("17Networks_RH_VisPeri_ExStrSup_1", (12.0, -86.0, 30.0)),
    ("17Networks_RH_SomMotA_1", (46.0, -12.0, 48.0)),
    ("17Networks_RH_SomMotA_2", (40.0, -22.0, 60.0)),
    ("17Networks_RH_SomMotA_3", (30.0, -38.0, 64.0)),
    ("17Networks_RH_SomMotA_4", (6.0, -28.0, 70.0)),
    ("17Networks_RH_SomMotB_Aud_1", (52.0, -16.0, 6.0)),
    ("17Networks_RH_SomMotB_S2_1", (40.0, -16.0, 16.0)),
    ("17Networks_RH_SomMotB_S2_2", (56.0, -4.0, 12.0)),
    ("17Networks_RH_SomMotB_Cent_1", (58.0, -6.0, 30.0)),
    ("17Networks_RH_DorsAttnA_TempOcc_1", (50.0, -60.0, -10.0)),
    ("17Networks_RH_DorsAttnA_ParOcc_1", (50.0, -62.0, 16.0)),
    ("17Networks_RH_DorsAttnA_SPL_1", (26.0, -66.0, 52.0)),
    ("17Networks_RH_DorsAttnB_PostC_1", (50.0, -24.0, 42.0)),
    ("17Networks_RH_DorsAttnB_PostC_2", (14.0, -52.0, 66.0)),
    ("17Networks_RH_DorsAttnB_FEF_1", (28.0, -2.0, 60.0)),
    ("17Networks_RH_SalVentAttnA_ParOper_1", (60.0, -26.0, 28.0)),
    ("17Networks_RH_SalVentAttnA_Ins_1", (40.0, 8.0, 2.0)),
    ("17Networks_RH_SalVentAttnA_ParMed_1", (12.0, -32.0, 46.0)),
    ("17Networks_RH_SalVentAttnA_FrMed_1", (8.0, 6.0, 52.0)),
    ("17Networks_RH_SalVentAttnB_IPL_1", (58.0, -38.0, 44.0)),
    ("17Networks_RH_SalVentAttnB_PFCl_1", (32.0, 46.0, 30.0)),
    ("17Networks_RH_SalVentAttnB_PFCmp_1", (6.0, 28.0, 30.0)),
    ("17Networks_RH_LimbicB_OFC_1", (12.0, 34.0, -20.0)),
    ("17Networks_RH_LimbicA_TempPole_1", (38.0, 0.0, -38.0)),
    ("17Networks_RH_ContA_IPS_1", (38.0, -46.0, 50.0)),
    ("17Networks_RH_ContA_PFCl_1", (46.0, 38.0, 16.0)),
    ("17Networks_RH_ContA_PFCl_2", (48.0, 10.0, 26.0)),
    ("17Networks_RH_ContB_Temp_1", (62.0, -24.0, -18.0)),
    ("17Networks_RH_ContB_IPL_1", (46.0, -62.0, 46.0)),
    ("17Networks_RH_ContB_PFCld_1", (44.0, 16.0, 44.0)),
    ("17Networks_RH_ContB_PFClv_1", (30.0, 58.0, -2.0)),
    ("17Networks_RH_ContC_Cingp_1", (6.0, -28.0, 34.0)),
    ("17Networks_RH_ContC_pCun_1", (10.0, -66.0, 42.0)),
    ("17Networks_RH_DefaultA_IPL_1", (54.0, -50.0, 30.0)),
    ("17Networks_RH_DefaultA_PFCd_1", (26.0, 24.0, 50.0)),
    ("17Networks_RH_DefaultA_pCunPCC_1", (6.0, -52.0, 30.0)),
    ("17Networks_RH_DefaultA_PFCm_1", (6.0, 48.0, 0.0)),
    ("17Networks_RH_DefaultB_PFCd_1", (12.0, 50.0, 40.0)),
    ("17Networks_RH_DefaultB_PFCv_1", (36.0, 26.0, -16.0)),
    ("17Networks_RH_DefaultB_PFCv_2", (50.0, 28.0, 0.0)),
    ("17Networks_RH_DefaultC_Rsp_1", (12.0, -54.0, 14.0)),
    ("17Networks_RH_DefaultC_PHC_1", (32.0, -32.0, -22.0)),
    ("17Networks_RH_TempPar_1", (50.0, 6.0, -18.0)),
    ("17Networks_RH_TempPar_2", (58.0, -26.0, -2.0)),
    ("17Networks_RH_TempPar_3", (58.0, -42.0, 12.0)),
]

# Base name rules (prefix strip LH_/RH_) -> weighted TVB base region contributions
_HOMOL_RULES: List[Tuple[str, Dict[str, float]]] = [
    ("VisCent_Striate", {"V1": 0.75, "V2": 0.25}),
    ("VisPeri_StriCal", {"V1": 0.65, "V2": 0.35}),
    ("VisCent_ExStr", {"V2": 0.60, "V1": 0.25, "TCV": 0.15}),
    ("VisPeri_ExStrInf", {"TCV": 0.55, "V2": 0.35, "PHC": 0.10}),
    ("VisPeri_ExStrSup", {"V2": 0.55, "PCIP": 0.25, "V1": 0.20}),
    ("SomMotA", {"M1": 0.60, "S1": 0.40}),
    ("SomMotB_Aud", {"A1": 0.65, "A2": 0.35}),
    ("SomMotB_S2", {"S2": 0.65, "S1": 0.20, "IP": 0.15}),
    ("SomMotB_Cent", {"M1": 0.50, "S1": 0.30, "PMCVL": 0.20}),
    ("DorsAttnA_TempOcc", {"TCI": 0.45, "TCV": 0.40, "TCC": 0.15}),
    ("DorsAttnA_ParOcc", {"PCS": 0.45, "PCIP": 0.40, "V2": 0.15}),
    ("DorsAttnA_SPL", {"PCS": 0.55, "PCIP": 0.45}),
    ("DorsAttnB_PostC", {"PCI": 0.45, "S1": 0.30, "PCS": 0.25}),
    ("DorsAttnB_FEF", {"FEF": 0.75, "PMCDL": 0.25}),
    ("SalVentAttnA_ParOper", {"S2": 0.50, "PCI": 0.35, "A2": 0.15}),
    ("SalVentAttnA_Ins", {"IA": 0.60, "IP": 0.40}),
    ("SalVentAttnA_ParMed", {"PCM": 0.55, "PCI": 0.25, "CCP": 0.20}),
    ("SalVentAttnA_FrMed", {"CCA": 0.55, "PMCM": 0.30, "PFCDM": 0.15}),
    ("SalVentAttnB_IPL", {"PCI": 0.60, "PCIP": 0.40}),
    ("SalVentAttnB_PFCl", {"PFCCL": 0.50, "PFCDL": 0.50}),
    ("SalVentAttnB_PFCmp", {"CCA": 0.65, "PFCDM": 0.35}),
    ("LimbicB_OFC", {"PFCORB": 0.70, "PFCM": 0.30}),
    ("LimbicA_TempPole", {"TCPOL": 1.00}),
    ("ContA_IPS", {"PCIP": 0.70, "PCI": 0.30}),
    ("ContA_PFCl", {"PFCDL": 0.55, "PFCCL": 0.30, "PFCVL": 0.15}),
    ("ContB_Temp", {"TCI": 0.65, "TCS": 0.35}),
    ("ContB_IPL", {"PCIP": 0.50, "PCI": 0.50}),
    ("ContB_PFCld", {"PFCDL": 0.65, "PMCDL": 0.35}),
    ("ContB_PFClv", {"PFCVL": 0.65, "PFCPOL": 0.35}),
    ("ContC_pCun", {"CCP": 0.50, "CCR": 0.50}),
    ("ContC_Cingp", {"CCP": 0.70, "CCS": 0.30}),
    ("DefaultA_PFCd", {"PFCDM": 0.60, "PFCDL": 0.40}),
    ("DefaultA_pCunPCC", {"CCP": 0.55, "CCR": 0.45}),
    ("DefaultA_PFCm", {"PFCM": 0.70, "CCR": 0.30}),
    ("DefaultA_IPL", {"PCI": 0.70, "TCC": 0.30}),
    ("DefaultB_Temp", {"TCS": 0.70, "TCC": 0.30}),
    ("DefaultB_IPL", {"PCI": 0.65, "TCC": 0.35}),
    ("DefaultB_PFCd", {"PFCDM": 0.65, "PFCDL": 0.35}),
    ("DefaultB_PFCl", {"PFCDL": 0.50, "PFCCL": 0.50}),
    ("DefaultB_PFCv", {"PFCVL": 0.65, "PFCORB": 0.35}),
    ("DefaultC_Rsp", {"CCS": 0.65, "CCR": 0.35}),
    ("DefaultC_PHC", {"PHC": 0.65, "HC": 0.35}),
    ("TempPar", {"TCC": 0.60, "TCS": 0.40}),
]


def _match_homol_rule(roi_name: str) -> Dict[str, float]:
    for pat, weights in _HOMOL_RULES:
        if pat in roi_name:
            return weights
    raise KeyError(f"No homologous TVB rule matched Schaefer ROI {roi_name!r}")


def build_schaefer100_mappings(
    roi_labels_100: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Construct P_homol (100, 76), P_euclid (100, 76), homol_support_mask, and ROI groups."""
    labels = roi_labels_100 if roi_labels_100 is not None else [r[0] for r in SCHAEFER100_17N_RAS]
    ras_map = {n: onp.asarray(xyz, dtype=onp.float32) for n, xyz in SCHAEFER100_17N_RAS}
    tvb_name_to_idx = {name: i for i, name in enumerate(_REGION_NAMES_76)}

    # TVB ALS (Ant, Left, Sup) -> RAS (-Y, X, Z)
    tvb_ras = onp.stack(
        [-_CENTRES_76_NP[:, 1], _CENTRES_76_NP[:, 0], _CENTRES_76_NP[:, 2]], axis=-1
    )

    p_homol = onp.zeros((100, 76), dtype=onp.float32)
    p_euclid = onp.zeros((100, 76), dtype=onp.float32)
    support = onp.zeros((100, 76), dtype=onp.float32)

    for s_idx, roi in enumerate(labels):
        is_left = "_LH_" in roi
        hemi_prefix = "l" if is_left else "r"
        hemi_offset = 38 if is_left else 0
        # Exclude callosal rCC (37) / lCC (75)
        valid_hemi = [hemi_offset + k for k in range(37)]

        # 1. Homologous functional-cytoarchitectonic projection
        rule = _match_homol_rule(roi)
        for base, w in rule.items():
            t_idx = tvb_name_to_idx[hemi_prefix + base]
            p_homol[s_idx, t_idx] = w
        p_homol[s_idx] /= onp.sum(p_homol[s_idx]) + 1e-8

        # Support mask allows homologous targets + nearby ipsilateral cortical nodes within 35 mm
        s_xyz = ras_map[roi]
        dists = onp.array([onp.linalg.norm(s_xyz - tvb_ras[k]) for k in range(76)], dtype=onp.float32)
        for k in valid_hemi:
            if p_homol[s_idx, k] > 0 or dists[k] <= 35.0:
                support[s_idx, k] = 1.0

        # 2. Naive MNI/ALS nearest-neighbor Euclidean projection (diagnostic baseline)
        hemi_dists = [dists[k] for k in valid_hemi]
        best_tvb = valid_hemi[int(onp.argmin(hemi_dists))]
        p_euclid[s_idx, best_tvb] = 1.0

    vis_indices = [i for i, n in enumerate(labels) if ("VisCent" in n or "VisPeri" in n)]
    groups = {
        "vis": vis_indices,
        "nonvis": [i for i in range(len(labels)) if i not in set(vis_indices)],
        "vis_striate": [i for i, n in enumerate(labels) if ("Striate" in n or "StriCal" in n)],
        "spl_ips": [i for i, n in enumerate(labels) if ("DorsAttnA_SPL" in n or "DorsAttnA_ParOcc" in n or "ContA_IPS" in n)],
        "fef": [i for i, n in enumerate(labels) if "DorsAttnB_FEF" in n],
        "dacc_frmed": [i for i, n in enumerate(labels) if ("SalVentAttnA_FrMed" in n or "SalVentAttnB_PFCmp" in n)],
        "pfcl": [i for i, n in enumerate(labels) if ("ContA_PFCl" in n or "ContB_PFCld" in n or "SalVentAttnB_PFCl" in n)],
        "exec_all": [i for i, n in enumerate(labels) if ("DorsAttn" in n or "SalVentAttn" in n or "Cont" in n)],
        "dmn": [i for i, n in enumerate(labels) if "Default" in n],
    }

    return {
        "roi_labels_100": labels,
        "P_homol": p_homol,
        "P_euclid": p_euclid,
        "homol_support_mask": support,
        "P_homol_jax": jax.device_put(p_homol),
        "P_euclid_jax": jax.device_put(p_euclid),
        "homol_support_jax": jax.device_put(support),
        "groups": groups,
    }


def make_dct_filter_matrix(n_vols: int, tr_s: float, hp_hz: float = 0.0039) -> onp.ndarray:
    """Discrete cosine high-pass residualizing matrix F = I - Q Q^T."""
    T = n_vols
    total_s = T * tr_s
    n = onp.arange(T, dtype=onp.float64)[:, None]
    cols = [onp.ones((T, 1), dtype=onp.float64) / onp.sqrt(T)]
    k_max = int(onp.floor(2.0 * total_s * hp_hz))
    for k in range(1, max(1, k_max) + 1):
        cols.append(onp.sqrt(2.0 / T) * onp.cos(onp.pi * (n + 0.5) * k / T))
    Q, _ = onp.linalg.qr(onp.concatenate(cols, axis=1))
    return (onp.eye(T) - Q @ Q.T).astype(onp.float32)


def zscore_bold_jax(ts_r_t: jax.Array) -> jax.Array:
    """Smoothly z-score (R, T) timeseries along time axis -1."""
    m = np.mean(ts_r_t, axis=-1, keepdims=True)
    v = np.mean((ts_r_t - m) ** 2, axis=-1, keepdims=True)
    return (ts_r_t - m) / np.sqrt(v + 1e-6)


def apply_matched_bold_filter(
    bold_r_t: jax.Array, F_filter: Optional[jax.Array] = None
) -> jax.Array:
    """Apply identical temporal DCT filter F and row z-scoring to simulated BOLD."""
    if F_filter is not None:
        bold_r_t = bold_r_t @ F_filter.T
    return zscore_bold_jax(bold_r_t)


def spm_hrf_np(dt: float = 0.25, duration: float = 32.0) -> onp.ndarray:
    t = onp.arange(0.0, duration, dt)
    h = scipy_gamma.pdf(t, 6.0) - scipy_gamma.pdf(t, 16.0) / 6.0
    return (h / onp.sum(onp.abs(h))).astype(onp.float32)


def glm_betas_jax(
    y_r_t: jax.Array,
    X_t_k: jax.Array,
    F_filter: Optional[jax.Array] = None,
) -> jax.Array:
    """Differentiable OLS regression matching empirical BIDS events GLM operator."""
    if F_filter is not None:
        X = F_filter @ X_t_k
        Y = y_r_t @ F_filter.T
    else:
        X = X_t_k
        Y = y_r_t
    X_aug = np.concatenate([X, np.ones((X.shape[0], 1), dtype=np.float32)], axis=1)
    xtX = X_aug.T @ X_aug + 1e-4 * np.eye(X_aug.shape[1], dtype=np.float32)
    B = np.linalg.solve(xtX, X_aug.T @ Y.T)  # (K+1, R)
    return B[: X_t_k.shape[1], :].T


def simulate_continuous_run_bold(
    cond_drives_76: jax.Array,
    schedule_idx: jax.Array,
    rest_drive_76: jax.Array,
    rest_noise_steps: Optional[jax.Array],
    dt_bold_s: float,
    tr_s: float,
    P_100_76: jax.Array,
    F_filter: Optional[jax.Array] = None,
    X_glm: Optional[jax.Array] = None,
    warmup_steps: int = 200,
    c_eff_76: Optional[jax.Array] = None,
    block_schedule_idx: Optional[jax.Array] = None,
    tonic_drives_76: Optional[jax.Array] = None,
    drive_tau_s: float = 0.0,
    resolvent_order: int = 2,
    g_sar: float = 0.55,
    deg_floor: float = 1.0,
) -> Dict[str, jax.Array]:
    """Differentiable continuous scanner-length Balloon-Windkessel BOLD/FC/GLM monitor.

    Parameters
    ----------
    cond_drives_76   : (n_conds, N) differentiable metabolic neural drive in [0, 1.2)
    schedule_idx     : (n_bold_steps,) int32 condition index per dt_bold_s (-1 = ITI/RestFix)
    rest_drive_76    : (N,) baseline fixation metabolic drive
    rest_noise_steps : optional (n_bold_steps, N) smooth intrinsic fluctuation field
    dt_bold_s        : BOLD integration timestep in seconds (e.g. 0.05 s = 20 Hz)
    tr_s             : scanner TR in seconds (e.g. 3.0 s or 1.5 s)
    P_100_76         : (100, N) Schaefer-100 projection matrix (identity when N == 100)
    F_filter         : optional (N_vols, N_vols) matched DCT high-pass matrix
    X_glm            : optional (N_vols, K) HRF design matrix
    warmup_steps     : warmup steps before scan start
    c_eff_76         : optional (N, N) effective connectome diffusing noise & drives
    block_schedule_idx : optional (n_bold_steps,) int32 macro-block index during ITIs (-1 = RestFix)
    tonic_drives_76  : optional (n_blocks, N) sustained task-set drive during intra-block ITIs
    drive_tau_s      : optional first-order low-pass smoothing constant (seconds) on neural drive
    resolvent_order  : graph-diffusion resolvent truncation order (2 or 3)
    g_sar            : coupling gain for connectome resolvent diffusion
    deg_floor        : minimum degree floor in symmetric normalization D^{-1/2} C D^{-1/2}
    """
    N = cond_drives_76.shape[1]
    if c_eff_76 is not None:
        c_sym = 0.5 * (c_eff_76 + c_eff_76.T) * (1.0 - np.eye(N, dtype=np.float32))
        deg = np.maximum(np.sum(np.abs(c_sym), axis=1, keepdims=True), deg_floor)
        c_norm = c_sym / np.sqrt(deg * deg.T + 1e-6)
        c2 = c_norm @ c_norm
        if resolvent_order >= 3:
            c3 = c2 @ c_norm
            r_net = (
                np.eye(N, dtype=np.float32)
                + g_sar * c_norm
                + (g_sar ** 2) * c2
                + (g_sar ** 3) * c3
            )
        else:
            r_net = np.eye(N, dtype=np.float32) + g_sar * c_norm + 0.30 * c2
        cond_drives_eff = 0.85 * cond_drives_76 + 0.15 * (cond_drives_76 @ c_norm.T)
        tonic_eff = (
            (0.85 * tonic_drives_76 + 0.15 * (tonic_drives_76 @ c_norm.T))
            if tonic_drives_76 is not None
            else None
        )
        noise_eff = (rest_noise_steps @ r_net.T) if rest_noise_steps is not None else None
    else:
        cond_drives_eff = cond_drives_76
        tonic_eff = tonic_drives_76
        noise_eff = rest_noise_steps

    theta = bold_default_theta
    state0 = np.stack(
        [
            np.zeros((N,), dtype=np.float32),
            np.ones((N,), dtype=np.float32),
            np.ones((N,), dtype=np.float32),
            np.ones((N,), dtype=np.float32),
        ],
        axis=0,
    )  # (4, 76)

    def heun_step(bw, u_in):
        # Strictly bound total drive in [0.0, 1.15] so f, v, q remain strictly positive
        u = np.clip(u_in, 0.0, 1.15)
        k1 = bold_dfun(bw, u, theta)
        bw1 = bw + dt_bold_s * k1
        bw1 = np.stack(
            [
                bw1[0],
                np.maximum(bw1[1], 0.15),
                np.maximum(bw1[2], 0.15),
                np.maximum(bw1[3], 0.05),
            ],
            axis=0,
        )
        k2 = bold_dfun(bw1, u, theta)
        bw_next = bw + 0.5 * dt_bold_s * (k1 + k2)
        bw_next = np.stack(
            [
                bw_next[0],
                np.maximum(bw_next[1], 0.15),
                np.maximum(bw_next[2], 0.15),
                np.maximum(bw_next[3], 0.05),
            ],
            axis=0,
        )
        y_bw = theta.v0 * (
            theta.k1 * (1.0 - bw_next[3])
            + theta.k2 * (1.0 - bw_next[3] / bw_next[2])
            + theta.k3 * (1.0 - bw_next[2])
        )
        return bw_next, y_bw

    if warmup_steps > 0:
        warm_u = np.broadcast_to(rest_drive_76[None, :], (warmup_steps, N))
        state0, _ = jax.lax.scan(lambda s, u: (heun_step(s, u)[0], None), state0, warm_u)

    # Gather drive sequence for scan duration (with optional intra-block tonic maintenance)
    if block_schedule_idx is not None and tonic_eff is not None:
        in_block = (block_schedule_idx >= 0)[:, None]
        safe_blk = np.maximum(block_schedule_idx, 0)
        gap_drive = np.where(in_block, tonic_eff[safe_blk], rest_drive_76[None, :])
    else:
        gap_drive = rest_drive_76[None, :]
    is_rest = (schedule_idx < 0)[:, None]
    safe_idx = np.maximum(schedule_idx, 0)
    u_sched = np.where(is_rest, gap_drive, cond_drives_eff[safe_idx])
    if drive_tau_s > 0.0:
        a_lp = min(1.0, float(dt_bold_s) / float(drive_tau_s))
        _, u_sched = jax.lax.scan(
            lambda prev, cur: ((1.0 - a_lp) * prev + a_lp * cur, (1.0 - a_lp) * prev + a_lp * cur),
            rest_drive_76,
            u_sched,
        )
    if noise_eff is not None:
        u_sched = u_sched + noise_eff

    _, bold_76_steps = jax.lax.scan(heun_step, state0, u_sched)  # (n_bold_steps, 76)

    step_tr = max(1, int(round(tr_s / dt_bold_s)))
    bold_76_tr = np.transpose(bold_76_steps[::step_tr, :], (1, 0))  # (76, N_vols)
    bold_100_tr = P_100_76 @ bold_76_tr  # (100, N_vols)
    bold_filt = apply_matched_bold_filter(bold_100_tr, F_filter=F_filter)

    n_vols = bold_filt.shape[1]
    fc_raw = (bold_filt @ bold_filt.T) / float(n_vols)
    diag = np.sqrt(np.maximum(np.outer(np.diag(fc_raw), np.diag(fc_raw)), 1e-8))
    fc_100 = 0.5 * ((fc_raw / diag) + (fc_raw / diag).T)

    eigs = np.maximum(np.linalg.eigvalsh(fc_100), 0.0)
    eig_sum = np.sum(eigs) + 1e-12
    p_eig = eigs / eig_sum
    r1_frac = np.max(eigs) / eig_sum
    eff_rank = np.exp(-np.sum(np.where(p_eig > 1e-8, p_eig * np.log(np.maximum(p_eig, 1e-8)), 0.0)))

    out: Dict[str, jax.Array] = {
        "bold_76_tr": bold_76_tr,
        "bold_100_filt": bold_filt,
        "fc_100": fc_100,
        "r1_frac": r1_frac,
        "eff_rank": eff_rank,
    }
    if X_glm is not None:
        out["glm_betas_100"] = glm_betas_jax(bold_filt, X_glm, F_filter=F_filter)
    return out


def predict_differentiable_rt(
    probs_seq: jax.Array,
    t0_s: float = 0.25,
    dt_fix_s: float = 0.20,
    thresh: float = 0.72,
    temp: float = 0.08,
) -> jax.Array:
    """Smooth hazard-based expected RT (seconds) across fixation rollout (B, T_fix, C)."""
    max_p = np.max(probs_seq, axis=-1)  # (B, T_fix)
    h = jax.nn.sigmoid((max_p[:, :-1] - thresh) / temp)  # (B, T_fix - 1)
    T_m1 = h.shape[1]
    # Survival probability before each step t: S_0 = 1, S_t = prod_{j<t} (1 - h_j)
    one_minus_h = 1.0 - h
    ones = np.ones((probs_seq.shape[0], 1), dtype=np.float32)
    surv_prefix = np.cumprod(np.concatenate([ones, one_minus_h[:, :-1]], axis=1), axis=1)
    p_stop_early = h * surv_prefix  # (B, T_m1)
    p_stop_final = np.maximum(1.0 - np.sum(p_stop_early, axis=1, keepdims=True), 0.0)
    p_stop = np.concatenate([p_stop_early, p_stop_final], axis=1)  # (B, T_fix)
    steps = np.arange(T_m1 + 1, dtype=np.float32)[None, :]
    exp_step = np.sum(p_stop * steps, axis=1)
    return t0_s + dt_fix_s * exp_step


def masked_vec_cosine(a: jax.Array, b: jax.Array, idx_jax: jax.Array) -> jax.Array:
    """Cosine similarity restricted to a subset of ROI indices."""
    ua = a[idx_jax]
    vb = b[idx_jax]
    return np.sum(ua * vb) / (np.sqrt(np.sum(ua * ua) + 1e-8) * np.sqrt(np.sum(vb * vb) + 1e-8))


def compute_split_glm_metrics(
    glm_sim_100: onp.ndarray,
    glm_emp_100: onp.ndarray,
    groups: Dict[str, List[int]],
) -> Dict[str, float]:
    """Evaluate Pearson r across all 100 ROIs vs 87 non-visual, 13 visual, and executive ROIs."""
    s = onp.asarray(glm_sim_100, dtype=onp.float64)
    e = onp.asarray(glm_emp_100, dtype=onp.float64)

    def _r(idx: Optional[List[int]]) -> float:
        u = s if idx is None else s[idx]
        v = e if idx is None else e[idx]
        if len(u) < 3 or float(onp.std(u)) < 1e-8 or float(onp.std(v)) < 1e-8:
            return 0.0
        return float(onp.corrcoef(u, v)[0, 1])

    return {
        "r_all_100": _r(None),
        "r_nonvis_87": _r(groups["nonvis"]),
        "r_vis_13": _r(groups["vis"]),
        "r_exec": _r(groups["exec_all"]),
    }
