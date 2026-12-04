"""Human Connectome Project (ENIGMA / CBIG) Schaefer-100 (17-Network) connectome builder & loader.

Builds and caches `schaefer100_hcp.npz` offline-ready from:
- MICA-MNI/ENIGMA HCP (n=207) structural connectivity (`strucMatrix_ctx_schaefer_100.csv`, 7Networks order)
- ThomasYeoLab/CBIG MNI152 2mm centroids (`7Networks` and `17Networks` 100-parcel orders)

Notice `jax` is imported lazily inside `load_schaefer100_connectome()` so `--main` build scripts
can run in standard host Python environments without GPU/JAX installed.
"""

import csv
import io
import os
import urllib.request
from typing import List, Optional, Tuple

import numpy as onp

_ENIGMA_SC_URL = (
    "https://raw.githubusercontent.com/MICA-MNI/ENIGMA/master/enigmatoolbox/datasets/"
    "matrices/hcp_connectivity/strucMatrix_ctx_schaefer_100.csv"
)
_CBIG_BASE = (
    "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/"
    "brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/MNI/Centroid_coordinates"
)
_CBIG_7N_URL = f"{_CBIG_BASE}/Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.csv"
_CBIG_17N_URL = f"{_CBIG_BASE}/Schaefer2018_100Parcels_17Networks_order_FSLMNI152_2mm.Centroid_RAS.csv"

DEFAULT_NPZ_PATH = os.path.join(os.path.dirname(__file__), "schaefer100_hcp.npz")

# Pinned functional contralateral anchor pairs (LH 0..49 <-> RH 50..99 in 17Networks order):
#   V1/Striate (2 <-> 53), TCI/TempOcc (13 <-> 64), SPL/PCIP (15 <-> 66),
#   FEF (19 <-> 69), SalVentAttnB_PFCmp/dACC (26 <-> 76), ContA_PFCl/DLPFC (31 <-> 80)
_PINNED_ANCHOR_PAIRS: Tuple[Tuple[int, int], ...] = (
    (2, 53),
    (13, 64),
    (15, 66),
    (19, 69),
    (26, 76),
    (31, 80),
)


def _load_centroids_from_url(url: str) -> Tuple[List[str], onp.ndarray]:
    txt = urllib.request.urlopen(url, timeout=15).read().decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(txt)))
    labels = [r["ROI Name"].strip() for r in rows]
    ras = onp.array(
        [[float(r["R"]), float(r["A"]), float(r["S"])] for r in rows],
        dtype=onp.float32,
    )
    return labels, ras


def build_and_save_schaefer100_hcp(out_path: str = DEFAULT_NPZ_PATH) -> str:
    """Download ENIGMA HCP Schaefer-100 SC & CBIG 7N/17N centroids, permute, and save NPZ."""
    labels_7, ras_7 = _load_centroids_from_url(_CBIG_7N_URL)
    labels_17, ras_17 = _load_centroids_from_url(_CBIG_17N_URL)
    if len(labels_7) != 100 or len(labels_17) != 100:
        raise RuntimeError(f"Expected 100 parcels, got {len(labels_7)} and {len(labels_17)}")

    mat_txt = urllib.request.urlopen(_ENIGMA_SC_URL, timeout=15).read().decode("utf-8").strip().splitlines()
    sc7 = onp.array([[float(x) for x in row.split(",")] for row in mat_txt], dtype=onp.float64)
    if sc7.shape != (100, 100):
        raise RuntimeError(f"Expected (100, 100) SC matrix, got {sc7.shape}")

    # Verify exact 0.0 mm 1-to-1 spatial correspondence from 7Networks -> 17Networks within hemisphere
    perm = onp.zeros((100,), dtype=onp.int32)
    dists_match = onp.zeros((100,), dtype=onp.float64)
    for i in range(100):
        h0 = 0 if i < 50 else 50
        d = onp.linalg.norm(ras_7[h0 : h0 + 50] - ras_17[i], axis=-1)
        j = h0 + int(onp.argmin(d))
        perm[i] = j
        dists_match[i] = float(d[j - h0])

    if len(set(perm.tolist())) != 100 or float(onp.max(dists_match)) > 1e-4:
        raise RuntimeError(
            f"7N->17N permutation check failed: unique={len(set(perm.tolist()))}, "
            f"max_dist={float(onp.max(dists_match)):.4f} mm"
        )

    sc_pos = onp.maximum(sc7, 0.0)
    sc17 = sc_pos[onp.ix_(perm, perm)] * (1.0 - onp.eye(100, dtype=onp.float64))
    sc17 = 0.5 * (sc17 + sc17.T) * (1.0 - onp.eye(100, dtype=onp.float64))

    eigvals = onp.linalg.eigvals(sc17)
    rho = float(onp.max(onp.abs(eigvals)))
    c_anat = (sc17 / (rho + 1e-8)).astype(onp.float32)

    # Anatomical fiber tract lengths (mm): straight+tortuosity intra-hemi, callosal via r_cc inter-hemi
    r_cc = onp.array([0.0, -15.0, 18.0], dtype=onp.float64)
    lengths = onp.zeros((100, 100), dtype=onp.float32)
    ras_64 = ras_17.astype(onp.float64)
    for i in range(100):
        for j in range(100):
            if i == j or sc17[i, j] <= 0.0:
                continue
            same_hemi = (i < 50) == (j < 50)
            if same_hemi:
                lengths[i, j] = float(1.25 * onp.linalg.norm(ras_64[i] - ras_64[j]))
            else:
                lengths[i, j] = float(
                    onp.linalg.norm(ras_64[i] - r_cc) + onp.linalg.norm(ras_64[j] - r_cc)
                )

    # Contralateral mirror index map (for i in 0..99 -> mirror partner in opposite hemisphere)
    mirror_idx = onp.zeros((100,), dtype=onp.int32)
    for i in range(100):
        target_start = 50 if i < 50 else 0
        refl = onp.array([-ras_64[i, 0], ras_64[i, 1], ras_64[i, 2]], dtype=onp.float64)
        d_opp = onp.linalg.norm(ras_64[target_start : target_start + 50] - refl, axis=-1)
        mirror_idx[i] = target_start + int(onp.argmin(d_opp))
    for lh_i, rh_i in _PINNED_ANCHOR_PAIRS:
        mirror_idx[lh_i] = rh_i
        mirror_idx[rh_i] = lh_i

    intra_nnz = int(onp.sum(sc17[:50, :50] > 0) + onp.sum(sc17[50:, 50:] > 0))
    inter_nnz = int(onp.sum(sc17[:50, 50:] > 0) + onp.sum(sc17[50:, :50] > 0))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    onp.savez_compressed(
        out_path,
        c_anat=c_anat,
        sc_raw=sc17.astype(onp.float32),
        lengths=lengths,
        ras_17=ras_17.astype(onp.float32),
        labels_17=onp.array(labels_17),
        perm_7_to_17=perm,
        mirror_idx=mirror_idx,
        rho=onp.array(rho, dtype=onp.float32),
    )
    print(
        f"Saved Schaefer-100 HCP connectome -> {out_path}\n"
        f"  nnz={intra_nnz + inter_nnz} (intra={intra_nnz}, inter_callosal={inter_nnz}), "
        f"rho={rho:.4f}, mean_nz_len={float(onp.mean(lengths[lengths > 0])):.2f} mm"
    )
    return out_path


def load_schaefer100_mirror_np(npz_path: str = DEFAULT_NPZ_PATH) -> onp.ndarray:
    """Load contralateral (100,) mirror index array without importing JAX."""
    data = onp.load(npz_path, allow_pickle=False)
    return data["mirror_idx"].astype(onp.int32)


def load_schaefer100_connectome(
    npz_path: str = DEFAULT_NPZ_PATH,
    sym_deg_normalize: bool = False,
) -> Tuple["jax.Array", "jax.Array", List[str], onp.ndarray]:
    """Load HCP Schaefer-100 (17N) connectome weights, tract lengths (mm), labels, and mirror map."""
    import jax

    if not os.path.exists(npz_path):
        build_and_save_schaefer100_hcp(npz_path)
    data = onp.load(npz_path, allow_pickle=False)
    if sym_deg_normalize:
        sc_raw = data["sc_raw"].astype(onp.float64) * (1.0 - onp.eye(100, dtype=onp.float64))
        deg = onp.maximum(onp.sum(sc_raw, axis=1, keepdims=True), 1e-6)
        c_arr = (sc_raw / onp.sqrt(deg @ deg.T)).astype(onp.float32)
    else:
        c_arr = data["c_anat"].astype(onp.float32)
    c_anat = jax.device_put(c_arr)
    lengths = jax.device_put(data["lengths"].astype(onp.float32))
    labels = [str(x) for x in data["labels_17"]]
    mirror_idx = data["mirror_idx"].astype(onp.int32)
    return c_anat, lengths, labels, mirror_idx


if __name__ == "__main__":
    build_and_save_schaefer100_hcp()
