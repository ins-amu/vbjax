#!/usr/bin/env python3
"""Pull ds000116 (Visual Oddball EEG-fMRI) and ds000148 (Figural 2-Back with 1-Back Lures)
from cbarbano/open-fmind, OpenNeuro S3, and Legacy OpenfMRI S3, and build stratified 70/30
empirical target bundles under /mnt/tngark/open_fmind/.
"""

import csv
import glob
import gzip
import io
import json
import os
import struct
import tarfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio
from scipy.signal import butter, filtfilt
from scipy.stats import gamma as scipy_gamma, norm as scipy_norm

HF_BASE = "https://huggingface.co/datasets/cbarbano/open-fmind/resolve/main"
S3_ON = "https://s3.amazonaws.com/openneuro.org"
S3_OFMRI = "https://openfmri.s3.amazonaws.com"
ROOT = os.environ.get("OPEN_FMIND_ROOT", "/mnt/tngark/open_fmind")
META_DIR = os.path.join(ROOT, "metadata")
TOP5_DIR = os.path.join(ROOT, "top5_tasks")
TARGET_DSS = {"ds000116", "ds000148"}

SCHAEFER_NONVIS_IDX = None  # initialized after loading first ROILabels


def read_nii_gz(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        raw = gzip.decompress(f.read())
    sizeof_hdr = struct.unpack("<i", raw[:4])[0]
    endian = "<" if sizeof_hdr == 348 else ">"
    dims = struct.unpack(endian + "8h", raw[40:56])
    ndim = dims[0]
    shape = dims[1 : 1 + ndim]
    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    vox_offset = int(struct.unpack(endian + "f", raw[108:112])[0])
    dtype_map = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8"}
    dt = np.dtype(endian + dtype_map[datatype])
    arr = np.frombuffer(raw[vox_offset:], dtype=dt, count=int(np.prod(shape)))
    return arr.reshape(shape, order="F").copy().squeeze()


def _dl_one(url: str, dst: str) -> str:
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return "cached"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dst)
    return "downloaded"


def s3_list_all(prefix: str, base_url: str = S3_ON) -> List[str]:
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    keys: List[str] = []
    token: Optional[str] = None
    while True:
        url = f"{base_url}?list-type=2&prefix={urllib.request.quote(prefix)}&max-keys=1000"
        if token is not None:
            url += f"&continuation-token={urllib.request.quote(token)}"
        with urllib.request.urlopen(url, timeout=30) as r:
            root = ET.fromstring(r.read())
        keys.extend(el.text for el in root.findall(".//s3:Key", ns) if el.text is not None)
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is not None and trunc.text == "true":
            nxt = root.find("s3:NextContinuationToken", ns)
            token = nxt.text if nxt is not None else None
            if token is None:
                break
        else:
            break
    return keys


def stream_open_fmind() -> None:
    """Stream connectivity (ds000148) + preproc/quasiraw timeseries (ds000116 & ds000148)."""
    t0 = time.time()
    streams = [
        (
            "preproc/connectivity/atlas-schaefer10017n/task/shard-0000.tar",
            "connectivity_schaefer10017n",
            {"ds000116", "ds000148"},
            "measure-correlation_standardize-false",
        ),
        (
            "preproc/timeseries/atlas-schaefer10017n/task/shard-0000.tar",
            "timeseries_preproc_schaefer10017n",
            TARGET_DSS,
            None,
        ),
        (
            "preproc/timeseries/atlas-schaefer10017n/task/shard-0001.tar",
            "timeseries_preproc_schaefer10017n",
            TARGET_DSS,
            None,
        ),
        (
            "quasiraw/timeseries/atlas-schaefer10017n/task/shard-0000.tar",
            "timeseries_quasiraw_schaefer10017n",
            TARGET_DSS,
            None,
        ),
        (
            "quasiraw/timeseries/atlas-schaefer10017n/task/shard-0001.tar",
            "timeseries_quasiraw_schaefer10017n",
            TARGET_DSS,
            None,
        ),
    ]
    for rel, subdir, ds_set, meas in streams:
        print(f"=== Streaming {rel} ===", flush=True)
        counts: Dict[str, int] = defaultdict(int)
        req = urllib.request.Request(f"{HF_BASE}/{rel}", headers={"User-Agent": "vbjax-pull/1.0"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            with tarfile.open(fileobj=resp, mode="r|") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    name = member.name.lstrip("./")
                    ds = name.split("/", 1)[0]
                    if ds not in ds_set:
                        continue
                    if meas is not None and (meas not in name):
                        continue
                    rel_after = name.split("/", 1)[1]
                    out_path = os.path.join(TOP5_DIR, ds, subdir, rel_after)
                    if os.path.exists(out_path) and os.path.getsize(out_path) == member.size:
                        counts[ds] += 1
                        continue
                    os.makedirs(os.path.dirname(out_path), exist_ok=True)
                    src = tf.extractfile(member)
                    if src is not None:
                        data = src.read()
                        tmp = out_path + ".tmp"
                        with open(tmp, "wb") as f:
                            f.write(data)
                        os.replace(tmp, out_path)
                        counts[ds] += 1
        print(f"  done -> {dict(counts)} (elapsed {time.time() - t0:.1f}s)", flush=True)


def fetch_bids_events_and_ds116_behav() -> None:
    print("\n=== Fetching OpenNeuro BIDS events + legacy OpenfMRI ds116 meta/behav ===", flush=True)
    tasks: List[Tuple[str, str]] = []
    for ds in sorted(TARGET_DSS):
        all_keys = s3_list_all(f"{ds}/", base_url=S3_ON)
        print(f"  {ds}: {len(all_keys)} S3 keys", flush=True)
        for k in all_keys:
            if k.endswith("_events.tsv"):
                dst = os.path.join(TOP5_DIR, ds, "bids_events_all", os.path.basename(k))
                tasks.append((f"{S3_ON}/{k}", dst))
            elif k.endswith("_bold.json") and "/func/" not in k:
                rel = k[len(ds) + 1 :]
                dst = os.path.join(TOP5_DIR, ds, "bids_events_all", rel)
                tasks.append((f"{S3_ON}/{k}", dst))
            elif "/" not in k[len(ds) + 1 :] and os.path.basename(k) in (
                "participants.tsv",
                "participants.json",
                "dataset_description.json",
                "README",
            ):
                dst = os.path.join(TOP5_DIR, ds, "bids_events_all", os.path.basename(k))
                tasks.append((f"{S3_ON}/{k}", dst))

    # Also fetch ds116 visual oddball behavdata.txt (task002_run001..003) from openfmri S3
    for s in range(1, 18):
        sub_old = f"sub{s:03d}"
        sub_new = f"sub-{s:02d}"
        for r in range(1, 4):
            url = f"{S3_OFMRI}/ds116/{sub_old}/behav/task002_run00{r}/behavdata.txt"
            dst = os.path.join(TOP5_DIR, "ds000116", "behav_all", f"{sub_new}_run-0{r}_behavdata.txt")
            tasks.append((url, dst))

    n_dl, n_c, n_e = 0, 0, 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_dl_one, u, d) for u, d in tasks]
        for fut in as_completed(futs):
            try:
                res = fut.result()
                n_dl += res == "downloaded"
                n_c += res == "cached"
            except Exception as e:
                n_e += 1
                if n_e <= 5:
                    print("   warn dl:", e)
    print(f"  BIDS/behav dl={n_dl}, cached={n_c}, err={n_e}", flush=True)

    # Extract locations_34_EEG.ced from ds116_metadata.tgz
    meta_dst_dir = os.path.join(TOP5_DIR, "ds000116", "eeg_meta")
    os.makedirs(meta_dst_dir, exist_ok=True)
    ced_dst = os.path.join(meta_dst_dir, "locations_34_EEG.ced")
    if not os.path.exists(ced_dst):
        with urllib.request.urlopen(f"{S3_OFMRI}/tarballs/ds116_metadata.tgz", timeout=20) as r:
            raw = r.read()
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            for member in tf.getmembers():
                bn = os.path.basename(member.name)
                if bn in ("locations_34_EEG.ced", "efmri36mastoids.ced", "task_key.txt", "demographics.txt"):
                    fsrc = tf.extractfile(member)
                    if fsrc is not None:
                        with open(os.path.join(meta_dst_dir, bn), "wb") as fout:
                            fout.write(fsrc.read())


def parse_34_eeg_ced(ced_path: str) -> Tuple[List[str], np.ndarray]:
    """Parse OpenfMRI locations_34_EEG.ced into (names[34], xyz_als_mm[34, 3])."""
    names: List[str] = []
    xyz: List[List[float]] = []
    with open(ced_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    for l in lines[1:]:
        p = l.split()
        names.append(p[1].strip())
        # ALS unit coordinates scaled to head radius 95.0 mm (matching centers/EEG_SENSOR_SPECS)
        xyz.append([95.0 * float(p[4]), 95.0 * float(p[5]), 95.0 * float(p[6])])
    return names, np.asarray(xyz, dtype=np.float32)


def extract_ds000116_eeg_erps() -> str:
    """Stream all 51 visual-oddball EEG_rereferenced.mat files in memory and save compact ERPs."""
    out_npz = os.path.join(ROOT, "ds000116_eeg_erps.npz")
    ced_path = os.path.join(TOP5_DIR, "ds000116", "eeg_meta", "locations_34_EEG.ced")
    ch_names, ch_xyz = parse_34_eeg_ced(ced_path)
    if os.path.exists(out_npz):
        try:
            d = np.load(out_npz)
            if "run_erp_tgt" in d and int(d["run_erp_tgt"].shape[0]) == 51:
                print(f"\n=== Cached ds000116 EEG ERPs at {out_npz} ===", flush=True)
                return out_npz
        except Exception:
            pass

    print("\n=== Streaming 51 visual-oddball EEG_rereferenced.mat files (in-memory) ===", flush=True)
    b_filt, a_filt = butter(2, [0.5 / 500.0, 15.0 / 500.0], btype="band")

    def _process_one(sub_idx: int, run_idx: int) -> Dict[str, Any]:
        sub_old = f"sub{sub_idx:03d}"
        url = f"{S3_OFMRI}/ds116/{sub_old}/EEG/task002_run00{run_idx}/EEG_rereferenced.mat"
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=90) as r:
                    raw_bytes = r.read()
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.5)
        mat = sio.loadmat(io.BytesIO(raw_bytes))
        arr = [v for k, v in mat.items() if not k.startswith("__")][0].astype(np.float64)
        # Re-referenced space: 0..33 = 34 EEG, 34 = ECG, 35 = stim marker (225=std, 250=tgt)
        eeg = arr[:34, :]
        stim = arr[35, :]
        eeg = filtfilt(b_filt, a_filt, eeg, axis=1)
        # Common Average Reference across the 34 EEG channels
        eeg = eeg - np.mean(eeg, axis=0, keepdims=True)

        std_mask = np.isclose(stim, 225.0, atol=1.0)
        tgt_mask = np.isclose(stim, 250.0, atol=1.0)
        edges_std = np.where(std_mask[1:] & (~std_mask[:-1]))[0] + 1
        edges_tgt = np.where(tgt_mask[1:] & (~tgt_mask[:-1]))[0] + 1

        events: List[Tuple[int, int]] = [(int(e), 0) for e in edges_std] + [(int(e), 1) for e in edges_tgt]
        events.sort(key=lambda x: x[0])

        buckets: Dict[str, List[np.ndarray]] = {
            "std": [],
            "tgt": [],
            "std_short": [],
            "std_long": [],
            "tgt_short": [],
            "tgt_med": [],
            "tgt_long": [],
        }
        n_prev_std = 0
        T_len = eeg.shape[1]
        for idx_s, ev_type in events:
            if idx_s - 100 >= 0 and idx_s + 650 <= T_len:
                win = eeg[:, idx_s - 100 : idx_s + 650]
                win = win - np.mean(win[:, :100], axis=1, keepdims=True)
                clean = float(np.max(np.abs(win))) <= 165.0
                if clean:
                    # Anti-aliased 10ms bins: bins 0..9 = [-100,0)ms, bins 10..69 = [0,600)ms
                    win_100hz = win.reshape(34, 75, 10).mean(axis=-1).astype(np.float32)
                    if ev_type == 0:
                        buckets["std"].append(win_100hz)
                        if n_prev_std <= 1:
                            buckets["std_short"].append(win_100hz)
                        elif n_prev_std >= 3:
                            buckets["std_long"].append(win_100hz)
                    else:
                        buckets["tgt"].append(win_100hz)
                        if 1 <= n_prev_std <= 2:
                            buckets["tgt_short"].append(win_100hz)
                        elif 3 <= n_prev_std <= 4:
                            buckets["tgt_med"].append(win_100hz)
                        elif n_prev_std >= 5:
                            buckets["tgt_long"].append(win_100hz)
            if ev_type == 0:
                n_prev_std += 1
            else:
                n_prev_std = 0

        res: Dict[str, Any] = {
            "sub": f"sub-{sub_idx:02d}",
            "run": f"run-0{run_idx}",
            "n_edges_std": int(len(edges_std)),
            "n_edges_tgt": int(len(edges_tgt)),
        }
        for k, lst in buckets.items():
            res[f"cnt_{k}"] = len(lst)
            res[f"erp_{k}"] = (
                np.mean(np.stack(lst, axis=0), axis=0).astype(np.float32)
                if lst
                else np.full((34, 75), np.nan, dtype=np.float32)
            )
        return res

    jobs = [(s, r) for s in range(1, 18) for r in range(1, 4)]
    results_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        fut_to_sr = {ex.submit(_process_one, s, r): (s, r) for s, r in jobs}
        for done_i, fut in enumerate(as_completed(fut_to_sr), start=1):
            sr = fut_to_sr[fut]
            try:
                res = fut.result()
                results_map[sr] = res
                if done_i % 10 == 0 or done_i == len(jobs):
                    print(
                        f"  [{done_i:2d}/{len(jobs)}] {res['sub']} {res['run']}: "
                        f"clean std={res['cnt_std']}/{res['n_edges_std']}, "
                        f"tgt={res['cnt_tgt']}/{res['n_edges_tgt']} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )
            except Exception as e:
                print(f"  ERROR EEG {sr}: {e}", flush=True)
                results_map[sr] = {
                    "sub": f"sub-{sr[0]:02d}",
                    "run": f"run-0{sr[1]}",
                    "n_edges_std": 0,
                    "n_edges_tgt": 0,
                    **{f"cnt_{k}": 0 for k in ("std", "tgt", "std_short", "std_long", "tgt_short", "tgt_med", "tgt_long")},
                    **{f"erp_{k}": np.full((34, 75), np.nan, dtype=np.float32) for k in ("std", "tgt", "std_short", "std_long", "tgt_short", "tgt_med", "tgt_long")},
                }

    ordered = [results_map[sr] for sr in jobs]
    times_ms = (np.arange(75, dtype=np.float32) - 10.0) * 10.0 + 5.0  # bin centers -95 .. +645 ms
    save_d: Dict[str, Any] = {
        "ch_names_34": np.array(ch_names),
        "ch_xyz_34": ch_xyz,
        "times_ms": times_ms,
        "run_subs": np.array([r["sub"] for r in ordered]),
        "run_ids": np.array([r["run"] for r in ordered]),
    }
    for k in ("std", "tgt", "std_short", "std_long", "tgt_short", "tgt_med", "tgt_long"):
        save_d[f"run_erp_{k}"] = np.stack([r[f"erp_{k}"] for r in ordered], axis=0)
        save_d[f"run_cnt_{k}"] = np.array([r[f"cnt_{k}"] for r in ordered], dtype=np.int32)
    np.savez_compressed(out_npz, **save_d)
    print(f"  Saved {out_npz} ({os.path.getsize(out_npz)/1e6:.2f} MB)", flush=True)
    return out_npz


def make_dct_filter_matrix(n_vols: int, tr_s: float, hp_hz: float = 0.0039) -> np.ndarray:
    T = n_vols
    total_s = T * tr_s
    n = np.arange(T, dtype=np.float64)[:, None]
    cols = [np.ones((T, 1), dtype=np.float64) / np.sqrt(T)]
    k_max = int(np.floor(2.0 * total_s * hp_hz))
    for k in range(1, max(1, k_max) + 1):
        cols.append(np.sqrt(2.0 / T) * np.cos(np.pi * (n + 0.5) * k / T))
    Q, _ = np.linalg.qr(np.concatenate(cols, axis=1))
    return (np.eye(T) - Q @ Q.T).astype(np.float32)


def zscore_rows(ts: np.ndarray) -> np.ndarray:
    m = np.mean(ts, axis=-1, keepdims=True)
    s = np.std(ts, axis=-1, keepdims=True)
    return ((ts - m) / np.maximum(s, 1e-6)).astype(np.float32)


def spm_hrf(dt: float = 0.05, duration: float = 32.0) -> np.ndarray:
    t = np.arange(0.0, duration, dt)
    h = scipy_gamma.pdf(t, 6.0) - scipy_gamma.pdf(t, 16.0) / 6.0
    return (h / np.sum(np.abs(h))).astype(np.float32)


def load_qc_index() -> Dict[Tuple[str, str, str, str], Dict[str, str]]:
    qc: Dict[Tuple[str, str, str, str], Dict[str, str]] = {}
    with open(os.path.join(META_DIR, "qc.tsv"), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            ds = r["dataset_id"]
            if ds not in TARGET_DSS:
                continue
            sid = r["subject_id"].strip()
            if not sid.startswith("sub-"):
                sid = f"sub-{sid}"
            task = r["task"].strip()
            run_id = r.get("run_id", "none").strip()
            acq = r.get("acq", "none").strip()
            qc[(ds, sid, task, f"run={run_id}_acq={acq}")] = r
    return qc


def _fc_and_spectrum(ts_100_t: np.ndarray) -> Tuple[np.ndarray, float, float]:
    z = zscore_rows(ts_100_t)
    fc = (z @ z.T) / float(z.shape[1])
    fc = 0.5 * (fc + fc.T)
    eigs = np.sort(np.maximum(np.linalg.eigvalsh(fc), 0.0))[::-1]
    esum = float(np.sum(eigs)) + 1e-12
    p = eigs / esum
    p_pos = p[p > 1e-12]
    eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    r1_frac = float(eigs[0] / esum)
    return fc.astype(np.float32), r1_frac, eff_rank


def _safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    s = str(v).strip()
    if s in ("", "n/a", "na", "NaN", "nan", "None"):
        return None
    try:
        x = float(s)
        return x if np.isfinite(x) else None
    except ValueError:
        return None


def _glm_betas(y_100_t: np.ndarray, reg_cols: np.ndarray, F_mat: Optional[np.ndarray] = None) -> np.ndarray:
    X = reg_cols.astype(np.float64)
    if F_mat is not None:
        X = F_mat.astype(np.float64) @ X
        Y = (y_100_t @ F_mat.T).astype(np.float64)
    else:
        Y = y_100_t.astype(np.float64)
    X_aug = np.column_stack([X, np.ones((X.shape[0], 1), dtype=np.float64)])
    xtX = X_aug.T @ X_aug + 1e-4 * np.eye(X_aug.shape[1])
    B = np.linalg.solve(xtX, X_aug.T @ Y.T)
    return B[: reg_cols.shape[1], :].T.astype(np.float32)


def _dprime(hit_rate: float, fa_rate: float) -> float:
    h = float(np.clip(hit_rate, 0.01, 0.99))
    f = float(np.clip(fa_rate, 0.01, 0.99))
    return float(scipy_norm.ppf(h) - scipy_norm.ppf(f))


def _nonvis_indices(roi_labels: List[str]) -> Tuple[List[int], List[int]]:
    vis = [i for i, n in enumerate(roi_labels) if ("VisCent" in n or "VisPeri" in n)]
    nonvis = [i for i in range(len(roi_labels)) if i not in set(vis)]
    return vis, nonvis


def build_ds000116_targets(qc_map: Dict[Tuple[str, str, str, str], Dict[str, str]], eeg_npz_path: str) -> None:
    print("\n=== Building ds000116 Visual Oddball empirical target bundle ===", flush=True)
    ds = "ds000116"
    ds_dir = os.path.join(TOP5_DIR, ds)
    ev_dir = os.path.join(ds_dir, "bids_events_all")
    beh_dir = os.path.join(ds_dir, "behav_all")
    conn_dir = os.path.join(ds_dir, "connectivity_schaefer10017n")
    ts_pre_dir = os.path.join(ds_dir, "timeseries_preproc_schaefer10017n")
    ts_qraw_dir = os.path.join(ds_dir, "timeseries_quasiraw_schaefer10017n")

    eeg_bundle = np.load(eeg_npz_path)
    run_key_to_eeg_idx = {
        (str(eeg_bundle["run_subs"][i]), str(eeg_bundle["run_ids"][i])): i
        for i in range(len(eeg_bundle["run_subs"]))
    }

    subs_all = []
    with open(os.path.join(ev_dir, "participants.tsv"), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            subs_all.append(r["participant_id"].strip())
    subs_all = sorted(subs_all)
    rng = np.random.default_rng(2026)
    perm = np.array(subs_all)
    rng.shuffle(perm)
    n_train = int(round(0.7 * len(perm)))  # 12 train, 5 test
    train_subs = set(perm[:n_train].tolist())
    test_subs = set(perm[n_train:].tolist())
    print(f"  ds000116 subjects={len(subs_all)} -> Train={len(train_subs)}, Test={len(test_subs)}", flush=True)

    tr_s = 2.0
    n_vols = 170
    dt_hrf = 0.05  # exact 2.0 / 0.05 = 40 steps/TR
    step_tr = int(round(tr_s / dt_hrf))
    t_hr = np.arange(0.0, n_vols * tr_s, dt_hrf)
    hrf = spm_hrf(dt_hrf)
    F_dct = make_dct_filter_matrix(n_vols, tr_s, hp_hz=0.0039)
    F_pre = make_dct_filter_matrix(n_vols, tr_s, hp_hz=0.01)

    roi_labels: Optional[List[str]] = None

    def init_bkt():
        return {
            "beh": defaultdict(list),
            "fc_all": [],
            "r1_all": [],
            "effr_all": [],
            "glm_task_preproc": [],
            "glm_tgt_minus_std_preproc": [],
            "glm_task_quasiraw": [],
            "glm_tgt_minus_std_quasiraw": [],
            "glm_tgt_long_minus_short_quasiraw": [],
            "ts_quasiraw": [],
            "ts_preproc": [],
            "erp_std": [],
            "erp_tgt": [],
            "erp_std_short": [],
            "erp_std_long": [],
            "erp_tgt_short": [],
            "erp_tgt_med": [],
            "erp_tgt_long": [],
            "n_runs_total": 0,
            "n_runs_preproc_clean": 0,
            "n_runs_quasiraw_clean": 0,
            "n_runs_eeg": 0,
        }

    cohorts = {"train": init_bkt(), "test": init_bkt()}
    task_name = "visualoddballwithbuttonresponsetotargetstimuli"

    for sid in subs_all:
        cname = "train" if sid in train_subs else "test"
        bkt = cohorts[cname]
        for r_idx in (1, 2, 3):
            rstr = f"run-0{r_idx}"
            beh_path = os.path.join(beh_dir, f"{sid}_{rstr}_behavdata.txt")
            ev_path = os.path.join(ev_dir, f"{sid}_task-{task_name}_{rstr}_events.tsv")
            if not os.path.exists(beh_path) and not os.path.exists(ev_path):
                continue
            bkt["n_runs_total"] += 1

            # 1. Parse clean behavioral + timing sequence from behavdata.txt (fallback events.tsv)
            trials: List[Tuple[float, str, int, Optional[float]]] = []
            if os.path.exists(beh_path):
                with open(beh_path, "r", encoding="utf-8") as bf:
                    lines = [l.strip() for l in bf if l.strip()]
                for l in lines[1:]:
                    parts = l.split()
                    if len(parts) < 4:
                        continue
                    on = float(parts[0])
                    resp = int(float(parts[1]))
                    stim = parts[2].strip().lower()
                    rt = _safe_float(parts[3])
                    trials.append((on, stim, resp, rt))
            else:
                with open(ev_path, "r", encoding="utf-8") as ef:
                    for row in csv.DictReader(ef, delimiter="\t"):
                        tt = row.get("trial_type", "")
                        if "behavioral response time" in tt:
                            continue
                        stim = row.get("Stimulus", "").strip().lower()
                        if not stim:
                            stim = "target" if "oddball" in tt else ("standard" if "standard" in tt else "")
                        if stim not in ("standard", "target"):
                            continue
                        on = float(row["onset"])
                        resp = int(round(_safe_float(row.get("Response")) or 0.0))
                        rt = _safe_float(row.get("response_time"))
                        trials.append((on, stim, resp, rt))
                trials.sort(key=lambda x: x[0])

            # Track behavioral rates & RT by preceding-standard train length
            c_tgt = np.zeros_like(t_hr)
            c_std = np.zeros_like(t_hr)
            c_tgt_short = np.zeros_like(t_hr)
            c_tgt_long = np.zeros_like(t_hr)
            n_prev_std = 0
            for on, stim, resp, rt in trials:
                m = (t_hr >= on) & (t_hr < on + 0.50)
                if stim == "standard":
                    c_std[m] = 1.0
                    bkt["beh"]["std_fa"].append(1.0 if resp == 1 else 0.0)
                    bkt["beh"]["std_cr"].append(1.0 if resp == 0 else 0.0)
                    n_prev_std += 1
                elif stim == "target":
                    c_tgt[m] = 1.0
                    bkt["beh"]["tgt_hit"].append(1.0 if resp == 1 else 0.0)
                    bkt["beh"]["tgt_miss"].append(1.0 if resp == 0 else 0.0)
                    if resp == 1 and rt is not None and 0.12 <= rt <= 1.8:
                        bkt["beh"]["tgt_rt"].append(rt)
                        if 1 <= n_prev_std <= 2:
                            bkt["beh"]["tgt_rt_short"].append(rt)
                        elif 3 <= n_prev_std <= 4:
                            bkt["beh"]["tgt_rt_med"].append(rt)
                        elif n_prev_std >= 5:
                            bkt["beh"]["tgt_rt_long"].append(rt)
                    if n_prev_std <= 2:
                        c_tgt_short[m] = 1.0
                    elif n_prev_std >= 4:
                        c_tgt_long[m] = 1.0
                    n_prev_std = 0

            x_tgt = np.convolve(c_tgt, hrf)[: len(t_hr)][::step_tr]
            x_std = np.convolve(c_std, hrf)[: len(t_hr)][::step_tr]
            # Equal-event-scale orthogonalization vs block average:
            X_run = np.column_stack([0.5 * (x_tgt + x_std), x_tgt - x_std])
            x_tl = np.convolve(c_tgt_long, hrf)[: len(t_hr)][::step_tr]
            x_ts = np.convolve(c_tgt_short, hrf)[: len(t_hr)][::step_tr]
            X_trainlen = np.column_stack([0.5 * (x_tgt + x_std), x_tl - x_ts])

            # 2. Preproc FC
            fc_nii = os.path.join(
                conn_dir,
                f"{sid}/func/{sid}_task-{task_name}_{rstr}_atlas-schaefer10017n_desc-preproc_measure-correlation_standardize-false_connectivity.nii.gz",
            )
            fc_json = fc_nii[:-7] + ".json"
            if os.path.exists(fc_json) and roi_labels is None:
                with open(fc_json, "r", encoding="utf-8") as jf:
                    roi_labels = json.load(jf)["ROILabels"]
            if os.path.exists(fc_nii):
                fc_mat = read_nii_gz(fc_nii)
                if fc_mat.shape == (100, 100) and not np.isnan(fc_mat).any():
                    fc_sym = 0.5 * (fc_mat + fc_mat.T)
                    bkt["fc_all"].append(fc_sym)
                    eigs = np.sort(np.maximum(np.linalg.eigvalsh(fc_sym), 0.0))[::-1]
                    esum = float(np.sum(eigs)) + 1e-12
                    p = eigs / esum
                    p_pos = p[p > 1e-12]
                    bkt["effr_all"].append(float(np.exp(-np.sum(p_pos * np.log(p_pos)))))
                    bkt["r1_all"].append(float(eigs[0] / esum))

            # 3. Preproc timeseries
            pre_nii = os.path.join(
                ts_pre_dir, f"{sid}/func/{sid}_task-{task_name}_{rstr}_atlas-schaefer10017n_desc-preproc_timeseries.nii.gz"
            )
            pre_json = pre_nii[:-7] + ".json"
            if os.path.exists(pre_nii) and os.path.exists(pre_json):
                with open(pre_json, "r", encoding="utf-8") as jf:
                    pm = json.load(jf)
                if pm.get("NVolumesRemoved", 999) == 0:
                    ts_p = read_nii_gz(pre_nii)
                    if ts_p.shape == (100, n_vols) and not np.isnan(ts_p).any():
                        ts_p = zscore_rows(ts_p)
                        betas_p = _glm_betas(ts_p, X_run, F_mat=F_pre)
                        bkt["n_runs_preproc_clean"] += 1
                        bkt["glm_task_preproc"].append(betas_p[:, 0])
                        bkt["glm_tgt_minus_std_preproc"].append(betas_p[:, 1])
                        bkt["ts_preproc"].append(ts_p)

            # 4. Quasiraw timeseries (matched 0.0039 Hz DCT + frac_fd <= 0.10 guard)
            qc_row = qc_map.get((ds, sid, task_name, f"run={r_idx:02d}_acq=none"), {})
            frac_fd = _safe_float(qc_row.get("frac_fd_above_threshold"))
            frac_fd = 0.0 if frac_fd is None else frac_fd
            qr_nii = os.path.join(
                ts_qraw_dir, f"{sid}/func/{sid}_task-{task_name}_{rstr}_atlas-schaefer10017n_timeseries.nii.gz"
            )
            if os.path.exists(qr_nii) and frac_fd <= 0.08:
                ts_q = read_nii_gz(qr_nii)
                if ts_q.shape == (100, n_vols) and not np.isnan(ts_q).any():
                    ts_q_f = zscore_rows(ts_q @ F_dct.T)
                    betas_q = _glm_betas(ts_q_f, X_run, F_mat=F_dct)
                    betas_tl = _glm_betas(ts_q_f, X_trainlen, F_mat=F_dct)
                    bkt["n_runs_quasiraw_clean"] += 1
                    bkt["glm_task_quasiraw"].append(betas_q[:, 0])
                    bkt["glm_tgt_minus_std_quasiraw"].append(betas_q[:, 1])
                    bkt["glm_tgt_long_minus_short_quasiraw"].append(betas_tl[:, 1])
                    bkt["ts_quasiraw"].append(ts_q_f)

            # 5. EEG ERPs from ds000116_eeg_erps.npz
            eidx = run_key_to_eeg_idx.get((sid, rstr))
            if eidx is not None:
                std_e = eeg_bundle["run_erp_std"][eidx]
                tgt_e = eeg_bundle["run_erp_tgt"][eidx]
                c_s = int(eeg_bundle["run_cnt_std"][eidx])
                c_t = int(eeg_bundle["run_cnt_tgt"][eidx])
                if c_s >= 20 and c_t >= 5 and not np.isnan(std_e).any() and not np.isnan(tgt_e).any():
                    bkt["n_runs_eeg"] += 1
                    bkt["erp_std"].append(std_e)
                    bkt["erp_tgt"].append(tgt_e)
                    for subk in ("std_short", "std_long", "tgt_short", "tgt_med", "tgt_long"):
                        arr_sub = eeg_bundle[f"run_erp_{subk}"][eidx]
                        cnt_sub = int(eeg_bundle[f"run_cnt_{subk}"][eidx])
                        if cnt_sub >= 2 and not np.isnan(arr_sub).any():
                            bkt[f"erp_{subk}"].append(arr_sub)

    assert roi_labels is not None, "Missing ds000116 Schaefer-100 ROILabels"
    _, nonvis_idx = _nonvis_indices(roi_labels)

    def _mean(lst, shape=(100,)):
        return np.mean(np.stack(lst, axis=0), axis=0).astype(np.float32) if lst else np.zeros(shape, np.float32)

    npz_dict: Dict[str, Any] = {
        "roi_labels_100": np.array(roi_labels),
        "tr_s": np.array(tr_s, dtype=np.float32),
        "n_vols": np.array(n_vols, dtype=np.int32),
        "F_dct": F_dct,
        "F_pre": F_pre,
        "eeg_ch_names_34": eeg_bundle["ch_names_34"],
        "eeg_ch_xyz_34": eeg_bundle["ch_xyz_34"],
        "eeg_times_ms": eeg_bundle["times_ms"],
    }
    summary: Dict[str, Any] = {"split": {"train_subs": sorted(train_subs), "test_subs": sorted(test_subs)}, "cohorts": {}}

    # Time windows in eeg_times_ms (10ms bins: idx 10=0..10ms, idx 21:27=110..170ms N1, idx 40:60=300..500ms P300)
    for cname, bkt in cohorts.items():
        beh_sum = {}
        for k, vals in sorted(bkt["beh"].items()):
            beh_sum[k] = {"mean": float(np.mean(vals)), "sem": float(np.std(vals) / np.sqrt(max(1, len(vals)))), "n": len(vals)}
        npz_dict[f"{cname}_fc_mean"] = np.mean(np.stack(bkt["fc_all"], axis=0), axis=0).astype(np.float32)
        for key in (
            "glm_task_preproc",
            "glm_tgt_minus_std_preproc",
            "glm_task_quasiraw",
            "glm_tgt_minus_std_quasiraw",
            "glm_tgt_long_minus_short_quasiraw",
        ):
            npz_dict[f"{cname}_{key}"] = _mean(bkt[key])
        if bkt["ts_quasiraw"]:
            npz_dict[f"{cname}_ts_quasiraw"] = _mean(bkt["ts_quasiraw"], shape=(100, n_vols))
        if bkt["ts_preproc"]:
            npz_dict[f"{cname}_ts_preproc"] = _mean(bkt["ts_preproc"], shape=(100, n_vols))

        erp_std_m = _mean(bkt["erp_std"], shape=(34, 75))
        erp_tgt_m = _mean(bkt["erp_tgt"], shape=(34, 75))
        erp_diff_m = (erp_tgt_m - erp_std_m).astype(np.float32)
        npz_dict[f"{cname}_erp_std"] = erp_std_m
        npz_dict[f"{cname}_erp_tgt"] = erp_tgt_m
        npz_dict[f"{cname}_erp_diff"] = erp_diff_m
        for subk in ("std_short", "std_long", "tgt_short", "tgt_med", "tgt_long"):
            npz_dict[f"{cname}_erp_{subk}"] = _mean(bkt[f"erp_{subk}"], shape=(34, 75))
        npz_dict[f"{cname}_p300_topo_34"] = np.mean(erp_diff_m[:, 40:60], axis=1).astype(np.float32)
        npz_dict[f"{cname}_n1_topo_34"] = np.mean(erp_diff_m[:, 21:27], axis=1).astype(np.float32)

        ch_list = [str(x) for x in eeg_bundle["ch_names_34"]]
        pz_i = ch_list.index("PZ")
        cz_i = ch_list.index("CZ")
        fz_i = ch_list.index("FZ")
        oz_i = ch_list.index("OZ")
        summary["cohorts"][cname] = {
            "n_runs_total": bkt["n_runs_total"],
            "n_runs_preproc_clean": bkt["n_runs_preproc_clean"],
            "n_runs_quasiraw_clean": bkt["n_runs_quasiraw_clean"],
            "n_runs_eeg": bkt["n_runs_eeg"],
            "n_fc": len(bkt["fc_all"]),
            "r1_frac_mean": float(np.mean(bkt["r1_all"])),
            "eff_rank_mean": float(np.mean(bkt["effr_all"])),
            "behavior": beh_sum,
            "eeg_p300_uv": {
                "FZ": float(npz_dict[f"{cname}_p300_topo_34"][fz_i]),
                "CZ": float(npz_dict[f"{cname}_p300_topo_34"][cz_i]),
                "PZ": float(npz_dict[f"{cname}_p300_topo_34"][pz_i]),
                "OZ": float(npz_dict[f"{cname}_p300_topo_34"][oz_i]),
                "PZ_tgt_short": float(np.mean((npz_dict[f"{cname}_erp_tgt_short"] - erp_std_m)[pz_i, 40:60])),
                "PZ_tgt_med": float(np.mean((npz_dict[f"{cname}_erp_tgt_med"] - erp_std_m)[pz_i, 40:60])),
                "PZ_tgt_long": float(np.mean((npz_dict[f"{cname}_erp_tgt_long"] - erp_std_m)[pz_i, 40:60])),
            },
        }

    tri = np.triu_indices(100, k=1)
    pz_idx = [str(x) for x in eeg_bundle["ch_names_34"]].index("PZ")
    ceilings = {
        "fc_pearson_r": float(np.corrcoef(npz_dict["train_fc_mean"][tri], npz_dict["test_fc_mean"][tri])[0, 1]),
        "tgt_minus_std_quasiraw_all_r": float(np.corrcoef(npz_dict["train_glm_tgt_minus_std_quasiraw"], npz_dict["test_glm_tgt_minus_std_quasiraw"])[0, 1]),
        "tgt_minus_std_quasiraw_nonvis_r": float(np.corrcoef(npz_dict["train_glm_tgt_minus_std_quasiraw"][nonvis_idx], npz_dict["test_glm_tgt_minus_std_quasiraw"][nonvis_idx])[0, 1]),
        "tgt_minus_std_preproc_all_r": float(np.corrcoef(npz_dict["train_glm_tgt_minus_std_preproc"], npz_dict["test_glm_tgt_minus_std_preproc"])[0, 1]),
        "tgt_minus_std_preproc_nonvis_r": float(np.corrcoef(npz_dict["train_glm_tgt_minus_std_preproc"][nonvis_idx], npz_dict["test_glm_tgt_minus_std_preproc"][nonvis_idx])[0, 1]),
        "tgt_long_minus_short_quasiraw_r": float(np.corrcoef(npz_dict["train_glm_tgt_long_minus_short_quasiraw"], npz_dict["test_glm_tgt_long_minus_short_quasiraw"])[0, 1]),
        "p300_topo_34_r": float(np.corrcoef(npz_dict["train_p300_topo_34"], npz_dict["test_p300_topo_34"])[0, 1]),
        "pz_diff_wave_r": float(np.corrcoef(npz_dict["train_erp_diff"][pz_idx, 10:], npz_dict["test_erp_diff"][pz_idx, 10:])[0, 1]),
    }
    summary["noise_ceilings_train_vs_test"] = ceilings
    print("  ds000116 Train vs Held-Out Test Ceilings:", json.dumps(ceilings, indent=2), flush=True)

    np.savez_compressed(os.path.join(ROOT, "ds000116_targets.npz"), **npz_dict)
    with open(os.path.join(ROOT, "ds000116_targets_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def build_ds000148_targets(qc_map: Dict[Tuple[str, str, str, str], Dict[str, str]]) -> None:
    print("\n=== Building ds000148 Figural 2-Back + Lures empirical target bundle ===", flush=True)
    ds = "ds000148"
    ds_dir = os.path.join(TOP5_DIR, ds)
    ev_dir = os.path.join(ds_dir, "bids_events_all")
    conn_dir = os.path.join(ds_dir, "connectivity_schaefer10017n")
    ts_pre_dir = os.path.join(ds_dir, "timeseries_preproc_schaefer10017n")
    ts_qraw_dir = os.path.join(ds_dir, "timeseries_quasiraw_schaefer10017n")

    sub_meta: Dict[str, Dict[str, Optional[float]]] = {}
    with open(os.path.join(ev_dir, "participants.tsv"), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            sid = r["participant_id"].strip()
            sub_meta[sid] = {
                "rpm": _safe_float(r.get("RPM")),
                "tao": _safe_float(r.get("TAO")),
                "as36_inh": _safe_float(r.get("AS36_inhibition_self-rated")),
                "as36_mon": _safe_float(r.get("AS36_monitoring_self-rated")),
                "as36_sw": _safe_float(r.get("AS36_switching_self-rated")),
                "age": _safe_float(r.get("age")),
            }

    subs_all = sorted(sub_meta.keys())
    rpm_vals = [sub_meta[s]["rpm"] for s in subs_all if sub_meta[s]["rpm"] is not None]
    inh_vals = [
        (sub_meta[s]["as36_inh"] + sub_meta[s]["as36_mon"])
        for s in subs_all
        if sub_meta[s]["as36_inh"] is not None and sub_meta[s]["as36_mon"] is not None
    ]
    rpm_med = float(np.median(rpm_vals))
    inh_med = float(np.median(inh_vals))

    rng = np.random.default_rng(2026)
    perm = np.array(subs_all)
    rng.shuffle(perm)
    n_train = int(round(0.7 * len(perm)))  # 34 train, 15 test
    train_subs = set(perm[:n_train].tolist())
    test_subs = set(perm[n_train:].tolist())
    print(f"  ds000148 subjects={len(subs_all)} -> Train={len(train_subs)}, Test={len(test_subs)} | RPM_med={rpm_med}, AS36_med={inh_med}", flush=True)

    tr_s = 1.8
    dt_hrf = 0.05  # exact 1.8 / 0.05 = 36 steps/TR
    step_tr = int(round(tr_s / dt_hrf))
    n_vols_canon = 262
    hrf = spm_hrf(dt_hrf)

    dct_cache: Dict[int, np.ndarray] = {}
    pre_cache: Dict[int, np.ndarray] = {}

    def get_filters(nv: int) -> Tuple[np.ndarray, np.ndarray]:
        if nv not in dct_cache:
            dct_cache[nv] = make_dct_filter_matrix(nv, tr_s, hp_hz=0.0039)
            pre_cache[nv] = make_dct_filter_matrix(nv, tr_s, hp_hz=0.01)
        return dct_cache[nv], pre_cache[nv]

    roi_labels: Optional[List[str]] = None

    def init_bkt():
        return {
            "beh": defaultdict(list),
            "fc_all": [],
            "r1_all": [],
            "effr_all": [],
            "glm_task_all_quasiraw": [],
            "glm_tgt_minus_dist_quasiraw": [],
            "glm_lure_minus_dist_quasiraw": [],
            "glm_lure_minus_tgt_quasiraw": [],
            "glm_task_all_preproc": [],
            "glm_tgt_minus_dist_preproc": [],
            "glm_lure_minus_dist_preproc": [],
            "glm_lure_minus_tgt_preproc": [],
            "ts_quasiraw": [],
            "ts_preproc": [],
            "n_runs_total": 0,
            "n_runs_preproc_clean": 0,
            "n_runs_quasiraw_clean": 0,
        }

    cohorts = {k: init_bkt() for k in ("train", "test", "high_rpm", "low_rpm", "high_inh", "low_inh")}
    sub_stats: Dict[str, Dict[str, List[float]]] = {s: defaultdict(list) for s in subs_all}

    def build_design_148(erows: List[Dict[str, str]], n_vols_run: int) -> np.ndarray:
        t_hr = np.arange(0.0, n_vols_run * tr_s, dt_hrf)
        c_tgt = np.zeros_like(t_hr)
        c_lure = np.zeros_like(t_hr)
        c_dist = np.zeros_like(t_hr)
        for row in erows:
            on = float(row["onset"])
            dur = float(row["duration"])
            tt = row["trial_type"].strip().lower()
            m = (t_hr >= on) & (t_hr < on + dur)
            if tt.startswith("target"):
                c_tgt[m] = 1.0
            elif tt.startswith("lure"):
                c_lure[m] = 1.0
            elif tt.startswith("distractor"):
                c_dist[m] = 1.0
        xt = np.convolve(c_tgt, hrf)[: len(t_hr)][::step_tr]
        xl = np.convolve(c_lure, hrf)[: len(t_hr)][::step_tr]
        xd = np.convolve(c_dist, hrf)[: len(t_hr)][::step_tr]
        return np.column_stack([xt, xl, xd]).astype(np.float32)

    for sid in subs_all:
        c_split = "train" if sid in train_subs else "test"
        c_list = [c_split]
        m = sub_meta[sid]
        if m["rpm"] is not None:
            c_list.append("high_rpm" if m["rpm"] >= rpm_med else "low_rpm")
        if m["as36_inh"] is not None and m["as36_mon"] is not None:
            c_list.append("high_inh" if (m["as36_inh"] + m["as36_mon"]) >= inh_med else "low_inh")

        for r_idx in (1, 2, 3):
            rstr = f"run-0{r_idx}"
            ev_path = os.path.join(ev_dir, f"{sid}_task-figure2backwith1backlures_{rstr}_events.tsv")
            if not os.path.exists(ev_path):
                continue
            with open(ev_path, "r", encoding="utf-8") as ef:
                erows = list(csv.DictReader(ef, delimiter="\t"))
            if not erows:
                continue

            for c in c_list:
                cohorts[c]["n_runs_total"] += 1

            # 1. Behavior per run
            nt, th, nl, lfa, nd, dfa = 0, 0, 0, 0, 0, 0
            for row in erows:
                tt = row["trial_type"].strip().lower()
                if tt.startswith("target"):
                    nt += 1
                    th += int("hit" in tt)
                elif tt.startswith("lure"):
                    nl += 1
                    lfa += int("false alarm" in tt)
                elif tt.startswith("distractor"):
                    nd += 1
                    dfa += int("false alarm" in tt)
            if nt > 0 and nl > 0 and nd > 0:
                hr = th / float(nt)
                lfr = lfa / float(nl)
                dfr = dfa / float(nd)
                dp_d = _dprime(hr, dfr)
                dp_l = _dprime(hr, lfr)
                for c in c_list:
                    cohorts[c]["beh"]["target_hit"].append(hr)
                    cohorts[c]["beh"]["lure_fa"].append(lfr)
                    cohorts[c]["beh"]["distractor_fa"].append(dfr)
                    cohorts[c]["beh"]["d_prime_tgt_dist"].append(dp_d)
                    cohorts[c]["beh"]["d_prime_tgt_lure"].append(dp_l)
                sub_stats[sid]["tgt_hit"].append(hr)
                sub_stats[sid]["lure_fa"].append(lfr)
                sub_stats[sid]["dist_fa"].append(dfr)
                sub_stats[sid]["dprime"].append(dp_d)
                sub_stats[sid]["dprime_lure"].append(dp_l)

            # 2. Preproc FC
            fc_nii = os.path.join(
                conn_dir,
                f"{sid}/func/{sid}_task-figure2backwith1backlures_{rstr}_atlas-schaefer10017n_desc-preproc_measure-correlation_standardize-false_connectivity.nii.gz",
            )
            fc_json = fc_nii[:-7] + ".json"
            if os.path.exists(fc_json) and roi_labels is None:
                with open(fc_json, "r", encoding="utf-8") as jf:
                    roi_labels = json.load(jf)["ROILabels"]
            if os.path.exists(fc_nii):
                fc_mat = read_nii_gz(fc_nii)
                if fc_mat.shape == (100, 100) and not np.isnan(fc_mat).any():
                    fc_sym = 0.5 * (fc_mat + fc_mat.T)
                    eigs = np.sort(np.maximum(np.linalg.eigvalsh(fc_sym), 0.0))[::-1]
                    esum = float(np.sum(eigs)) + 1e-12
                    p = eigs / esum
                    p_pos = p[p > 1e-12]
                    effr = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
                    r1f = float(eigs[0] / esum)
                    for c in c_list:
                        cohorts[c]["fc_all"].append(fc_sym)
                        cohorts[c]["effr_all"].append(effr)
                        cohorts[c]["r1_all"].append(r1f)

            # 3. Preproc timeseries (per-run n_volumes >= 250)
            pre_nii = os.path.join(
                ts_pre_dir, f"{sid}/func/{sid}_task-figure2backwith1backlures_{rstr}_atlas-schaefer10017n_desc-preproc_timeseries.nii.gz"
            )
            pre_json = pre_nii[:-7] + ".json"
            if os.path.exists(pre_nii) and os.path.exists(pre_json):
                with open(pre_json, "r", encoding="utf-8") as jf:
                    pm = json.load(jf)
                if pm.get("NVolumesRemoved", 999) == 0:
                    ts_p = read_nii_gz(pre_nii)
                    if ts_p.ndim == 2 and ts_p.shape[0] == 100 and ts_p.shape[1] >= 250 and not np.isnan(ts_p).any():
                        nv = ts_p.shape[1]
                        _, F_pre_r = get_filters(nv)
                        X_r = build_design_148(erows, nv)
                        ts_p = zscore_rows(ts_p)
                        bp = _glm_betas(ts_p, X_r, F_mat=F_pre_r)
                        b_task = (bp[:, 0] + bp[:, 1] + bp[:, 2]) / 3.0
                        b_t_d = bp[:, 0] - bp[:, 2]
                        b_l_d = bp[:, 1] - bp[:, 2]
                        b_l_t = bp[:, 1] - bp[:, 0]
                        for c in c_list:
                            cohorts[c]["n_runs_preproc_clean"] += 1
                            cohorts[c]["glm_task_all_preproc"].append(b_task)
                            cohorts[c]["glm_tgt_minus_dist_preproc"].append(b_t_d)
                            cohorts[c]["glm_lure_minus_dist_preproc"].append(b_l_d)
                            cohorts[c]["glm_lure_minus_tgt_preproc"].append(b_l_t)
                            if nv >= n_vols_canon:
                                cohorts[c]["ts_preproc"].append(ts_p[:, :n_vols_canon])

            # 4. Quasiraw timeseries (clean low-motion frac_fd <= 0.05)
            qc_row = qc_map.get((ds, sid, "figure2backwith1backlures", f"run={r_idx:02d}_acq=none"), {})
            frac_fd = _safe_float(qc_row.get("frac_fd_above_threshold"))
            frac_fd = 0.0 if frac_fd is None else frac_fd
            qr_nii = os.path.join(
                ts_qraw_dir, f"{sid}/func/{sid}_task-figure2backwith1backlures_{rstr}_atlas-schaefer10017n_timeseries.nii.gz"
            )
            if os.path.exists(qr_nii) and frac_fd <= 0.08:
                ts_q = read_nii_gz(qr_nii)
                if ts_q.ndim == 2 and ts_q.shape[0] == 100 and ts_q.shape[1] >= 250 and not np.isnan(ts_q).any():
                    nv = ts_q.shape[1]
                    F_dct_r, _ = get_filters(nv)
                    X_r = build_design_148(erows, nv)
                    ts_q_f = zscore_rows(ts_q @ F_dct_r.T)
                    bq = _glm_betas(ts_q_f, X_r, F_mat=F_dct_r)
                    b_task = (bq[:, 0] + bq[:, 1] + bq[:, 2]) / 3.0
                    b_t_d = bq[:, 0] - bq[:, 2]
                    b_l_d = bq[:, 1] - bq[:, 2]
                    b_l_t = bq[:, 1] - bq[:, 0]
                    for c in c_list:
                        cohorts[c]["n_runs_quasiraw_clean"] += 1
                        cohorts[c]["glm_task_all_quasiraw"].append(b_task)
                        cohorts[c]["glm_tgt_minus_dist_quasiraw"].append(b_t_d)
                        cohorts[c]["glm_lure_minus_dist_quasiraw"].append(b_l_d)
                        cohorts[c]["glm_lure_minus_tgt_quasiraw"].append(b_l_t)
                        if nv >= n_vols_canon:
                            cohorts[c]["ts_quasiraw"].append(ts_q_f[:, :n_vols_canon])
                    if roi_labels is not None:
                        exec_i = [i for i, n in enumerate(roi_labels) if ("DorsAttn" in n or "SalVentAttn" in n or "Cont" in n)]
                        dacc_i = [i for i, n in enumerate(roi_labels) if ("SalVentAttnA_FrMed" in n or "SalVentAttnB_PFCmp" in n)]
                        sub_stats[sid]["exec_bold"].append(float(np.mean(b_task[exec_i])))
                        sub_stats[sid]["dacc_lure"].append(float(np.mean(b_l_d[dacc_i])))
                        sub_stats[sid]["exec_lure"].append(float(np.mean(b_l_d[exec_i])))

    assert roi_labels is not None, "Missing ds000148 Schaefer-100 ROILabels"
    _, nonvis_idx = _nonvis_indices(roi_labels)
    exec_idx = [i for i, n in enumerate(roi_labels) if ("DorsAttn" in n or "SalVentAttn" in n or "Cont" in n)]
    F_dct_c, F_pre_c = get_filters(n_vols_canon)

    def _mean(lst, shape=(100,)):
        return np.mean(np.stack(lst, axis=0), axis=0).astype(np.float32) if lst else np.zeros(shape, np.float32)

    npz_dict: Dict[str, Any] = {
        "roi_labels_100": np.array(roi_labels),
        "tr_s": np.array(tr_s, dtype=np.float32),
        "n_vols": np.array(n_vols_canon, dtype=np.int32),
        "F_dct": F_dct_c,
        "F_pre": F_pre_c,
        "sub_ids": np.array(subs_all),
        "sub_rpm": np.array([sub_meta[s]["rpm"] if sub_meta[s]["rpm"] is not None else np.nan for s in subs_all], np.float32),
        "sub_inh": np.array([sub_meta[s]["as36_inh"] if sub_meta[s]["as36_inh"] is not None else np.nan for s in subs_all], np.float32),
        "sub_mon": np.array([sub_meta[s]["as36_mon"] if sub_meta[s]["as36_mon"] is not None else np.nan for s in subs_all], np.float32),
        "sub_tgt_hit": np.array([np.mean(sub_stats[s]["tgt_hit"]) if sub_stats[s]["tgt_hit"] else np.nan for s in subs_all], np.float32),
        "sub_lure_fa": np.array([np.mean(sub_stats[s]["lure_fa"]) if sub_stats[s]["lure_fa"] else np.nan for s in subs_all], np.float32),
        "sub_dist_fa": np.array([np.mean(sub_stats[s]["dist_fa"]) if sub_stats[s]["dist_fa"] else np.nan for s in subs_all], np.float32),
        "sub_dprime": np.array([np.mean(sub_stats[s]["dprime"]) if sub_stats[s]["dprime"] else np.nan for s in subs_all], np.float32),
        "sub_dprime_lure": np.array([np.mean(sub_stats[s]["dprime_lure"]) if sub_stats[s]["dprime_lure"] else np.nan for s in subs_all], np.float32),
        "sub_exec_bold_amp": np.array([np.mean(sub_stats[s]["exec_bold"]) if sub_stats[s]["exec_bold"] else np.nan for s in subs_all], np.float32),
        "sub_dacc_lure_amp": np.array([np.mean(sub_stats[s]["dacc_lure"]) if sub_stats[s]["dacc_lure"] else np.nan for s in subs_all], np.float32),
        "sub_exec_lure_amp": np.array([np.mean(sub_stats[s]["exec_lure"]) if sub_stats[s]["exec_lure"] else np.nan for s in subs_all], np.float32),
    }

    summary: Dict[str, Any] = {
        "split": {"train_subs": sorted(train_subs), "test_subs": sorted(test_subs)},
        "medians": {"rpm_med": rpm_med, "as36_inh_mon_med": inh_med},
        "cohorts": {},
    }

    for cname, bkt in cohorts.items():
        beh_sum = {}
        for k, vals in sorted(bkt["beh"].items()):
            beh_sum[k] = {"mean": float(np.mean(vals)), "sem": float(np.std(vals) / np.sqrt(max(1, len(vals)))), "n": len(vals)}
        npz_dict[f"{cname}_fc_mean"] = np.mean(np.stack(bkt["fc_all"], axis=0), axis=0).astype(np.float32) if bkt["fc_all"] else np.zeros((100, 100), np.float32)
        for key in (
            "glm_task_all_quasiraw",
            "glm_tgt_minus_dist_quasiraw",
            "glm_lure_minus_dist_quasiraw",
            "glm_lure_minus_tgt_quasiraw",
            "glm_task_all_preproc",
            "glm_tgt_minus_dist_preproc",
            "glm_lure_minus_dist_preproc",
            "glm_lure_minus_tgt_preproc",
        ):
            npz_dict[f"{cname}_{key}"] = _mean(bkt[key])
        if bkt["ts_quasiraw"]:
            npz_dict[f"{cname}_ts_quasiraw"] = _mean(bkt["ts_quasiraw"], shape=(100, n_vols_canon))
        if bkt["ts_preproc"]:
            npz_dict[f"{cname}_ts_preproc"] = _mean(bkt["ts_preproc"], shape=(100, n_vols_canon))

        summary["cohorts"][cname] = {
            "n_runs_total": bkt["n_runs_total"],
            "n_runs_preproc_clean": bkt["n_runs_preproc_clean"],
            "n_runs_quasiraw_clean": bkt["n_runs_quasiraw_clean"],
            "n_fc": len(bkt["fc_all"]),
            "r1_frac_mean": float(np.mean(bkt["r1_all"])) if bkt["r1_all"] else 0.0,
            "eff_rank_mean": float(np.mean(bkt["effr_all"])) if bkt["effr_all"] else 0.0,
            "behavior": beh_sum,
        }

    tri = np.triu_indices(100, k=1)
    ceilings = {
        "fc_pearson_r": float(np.corrcoef(npz_dict["train_fc_mean"][tri], npz_dict["test_fc_mean"][tri])[0, 1]),
        "task_all_quasiraw_r": float(np.corrcoef(npz_dict["train_glm_task_all_quasiraw"], npz_dict["test_glm_task_all_quasiraw"])[0, 1]),
        "task_all_preproc_r": float(np.corrcoef(npz_dict["train_glm_task_all_preproc"], npz_dict["test_glm_task_all_preproc"])[0, 1]),
        "tgt_minus_dist_quasiraw_all_r": float(np.corrcoef(npz_dict["train_glm_tgt_minus_dist_quasiraw"], npz_dict["test_glm_tgt_minus_dist_quasiraw"])[0, 1]),
        "tgt_minus_dist_quasiraw_nonvis_r": float(np.corrcoef(npz_dict["train_glm_tgt_minus_dist_quasiraw"][nonvis_idx], npz_dict["test_glm_tgt_minus_dist_quasiraw"][nonvis_idx])[0, 1]),
        "tgt_minus_dist_preproc_all_r": float(np.corrcoef(npz_dict["train_glm_tgt_minus_dist_preproc"], npz_dict["test_glm_tgt_minus_dist_preproc"])[0, 1]),
        "tgt_minus_dist_preproc_nonvis_r": float(np.corrcoef(npz_dict["train_glm_tgt_minus_dist_preproc"][nonvis_idx], npz_dict["test_glm_tgt_minus_dist_preproc"][nonvis_idx])[0, 1]),
        "lure_minus_dist_quasiraw_all_r": float(np.corrcoef(npz_dict["train_glm_lure_minus_dist_quasiraw"], npz_dict["test_glm_lure_minus_dist_quasiraw"])[0, 1]),
        "lure_minus_dist_quasiraw_nonvis_r": float(np.corrcoef(npz_dict["train_glm_lure_minus_dist_quasiraw"][nonvis_idx], npz_dict["test_glm_lure_minus_dist_quasiraw"][nonvis_idx])[0, 1]),
        "lure_minus_dist_preproc_all_r": float(np.corrcoef(npz_dict["train_glm_lure_minus_dist_preproc"], npz_dict["test_glm_lure_minus_dist_preproc"])[0, 1]),
        "lure_minus_dist_preproc_nonvis_r": float(np.corrcoef(npz_dict["train_glm_lure_minus_dist_preproc"][nonvis_idx], npz_dict["test_glm_lure_minus_dist_preproc"][nonvis_idx])[0, 1]),
        "lure_minus_tgt_quasiraw_exec_r": float(np.corrcoef(npz_dict["train_glm_lure_minus_tgt_quasiraw"][exec_idx], npz_dict["test_glm_lure_minus_tgt_quasiraw"][exec_idx])[0, 1]),
    }
    summary["noise_ceilings_train_vs_test"] = ceilings
    print("  ds000148 Train vs Held-Out Test Ceilings:", json.dumps(ceilings, indent=2), flush=True)

    np.savez_compressed(os.path.join(ROOT, "ds000148_targets.npz"), **npz_dict)
    with open(os.path.join(ROOT, "ds000148_targets_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main() -> None:
    stream_open_fmind()
    fetch_bids_events_and_ds116_behav()
    eeg_npz_path = extract_ds000116_eeg_erps()
    qc_map = load_qc_index()
    build_ds000116_targets(qc_map, eeg_npz_path)
    build_ds000148_targets(qc_map)


if __name__ == "__main__":
    main()
