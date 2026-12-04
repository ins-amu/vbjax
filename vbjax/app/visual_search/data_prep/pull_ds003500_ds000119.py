#!/usr/bin/env python3
"""Pull full ds003500 & ds000119 preproc+quasiraw Schaefer-100 timeseries, OpenNeuro S3 events/stimuli,
and build stratified Train / Held-Out Test target bundles with noise ceilings under /mnt/tngark/open_fmind/.
"""

import csv
import gzip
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
from scipy.stats import gamma as scipy_gamma

HF_BASE = "https://huggingface.co/datasets/cbarbano/open-fmind/resolve/main"
S3_BASE = "https://s3.amazonaws.com/openneuro.org"
ROOT = os.environ.get("OPEN_FMIND_ROOT", "/mnt/tngark/open_fmind")
META_DIR = os.path.join(ROOT, "metadata")
TOP5_DIR = os.path.join(ROOT, "top5_tasks")
TARGET_DSS = {"ds003500", "ds000119"}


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


def stream_timeseries_full(kind: str) -> Dict[str, int]:
    """Stream preproc or quasiraw schaefer10017n task shards extracting ALL runs for ds003500 & ds000119."""
    assert kind in ("preproc", "quasiraw")
    subdir = f"timeseries_{kind}_schaefer10017n"
    counts: Dict[str, int] = defaultdict(int)
    t0 = time.time()
    for shard in ("shard-0000.tar", "shard-0001.tar"):
        rel = f"{kind}/timeseries/atlas-schaefer10017n/task/{shard}"
        print(f"=== Streaming {rel} ===", flush=True)
        req = urllib.request.Request(f"{HF_BASE}/{rel}", headers={"User-Agent": "vbjax-pull/1.0"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            with tarfile.open(fileobj=resp, mode="r|") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    name = member.name.lstrip("./")
                    ds = name.split("/", 1)[0]
                    if ds not in TARGET_DSS:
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
    print(f"  Finished {kind} in {time.time() - t0:.1f}s -> files: {dict(counts)}", flush=True)
    return dict(counts)


def s3_list_all(prefix: str) -> List[str]:
    """List all S3 keys under prefix using list-type=2 pagination."""
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    keys: List[str] = []
    token: Optional[str] = None
    while True:
        url = f"{S3_BASE}?list-type=2&prefix={urllib.request.quote(prefix)}&max-keys=1000"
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


def _dl_one(url: str, dst: str) -> str:
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return "cached"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dst)
    return "downloaded"


def download_s3_events_and_stimuli() -> None:
    print("\n=== Listing & downloading all BIDS events.tsv + ds003500 stimuli from OpenNeuro S3 ===", flush=True)
    tasks = []
    for ds in sorted(TARGET_DSS):
        all_keys = s3_list_all(f"{ds}/")
        print(f"  {ds}: {len(all_keys)} total S3 keys", flush=True)
        for k in all_keys:
            if k.endswith("_events.tsv") or k.endswith("_bold.json") and "/func/" not in k:
                rel = k[len(ds) + 1 :]
                if k.endswith("_events.tsv"):
                    dst = os.path.join(TOP5_DIR, ds, "bids_events_all", os.path.basename(k))
                else:
                    dst = os.path.join(TOP5_DIR, ds, "bids_events_all", rel)
                tasks.append((f"{S3_BASE}/{k}", dst))
            elif ds == "ds003500" and k.startswith("ds003500/stimuli/") and not k.endswith("/"):
                dst = os.path.join(TOP5_DIR, ds, "stimuli", k[len("ds003500/stimuli/") :])
                tasks.append((f"{S3_BASE}/{k}", dst))
            elif os.path.basename(k) in ("participants.tsv", "participants.json", "dataset_description.json", "README"):
                if "/" not in k[len(ds) + 1 :]:
                    dst = os.path.join(TOP5_DIR, ds, "bids_events_all", os.path.basename(k))
                    tasks.append((f"{S3_BASE}/{k}", dst))

    print(f"  Queued {len(tasks)} S3 files for parallel fetch...", flush=True)
    n_dl, n_cache, n_err = 0, 0, 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_dl_one, u, d) for u, d in tasks]
        for fut in as_completed(futs):
            try:
                res = fut.result()
                if res == "downloaded":
                    n_dl += 1
                else:
                    n_cache += 1
            except Exception as e:
                n_err += 1
                if n_err <= 5:
                    print("   warn S3 dl:", e)
    print(f"  S3 fetch done: downloaded={n_dl}, cached={n_cache}, errors={n_err}", flush=True)


def make_dct_filter_matrix(n_vols: int, tr_s: float, hp_hz: float = 0.0039) -> np.ndarray:
    """Discrete cosine high-pass projection F = I - Q Q^T preserving block structure (> ~256 s)."""
    T = n_vols
    total_s = T * tr_s
    # k=0 constant + cosines up to hp_hz
    n = np.arange(T, dtype=np.float64)[:, None]
    cols = [np.ones((T, 1), dtype=np.float64) / np.sqrt(T)]
    k_max = int(np.floor(2.0 * total_s * hp_hz))
    for k in range(1, max(1, k_max) + 1):
        c = np.sqrt(2.0 / T) * np.cos(np.pi * (n + 0.5) * k / T)
        cols.append(c)
    Q = np.concatenate(cols, axis=1)
    # Orthonormalize cleanly via QR
    Q, _ = np.linalg.qr(Q)
    return (np.eye(T) - Q @ Q.T).astype(np.float32)


def zscore_rows(ts: np.ndarray) -> np.ndarray:
    """Z-score along time axis (-1) for (R, T) timeseries."""
    m = np.mean(ts, axis=-1, keepdims=True)
    s = np.std(ts, axis=-1, keepdims=True)
    return ((ts - m) / np.maximum(s, 1e-6)).astype(np.float32)


def spm_hrf(dt: float = 0.25, duration: float = 32.0) -> np.ndarray:
    t = np.arange(0.0, duration, dt)
    h = scipy_gamma.pdf(t, 6.0) - scipy_gamma.pdf(t, 16.0) / 6.0
    return (h / np.sum(np.abs(h))).astype(np.float32)


def load_qc_index() -> Dict[Tuple[str, str, str, str], Dict[str, str]]:
    """Map (dataset, sub, task, acq_or_run_key) -> qc row."""
    qc: Dict[Tuple[str, str, str, str], Dict[str, str]] = {}
    with open(os.path.join(META_DIR, "qc.tsv"), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            ds = r["dataset_id"]
            if ds not in TARGET_DSS:
                continue
            sub = r["subject_id"]
            task = r["task"]
            run_id = r.get("run_id", "none")
            acq = r.get("acq", "none")
            qc[(ds, sub, task, f"run={run_id}_acq={acq}")] = r
    return qc


def _fc_and_spectrum(ts_100_t: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Compute Pearson FC (100, 100), r1_frac, eff_rank from (100, T) timeseries."""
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
    """Solve OLS betas (100, K) for design (T, K) with matched temporal filtering."""
    X = reg_cols.astype(np.float64)
    if F_mat is not None:
        X = F_mat.astype(np.float64) @ X
        Y = (y_100_t @ F_mat.T).astype(np.float64)
    else:
        Y = y_100_t.astype(np.float64)
    # Add small intercept & L2 ridge for stability across filtered cols
    X_aug = np.column_stack([X, np.ones((X.shape[0], 1), dtype=np.float64)])
    xtX = X_aug.T @ X_aug + 1e-4 * np.eye(X_aug.shape[1])
    B = np.linalg.solve(xtX, X_aug.T @ Y.T)  # (K+1, 100)
    return B[: reg_cols.shape[1], :].T.astype(np.float32)  # (100, K)


def build_ds003500_targets(qc_map: Dict[Tuple[str, str, str, str], Dict[str, str]]) -> None:
    print("\n=== Building ds003500 empirical target bundle ===", flush=True)
    ds = "ds003500"
    ds_dir = os.path.join(TOP5_DIR, ds)
    ev_dir = os.path.join(ds_dir, "bids_events_all")

    # 1. Subject cohorts & deterministic 70/30 Healthy split
    subs_all, subs_healthy, subs_adhd = [], [], []
    sub_meta = {}
    with open(os.path.join(ev_dir, "participants.tsv"), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            sid = r["participant_id"].strip()
            subs_all.append(sid)
            sub_meta[sid] = r
            if r["adhd"].strip() == "0":
                subs_healthy.append(sid)
            else:
                subs_adhd.append(sid)

    rng = np.random.default_rng(2026)
    healthy_perm = np.array(sorted(subs_healthy))
    rng.shuffle(healthy_perm)
    n_train = int(round(0.7 * len(healthy_perm)))
    train_subs = set(healthy_perm[:n_train].tolist())
    test_subs = set(healthy_perm[n_train:].tolist())
    adhd_subs = set(subs_adhd)
    print(f"  Healthy subjects={len(subs_healthy)} -> Train={len(train_subs)}, Test={len(test_subs)} | ADHD={len(adhd_subs)}")

    tr_s = 3.0
    n_vols = 156
    dt_hrf = 0.25
    t_hr = np.arange(0.0, n_vols * tr_s, dt_hrf)
    hrf = spm_hrf(dt_hrf)
    F_dct = make_dct_filter_matrix(n_vols, tr_s, hp_hz=0.0039)
    F_pre = make_dct_filter_matrix(n_vols, tr_s, hp_hz=0.01)

    roi_labels: Optional[List[str]] = None
    tasks_order = ["Feat19Sel", "Conj19Sel", "Feat1Inh", "Feat9Inh", "Conj1Inh", "Conj9Inh"]

    # Collect per-cohort metrics
    def init_bucket():
        return {
            "beh": defaultdict(list),
            "fc_all": [],
            "fc_by_task": defaultdict(list),
            "r1_all": [],
            "effr_all": [],
            "glm_arr_minus_sng_quasiraw": [],
            "glm_arr_minus_sng_preproc": [],
            "glm_nogo_minus_go_quasiraw": [],
            "glm_nogo_minus_go_preproc": [],
            "glm_task_feat_quasiraw": [],
            "glm_task_conj_quasiraw": [],
            "glm_task_feat_preproc": [],
            "glm_task_conj_preproc": [],
            "ts_quasiraw_by_task": defaultdict(list),
            "ts_preproc_by_task": defaultdict(list),
            "n_runs_total": 0,
            "n_runs_quasiraw_clean": 0,
            "n_runs_preproc_clean": 0,
        }

    buckets = {"train": init_bucket(), "test": init_bucket(), "adhd": init_bucket()}

    # Iterate all preproc/quasiraw timeseries & connectivity
    conn_dir = os.path.join(ds_dir, "connectivity_schaefer10017n")
    ts_pre_dir = os.path.join(ds_dir, "timeseries_preproc_schaefer10017n")
    ts_qraw_dir = os.path.join(ds_dir, "timeseries_quasiraw_schaefer10017n")

    for sid in sorted(subs_all):
        cohort = "train" if sid in train_subs else ("test" if sid in test_subs else "adhd")
        bkt = buckets[cohort]
        for task in tasks_order:
            cand_acqs = [
                c for c in ("a", "b")
                if os.path.exists(os.path.join(ev_dir, f"{sid}_task-{task}_acq-{c}_events.tsv"))
            ]
            if not cand_acqs:
                continue
            acq = cand_acqs[0]
            ev_path = os.path.join(ev_dir, f"{sid}_task-{task}_acq-{acq}_events.tsv")
            bkt["n_runs_total"] += 1

            # QC lookup
            qc_row = qc_map.get((ds, sid, task, f"run=none_acq={acq}"), {})
            frac_fd = _safe_float(qc_row.get("frac_fd_above_threshold"))
            frac_fd = 0.0 if frac_fd is None else frac_fd

            # 1. Behavior from events.tsv
            with open(ev_path, "r", encoding="utf-8") as ef:
                erows = list(csv.DictReader(ef, delimiter="\t"))
            for r in erows:
                btype = r.get("block_type_performed", r.get("block_type_intended", "")).strip()
                rt = _safe_float(r.get("response_time_avg"))
                corr = _safe_float(r.get("correct_total"))
                err = _safe_float(r.get("errors_total"))
                if corr is not None and err is not None and (corr + err) > 0:
                    acc = corr / (corr + err)
                elif corr is not None:
                    acc = corr / 18.0
                else:
                    acc = None
                f_pos = _safe_float(r.get("false-pos") or r.get("false-go")) or 0.0
                f_neg = _safe_float(r.get("false-neg") or r.get("false-no_go")) or 0.0
                key_p = f"{task}_{btype}"
                if acc is not None:
                    bkt["beh"][f"{key_p}_acc"].append(acc)
                    bkt["beh"][f"{key_p}_fp_rate"].append(f_pos / 18.0)
                    bkt["beh"][f"{key_p}_fn_rate"].append(f_neg / 18.0)
                if rt is not None:
                    bkt["beh"][f"{key_p}_rt"].append(rt)

            # 2. Design matrix for this run
            c_on = np.zeros_like(t_hr)
            c_mod = np.zeros_like(t_hr)
            is_sel = "Sel" in task
            for r in erows:
                on = float(r["onset"])
                dur = float(r["duration"])
                m = (t_hr >= on) & (t_hr < on + dur)
                c_on[m] = 1.0
                btype = r.get("block_type_performed", r.get("block_type_intended", "")).strip()
                if is_sel:
                    c_mod[m] = 1.0 if btype == "array" else -1.0
                else:
                    c_mod[m] = 1.0 if btype == "no-go" else -1.0
            x_on = np.convolve(c_on, hrf)[: len(t_hr)][:: int(round(tr_s / dt_hrf))]
            x_mod = np.convolve(c_mod, hrf)[: len(t_hr)][:: int(round(tr_s / dt_hrf))]
            X_run = np.column_stack([x_on, x_mod])

            # 3. Preproc FC
            fc_nii = os.path.join(
                conn_dir, f"{sid}/func/{sid}_task-{task}_acq-{acq}_atlas-schaefer10017n_desc-preproc_measure-correlation_standardize-false_connectivity.nii.gz"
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
                    bkt["fc_by_task"][task].append(fc_sym)
                    eigs = np.sort(np.maximum(np.linalg.eigvalsh(fc_sym), 0.0))[::-1]
                    esum = float(np.sum(eigs)) + 1e-12
                    p = eigs / esum
                    p_pos = p[p > 1e-12]
                    bkt["effr_all"].append(float(np.exp(-np.sum(p_pos * np.log(p_pos)))))
                    bkt["r1_all"].append(float(eigs[0] / esum))

            # 4. Preproc timeseries (only unscrubbed exact 156 vols)
            pre_nii = os.path.join(
                ts_pre_dir, f"{sid}/func/{sid}_task-{task}_acq-{acq}_atlas-schaefer10017n_desc-preproc_timeseries.nii.gz"
            )
            pre_json = pre_nii[:-7] + ".json"
            if os.path.exists(pre_nii) and os.path.exists(pre_json):
                with open(pre_json, "r", encoding="utf-8") as jf:
                    pm = json.load(jf)
                if pm.get("NVolumesRemoved", 999) == 0:
                    ts_p = read_nii_gz(pre_nii)
                    if ts_p.shape == (100, n_vols) and not np.isnan(ts_p).any():
                        ts_p = zscore_rows(ts_p)
                        bkt["n_runs_preproc_clean"] += 1
                        bkt["ts_preproc_by_task"][task].append(ts_p)
                        betas_p = _glm_betas(ts_p, X_run, F_mat=F_pre)
                        if is_sel:
                            bkt["glm_arr_minus_sng_preproc"].append(betas_p[:, 1])
                        else:
                            bkt["glm_nogo_minus_go_preproc"].append(betas_p[:, 1])
                        if task.startswith("Feat"):
                            bkt["glm_task_feat_preproc"].append(betas_p[:, 0])
                        else:
                            bkt["glm_task_conj_preproc"].append(betas_p[:, 0])

            # 5. Quasiraw timeseries (clean low-motion frac_fd <= 0.05) + matched 0.0039 Hz DCT filter
            qr_nii = os.path.join(
                ts_qraw_dir, f"{sid}/func/{sid}_task-{task}_acq-{acq}_atlas-schaefer10017n_timeseries.nii.gz"
            )
            if os.path.exists(qr_nii) and frac_fd <= 0.05:
                ts_q = read_nii_gz(qr_nii)
                if ts_q.shape == (100, n_vols) and not np.isnan(ts_q).any():
                    ts_q_f = zscore_rows(ts_q @ F_dct.T)
                    bkt["n_runs_quasiraw_clean"] += 1
                    bkt["ts_quasiraw_by_task"][task].append(ts_q_f)
                    betas_q = _glm_betas(ts_q_f, X_run, F_mat=F_dct)
                    if is_sel:
                        bkt["glm_arr_minus_sng_quasiraw"].append(betas_q[:, 1])
                    else:
                        bkt["glm_nogo_minus_go_quasiraw"].append(betas_q[:, 1])
                    if task.startswith("Feat"):
                        bkt["glm_task_feat_quasiraw"].append(betas_q[:, 0])
                    else:
                        bkt["glm_task_conj_quasiraw"].append(betas_q[:, 0])

    # Aggregate into clean JSON + NPZ arrays
    def _mean(lst):
        return np.mean(np.stack(lst, axis=0), axis=0).astype(np.float32) if lst else np.zeros((100,), np.float32)

    npz_dict: Dict[str, Any] = {
        "roi_labels_100": np.array(roi_labels or []),
        "tr_s": np.array(tr_s, dtype=np.float32),
        "n_vols": np.array(n_vols, dtype=np.int32),
        "F_dct": F_dct,
        "F_pre": F_pre,
    }
    summary: Dict[str, Any] = {"split": {"train_subs": sorted(train_subs), "test_subs": sorted(test_subs), "adhd_subs": sorted(adhd_subs)}, "cohorts": {}}

    for cname, bkt in buckets.items():
        beh_sum = {}
        for k, vals in sorted(bkt["beh"].items()):
            beh_sum[k] = {"mean": float(np.mean(vals)), "sem": float(np.std(vals) / np.sqrt(max(1, len(vals)))), "n": len(vals)}

        fc_mean = np.mean(np.stack(bkt["fc_all"], axis=0), axis=0).astype(np.float32)
        npz_dict[f"{cname}_fc_mean"] = fc_mean
        for t in tasks_order:
            if bkt["fc_by_task"][t]:
                npz_dict[f"{cname}_fc_{t}"] = np.mean(np.stack(bkt["fc_by_task"][t], axis=0), axis=0).astype(np.float32)
            if bkt["ts_quasiraw_by_task"][t]:
                npz_dict[f"{cname}_ts_quasiraw_{t}"] = np.mean(np.stack(bkt["ts_quasiraw_by_task"][t], axis=0), axis=0).astype(np.float32)
            if bkt["ts_preproc_by_task"][t]:
                npz_dict[f"{cname}_ts_preproc_{t}"] = np.mean(np.stack(bkt["ts_preproc_by_task"][t], axis=0), axis=0).astype(np.float32)

        for key in (
            "glm_arr_minus_sng_quasiraw",
            "glm_arr_minus_sng_preproc",
            "glm_nogo_minus_go_quasiraw",
            "glm_nogo_minus_go_preproc",
        ):
            npz_dict[f"{cname}_{key}"] = _mean(bkt[key])

        npz_dict[f"{cname}_glm_conj_minus_feat_quasiraw"] = (_mean(bkt["glm_task_conj_quasiraw"]) - _mean(bkt["glm_task_feat_quasiraw"])).astype(np.float32)
        npz_dict[f"{cname}_glm_conj_minus_feat_preproc"] = (_mean(bkt["glm_task_conj_preproc"]) - _mean(bkt["glm_task_feat_preproc"])).astype(np.float32)

        summary["cohorts"][cname] = {
            "n_runs_total": bkt["n_runs_total"],
            "n_runs_preproc_clean": bkt["n_runs_preproc_clean"],
            "n_runs_quasiraw_clean": bkt["n_runs_quasiraw_clean"],
            "n_fc": len(bkt["fc_all"]),
            "r1_frac_mean": float(np.mean(bkt["r1_all"])),
            "eff_rank_mean": float(np.mean(bkt["effr_all"])),
            "behavior": beh_sum,
        }

    # Train -> Held-Out Test Empirical Noise Ceilings
    tri = np.triu_indices(100, k=1)
    ceilings = {
        "fc_pearson_r": float(np.corrcoef(npz_dict["train_fc_mean"][tri], npz_dict["test_fc_mean"][tri])[0, 1]),
        "arr_minus_sng_quasiraw_r": float(np.corrcoef(npz_dict["train_glm_arr_minus_sng_quasiraw"], npz_dict["test_glm_arr_minus_sng_quasiraw"])[0, 1]),
        "arr_minus_sng_preproc_r": float(np.corrcoef(npz_dict["train_glm_arr_minus_sng_preproc"], npz_dict["test_glm_arr_minus_sng_preproc"])[0, 1]),
        "nogo_minus_go_quasiraw_r": float(np.corrcoef(npz_dict["train_glm_nogo_minus_go_quasiraw"], npz_dict["test_glm_nogo_minus_go_quasiraw"])[0, 1]),
        "nogo_minus_go_preproc_r": float(np.corrcoef(npz_dict["train_glm_nogo_minus_go_preproc"], npz_dict["test_glm_nogo_minus_go_preproc"])[0, 1]),
        "conj_minus_feat_quasiraw_r": float(np.corrcoef(npz_dict["train_glm_conj_minus_feat_quasiraw"], npz_dict["test_glm_conj_minus_feat_quasiraw"])[0, 1]),
        "conj_minus_feat_preproc_r": float(np.corrcoef(npz_dict["train_glm_conj_minus_feat_preproc"], npz_dict["test_glm_conj_minus_feat_preproc"])[0, 1]),
    }
    summary["noise_ceilings_train_vs_test"] = ceilings
    print("  ds003500 Train vs Held-Out Test Ceilings:", json.dumps(ceilings, indent=2), flush=True)

    np.savez_compressed(os.path.join(ROOT, "ds003500_targets.npz"), **npz_dict)
    with open(os.path.join(ROOT, "ds003500_targets_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def build_ds000119_targets(qc_map: Dict[Tuple[str, str, str, str], Dict[str, str]]) -> None:
    print("\n=== Building ds000119 empirical target bundle ===", flush=True)
    ds = "ds000119"
    ds_dir = os.path.join(TOP5_DIR, ds)
    ev_dir = os.path.join(ds_dir, "bids_events_all")

    # 1. Participants with swapped age/sex column guard
    sub_age: Dict[str, float] = {}
    with open(os.path.join(ev_dir, "participants.tsv"), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            sid = r["participant_id"].strip()
            a1 = _safe_float(r.get("age"))
            a2 = _safe_float(r.get("sex"))
            sub_age[sid] = a1 if a1 is not None else (a2 if a2 is not None else 15.0)

    def age_bin(sid: str) -> str:
        a = sub_age.get(sid, 15.0)
        return "child" if a < 13.0 else ("adolescent" if a < 18.0 else "adult")

    # Stratified 70/30 split across age bins
    rng = np.random.default_rng(2026)
    train_subs, test_subs = set(), set()
    for ab in ("child", "adolescent", "adult"):
        grp = np.array(sorted(s for s in sub_age if age_bin(s) == ab))
        rng.shuffle(grp)
        ntr = int(round(0.7 * len(grp)))
        train_subs.update(grp[:ntr].tolist())
        test_subs.update(grp[ntr:].tolist())
    print(f"  ds000119 subjects={len(sub_age)} -> Train={len(train_subs)}, Test={len(test_subs)}")

    tr_s = 1.5
    n_vols = 244
    dt_hrf = 0.25
    t_hr = np.arange(0.0, n_vols * tr_s, dt_hrf)
    hrf = spm_hrf(dt_hrf)
    F_dct = make_dct_filter_matrix(n_vols, tr_s, hp_hz=0.0039)
    F_pre = make_dct_filter_matrix(n_vols, tr_s, hp_hz=0.01)

    roi_labels: Optional[List[str]] = None
    # Note: pos codes {'7': left far, '108': left mid, '214': left near, '426': right near, '532': right mid, '633': right far}
    left_codes = {"7", "108", "214"}

    def init_bkt():
        return {
            "beh": defaultdict(list),
            "fc_all": [],
            "r1_all": [],
            "effr_all": [],
            "glm_task_minus_fix_preproc": [],
            "glm_anti_minus_vgs_preproc": [],
            "glm_task_minus_fix_quasiraw": [],
            "glm_anti_minus_vgs_quasiraw": [],
            "ts_preproc_av": [],
            "ts_preproc_va": [],
            "ts_quasiraw_av": [],
            "ts_quasiraw_va": [],
            "n_runs_total": 0,
            "n_runs_preproc_clean": 0,
            "n_runs_quasiraw_clean": 0,
        }

    cohorts = {"train": init_bkt(), "test": init_bkt(), "child": init_bkt(), "adolescent": init_bkt(), "adult": init_bkt()}
    conn_dir = os.path.join(ds_dir, "connectivity_schaefer10017n")
    ts_pre_dir = os.path.join(ds_dir, "timeseries_preproc_schaefer10017n")
    ts_qraw_dir = os.path.join(ds_dir, "timeseries_quasiraw_schaefer10017n")

    for sid in sorted(sub_age):
        c_main = "train" if sid in train_subs else "test"
        c_age = age_bin(sid)
        for run_idx in range(1, 7):
            rstr = f"run-0{run_idx}"
            ev_path = os.path.join(ev_dir, f"{sid}_task-visualguidedsaccade_{rstr}_events.tsv")
            if not os.path.exists(ev_path):
                continue
            qc_row = qc_map.get((ds, sid, "visualguidedsaccade", f"run={run_idx}_acq=none"), {})
            frac_fd = _safe_float(qc_row.get("frac_fd_above_threshold"))
            frac_fd = 0.0 if frac_fd is None else frac_fd

            with open(ev_path, "r", encoding="utf-8") as ef:
                erows = list(csv.DictReader(ef, delimiter="\t"))
            if not erows:
                continue
            run_type = erows[0].get("run_type", "")
            is_av = run_type.endswith("AV")

            # Design regressors (ANTI vs VGS over full cue+target trial windows)
            c_anti = np.zeros_like(t_hr)
            c_vgs = np.zeros_like(t_hr)
            for r in erows:
                on = float(r["onset"])
                dur = float(r["duration"])
                m = (t_hr >= on) & (t_hr < on + dur)
                tt = r["trial_type"].strip()
                if "ANTI" in tt:
                    c_anti[m] = 1.0
                elif "VGS" in tt:
                    c_vgs[m] = 1.0
                if tt in ("ANTITARG", "VGSTARG"):
                    cond = "ANTI" if tt == "ANTITARG" else "VGS"
                    stxt = r.get("score_txt", "").strip()
                    lat = _safe_float(r.get("latency"))
                    hemi = "L" if r.get("cue_position", "").strip() in left_codes else "R"
                    if stxt in ("CORRECT", "ERROR_CORRECTED", "INCORRECT"):
                        is_corr = 1.0 if stxt == "CORRECT" else 0.0
                        is_ec = 1.0 if stxt == "ERROR_CORRECTED" else 0.0
                        is_inc = 1.0 if stxt == "INCORRECT" else 0.0
                        for cname in (c_main, c_age):
                            cohorts[cname]["beh"][f"{cond}_correct"].append(is_corr)
                            cohorts[cname]["beh"][f"{cond}_err_corrected"].append(is_ec)
                            cohorts[cname]["beh"][f"{cond}_incorrect"].append(is_inc)
                            cohorts[cname]["beh"][f"{cond}_{hemi}_correct"].append(is_corr)
                            if lat is not None and lat > 0.08:
                                cohorts[cname]["beh"][f"{cond}_latency"].append(lat)
                                cohorts[cname]["beh"][f"{cond}_{hemi}_latency"].append(lat)

            step = int(round(tr_s / dt_hrf))
            x_anti = np.convolve(c_anti, hrf)[: len(t_hr)][::step]
            x_vgs = np.convolve(c_vgs, hrf)[: len(t_hr)][::step]
            X_run = np.column_stack([0.5 * (x_anti + x_vgs), x_anti - x_vgs])

            fc_nii = os.path.join(
                conn_dir, f"{sid}/func/{sid}_task-visualguidedsaccade_{rstr}_atlas-schaefer10017n_desc-preproc_measure-correlation_standardize-false_connectivity.nii.gz"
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
                    for cname in (c_main, c_age):
                        cohorts[cname]["fc_all"].append(fc_sym)
                        cohorts[cname]["effr_all"].append(effr)
                        cohorts[cname]["r1_all"].append(r1f)

            for cname in (c_main, c_age):
                cohorts[cname]["n_runs_total"] += 1

            pre_nii = os.path.join(
                ts_pre_dir, f"{sid}/func/{sid}_task-visualguidedsaccade_{rstr}_atlas-schaefer10017n_desc-preproc_timeseries.nii.gz"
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
                        for cname in (c_main, c_age):
                            cohorts[cname]["n_runs_preproc_clean"] += 1
                            cohorts[cname]["glm_task_minus_fix_preproc"].append(betas_p[:, 0])
                            cohorts[cname]["glm_anti_minus_vgs_preproc"].append(betas_p[:, 1])
                            if is_av:
                                cohorts[cname]["ts_preproc_av"].append(ts_p)
                            else:
                                cohorts[cname]["ts_preproc_va"].append(ts_p)

            qr_nii = os.path.join(
                ts_qraw_dir, f"{sid}/func/{sid}_task-visualguidedsaccade_{rstr}_atlas-schaefer10017n_timeseries.nii.gz"
            )
            if os.path.exists(qr_nii) and frac_fd <= 0.05:
                ts_q = read_nii_gz(qr_nii)
                if ts_q.shape == (100, n_vols) and not np.isnan(ts_q).any():
                    ts_q_f = zscore_rows(ts_q @ F_dct.T)
                    betas_q = _glm_betas(ts_q_f, X_run, F_mat=F_dct)
                    for cname in (c_main, c_age):
                        cohorts[cname]["n_runs_quasiraw_clean"] += 1
                        cohorts[cname]["glm_task_minus_fix_quasiraw"].append(betas_q[:, 0])
                        cohorts[cname]["glm_anti_minus_vgs_quasiraw"].append(betas_q[:, 1])
                        if is_av:
                            cohorts[cname]["ts_quasiraw_av"].append(ts_q_f)
                        else:
                            cohorts[cname]["ts_quasiraw_va"].append(ts_q_f)

    def _mean(lst):
        return np.mean(np.stack(lst, axis=0), axis=0).astype(np.float32) if lst else np.zeros((100,), np.float32)

    npz_dict: Dict[str, Any] = {
        "roi_labels_100": np.array(roi_labels or []),
        "tr_s": np.array(tr_s, dtype=np.float32),
        "n_vols": np.array(n_vols, dtype=np.int32),
        "F_dct": F_dct,
        "F_pre": F_pre,
    }
    summary: Dict[str, Any] = {"split": {"train_subs": sorted(train_subs), "test_subs": sorted(test_subs)}, "cohorts": {}}

    for cname, bkt in cohorts.items():
        beh_sum = {}
        for k, vals in sorted(bkt["beh"].items()):
            beh_sum[k] = {"mean": float(np.mean(vals)), "sem": float(np.std(vals) / np.sqrt(max(1, len(vals)))), "n": len(vals)}
        npz_dict[f"{cname}_fc_mean"] = np.mean(np.stack(bkt["fc_all"], axis=0), axis=0).astype(np.float32)
        for key in (
            "glm_task_minus_fix_preproc",
            "glm_anti_minus_vgs_preproc",
            "glm_task_minus_fix_quasiraw",
            "glm_anti_minus_vgs_quasiraw",
        ):
            npz_dict[f"{cname}_{key}"] = _mean(bkt[key])
        for ts_key in ("ts_preproc_av", "ts_preproc_va", "ts_quasiraw_av", "ts_quasiraw_va"):
            if bkt[ts_key]:
                npz_dict[f"{cname}_{ts_key}"] = np.mean(np.stack(bkt[ts_key], axis=0), axis=0).astype(np.float32)

        summary["cohorts"][cname] = {
            "n_runs_total": bkt["n_runs_total"],
            "n_runs_preproc_clean": bkt["n_runs_preproc_clean"],
            "n_runs_quasiraw_clean": bkt["n_runs_quasiraw_clean"],
            "n_fc": len(bkt["fc_all"]),
            "r1_frac_mean": float(np.mean(bkt["r1_all"])),
            "eff_rank_mean": float(np.mean(bkt["effr_all"])),
            "behavior": beh_sum,
        }

    tri = np.triu_indices(100, k=1)
    ceilings = {
        "fc_pearson_r": float(np.corrcoef(npz_dict["train_fc_mean"][tri], npz_dict["test_fc_mean"][tri])[0, 1]),
        "task_minus_fix_preproc_r": float(np.corrcoef(npz_dict["train_glm_task_minus_fix_preproc"], npz_dict["test_glm_task_minus_fix_preproc"])[0, 1]),
        "task_minus_fix_quasiraw_r": float(np.corrcoef(npz_dict["train_glm_task_minus_fix_quasiraw"], npz_dict["test_glm_task_minus_fix_quasiraw"])[0, 1]),
        "anti_minus_vgs_preproc_r": float(np.corrcoef(npz_dict["train_glm_anti_minus_vgs_preproc"], npz_dict["test_glm_anti_minus_vgs_preproc"])[0, 1]),
        "anti_minus_vgs_quasiraw_r": float(np.corrcoef(npz_dict["train_glm_anti_minus_vgs_quasiraw"], npz_dict["test_glm_anti_minus_vgs_quasiraw"])[0, 1]),
    }
    summary["noise_ceilings_train_vs_test"] = ceilings
    print("  ds000119 Train vs Held-Out Test Ceilings (preproc 0.01Hz vs quasiraw DCT):", json.dumps(ceilings, indent=2), flush=True)

    np.savez_compressed(os.path.join(ROOT, "ds000119_targets.npz"), **npz_dict)
    with open(os.path.join(ROOT, "ds000119_targets_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main() -> None:
    stream_timeseries_full("preproc")
    stream_timeseries_full("quasiraw")
    download_s3_events_and_stimuli()
    qc_map = load_qc_index()
    build_ds003500_targets(qc_map)
    build_ds000119_targets(qc_map)


if __name__ == "__main__":
    main()
