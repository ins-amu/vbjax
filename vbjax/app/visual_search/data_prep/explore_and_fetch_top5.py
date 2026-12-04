#!/usr/bin/env python3
"""Explore cbarbano/open-fmind and fetch metadata + empirical samples for top 5 visual-attention/search datasets.

Stores everything under /mnt/tngark/open_fmind/:
  - metadata/: global Open-fMIND README, atlases.tsv, task_type_mapping.tsv, LICENSES.tsv, qc.tsv,
               dataset_descriptions.json, preproc_{timeseries,connectivity}.parquet
  - top5_tasks/<ds_id>/:
      * connectivity_schaefer10017n/: ALL matching preproc Schaefer-100 (17 networks) FC matrices (.nii.gz + .json)
      * timeseries_schaefer10017n/: up to 8 sample preproc Schaefer-100 BOLD timeseries (.nii.gz + .json)
      * bids_events/: dataset_description.json, participants.tsv, task-*_bold.json, and sample *_events.tsv from OpenNeuro S3
  - top5_summary.json: empirical motion QC, TR/n_volumes, and FC eigenmode spectrum (r1_frac, eff_rank)
"""

import csv
import gzip
import io
import json
import os
import struct
import tarfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

HF_BASE = "https://huggingface.co/datasets/cbarbano/open-fmind/resolve/main"
S3_BASE = "https://s3.amazonaws.com/openneuro.org"
ROOT = os.environ.get("OPEN_FMIND_ROOT", "/mnt/tngark/open_fmind")
META_DIR = os.path.join(ROOT, "metadata")
TOP5_DIR = os.path.join(ROOT, "top5_tasks")

# Top 5 ranked candidates + companions (+ multimodal EEG-fMRI ds000116)
TARGET_DATASETS = [
    "ds003500",  # Rank 1: Feature vs Conjunction Selective Attention & Inhibition (N=1 vs N=9 3x3)
    "ds000119",  # Rank 2a: Visually Guided Pro-Saccade / Anti-Saccade
    "ds000121",  # Rank 2b: Incentive Anti-Saccade (companion)
    "ds001634",  # Rank 3a: Cued 4x4 Visual Working Memory (Encode -> 10s Maintain -> Probe)
    "ds001635",  # Rank 3b: Visual Working Memory Study 2 (companion)
    "ds001715",  # Rank 4: Evidence Accumulation for Attention vs Action Selection (dts)
    "ds001907",  # Rank 5: Attention Network Test (ANT: Alerting, Spatial Orienting, Flanker)
    "ds000116",  # Multimodal bonus: Simultaneous EEG-fMRI Visual Oddball
]
TARGET_SET = set(TARGET_DATASETS)


def read_nii_gz(path: str) -> np.ndarray:
    """Pure-NumPy NIfTI-1 .nii.gz reader (no nibabel dependency)."""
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
    return arr.reshape(shape, order="F").copy()


def download_file(url: str, dst: str, force: bool = False) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if (not force) and os.path.exists(dst) and os.path.getsize(dst) > 0:
        return
    tmp = dst + ".tmp"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dst)


def fetch_global_metadata() -> None:
    print("=== Step A: Fetching global Open-fMIND metadata & indices ===")
    files = [
        ("README.md", "README.md"),
        ("atlases.tsv", "atlases.tsv"),
        ("task_type_mapping.tsv", "task_type_mapping.tsv"),
        ("LICENSES.tsv", "LICENSES.tsv"),
        ("qc.tsv", "qc.tsv"),
        ("quasiraw/timeseries/dataset_descriptions.json", "dataset_descriptions.json"),
        ("index/preproc_timeseries.parquet", "preproc_timeseries.parquet"),
        ("index/preproc_connectivity.parquet", "preproc_connectivity.parquet"),
    ]
    for remote, local in files:
        dst = os.path.join(META_DIR, local)
        t0 = time.time()
        existed = os.path.exists(dst) and os.path.getsize(dst) > 0
        download_file(f"{HF_BASE}/{remote}", dst)
        sz = os.path.getsize(dst)
        tag = "cached" if existed else f"fetched in {time.time() - t0:.1f}s"
        print(f"  {local:<30} {sz/1e6:7.2f} MB ({tag})")


def stream_extract_targets(
    rel_tar_path: str,
    subdir_name: str,
    max_runs_per_ds: Optional[int] = None,
    measure_filter: Optional[str] = "measure-correlation_standardize-false",
) -> Dict[str, int]:
    """Stream WebDataset tar over HTTP and extract matching dataset entries into TOP5_DIR."""
    url = f"{HF_BASE}/{rel_tar_path}"
    print(f"\n=== Streaming {rel_tar_path} ===")
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "vbjax-open-fmind-explorer/1.0"})
    extracted_counts: Dict[str, int] = defaultdict(int)
    seen_runs_per_ds: Dict[str, set] = defaultdict(set)
    skipped_measure = 0
    total_members = 0

    with urllib.request.urlopen(req, timeout=300) as resp:
        with tarfile.open(fileobj=resp, mode="r|") as tf:
            for member in tf:
                total_members += 1
                if not member.isfile():
                    continue
                name = member.name.lstrip("./")
                ds = name.split("/", 1)[0]
                if ds not in TARGET_SET:
                    continue
                if measure_filter is not None and (measure_filter not in name):
                    skipped_measure += 1
                    continue

                stem = name.rsplit(".", 1)[0]
                if stem.endswith(".nii"):
                    stem = stem[:-4]

                if max_runs_per_ds is not None:
                    if stem not in seen_runs_per_ds[ds] and len(seen_runs_per_ds[ds]) >= max_runs_per_ds:
                        continue
                seen_runs_per_ds[ds].add(stem)

                rel_after_ds = name.split("/", 1)[1] if "/" in name else os.path.basename(name)
                out_path = os.path.join(TOP5_DIR, ds, subdir_name, rel_after_ds)
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                src_f = tf.extractfile(member)
                if src_f is not None:
                    data = src_f.read()
                    tmp = out_path + ".tmp"
                    with open(tmp, "wb") as out_f:
                        out_f.write(data)
                    os.replace(tmp, out_path)
                    extracted_counts[ds] += 1

    dt = time.time() - t0
    print(f"  Streamed {total_members} tar members in {dt:.1f}s (skipped measure={skipped_measure})")
    for ds in TARGET_DATASETS:
        print(f"    {ds}: {len(seen_runs_per_ds[ds])} runs ({extracted_counts[ds]} files)")
    return dict(extracted_counts)


def fetch_openneuro_events_and_meta() -> Dict[str, Any]:
    """Fetch BIDS root metadata + up to 3 sample *_events.tsv per dataset from OpenNeuro S3."""
    print("\n=== Step D: Fetching OpenNeuro S3 task JSONs, participants, & sample events.tsv ===")
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    bids_info: Dict[str, Any] = {}
    for ds in TARGET_DATASETS:
        ev_dir = os.path.join(TOP5_DIR, ds, "bids_events")
        os.makedirs(ev_dir, exist_ok=True)

        # 1. Root files (delimiter=/)
        root_keys: List[str] = []
        try:
            with urllib.request.urlopen(f"{S3_BASE}?prefix={ds}/&delimiter=/&max-keys=100", timeout=20) as r:
                root = ET.fromstring(r.read())
                root_keys = [el.text for el in root.findall(".//s3:Key", ns)]
        except Exception as e:
            print(f"  {ds} root list error: {e}")

        downloaded_root = []
        for rk in root_keys:
            bn = os.path.basename(rk)
            if bn in ("dataset_description.json", "participants.tsv", "participants.json", "README") or (
                bn.startswith("task-") and bn.endswith("_bold.json")
            ):
                dst = os.path.join(ev_dir, bn)
                try:
                    download_file(f"{S3_BASE}/{rk}", dst)
                    downloaded_root.append(bn)
                except Exception as e:
                    print(f"    warn {rk}: {e}")

        # 2. Sample subject events.tsv + task JSONs inside sub-*/
        sample_events = []
        try:
            with urllib.request.urlopen(f"{S3_BASE}?prefix={ds}/sub-&max-keys=80", timeout=20) as r:
                root = ET.fromstring(r.read())
                sub_keys = [el.text for el in root.findall(".//s3:Key", ns)]
            ev_keys = [k for k in sub_keys if k.endswith("_events.tsv")]
            # Pick diverse tasks up to 6 files
            seen_tasks = set()
            chosen = []
            for k in ev_keys:
                bn = os.path.basename(k)
                parts = [p for p in bn.split("_") if p.startswith("task-")]
                tname = parts[0] if parts else "unknown"
                if tname not in seen_tasks or len(chosen) < 3:
                    chosen.append(k)
                    seen_tasks.add(tname)
                if len(chosen) >= 6:
                    break
            for k in chosen:
                dst = os.path.join(ev_dir, os.path.basename(k))
                download_file(f"{S3_BASE}/{k}", dst)
                sample_events.append(os.path.basename(k))
        except Exception as e:
            print(f"  {ds} sub- events list error: {e}")

        bids_info[ds] = {"root_files": downloaded_root, "sample_events": sample_events}
        print(f"  {ds}: root={downloaded_root} | events={sample_events}")
    return bids_info


def compute_empirical_summary(bids_info: Dict[str, Any]) -> Dict[str, Any]:
    """Compute motion QC, TR, n_volumes, FC eigenmode metrics (r1_frac, eff_rank) across TOP5_DIR."""
    print("\n=== Step E: Computing empirical QC + Schaefer-100 (17-network) FC & BOLD summary ===")
    qc_by_ds: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    with open(os.path.join(META_DIR, "qc.tsv"), "r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            ds = row["dataset_id"]
            if ds in TARGET_SET:
                qc_by_ds[ds].append(row)

    lic_by_ds: Dict[str, Dict[str, str]] = {}
    with open(os.path.join(META_DIR, "LICENSES.tsv"), "r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["dataset"] in TARGET_SET:
                lic_by_ds[row["dataset"]] = row

    ttm_by_ds: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with open(os.path.join(META_DIR, "task_type_mapping.tsv"), "r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["dataset"] in TARGET_SET:
                ttm_by_ds[row["dataset"]].append({"task": row["task"], "n_runs": int(row["n_runs"]), "task_type": row["task_type"]})

    summary: Dict[str, Any] = {}
    for ds in TARGET_DATASETS:
        qc_rows = qc_by_ds[ds]
        subs = sorted({r["subject_id"] for r in qc_rows})
        mean_fds = [float(r["mean_fd"]) for r in qc_rows if r.get("mean_fd", "") not in ("", "n/a", "nan")]
        n_vols = [int(float(r["n_volumes"])) for r in qc_rows if r.get("n_volumes", "") not in ("", "n/a", "nan")]

        # Scan extracted connectivity matrices
        conn_root = os.path.join(TOP5_DIR, ds, "connectivity_schaefer10017n")
        task_fc_stats: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        n_conn_files = 0
        trs: List[float] = []
        if os.path.exists(conn_root):
            for dirpath, _, fns in os.walk(conn_root):
                for fn in sorted(fns):
                    if not fn.endswith(".nii.gz"):
                        continue
                    n_conn_files += 1
                    nii_path = os.path.join(dirpath, fn)
                    json_path = nii_path[:-7] + ".json"
                    tname = "unknown"
                    for part in fn.split("_"):
                        if part.startswith("task-"):
                            tname = part[5:]
                    if os.path.exists(json_path):
                        try:
                            with open(json_path, "r", encoding="utf-8") as jf:
                                meta = json.load(jf)
                            tr = meta.get("RepetitionTime")
                            if tr is not None:
                                trs.append(float(tr))
                        except Exception:
                            pass
                    mat = read_nii_gz(nii_path).squeeze()
                    if mat.ndim == 2 and mat.shape[0] == mat.shape[1] and not np.isnan(mat).any():
                        mat_sym = 0.5 * (mat + mat.T)
                        eigs = np.sort(np.maximum(np.linalg.eigvalsh(mat_sym), 0.0))[::-1]
                        eig_sum = float(np.sum(eigs)) + 1e-12
                        p_eig = eigs / eig_sum
                        p_pos = p_eig[p_eig > 1e-12]
                        eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
                        r1_frac = float(eigs[0] / eig_sum)
                        mean_abs_off = float(np.mean(np.abs(mat_sym - np.diag(np.diag(mat_sym)))))
                        task_fc_stats[tname]["eff_rank"].append(eff_rank)
                        task_fc_stats[tname]["r1_frac"].append(r1_frac)
                        task_fc_stats[tname]["mean_abs_fc"].append(mean_abs_off)

        # Scan extracted BOLD timeseries samples
        ts_root = os.path.join(TOP5_DIR, ds, "timeseries_schaefer10017n")
        ts_samples = []
        if os.path.exists(ts_root):
            for dirpath, _, fns in os.walk(ts_root):
                for fn in sorted(fns):
                    if not fn.endswith(".nii.gz"):
                        continue
                    p = os.path.join(dirpath, fn)
                    arr = read_nii_gz(p).squeeze()
                    ts_samples.append({
                        "file": fn,
                        "shape": list(arr.shape),
                        "std_mean": float(np.mean(np.std(arr, axis=-1))) if arr.ndim == 2 else 0.0,
                    })

        per_task_summary = {}
        all_eff, all_r1 = [], []
        for tname, d in sorted(task_fc_stats.items()):
            all_eff.extend(d["eff_rank"])
            all_r1.extend(d["r1_frac"])
            per_task_summary[tname] = {
                "n_fc_matrices": len(d["eff_rank"]),
                "eff_rank_mean": float(np.mean(d["eff_rank"])),
                "eff_rank_std": float(np.std(d["eff_rank"])),
                "r1_frac_mean": float(np.mean(d["r1_frac"])),
                "r1_frac_std": float(np.std(d["r1_frac"])),
                "mean_abs_fc": float(np.mean(d["mean_abs_fc"])),
            }

        lic = lic_by_ds.get(ds, {})
        summary[ds] = {
            "name": lic.get("name", ""),
            "license": lic.get("license_norm", ""),
            "doi": lic.get("doi", ""),
            "in_preproc": lic.get("in_preproc", ""),
            "n_qc_runs": len(qc_rows),
            "n_subjects": len(subs),
            "median_n_volumes": float(np.median(n_vols)) if n_vols else None,
            "min_max_volumes": [int(min(n_vols)), int(max(n_vols))] if n_vols else None,
            "mean_fd_median": float(np.median(mean_fds)) if mean_fds else None,
            "tr_unique_s": sorted({round(x, 4) for x in trs}),
            "tasks_catalog": ttm_by_ds[ds],
            "n_conn_schaefer10017n_corr": n_conn_files,
            "fc_eff_rank_overall_mean": float(np.mean(all_eff)) if all_eff else None,
            "fc_r1_frac_overall_mean": float(np.mean(all_r1)) if all_r1 else None,
            "fc_by_task": per_task_summary,
            "timeseries_samples_extracted": ts_samples,
            "bids_events_downloaded": bids_info.get(ds, {}),
        }
        print(
            f"  [{ds}] subs={len(subs):3d} qc_runs={len(qc_rows):3d} TR={summary[ds]['tr_unique_s']} "
            f"med_vols={summary[ds]['median_n_volumes']} FC_mats={n_conn_files:3d} "
            f"r1={summary[ds]['fc_r1_frac_overall_mean']} effR={summary[ds]['fc_eff_rank_overall_mean']}"
        )

    out_json = os.path.join(ROOT, "top5_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved empirical summary -> {out_json}")
    return summary


def main() -> None:
    os.makedirs(META_DIR, exist_ok=True)
    os.makedirs(TOP5_DIR, exist_ok=True)
    fetch_global_metadata()

    # Stream ALL preproc Schaefer-100 (17 networks) Pearson correlation connectivity matrices for target datasets
    stream_extract_targets(
        "preproc/connectivity/atlas-schaefer10017n/task/shard-0000.tar",
        subdir_name="connectivity_schaefer10017n",
        max_runs_per_ds=None,
        measure_filter="measure-correlation_standardize-false",
    )

    # Stream sample preproc Schaefer-100 BOLD timeseries (up to 6 runs per target dataset) across both shards
    for shard in (
        "preproc/timeseries/atlas-schaefer10017n/task/shard-0000.tar",
        "preproc/timeseries/atlas-schaefer10017n/task/shard-0001.tar",
    ):
        stream_extract_targets(
            shard,
            subdir_name="timeseries_schaefer10017n",
            max_runs_per_ds=6,
            measure_filter=None,
        )

    bids_info = fetch_openneuro_events_and_meta()
    compute_empirical_summary(bids_info)


if __name__ == "__main__":
    main()
