"""Gate 3 HRF-BOLD slow network routing, pulvinar hub, and endogenous noise suite.

Implements:
1. Canonical Stage 1B-locked Gate 3 configurations (`static_gain`, `hrf`,
   `late_300_500ms`, `region_rank=10`, `harmonic`, `freeze_conn_mult`,
   `tie_node_bias`, `tie_prec_beta`, `use_tribe_features=False`,
   `seeg_readout_mode="linear_y"`, `use_conj_coincidence=True`, clean `v3`
   OpenNeuro + `v4` sEEG stub with `w_seeg_speech=w_seeg_music=0`).
2. Exact evaluator rollout capture via `trainer.evaluate_multitask` + `_bold_from_trials`
   (never a second approximate evaluator).
3. Both Stage 1B apples-to-apples empirical-backbone FC/GLM metrics AND new
   zero-leakage scale-matched model-backbone / z-score-backbone residual FC metrics
   and residual FC scale diagnostics (`within_sim_diff_std`).
4. Deterministic winner selection between `hrf_full_pulv16` and
   `hrf_full_pulv16_endog`, structural controls (`Shuf-SC`, `Zero-SC` with exact
   mathematical characterization), `seed_paired_t_ci95` (`df=2`), and privacy checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sp_stats

import vbjax.app.multitask.trainer as tr
from vbjax.app.multitask.trainer import (
    MultiTaskTrainerConfig,
    evaluate_multitask,
    load_multitask_checkpoint,
    load_schaefer100_anatomy,
)

TASKS: Tuple[str, ...] = (
    "ds000116",
    "ds000148",
    "ds003500",
    "ds000030_stopsignal",
    "ds004302",
    "ds000030_taskswitch",
    "ds001715",
    "ds000030_bart",
    "ds000212",
)
PREFIX: Tuple[str, ...] = (
    "d116",
    "d148",
    "d3500",
    "d30",
    "d4302_hc",
    "d030sw",
    "dts",
    "bart",
    "d212",
)
EV_SEEDS: Tuple[int, ...] = (116, 148, 3500, 301, 4302, 303, 1715, 305, 212)
HELD_IDX: Tuple[int, ...] = (0, 5, 7)
SUP_IDX: Tuple[int, ...] = (1, 2, 3, 4, 6, 8)
UCLA_IDX: Tuple[int, ...] = (3, 5, 7)
GATE3_SEEDS: Tuple[int, ...] = (42, 43, 44)
HOLDOUT_TASKS: Tuple[str, ...] = ("ds000116", "ds000030_taskswitch", "ds000030_bart")

OPENNEURO_V3_SHA256 = "2f262b6ee084886e5393ac07227f899d7f35a777679f4e6c93d23598ada405ae"

GATE3_MAIN_ARMS: Dict[str, Dict[str, Any]] = {
    "hrf_static_conj_base": {
        "use_conj_coincidence": True,
        "nr_eps_lin": 0.0,
        "use_subspace_routing": False,
        "sustained_kv_mix": 0.0,
        "thal_rank": 0,
        "intrinsic_noise_std": 0.0,
    },
    "hrf_subspace_sustained": {
        "use_conj_coincidence": True,
        "nr_eps_lin": 0.12,
        "use_subspace_routing": True,
        "sustained_kv_mix": 0.20,
        "thal_rank": 0,
        "intrinsic_noise_std": 0.0,
    },
    "hrf_full_pulv16": {
        "use_conj_coincidence": True,
        "nr_eps_lin": 0.12,
        "use_subspace_routing": True,
        "sustained_kv_mix": 0.20,
        "thal_rank": 16,
        "intrinsic_noise_std": 0.0,
    },
    "hrf_full_pulv16_endog": {
        "use_conj_coincidence": True,
        "nr_eps_lin": 0.12,
        "use_subspace_routing": True,
        "sustained_kv_mix": 0.20,
        "thal_rank": 16,
        "intrinsic_noise_std": 0.05,
    },
}

ZERO_SC_MATHEMATICAL_BEHAVIOR = (
    "In trainer.py (apply_connectome_mode -> compute_connectome_harmonics -> init_unified_params), "
    "connectome_mode='zero' sets c_use=0 and l_use=0. Because max(|c_sym|) < 1e-8, "
    "compute_connectome_harmonics returns all-zero (N, R) eigenvectors, so with region_basis_mode='harmonic' "
    "(frozen zero region_embed), all lowrank cortical deltas contribute zero (count_trainable_params excludes "
    "all 327,840 lowrank deltas from active_total, collapsing cortical microcircuitry to spatially homogeneous "
    "tied parameters). Likewise, thal_basis=[const_col, harm_unit] reduces to [1/sqrt(N), 0, ..., 0], making "
    "the pulvinar broadcast (thal_rank=16) a rank-1 spatially uniform global scalar drive across all 100 parcels, "
    "while C_eff=0 zeroes all cortico-cortical coupling and cortical g_send/g_recv subspace routing."
)

PRIVACY_FORBIDDEN_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("subject_id", r"sub-[A-Za-z0-9]+"),
    ("home_path", r"/home/"),
    ("raw_mount_path", r"/mnt/"),
    ("private_manifest", r"ucla_split_manifest_local_only"),
    ("private_persub", r"ucla_persub_local_only"),
    ("identity_field", r"(?i)patient[_ -]?id"),
    ("institutional_identity", r"@lnn\."),
    ("credential_token", r'(?i)token["\s]*:'),
)


def sha256_file(path: Path | str) -> str:
    """Compute hex SHA-256 of a file without loading large files at once."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_gate3_config(
    arm_name: str,
    seed: int = 42,
    connectome_mode: str = "real",
) -> MultiTaskTrainerConfig:
    """Return Stage 1B-locked `MultiTaskTrainerConfig` for a Gate 3 arm."""
    if arm_name not in GATE3_MAIN_ARMS:
        raise ValueError(f"Unknown Gate 3 arm {arm_name!r}; expected one of {sorted(GATE3_MAIN_ARMS)}")
    if connectome_mode not in ("real", "shuffled", "zero"):
        raise ValueError(f"Unknown connectome_mode={connectome_mode!r}")
    arm_kw = GATE3_MAIN_ARMS[arm_name]
    return MultiTaskTrainerConfig(
        d_model=64,
        n_heads=8,
        d_k=16,
        dt_ms=25.0,
        v_c=3.0,
        coupling_g=0.85,
        tau_adapt_ms=150.0,
        use_error_port=True,
        precision_mode="static_gain",
        shared_kv_basis=True,
        tie_regions=True,
        region_rank=10,
        region_basis_mode="harmonic",
        basis_l2=1e-3,
        connectome_mode=connectome_mode,
        supervise_openneuro_brain=True,
        holdout_neural_tasks=HOLDOUT_TASKS,
        use_tribe_features=False,
        include_seeg_music=False,
        n_steps=400,
        lr_max=3.5e-3,
        lr_min=3.5e-3 * 0.1,
        warmup_steps=25,
        weight_decay=1e-4,
        clip_norm=1.5,
        matmul_precision="tensorfloat32",
        seed=int(seed),
        balanced_grad=True,
        w_116=1.0,
        w_148=1.0,
        w_3500=1.0,
        w_stopsignal=1.0,
        w_4302=1.0,
        w_taskswitch=1.0,
        w_dts=1.0,
        w_bart=1.0,
        w_212=1.0,
        w_seeg_speech=0.0,
        w_seeg_music=0.0,
        w_lex_pred=0.0,
        w_music_pred=0.0,
        dts_noise_std=0.85,
        batch_openneuro=12,
        batch_seeg=1,
        batch_4302=4,
        avh_epoch_steps=100,
        seeg_checkpoint_block=20,
        seeg_warmup_steps=20,
        eval_every=100,
        bold_mode="hrf",
        freeze_conn_mult=True,
        tie_node_bias=True,
        tie_prec_beta=True,
        supervise_d3500_conj_feat=False,
        seeg_readout_mode="linear_y",
        p300_window_mode="late_300_500ms",
        seeg_a1_lags=0,
        nr_eps_lin=float(arm_kw["nr_eps_lin"]),
        b_node_init=-0.35,
        thal_rank=int(arm_kw["thal_rank"]),
        thal_scale=0.35,
        use_conj_coincidence=bool(arm_kw["use_conj_coincidence"]),
        trainable_kv=False,
        temporal_basis_k=0,
        use_subspace_routing=bool(arm_kw["use_subspace_routing"]),
        sustained_kv_mix=float(arm_kw["sustained_kv_mix"]),
        intrinsic_noise_std=float(arm_kw["intrinsic_noise_std"]),
    )


def build_gate3_cli_flags(
    arm_name: str,
    openneuro_npz: str,
    seeg_npz: str,
    out_dir: str,
    run_name: str,
    seed: int = 42,
    connectome_mode: str = "real",
    n_steps: Optional[int] = None,
) -> List[str]:
    """Construct exact `vbjax.app.multitask.run_train` CLI flags matching `build_gate3_config`."""
    cfg = build_gate3_config(arm_name=arm_name, seed=seed, connectome_mode=connectome_mode)
    steps = cfg.n_steps if n_steps is None else int(n_steps)
    flags = [
        "--openneuro-npz", openneuro_npz,
        "--seeg-npz", seeg_npz,
        "--out-dir", out_dir,
        "--run-name", run_name,
        "--d-model", str(cfg.d_model),
        "--n-heads", str(cfg.n_heads),
        "--region-rank", str(cfg.region_rank),
        "--region-basis-mode", cfg.region_basis_mode,
        "--connectome-mode", cfg.connectome_mode,
        "--precision-mode", cfg.precision_mode,
        "--b-node-init", str(cfg.b_node_init),
        "--n-steps", str(steps),
        "--lr-max", str(cfg.lr_max),
        "--batch-openneuro", str(cfg.batch_openneuro),
        "--batch-seeg", str(cfg.batch_seeg),
        "--batch-4302", str(cfg.batch_4302),
        "--avh-epoch-steps", str(cfg.avh_epoch_steps),
        "--w-116", "1",
        "--w-148", "1",
        "--w-3500", "1",
        "--w-stopsignal", "1",
        "--w-4302", "1",
        "--w-taskswitch", "1",
        "--w-dts", "1",
        "--w-bart", "1",
        "--w-212", "1",
        "--w-seeg-speech", "0",
        "--w-seeg-music", "0",
        "--no-tribe",
        "--seeg-readout-mode", cfg.seeg_readout_mode,
        "--bold-mode", cfg.bold_mode,
        "--p300-window-mode", cfg.p300_window_mode,
        "--freeze-conn-mult",
        "--tie-node-bias",
        "--tie-prec-beta",
        "--nr-eps-lin", str(cfg.nr_eps_lin),
        "--thal-rank", str(cfg.thal_rank),
        "--thal-scale", str(cfg.thal_scale),
        "--sustained-kv-mix", str(cfg.sustained_kv_mix),
        "--intrinsic-noise-std", str(cfg.intrinsic_noise_std),
        "--seed", str(cfg.seed),
        "--holdout-neural-tasks", *cfg.holdout_neural_tasks,
    ]
    if cfg.use_conj_coincidence:
        flags.append("--use-conj-coincidence")
    if cfg.use_subspace_routing:
        flags.append("--use-subspace-routing")
    return flags


def pearson_corr(a: Any, b: Any) -> float:
    """Centered Pearson r over flattened finite vectors."""
    xa = np.asarray(a, dtype=float).ravel()
    xb = np.asarray(b, dtype=float).ravel()
    if not (np.isfinite(xa).all() and np.isfinite(xb).all()):
        raise ValueError("Nonfinite arrays are invalid scores, not zero similarity")
    xa = xa - xa.mean()
    xb = xb - xb.mean()
    den = float(np.linalg.norm(xa) * np.linalg.norm(xb))
    return float(xa @ xb / den) if den > 1e-14 else 0.0


def cosine_sim(a: Any, b: Any) -> float:
    """Uncentered cosine similarity over flattened finite vectors."""
    xa = np.asarray(a, dtype=float).ravel()
    xb = np.asarray(b, dtype=float).ravel()
    if not (np.isfinite(xa).all() and np.isfinite(xb).all()):
        raise ValueError("Nonfinite arrays are invalid scores, not zero similarity")
    den = float(np.linalg.norm(xa) * np.linalg.norm(xb))
    return float(xa @ xb / den) if den > 1e-14 else 0.0


def score_map(p: Any, t: Any) -> Dict[str, float]:
    """Score a predicted parcel contrast map against a target map (matching Stage 1B)."""
    pa = np.asarray(p, dtype=float)
    ta = np.asarray(t, dtype=float)
    if not (np.isfinite(pa).all() and np.isfinite(ta).all()):
        raise ValueError("Nonfinite GLM maps are invalid scores")
    pp = float(pa @ pa)
    scale = float((pa @ ta) / pp) if pp > 1e-24 else 0.0
    return {
        "r": pearson_corr(pa, ta),
        "cosine": cosine_sim(pa, ta),
        "rmse": float(np.sqrt(np.mean((pa - ta) ** 2))),
        "optimal_scale": scale,
        "optimal_scale_residual_norm": float(np.linalg.norm(ta - scale * pa)),
    }


def corr_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute `(M, N)` pairwise Pearson correlation matrix across rows of `a` and `b`."""
    return np.array([[pearson_corr(x, y) for y in b] for x in a], dtype=float)


def specificity(m: np.ndarray, indices: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Compute diagonal, off-diagonal mean, delta_spec, and strict top-1 accuracy."""
    arr = np.asarray(m, dtype=float)
    ids = list(range(len(arr))) if indices is None else list(indices)
    task_names = TASKS if len(arr) == 9 else tuple(TASKS[i] for i in UCLA_IDX)
    rows = []
    for i in ids:
        diag = float(arr[i, i])
        off_arr = np.delete(arr[i], i)
        off = float(off_arr.mean())
        rows.append(
            {
                "task": task_names[i],
                "diag": diag,
                "offdiag": off,
                "delta_spec": diag - off,
                # Ties count as failures so task-independent models score 0.
                "top1": bool(arr[i, i] > np.max(off_arr)),
            }
        )
    return {
        "diag": float(np.mean([r["diag"] for r in rows])),
        "offdiag": float(np.mean([r["offdiag"] for r in rows])),
        "delta_spec": float(np.mean([r["delta_spec"] for r in rows])),
        "top1_accuracy": float(np.mean([r["top1"] for r in rows])),
        "per_task": rows,
    }


def summarize_matrix(
    m: np.ndarray,
    held: Sequence[int] = HELD_IDX,
    sup: Sequence[int] = SUP_IDX,
) -> Dict[str, Any]:
    """Summarize a `9x9` similarity matrix across all, supervised, and held-out subsets."""
    return {
        "matrix": np.asarray(m, dtype=float).tolist(),
        "all": specificity(m),
        "supervised": specificity(m, sup) if sup else None,
        "heldout": specificity(m, held),
    }


def _summarize_ucla_block(mat_9x9: np.ndarray, ucla: Sequence[int] = UCLA_IDX) -> Dict[str, Any]:
    """Summarize within-UCLA `3x3` block and `TaskSwitch vs BART` `2x2` subblock."""
    u = np.asarray(mat_9x9, dtype=float)[np.ix_(ucla, ucla)]
    pair = u[1:, 1:]
    return {
        "matrix": u.tolist(),
        "all": specificity(u),
        "supervised": specificity(u, (0,)),
        "heldout": specificity(u, (1, 2)),
        "heldout_taskswitch_vs_bart_2x2": {
            "tasks": [TASKS[ucla[1]], TASKS[ucla[2]]],
            "matrix": pair.tolist(),
            "diag": float(np.trace(pair) / 2.0),
            "offdiag": float((pair[0, 1] + pair[1, 0]) / 2.0),
            "delta_spec": float((pair[0, 0] + pair[1, 1] - pair[0, 1] - pair[1, 0]) / 2.0),
            "top1_accuracy": float((int(pair[0, 0] > pair[0, 1]) + int(pair[1, 1] > pair[1, 0])) / 2.0),
        },
    }


def zscore_rows(x: np.ndarray) -> np.ndarray:
    """Row-wise standardization `(v - mean(v)) / std(v)` across FC edges."""
    arr = np.asarray(x, dtype=float)
    mu = arr.mean(axis=-1, keepdims=True)
    sd = arr.std(axis=-1, keepdims=True)
    return np.where(sd > 1e-12, (arr - mu) / np.maximum(sd, 1e-12), 0.0)


def capture_evaluation(evaluate, out_path: Path | str, *args, **kwargs) -> Dict[str, Any]:
    """Run exact `evaluate_multitask` while capturing `_bold_from_trials` FCs and GLM maps."""
    original = tr._bold_from_trials
    arrays: Dict[str, Any] = {}
    local: Dict[str, Any] = {}

    def bold(*a, **k):
        result = original(*a, **k)
        seed = k.get("seed", a[4] if len(a) > 4 else None)
        idx = EV_SEEDS.index(seed)
        for name in ("fc_total", "fc_residual", "glm_betas"):
            arrays[f"{TASKS[idx]}__{name}"] = np.asarray(result[name])
        return result

    def profile(frame, event, arg):
        if event == "return" and frame.f_code is evaluate.__code__:
            local.update(frame.f_locals)

    old_profile = sys.getprofile()
    tr._bold_from_trials = bold
    sys.setprofile(profile)
    try:
        metrics = evaluate(*args, **kwargs)
    finally:
        sys.setprofile(old_profile)
        tr._bold_from_trials = original

    maps = {
        "d116_train_glm_tgt_std": "glm1",
        "d148_train_glm_tgt_dist": "glm2_td",
        "d148_train_glm_lure_dist": "glm2_ld",
        "d3500_train_glm_arr_sng": "glm3_as",
        "d3500_train_glm_conj_feat": "glm3_cf",
        "d30_train_glm_stop_go": "glm_sg",
        "d30_train_glm_unsucc_succ": "glm_us",
        "d30_train_glm_go_base": "glm_gb",
        "d030sw_train_glm_sw_ns": "glm_sw",
        "d030sw_train_glm_incong_cong": "glm_in",
        "d030sw_train_glm_long_short_csi": "glm_lo",
        "dts_train_glm_unc": "glm_u",
        "dts_train_glm_conf": "glm_c",
        "dts_train_glm_rewdiff": "glm_rw",
        "bart_train_glm_risk_param": "glm_rk",
        "bart_train_glm_explode_accept": "glm_ea",
        "bart_train_glm_cashout_accept": "glm_ca",
        "d212_train_fb_belief_photo": "g2_fb",
        "d212_train_dis_acc_int_harm": "g2_ai",
        "d212_train_dis_harm_neutral": "g2_hn",
    }
    for key, var_name in maps.items():
        arrays["map__" + key] = np.asarray(local[var_name])
    m_4c = np.asarray(local["m_4c"])
    for name, a_i, b_i in (
        ("sent_gt_rev", 0, 2),
        ("sent_gt_word", 0, 1),
        ("word_gt_rev", 1, 2),
        ("rev_gt_wn", 2, 3),
        ("sent_gt_wn", 0, 3),
        ("word_gt_wn", 1, 3),
    ):
        arrays["map__d4302_hc_train_" + name] = m_4c[a_i] - m_4c[b_i]

    mask = (np.asarray(local["arr3"]) > 0.5) & (np.asarray(local["conj3"]) > 0.5)
    metrics["ds003500_test"]["beh_array_conjunction_auroc"] = tr._compute_auroc_np(
        np.asarray(local["p3"])[mask], np.asarray(local["t3"])[mask]
    )
    open_d = kwargs.get("openneuro_data", args[5])
    ev_open = kwargs.get("eval_batches_open", args[8])
    target_p300 = np.asarray(open_d["d116_test_p300"])
    metrics["ds000116_test"]["late_p300_topo_pearson_r"] = pearson_corr(
        np.asarray(local["p300_s"]), target_p300
    )
    arrays["meta__metrics_json"] = np.array(json.dumps(metrics))
    arrays["meta__eval_batch_sizes"] = np.array([int(x[0].shape[1]) for x in ev_open], dtype=np.int32)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    return metrics


def rollout_checkpoint(
    checkpoint: Path | str,
    openneuro_data: Dict[str, np.ndarray],
    seeg_data: Dict[str, np.ndarray],
    out_path: Path | str,
) -> Dict[str, Any]:
    """Rebuild checkpointed model state and capture exact `evaluate_multitask` rollout."""
    import jax
    import jax.numpy as jnp

    p, cfg, _, saved = load_multitask_checkpoint(str(checkpoint))
    anatomy = load_schaefer100_anatomy("vbjax/app/visual_search/schaefer100_hcp.npz")
    _, st, hp, lag = tr.init_unified_params(
        cfg,
        jax.random.PRNGKey(cfg.seed),
        anatomy["c_anat"],
        anatomy["lengths"],
        anatomy["h_lvl"],
        n_audio_feats=int(p.seeg.W_audio_in.shape[0]),
    )
    st = st._replace(**saved)
    od = {k: jnp.asarray(v) for k, v in openneuro_data.items()}
    sd = {}
    for k, v in seeg_data.items():
        arr = np.asarray(v)
        if arr.dtype.kind not in "biufc":
            continue
        if k.endswith("_stim_train") or k.endswith("_stim_val"):
            arr = tr._slice_stim_features(arr, cfg.use_tribe_features)
        sd[k] = jnp.asarray(arr)
    rng = np.random.default_rng(777)
    b = min(32, max(16, cfg.batch_openneuro * 2))
    ev = (
        tr.sample_ds000116_batch(rng, b, cfg.d_model, p300_window_mode=cfg.p300_window_mode),
        tr.sample_ds000148_batch(rng, b, cfg.d_model),
        tr.sample_ds003500_batch(rng, b, cfg.d_model),
    )
    ext = {
        "stopsignal": tr.sample_ds000030_stopsignal_batch(rng, max(b, 32), cfg.d_model),
        "taskswitch": tr.sample_ds000030_taskswitch_batch(rng, max(b, 32), cfg.d_model),
        "dts": tr.sample_ds001715_dts_batch(rng, 48, cfg.d_model, noise_std=cfg.dts_noise_std),
        "bart": tr.sample_ds000030_bart_batch(rng, b, cfg.d_model),
        "ds212": tr.sample_ds000212_tom_batch(rng, b, cfg.d_model),
    }
    return capture_evaluation(
        evaluate_multitask,
        out_path,
        p,
        st,
        hp,
        lag,
        cfg,
        od,
        sd,
        tr.build_dipole_eeg_leadfield(anatomy["ras_17"], openneuro_data["d116_eeg_xyz"]),
        ev,
        eval_batches_ext=ext,
    )


def score_fc_residuals(
    sim_fc_9: np.ndarray,
    tr_fc_9: np.ndarray,
    te_fc_9: np.ndarray,
    resid_fc_9: Optional[np.ndarray] = None,
    held: Sequence[int] = HELD_IDX,
    sup: Sequence[int] = SUP_IDX,
    ucla: Sequence[int] = UCLA_IDX,
) -> Dict[str, Any]:
    """Compute Stage 1B empirical-backbone AND zero-leakage model-backbone FC scores.

    Zero-leakage guarantees:
    - `emp_bb_sup6 = mean_{k in sup}(tr_fc_9[k])` uses ONLY `sup` train targets.
    - `sim_bb_sup6 = mean_{k in sup}(sim_fc_9[k])` uses ONLY `sup` simulated FCs.
    - `z_emp_bb_sup6` and `z_sim_bb_sup6` likewise use ONLY `sup`.
    """
    sim = np.asarray(sim_fc_9, dtype=float)
    tr_a = np.asarray(tr_fc_9, dtype=float)
    te_a = np.asarray(te_fc_9, dtype=float)
    sup_list = list(sup)
    held_list = list(held)
    ucla_list = list(ucla)

    emp_bb_sup6 = tr_a[sup_list].mean(axis=0)
    sim_bb_sup6 = sim[sup_list].mean(axis=0)
    bb_all9 = tr_a.mean(axis=0)
    bb_ucla = tr_a[ucla_list].mean(axis=0)

    # Note: LOTO comparator follows Stage 1B convention (mean of other 8 train FCs).
    loto = (tr_a.sum(axis=0)[None, :] - tr_a) / 8.0
    loto_r = np.array([pearson_corr(x, y) for x, y in zip(loto, te_a)], dtype=float)

    raw_m = corr_matrix(sim, te_a)
    all_gain = np.arctanh(np.clip(np.diag(raw_m), -0.999999, 0.999999)) - np.arctanh(
        np.clip(loto_r, -0.999999, 0.999999)
    )

    primary_m = corr_matrix(sim - emp_bb_sup6[None, :], te_a - emp_bb_sup6[None, :])
    ucla_emp = _summarize_ucla_block(primary_m, ucla=ucla_list)
    ucla_emp["primary_matrix"] = ucla_emp["matrix"]
    ucla_comp_m = corr_matrix(
        sim[ucla_list] - bb_ucla[None, :],
        te_a[ucla_list] - bb_ucla[None, :],
    )
    ucla_emp["ucla_train_backbone_comparator"] = {
        "matrix": ucla_comp_m.tolist(),
        "all": specificity(ucla_comp_m),
    }

    mbb_m = corr_matrix(sim - sim_bb_sup6[None, :], te_a - emp_bb_sup6[None, :])
    mbb_summary = summarize_matrix(mbb_m, held=held_list, sup=sup_list)
    mbb_summary["within_UCLA"] = _summarize_ucla_block(mbb_m, ucla=ucla_list)

    z_sim = zscore_rows(sim)
    z_tr = zscore_rows(tr_a)
    z_te = zscore_rows(te_a)
    z_sim_bb_sup6 = z_sim[sup_list].mean(axis=0)
    z_emp_bb_sup6 = z_tr[sup_list].mean(axis=0)
    zbb_m = corr_matrix(z_sim - z_sim_bb_sup6[None, :], z_te - z_emp_bb_sup6[None, :])
    zbb_summary = summarize_matrix(zbb_m, held=held_list, sup=sup_list)
    zbb_summary["within_UCLA"] = _summarize_ucla_block(zbb_m, ucla=ucla_list)

    sim_diff_std = np.std(sim - sim_bb_sup6[None, :], axis=1)
    emp_diff_std = np.std(te_a - emp_bb_sup6[None, :], axis=1)
    ratios = sim_diff_std / np.maximum(emp_diff_std, 1e-12)
    ucla_hold2_idx = [ucla_list[1], ucla_list[2]]
    diff_std_diag = {
        "sim_diff_std_per_task": dict(zip(TASKS, sim_diff_std.tolist())),
        "emp_diff_std_per_task": dict(zip(TASKS, emp_diff_std.tolist())),
        "sim_to_emp_diff_std_ratio_per_task": dict(zip(TASKS, ratios.tolist())),
        "mean_sim_diff_std_all": float(np.mean(sim_diff_std)),
        "mean_sim_diff_std_sup6": float(np.mean(sim_diff_std[sup_list])) if sup_list else None,
        "mean_sim_diff_std_hold3": float(np.mean(sim_diff_std[held_list])),
        "mean_sim_diff_std_ucla_hold2": float(np.mean(sim_diff_std[ucla_hold2_idx])),
        "mean_emp_diff_std_all": float(np.mean(emp_diff_std)),
        "mean_emp_diff_std_sup6": float(np.mean(emp_diff_std[sup_list])) if sup_list else None,
        "mean_emp_diff_std_hold3": float(np.mean(emp_diff_std[held_list])),
        "mean_emp_diff_std_ucla_hold2": float(np.mean(emp_diff_std[ucla_hold2_idx])),
        "ratio_all": float(np.mean(sim_diff_std) / max(float(np.mean(emp_diff_std)), 1e-12)),
        "ratio_sup6": float(np.mean(sim_diff_std[sup_list]) / max(float(np.mean(emp_diff_std[sup_list])), 1e-12))
        if sup_list
        else None,
        "ratio_hold3": float(np.mean(sim_diff_std[held_list]) / max(float(np.mean(emp_diff_std[held_list])), 1e-12)),
        "ratio_ucla_hold2": float(
            np.mean(sim_diff_std[ucla_hold2_idx]) / max(float(np.mean(emp_diff_std[ucla_hold2_idx])), 1e-12)
        ),
        "sim_raw_fc_mean_per_task": dict(zip(TASKS, np.mean(sim, axis=1).tolist())),
        "sim_raw_fc_std_per_task": dict(zip(TASKS, np.std(sim, axis=1).tolist())),
        "emp_test_raw_fc_mean_per_task": dict(zip(TASKS, np.mean(te_a, axis=1).tolist())),
        "emp_test_raw_fc_std_per_task": dict(zip(TASKS, np.std(te_a, axis=1).tolist())),
    }

    out: Dict[str, Any] = {
        "raw_FC": summarize_matrix(raw_m, held=held_list, sup=sup_list),
        "residual_FC_primary": summarize_matrix(primary_m, held=held_list, sup=sup_list),
        "residual_FC_all9_backbone_comparator": summarize_matrix(
            corr_matrix(sim - bb_all9[None, :], te_a - bb_all9[None, :]),
            held=held_list,
            sup=sup_list,
        ),
        "residual_FC_sim_direct_vs_empirical_residual": summarize_matrix(
            corr_matrix(sim, te_a - emp_bb_sup6[None, :]),
            held=held_list,
            sup=sup_list,
        ),
        "within_UCLA": ucla_emp,
        "model_backbone_residual_fc": mbb_summary,
        "zscore_backbone_residual_fc": zbb_summary,
        "within_sim_diff_std": diff_std_diag,
        "mean_heldout_fisher_z_gain_over_LOTO": float(all_gain[held_list].mean()),
        "raw_fc_mean_supervised": float(np.diag(raw_m)[sup_list].mean()) if sup_list else None,
        "raw_fc_mean_reference_six": float(np.diag(raw_m)[sup_list].mean()) if sup_list else None,
        "raw_fc_mean_holdout": float(np.diag(raw_m)[held_list].mean()),
    }

    if resid_fc_9 is not None:
        res_a = np.asarray(resid_fc_9, dtype=float)
        taskreg_m = corr_matrix(res_a, te_a)
        out["task_regressed_FC_vs_empirical_total"] = summarize_matrix(
            taskreg_m, held=held_list, sup=sup_list
        )
        out["task_regressed_FC_vs_empirical_backbone_residual"] = summarize_matrix(
            corr_matrix(res_a, te_a - emp_bb_sup6[None, :]),
            held=held_list,
            sup=sup_list,
        )
        out["taskreg_fc_mean_supervised"] = (
            float(np.diag(taskreg_m)[sup_list].mean()) if sup_list else None
        )
        out["taskreg_fc_mean_reference_six"] = out["taskreg_fc_mean_supervised"]
        out["taskreg_fc_mean_holdout"] = float(np.diag(taskreg_m)[held_list].mean())
    return out


def score_glm_contrasts(
    rollout_npz: Any,
    openneuro_data: Dict[str, np.ndarray],
    E_harm10: np.ndarray,
    pinv_harm10: np.ndarray,
    sup: Sequence[int] = SUP_IDX,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Score all 25 GLM contrasts (17 supervised, 7 held-out, 1 dropped exploratory)."""
    glm: Dict[str, Any] = {}
    baseline_glm: Dict[str, Any] = {}
    sup_set = set(sup)
    map_keys = [
        k.removeprefix("map__")
        for k in rollout_npz.files
        if k.startswith("map__")
        and k.removeprefix("map__") in openneuro_data
        and k.removeprefix("map__").replace("_train_", "_test_") in openneuro_data
    ]
    for train_key in map_keys:
        test_key = train_key.replace("_train_", "_test_")
        p = np.asarray(rollout_npz["map__" + train_key], dtype=float)
        t_train = np.asarray(openneuro_data[train_key], dtype=float)
        t_test = np.asarray(openneuro_data[test_key], dtype=float)
        ti = next(
            i
            for i, pre in sorted(enumerate(PREFIX), key=lambda x: -len(x[1]))
            if train_key.startswith(pre + "_")
        )
        dropped = train_key == "d3500_train_glm_conj_feat"
        supervised = (ti in sup_set) and not dropped
        tr_score = score_map(p, t_train)
        te_score = score_map(p, t_test)
        glm[test_key] = {
            "task": TASKS[ti],
            "supervised": supervised,
            "exploratory_dropped": dropped,
            "train": tr_score,
            "test": te_score,
            "train_glm_cos": tr_score["cosine"],
            "test_glm_cos": te_score["cosine"],
            "train_test_cos_gap": tr_score["cosine"] - te_score["cosine"],
        }
        candidates = [
            np.asarray(openneuro_data[k], dtype=float)
            for k in map_keys
            if any(k.startswith(PREFIX[j] + "_") for j in sup_set)
            and k != "d3500_train_glm_conj_feat"
            and not k.startswith(PREFIX[ti] + "_")
        ]
        mean_map = np.mean(candidates, axis=0) if candidates else np.zeros(100, dtype=float)
        baseline_glm[test_key] = {
            "supervised": supervised,
            "train_map_replay": score_map(t_train, t_test) if supervised else None,
            "harm10_basis_projection": score_map(
                E_harm10 @ pinv_harm10 @ (t_train if supervised else mean_map), t_test
            ),
            "harm10_projection_oracle_diagnostic": score_map(
                E_harm10 @ pinv_harm10 @ t_train, t_test
            ),
            "loto_mean_glm": score_map(mean_map, t_test),
            "zero": score_map(np.zeros(100, dtype=float), t_test),
        }

    group_summary: Dict[str, Any] = {}
    groups = (
        ("supervised", lambda x: x["supervised"]),
        ("heldout", lambda x: (not x["supervised"]) and (not x["exploratory_dropped"])),
        ("designated_three_holdout", lambda x: x["task"] in [TASKS[i] for i in HELD_IDX]),
        (
            "reference_six",
            lambda x: (x["task"] in [TASKS[i] for i in SUP_IDX]) and (not x["exploratory_dropped"]),
        ),
        ("dropped_exploratory", lambda x: x["exploratory_dropped"]),
    )
    for group_name, eligible in groups:
        keys = [k for k, v in glm.items() if eligible(v)]
        group_summary[group_name] = {
            "n_contrasts": len(keys),
            "mean_train_glm_cos": float(np.mean([glm[k]["train_glm_cos"] for k in keys])) if keys else None,
            "mean_test_glm_cos": float(np.mean([glm[k]["test_glm_cos"] for k in keys])) if keys else None,
            "mean_train_test_cos_gap": (
                float(np.mean([glm[k]["train_test_cos_gap"] for k in keys])) if keys else None
            ),
            "baseline_mean_test_cos": {
                bname: (
                    float(
                        np.mean(
                            [
                                baseline_glm[k][bname]["cosine"]
                                for k in keys
                                if baseline_glm[k][bname] is not None
                            ]
                        )
                    )
                    if any(baseline_glm[k][bname] is not None for k in keys)
                    else None
                )
                for bname in (
                    "train_map_replay",
                    "harm10_basis_projection",
                    "harm10_projection_oracle_diagnostic",
                    "loto_mean_glm",
                    "zero",
                )
            },
        }
    return glm, baseline_glm, group_summary


def verify_checkpoint_locks(ckpt_path: Path | str, expected_cfg: MultiTaskTrainerConfig) -> Dict[str, Any]:
    """Verify parameter finiteness, Stage 1B locks, and disabled sEEG parameter count."""
    with np.load(ckpt_path, allow_pickle=False) as ck:
        nonfinite = [k for k in ck.files if ck[k].dtype.kind in "biufc" and not np.isfinite(ck[k]).all()]
        if nonfinite:
            raise ValueError(f"Nonfinite checkpoint arrays in {ckpt_path}: {nonfinite}")
        cfg = json.loads(str(ck["meta__config_json"]))
        for field in (
            "bold_mode",
            "p300_window_mode",
            "precision_mode",
            "b_node_init",
            "region_rank",
            "region_basis_mode",
            "connectome_mode",
            "freeze_conn_mult",
            "tie_node_bias",
            "tie_prec_beta",
            "supervise_d3500_conj_feat",
            "use_tribe_features",
            "seeg_readout_mode",
            "include_seeg_music",
            "w_seeg_speech",
            "w_seeg_music",
            "use_conj_coincidence",
            "nr_eps_lin",
            "use_subspace_routing",
            "sustained_kv_mix",
            "thal_rank",
            "intrinsic_noise_std",
            "n_steps",
            "lr_max",
            "batch_openneuro",
            "batch_4302",
            "seed",
        ):
            exp_val = getattr(expected_cfg, field)
            if isinstance(exp_val, tuple):
                assert tuple(cfg[field]) == exp_val, f"{field}: {cfg[field]} != {exp_val}"
            else:
                assert cfg[field] == exp_val, f"{field}: {cfg[field]} != {exp_val}"
        assert tuple(cfg["holdout_neural_tasks"]) == tuple(expected_cfg.holdout_neural_tasks)
        assert ck["core__b_node"].shape == (1, 64), ck["core__b_node"].shape
        assert ck["core__prec_log_beta"].shape == (1,), ck["core__prec_log_beta"].shape
        assert np.count_nonzero(ck["core__conn_log_mult"]) == 0
        assert ck["seeg__W_audio_in"].shape == (16, 64), ck["seeg__W_audio_in"].shape
        disabled_seeg = int(ck["seeg__seeg_scale"].size + ck["seeg__seeg_bias"].size)
        if cfg["seeg_readout_mode"] == "linear_y":
            assert "seeg__W_seeg_y" in ck.files
            disabled_seeg += int(ck["seeg__W_seeg_y"].size)
        else:
            disabled_seeg += int(ck["seeg__seeg_y_mix"].size)
        if cfg["connectome_mode"] == "zero":
            assert float(np.linalg.norm(ck["lowrank__region_embed"])) == 0.0
            if "static__thal_basis" in ck.files:
                assert float(np.linalg.norm(ck["static__thal_basis"][:, 1:])) == 0.0
        return {
            "all_finite": True,
            "conn_log_mult_all_zero": True,
            "b_node_shape": list(ck["core__b_node"].shape),
            "prec_log_beta_shape": list(ck["core__prec_log_beta"].shape),
            "w_audio_in_shape": list(ck["seeg__W_audio_in"].shape),
            "disabled_seeg_output_parameter_count": disabled_seeg,
            "zero_sc_harmonics_zeroed": cfg["connectome_mode"] == "zero",
        }


def extract_key_endpoints(run_record: Dict[str, Any]) -> Dict[str, float]:
    """Extract flat numeric scalar endpoints for seed aggregation and paired CI95s."""
    beh = run_record["behavior"]
    glm_g = run_record["glm_group_summary"]
    mbb = run_record["model_backbone_residual_fc"]
    zbb = run_record["zscore_backbone_residual_fc"]
    dstd = run_record["within_sim_diff_std"]
    return {
        "raw_fc_sup6": float(run_record["raw_FC"]["supervised"]["diag"]),
        "raw_fc_hold3": float(run_record["raw_FC"]["heldout"]["diag"]),
        "raw_fc_hold3_delta_spec": float(run_record["raw_FC"]["heldout"]["delta_spec"]),
        "emp_bb_hold3_delta_spec": float(run_record["residual_FC_primary"]["heldout"]["delta_spec"]),
        "mean_heldout_fisher_z_gain_over_LOTO": float(run_record["mean_heldout_fisher_z_gain_over_LOTO"]),
        "emp_bb_within_ucla_all_delta_spec": float(run_record["within_UCLA"]["all"]["delta_spec"]),
        "emp_bb_within_ucla_hold2_delta_spec": float(run_record["within_UCLA"]["heldout"]["delta_spec"]),
        "emp_bb_within_ucla_2x2_delta_spec": float(
            run_record["within_UCLA"]["heldout_taskswitch_vs_bart_2x2"]["delta_spec"]
        ),
        "emp_bb_within_ucla_2x2_top1": float(
            run_record["within_UCLA"]["heldout_taskswitch_vs_bart_2x2"]["top1_accuracy"]
        ),
        "model_bb_hold3_diag": float(mbb["heldout"]["diag"]),
        "model_bb_hold3_delta_spec": float(mbb["heldout"]["delta_spec"]),
        "model_bb_hold3_top1": float(mbb["heldout"]["top1_accuracy"]),
        "model_bb_within_ucla_all_delta_spec": float(mbb["within_UCLA"]["all"]["delta_spec"]),
        "model_bb_within_ucla_hold2_delta_spec": float(mbb["within_UCLA"]["heldout"]["delta_spec"]),
        "model_bb_within_ucla_2x2_delta_spec": float(
            mbb["within_UCLA"]["heldout_taskswitch_vs_bart_2x2"]["delta_spec"]
        ),
        "model_bb_within_ucla_2x2_top1": float(
            mbb["within_UCLA"]["heldout_taskswitch_vs_bart_2x2"]["top1_accuracy"]
        ),
        "zscore_bb_hold3_diag": float(zbb["heldout"]["diag"]),
        "zscore_bb_hold3_delta_spec": float(zbb["heldout"]["delta_spec"]),
        "zscore_bb_within_ucla_hold2_delta_spec": float(zbb["within_UCLA"]["heldout"]["delta_spec"]),
        "zscore_bb_within_ucla_2x2_delta_spec": float(
            zbb["within_UCLA"]["heldout_taskswitch_vs_bart_2x2"]["delta_spec"]
        ),
        "mean_sim_diff_std_all": float(dstd["mean_sim_diff_std_all"]),
        "mean_sim_diff_std_hold3": float(dstd["mean_sim_diff_std_hold3"]),
        "sim_to_emp_diff_std_ratio_all": float(dstd["ratio_all"]),
        "glm_supervised_test_cos": float(glm_g["supervised"]["mean_test_glm_cos"]),
        "glm_heldout_test_cos": float(glm_g["heldout"]["mean_test_glm_cos"]),
        "ds000116_late_p300_r": float(beh["ds000116_test"]["late_p300_topo_pearson_r"]),
        "ds000116_oddball_auroc": float(beh["ds000116_test"]["beh_auroc"]),
        "ds000148_2back_auroc": float(beh["ds000148_test"]["beh_auroc"]),
        "ds003500_overall_auroc": float(beh["ds003500_test"]["beh_auroc"]),
        "ds003500_array_conjunction_auroc": float(beh["ds003500_test"]["beh_array_conjunction_auroc"]),
        "p1_stopsignal_go_auroc": float(beh["ds000030_stopsignal_test"]["go_auroc"]),
        "p1_stopsignal_post_inh_acc": float(beh["ds000030_stopsignal_test"]["stop_post_inh_acc"]),
        "p3_taskswitch_auroc": float(beh["ds000030_taskswitch_test"]["beh_auroc"]),
        "p5_bart_auroc": float(beh["ds000030_bart_test"]["beh_cash_vs_pump_auroc"]),
        "ds001715_dts_auroc": float(beh["ds001715_dts_test"]["beh_auroc"]),
        "ds000212_tom_auroc": float(beh["ds000212_tom_test"]["beh_auroc_all"]),
    }


def score_single_run(
    arm_name: str,
    seed: int,
    connectome_mode: str,
    ckpt_path: Path | str,
    report_path: Path | str,
    rollout_path: Path | str,
    manifest_path: Path | str,
    openneuro_data: Dict[str, np.ndarray],
    E_harm10: np.ndarray,
    pinv_harm10: np.ndarray,
) -> Dict[str, Any]:
    """Score one trained checkpoint + rollout cache with full Stage 1B and Gate 3 metrics."""
    expected_cfg = build_gate3_config(arm_name=arm_name, seed=seed, connectome_mode=connectome_mode)
    lock_checks = verify_checkpoint_locks(ckpt_path, expected_cfg)
    report = json.loads(Path(report_path).read_text())
    manifest = json.loads(Path(manifest_path).read_text())
    assert manifest["checkpoint_sha256"] == sha256_file(ckpt_path)
    assert manifest["rollout_sha256"] == sha256_file(rollout_path)

    tri = np.triu_indices(100, 1)
    tr_fc = np.stack([openneuro_data[p + "_train_fc"][tri] for p in PREFIX]).astype(float)
    te_fc = np.stack([openneuro_data[p + "_test_fc"][tri] for p in PREFIX]).astype(float)

    with np.load(rollout_path, allow_pickle=False) as z:
        nonfinite_r = [k for k in z.files if z[k].dtype.kind in "biufc" and not np.isfinite(z[k]).all()]
        if nonfinite_r:
            raise ValueError(f"Nonfinite rollout arrays in {rollout_path}: {nonfinite_r}")
        sim_fc = np.stack([z[t + "__fc_total"][tri] for t in TASKS]).astype(float)
        resid_fc = np.stack([z[t + "__fc_residual"][tri] for t in TASKS]).astype(float)
        fc_metrics = score_fc_residuals(sim_fc, tr_fc, te_fc, resid_fc_9=resid_fc)
        glm_maps, circuit_free_glm, glm_group_summary = score_glm_contrasts(
            z, openneuro_data, E_harm10, pinv_harm10
        )
        raw_behavior = json.loads(str(z["meta__metrics_json"]))
        eval_batch_sizes = [int(x) for x in np.asarray(z["meta__eval_batch_sizes"]).tolist()]

    disabled_seeg = lock_checks["disabled_seeg_output_parameter_count"]
    record: Dict[str, Any] = {
        "arm": arm_name,
        "seed": int(seed),
        "connectome_mode": connectome_mode,
        "config": report["config"],
        "exact_cli_flags": manifest["cli_flags"],
        "checkpoint_sha256": sha256_file(ckpt_path),
        "rollout_sha256": sha256_file(rollout_path),
        "param_counts": report["param_counts"],
        "disabled_seeg_output_parameter_count": disabled_seeg,
        "data_gradient_active_total": int(report["param_counts"]["active_total"]) - disabled_seeg,
        "wall_s": float(report["wall_s"]),
        "step_median_ms": float(report["step_median_ms"]),
        "warmup10_post_compile_ms": manifest.get("warmup10_post_compile_ms"),
        "jax_version": manifest.get("remote_jax_version"),
        "device": report.get("device"),
        "gpu": manifest.get("gpu"),
        "peak_vram_mb": float(report.get("peak_vram_mb", 0.0)),
        "eval_batch_sizes": eval_batch_sizes,
        "parameter_lock_checks": lock_checks,
        "behavior": {k: v for k, v in raw_behavior.items() if k.startswith("ds")},
        **fc_metrics,
        "glm_maps": glm_maps,
        "circuit_free_glm": circuit_free_glm,
        "glm_group_summary": glm_group_summary,
        "loss_trace": report["loss_trace"],
    }
    record["key_endpoints"] = extract_key_endpoints(record)
    return record


def score_stage1b_reference(
    rollout_path: Path | str,
    stage1b_json_path: Path | str,
    openneuro_data: Dict[str, np.ndarray],
    E_harm10: np.ndarray,
    pinv_harm10: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """Score Stage 1B `hrf_locked_holdout_r10_real` using the exact Gate 3 evaluator."""
    rp = Path(rollout_path)
    jp = Path(stage1b_json_path)
    if not rp.exists() or not jp.exists():
        return None
    s1b = json.loads(jp.read_text())
    arm1b = s1b["arms"]["hrf_locked_holdout_r10_real"]
    tri = np.triu_indices(100, 1)
    tr_fc = np.stack([openneuro_data[p + "_train_fc"][tri] for p in PREFIX]).astype(float)
    te_fc = np.stack([openneuro_data[p + "_test_fc"][tri] for p in PREFIX]).astype(float)
    with np.load(rp, allow_pickle=False) as z:
        sim_fc = np.stack([z[t + "__fc_total"][tri] for t in TASKS]).astype(float)
        resid_fc = np.stack([z[t + "__fc_residual"][tri] for t in TASKS]).astype(float)
        fc_metrics = score_fc_residuals(sim_fc, tr_fc, te_fc, resid_fc_9=resid_fc)
        _, _, glm_group_summary = score_glm_contrasts(z, openneuro_data, E_harm10, pinv_harm10)
        raw_behavior = json.loads(str(z["meta__metrics_json"]))
    record = {
        "arm": "stage1b_hrf_locked_holdout_r10_real",
        "seed": int(arm1b["config"]["seed"]),
        "connectome_mode": "real",
        "param_counts": arm1b["param_counts"],
        "data_gradient_active_total": arm1b.get("data_gradient_active_total"),
        "wall_s": arm1b["wall_s"],
        "behavior": {k: v for k, v in raw_behavior.items() if k.startswith("ds")},
        **fc_metrics,
        "glm_group_summary": glm_group_summary,
    }
    record["key_endpoints"] = extract_key_endpoints(record)
    return record


def paired_t_ci95(vals_a: Sequence[float], vals_b: Sequence[float]) -> Dict[str, Any]:
    """Compute paired seed difference `a - b` and exact Student-t 95% CI (`df = n - 1`)."""
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError(f"Need matched 1D arrays with n >= 2, got {a.shape} vs {b.shape}")
    diff = a - b
    n = int(diff.size)
    df = n - 1
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    se_d = sd_d / float(np.sqrt(n))
    t_crit = float(sp_stats.t.ppf(0.975, df=df))
    half = t_crit * se_d
    return {
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "per_seed_diff": [float(x) for x in diff],
        "n_seeds": n,
        "df": df,
        "n_seeds_improved": int(np.sum(diff > 0.0)),
        "seed_paired_t_ci95": [mean_d - half, mean_d + half],
    }


def summarize_arm_seeds(seed_runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate key scalar endpoints (`mean`, `sd`, `min`, `max`, `per_seed`) over seeds."""
    keys = list(seed_runs[0]["key_endpoints"].keys())
    summary: Dict[str, Any] = {}
    for k in keys:
        vals = np.array([float(r["key_endpoints"][k]) for r in seed_runs], dtype=float)
        summary[k] = {
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "per_seed": {str(r["seed"]): float(r["key_endpoints"][k]) for r in seed_runs},
        }
    return {
        "n_seeds": len(seed_runs),
        "seeds": [int(r["seed"]) for r in seed_runs],
        "param_counts": seed_runs[0]["param_counts"],
        "data_gradient_active_total": seed_runs[0]["data_gradient_active_total"],
        "disabled_seeg_output_parameter_count": seed_runs[0]["disabled_seeg_output_parameter_count"],
        "mean_wall_s": float(np.mean([r["wall_s"] for r in seed_runs])),
        "endpoints": summary,
    }


def compute_paired_comparisons(arms_by_seed: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Compute `seed_paired_t_ci95` (`df=2`) vs base and key factorial contrasts."""
    pairs = [
        ("hrf_subspace_sustained_minus_base", "hrf_subspace_sustained", "hrf_static_conj_base"),
        ("hrf_full_pulv16_minus_base", "hrf_full_pulv16", "hrf_static_conj_base"),
        ("hrf_full_pulv16_endog_minus_base", "hrf_full_pulv16_endog", "hrf_static_conj_base"),
        ("hrf_full_pulv16_minus_subspace_sustained", "hrf_full_pulv16", "hrf_subspace_sustained"),
        ("hrf_full_pulv16_endog_minus_pulv16", "hrf_full_pulv16_endog", "hrf_full_pulv16"),
    ]
    out: Dict[str, Any] = {}
    for comp_name, arm_a, arm_b in pairs:
        if arm_a not in arms_by_seed or arm_b not in arms_by_seed:
            continue
        runs_a = sorted(arms_by_seed[arm_a], key=lambda r: r["seed"])
        runs_b = sorted(arms_by_seed[arm_b], key=lambda r: r["seed"])
        assert [r["seed"] for r in runs_a] == [r["seed"] for r in runs_b]
        ep_keys = list(runs_a[0]["key_endpoints"].keys())
        out[comp_name] = {
            k: paired_t_ci95(
                [r["key_endpoints"][k] for r in runs_a],
                [r["key_endpoints"][k] for r in runs_b],
            )
            for k in ep_keys
        }
    return out


def select_best_pulvinar_arm(arms_by_seed: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Deterministically pick between `hrf_full_pulv16` and `hrf_full_pulv16_endog`.

    Pre-registered rule: compare mean (`N=3` seeds) held-out model-backbone specificity
    across global `hold3` and within-UCLA `hold2`, i.e.
    `0.5 * (model_bb_hold3_delta_spec + model_bb_within_ucla_hold2_delta_spec)`,
    tie-broken by `emp_bb_within_ucla_hold2_delta_spec`, then `raw_fc_hold3`,
    defaulting to `hrf_full_pulv16_endog` on exact ties.
    """
    candidates = ("hrf_full_pulv16_endog", "hrf_full_pulv16")
    scored = []
    for name in candidates:
        runs = arms_by_seed[name]
        mbb_h3 = float(np.mean([r["key_endpoints"]["model_bb_hold3_delta_spec"] for r in runs]))
        mbb_u2 = float(np.mean([r["key_endpoints"]["model_bb_within_ucla_hold2_delta_spec"] for r in runs]))
        ebb_u2 = float(np.mean([r["key_endpoints"]["emp_bb_within_ucla_hold2_delta_spec"] for r in runs]))
        raw_h3 = float(np.mean([r["key_endpoints"]["raw_fc_hold3"] for r in runs]))
        score = 0.5 * (mbb_h3 + mbb_u2)
        scored.append(
            {
                "arm": name,
                "selection_score": score,
                "model_bb_hold3_delta_spec_mean": mbb_h3,
                "model_bb_within_ucla_hold2_delta_spec_mean": mbb_u2,
                "emp_bb_within_ucla_hold2_delta_spec_mean": ebb_u2,
                "raw_fc_hold3_mean": raw_h3,
            }
        )
    winner = max(
        scored,
        key=lambda x: (
            x["selection_score"],
            x["emp_bb_within_ucla_hold2_delta_spec_mean"],
            x["raw_fc_hold3_mean"],
            1 if x["arm"] == "hrf_full_pulv16_endog" else 0,
        ),
    )
    return {
        "rule": (
            "Maximize mean 0.5*(model_bb_hold3_delta_spec + model_bb_within_ucla_hold2_delta_spec) "
            "over N=3 seeds (tie-break: emp_bb_within_ucla_hold2_delta_spec, then raw_fc_hold3)."
        ),
        "selected_arm": winner["arm"],
        "candidates": scored,
    }


def scan_privacy(text: str) -> Dict[str, Any]:
    """Scan serialized JSON text against strict privacy regexes before saving."""
    hits = [name for name, pat in PRIVACY_FORBIDDEN_PATTERNS if re.search(pat, text)]
    if hits:
        raise ValueError(f"Privacy scan failed with forbidden pattern hits: {hits}")
    return {
        "hits": 0,
        "pattern_names": [name for name, _ in PRIVACY_FORBIDDEN_PATTERNS],
        "scope": "full serialized JSON payload excluding pattern names; zero private inputs read",
    }


def _load_human_and_baselines(openneuro_data: Dict[str, np.ndarray], stage1b_json_path: Optional[Path]) -> Tuple[Any, Any]:
    if stage1b_json_path is not None and stage1b_json_path.exists():
        s1b = json.loads(stage1b_json_path.read_text())
        return s1b.get("human_reference"), s1b.get("baselines")
    tri = np.triu_indices(100, 1)
    tr_fc = np.stack([openneuro_data[p + "_train_fc"][tri] for p in PREFIX]).astype(float)
    te_fc = np.stack([openneuro_data[p + "_test_fc"][tri] for p in PREFIX]).astype(float)
    bb = tr_fc[list(SUP_IDX)].mean(0)
    loto = (tr_fc.sum(0)[None] - tr_fc) / 8.0
    loto_r = np.array([pearson_corr(x, y) for x, y in zip(loto, te_fc)])
    return None, {
        "LOTO_mean_FC": {
            "per_task_r": dict(zip(TASKS, loto_r.tolist())),
            "mean_r": float(loto_r.mean()),
            "reference_six_mean_r": float(loto_r[list(SUP_IDX)].mean()),
            "designated_three_holdout_mean_r": float(loto_r[list(HELD_IDX)].mean()),
        },
        "six_supervised_mean_FC": {
            "per_task_r": dict(zip(TASKS, [pearson_corr(bb, t) for t in te_fc])),
        },
    }


def assemble_stage4c_report(
    runs_dir: Path,
    openneuro_npz: Path,
    seeg_npz: Path,
    stage1b_rollout: Optional[Path] = None,
    stage1b_json: Optional[Path] = None,
    colab_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Score all downloaded Gate 3 arms and structural controls into the final JSON artifact."""
    open_d = dict(np.load(openneuro_npz, allow_pickle=False))
    assert all(v.dtype.kind in "biufc" for v in open_d.values()), "OpenNeuro bundle must be numeric"
    assert sha256_file(openneuro_npz) == OPENNEURO_V3_SHA256

    anatomy = load_schaefer100_anatomy("vbjax/app/visual_search/schaefer100_hcp.npz")
    E_harm10 = np.asarray(tr.compute_connectome_harmonics(anatomy["c_anat"], 10), dtype=float)
    pinv_harm10 = np.linalg.pinv(E_harm10)

    arms_by_seed: Dict[str, List[Dict[str, Any]]] = {}
    for arm_name in GATE3_MAIN_ARMS:
        seed_list = []
        for seed in GATE3_SEEDS:
            run_tag = f"{arm_name}_s{seed}"
            seed_list.append(
                score_single_run(
                    arm_name=arm_name,
                    seed=seed,
                    connectome_mode="real",
                    ckpt_path=runs_dir / f"{run_tag}_ckpt.npz",
                    report_path=runs_dir / f"{run_tag}_report.json",
                    rollout_path=runs_dir / f"{run_tag}_rollout.npz",
                    manifest_path=runs_dir / f"{run_tag}_manifest.json",
                    openneuro_data=open_d,
                    E_harm10=E_harm10,
                    pinv_harm10=pinv_harm10,
                )
            )
        arms_by_seed[arm_name] = seed_list

    arm_aggregates = {arm: summarize_arm_seeds(runs) for arm, runs in arms_by_seed.items()}
    paired = compute_paired_comparisons(arms_by_seed)
    selection = select_best_pulvinar_arm(arms_by_seed)
    best_arm = selection["selected_arm"]

    real_s42 = next(r for r in arms_by_seed[best_arm] if r["seed"] == 42)
    ctrl_runs: Dict[str, Dict[str, Any]] = {}
    ctrl_deltas: Dict[str, Dict[str, float]] = {}
    for label, cmode, tag_suffix in (
        ("Shuf-SC", "shuffled", "shufsc"),
        ("Zero-SC", "zero", "zerosc"),
    ):
        run_tag = f"{best_arm}_{tag_suffix}_s42"
        rec = score_single_run(
            arm_name=best_arm,
            seed=42,
            connectome_mode=cmode,
            ckpt_path=runs_dir / f"{run_tag}_ckpt.npz",
            report_path=runs_dir / f"{run_tag}_report.json",
            rollout_path=runs_dir / f"{run_tag}_rollout.npz",
            manifest_path=runs_dir / f"{run_tag}_manifest.json",
            openneuro_data=open_d,
            E_harm10=E_harm10,
            pinv_harm10=pinv_harm10,
        )
        ctrl_runs[label] = rec
        ctrl_deltas[f"Real_minus_{label}"] = {
            k: float(real_s42["key_endpoints"][k] - rec["key_endpoints"][k])
            for k in real_s42["key_endpoints"]
        }

    s1b_ref = (
        score_stage1b_reference(stage1b_rollout, stage1b_json, open_d, E_harm10, pinv_harm10)
        if stage1b_rollout is not None and stage1b_json is not None
        else None
    )
    human_ref, baselines = _load_human_and_baselines(open_d, stage1b_json)

    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        git_head = "unknown"

    sessions_out = subprocess.check_output(
        [str(Path.home() / ".local/bin/colab"), "sessions"], text=True, stderr=subprocess.STDOUT
    ).strip()

    result: Dict[str, Any] = {
        "schema_version": "stage4c_gate3_bold_routing_v1",
        "provenance": {
            "git_head": git_head,
            "openneuro_v3_sha256": sha256_file(openneuro_npz),
            "anonymized_seeg_v4_sha256": sha256_file(seeg_npz),
            "uploaded_data_bundles": [openneuro_npz.name, seeg_npz.name],
            "task_order": list(TASKS),
            "designated_neural_holdouts": list(HOLDOUT_TASKS),
            "seeds": list(GATE3_SEEDS),
            "sEEG_training_weights": {"speech": 0.0, "music": 0.0, "include_seeg_music": False},
            "ds004302_audio_input_mode": "16_fast_features_only_use_tribe_features_false",
            "seeg_readout_mode": "linear_y",
            "precision_mode": "static_gain",
            "zero_leakage_convention": (
                "All empirical and model/zscore backbones average strictly over the 6 supervised tasks (SUP_IDX); "
                "zero held-out task train or simulated FCs enter any backbone."
            ),
            "top1_convention": "Strict own-task argmax; ties count as failures.",
            "zero_sc_mathematical_behavior": ZERO_SC_MATHEMATICAL_BEHAVIOR,
        },
        "human_reference": human_ref,
        "baselines": baselines,
        "stage1b_reference": s1b_ref,
        "arm_aggregates": arm_aggregates,
        "runs_by_arm": arms_by_seed,
        "paired_comparisons": paired,
        "structural_control_selection": selection,
        "structural_controls": {
            "base_arm": best_arm,
            "seed": 42,
            "Real-SC": real_s42,
            **ctrl_runs,
            "deltas": ctrl_deltas,
        },
        "colab_session_cleanup": {
            "owned_session": "c3-bold",
            "session_status": sessions_out,
            "c3_bold_stopped": "c3-bold" not in sessions_out,
            **(colab_info or {}),
        },
    }
    raw_text = json.dumps(result, indent=2, allow_nan=False)
    result["privacy_scan"] = scan_privacy(raw_text)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Score Gate 3 HRF-BOLD routing runs into Stage 4C JSON.")
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--openneuro-npz", type=Path, required=True)
    ap.add_argument("--seeg-npz", type=Path, required=True)
    ap.add_argument("--stage1b-rollout", type=Path, default=None)
    ap.add_argument("--stage1b-json", type=Path, default=Path("docs/multitask/results/stage1b_hrf_bold_transfer.json"))
    ap.add_argument("--colab-info-json", type=Path, default=None)
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("docs/multitask/results/stage4c_gate3_bold_routing.json"),
    )
    args = ap.parse_args()
    colab_info = json.loads(args.colab_info_json.read_text()) if args.colab_info_json and args.colab_info_json.exists() else None
    result = assemble_stage4c_report(
        runs_dir=args.runs_dir,
        openneuro_npz=args.openneuro_npz,
        seeg_npz=args.seeg_npz,
        stage1b_rollout=args.stage1b_rollout,
        stage1b_json=args.stage1b_json,
        colab_info=colab_info,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {args.output} (PRIVACY_SCAN_HITS=0)")


if __name__ == "__main__":
    main()
