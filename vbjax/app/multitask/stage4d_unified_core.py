"""Stage 4D Unified Core Triad Check: joint cognitive, HRF-BOLD, and causal v4 sEEG evaluation.

Combines the validated Stage 4 upgrades across Gates 1-3 (`use_conj_coincidence=True`,
`nr_eps_lin=0.12`, `thal_rank=16`, `trainable_kv=True`, `temporal_basis_k=4`,
`use_subspace_routing=True`, `sustained_kv_mix=0.20`, `intrinsic_noise_std=0.0`) under
calibrated `precision_mode="static_gain"` (`b_node_init=-0.35`) and compares head-to-head
against the matched `core_static_base` control (`N=3` seeds `42, 43, 44`, `500` steps).

Active core OpenNeuro tasks (`6` tasks, `3` supervised + `3` neural held out):
  - `ds000116` (Oddball; neural held out)
  - `ds000148` (2-Back WM; neural supervised)
  - `ds003500` (Visual Search; neural supervised on `arr_sng` only, `conj_feat` off)
  - `ds000030_stopsignal` (`P1` UCLA; neural supervised)
  - `ds000030_taskswitch` (`P3` UCLA; neural held out)
  - `ds000030_bart` (`P5` UCLA; neural held out)
Parked tasks (zero training weight and zero training gradient):
  - `ds004302` (`P2`), `ds001715` (`P4`), `ds000212` (`P6`), plus clinical maps & `conj_feat`.
Joint sEEG streams:
  - Causal `v4` Speech (`w_seeg_speech=1.0`) and Music (`w_seeg_music=1.0`) with
    `use_tribe_features=False` (`fast16`) and `seeg_readout_mode="linear_y"`.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

import vbjax.app.multitask.trainer as tr
from vbjax.app.multitask.gate2_seeg_strf import (
    TRF_TAPS_500MS,
    WARMUP_STEPS as SEEG_WARMUP_STEPS,
    fit_y_only_ridge,
    lagged_causal,
    make_seeg_scorer,
    paired_seed_mean_bootstrap_ci,
    paired_seed_t_ci95_from_vectors,
    residual_to_trf_analysis,
    ridge_predict_seeg,
    rollout_seeg_checkpoint,
    score_both_cohorts,
    summarize_paired_seed_diffs,
    summarize_seed_vs_scalar_baseline,
    summarize_seeds,
)
from vbjax.app.multitask.gate3_bold_routing import (
    OPENNEURO_V3_SHA256,
    PRIVACY_FORBIDDEN_PATTERNS,
    SUP_IDX as ALL9_SUP_IDX,
    PREFIX as ALL9_PREFIX,
    corr_matrix,
    pearson_corr,
    score_map,
    sha256_file,
    zscore_rows,
)
from vbjax.app.multitask.trainer import (
    M1_NODES,
    MultiTaskTrainerConfig,
    N_TRIALS,
    T_CUE,
    T_TRIAL,
    _compute_auroc_np,
    _materialize_core_params,
    evaluate_multitask,
    load_multitask_checkpoint,
    load_schaefer100_anatomy,
)
from vbjax.app.multitask.vsearch_binding_diag import verify_pooled_v1_shortcut_invariance
from vbjax.multitask_ct_mhsa import make_zero_state, rollout_multitask

CORE_TASKS: Tuple[str, ...] = (
    "ds000116",
    "ds000148",
    "ds003500",
    "ds000030_stopsignal",
    "ds000030_taskswitch",
    "ds000030_bart",
)
CORE_PREFIX: Tuple[str, ...] = ("d116", "d148", "d3500", "d30", "d030sw", "bart")
CORE_EV_SEEDS: Tuple[int, ...] = (116, 148, 3500, 301, 303, 305)
CORE_SUP_IDX: Tuple[int, ...] = (1, 2, 3)  # ds000148, ds003500, ds000030_stopsignal
CORE_HELD_IDX: Tuple[int, ...] = (0, 4, 5)  # ds000116, ds000030_taskswitch, ds000030_bart
CORE_UCLA_IDX: Tuple[int, ...] = (3, 4, 5)  # stopsignal (sup), taskswitch (held), bart (held)
PARKED_TASKS: Tuple[str, ...] = ("ds004302", "ds001715", "ds000212")
HOLDOUT_TASKS: Tuple[str, ...] = ("ds000116", "ds000030_taskswitch", "ds000030_bart")
STAGE4D_SEEDS: Tuple[int, ...] = (42, 43, 44)

CORE_MAP_VARS: Tuple[Tuple[str, str], ...] = (
    ("d116_train_glm_tgt_std", "glm1"),
    ("d148_train_glm_tgt_dist", "glm2_td"),
    ("d148_train_glm_lure_dist", "glm2_ld"),
    ("d3500_train_glm_arr_sng", "glm3_as"),
    ("d3500_train_glm_conj_feat", "glm3_cf"),
    ("d30_train_glm_stop_go", "glm_sg"),
    ("d30_train_glm_unsucc_succ", "glm_us"),
    ("d30_train_glm_go_base", "glm_gb"),
    ("d030sw_train_glm_sw_ns", "glm_sw"),
    ("d030sw_train_glm_incong_cong", "glm_in"),
    ("d030sw_train_glm_long_short_csi", "glm_lo"),
    ("bart_train_glm_risk_param", "glm_rk"),
    ("bart_train_glm_explode_accept", "glm_ea"),
    ("bart_train_glm_cashout_accept", "glm_ca"),
)

STAGE4D_ARMS: Dict[str, Dict[str, Any]] = {
    "core_static_base": {
        "use_conj_coincidence": True,
        "nr_eps_lin": 0.0,
        "thal_rank": 0,
        "trainable_kv": False,
        "temporal_basis_k": 0,
        "use_subspace_routing": False,
        "sustained_kv_mix": 0.0,
        "intrinsic_noise_std": 0.0,
    },
    "core_stage4_unified": {
        "use_conj_coincidence": True,
        "nr_eps_lin": 0.12,
        "thal_rank": 16,
        "trainable_kv": True,
        "temporal_basis_k": 4,
        "use_subspace_routing": True,
        "sustained_kv_mix": 0.20,
        "intrinsic_noise_std": 0.0,
    },
}


def build_stage4d_config(
    arm_name: str,
    seed: int = 42,
    n_steps: int = 500,
    connectome_mode: str = "real",
) -> MultiTaskTrainerConfig:
    """Return locked Stage 4D unified core `MultiTaskTrainerConfig` for `arm_name`."""
    if arm_name not in STAGE4D_ARMS:
        raise ValueError(f"Unknown Stage 4D arm {arm_name!r}; expected {sorted(STAGE4D_ARMS)}")
    if connectome_mode not in ("real", "shuffled", "zero"):
        raise ValueError(f"Unknown connectome_mode={connectome_mode!r}")
    kw = STAGE4D_ARMS[arm_name]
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
        include_seeg_music=True,
        n_steps=int(n_steps),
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
        w_4302=0.0,
        w_taskswitch=1.0,
        w_dts=0.0,
        w_bart=1.0,
        w_212=0.0,
        w_seeg_speech=1.0,
        w_seeg_music=1.0,
        w_lex_pred=0.0,
        w_music_pred=0.0,
        dts_noise_std=0.85,
        batch_openneuro=12,
        batch_seeg=4,
        batch_4302=4,
        avh_epoch_steps=100,
        seeg_checkpoint_block=20,
        seeg_warmup_steps=SEEG_WARMUP_STEPS,
        eval_every=100,
        bold_mode="hrf",
        freeze_conn_mult=True,
        tie_node_bias=True,
        tie_prec_beta=True,
        supervise_d3500_conj_feat=False,
        seeg_readout_mode="linear_y",
        p300_window_mode="late_300_500ms",
        seeg_a1_lags=0,
        nr_eps_lin=float(kw["nr_eps_lin"]),
        b_node_init=-0.35,
        thal_rank=int(kw["thal_rank"]),
        thal_scale=0.35,
        use_conj_coincidence=bool(kw["use_conj_coincidence"]),
        trainable_kv=bool(kw["trainable_kv"]),
        temporal_basis_k=int(kw["temporal_basis_k"]),
        use_subspace_routing=bool(kw["use_subspace_routing"]),
        sustained_kv_mix=float(kw["sustained_kv_mix"]),
        intrinsic_noise_std=float(kw["intrinsic_noise_std"]),
    )


def build_stage4d_cli_flags(
    arm_name: str,
    openneuro_npz: str,
    seeg_npz: str,
    out_dir: str,
    run_name: str,
    seed: int = 42,
    n_steps: Optional[int] = None,
    connectome_mode: str = "real",
) -> List[str]:
    """Construct exact `vbjax.app.multitask.run_train` CLI flags matching `build_stage4d_config`."""
    cfg = build_stage4d_config(arm_name=arm_name, seed=seed, connectome_mode=connectome_mode)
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
        "--w-116", str(cfg.w_116),
        "--w-148", str(cfg.w_148),
        "--w-3500", str(cfg.w_3500),
        "--w-stopsignal", str(cfg.w_stopsignal),
        "--w-4302", str(cfg.w_4302),
        "--w-taskswitch", str(cfg.w_taskswitch),
        "--w-dts", str(cfg.w_dts),
        "--w-bart", str(cfg.w_bart),
        "--w-212", str(cfg.w_212),
        "--w-seeg-speech", str(cfg.w_seeg_speech),
        "--w-seeg-music", str(cfg.w_seeg_music),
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
        "--temporal-basis-k", str(cfg.temporal_basis_k),
        "--sustained-kv-mix", str(cfg.sustained_kv_mix),
        "--intrinsic-noise-std", str(cfg.intrinsic_noise_std),
        "--precision", cfg.matmul_precision,
        "--seed", str(cfg.seed),
        "--holdout-neural-tasks", *cfg.holdout_neural_tasks,
    ]
    if cfg.use_conj_coincidence:
        flags.append("--use-conj-coincidence")
    if cfg.trainable_kv:
        flags.append("--trainable-kv")
    if cfg.use_subspace_routing:
        flags.append("--use-subspace-routing")
    return flags


def verify_stage4d_checkpoint_locks(
    ckpt_path: Path | str,
    expected_cfg: MultiTaskTrainerConfig,
) -> Dict[str, Any]:
    """Assert locked configuration, parameter shapes, parked task weights, and finiteness."""
    with np.load(ckpt_path, allow_pickle=False) as ck:
        nonfinite = [k for k in ck.files if ck[k].dtype.kind in "biufc" and not np.isfinite(ck[k]).all()]
        if nonfinite:
            raise ValueError(f"Nonfinite checkpoint arrays in {ckpt_path}: {nonfinite}")
        cfg_json = json.loads(str(ck["meta__config_json"]))
        assert cfg_json["bold_mode"] == "hrf"
        assert cfg_json["precision_mode"] == "static_gain"
        assert abs(float(cfg_json["b_node_init"]) - (-0.35)) < 1e-6
        assert cfg_json["p300_window_mode"] == "late_300_500ms"
        assert cfg_json["freeze_conn_mult"] and cfg_json["tie_node_bias"] and cfg_json["tie_prec_beta"]
        assert not cfg_json["supervise_d3500_conj_feat"]
        assert not cfg_json["use_tribe_features"]
        assert cfg_json["seeg_readout_mode"] == "linear_y"
        assert cfg_json["use_conj_coincidence"] is True
        assert tuple(cfg_json["holdout_neural_tasks"]) == HOLDOUT_TASKS
        assert cfg_json["w_4302"] == 0.0 and cfg_json["w_dts"] == 0.0 and cfg_json["w_212"] == 0.0
        assert cfg_json["w_seeg_speech"] == 1.0 and cfg_json["w_seeg_music"] == 1.0
        for field in (
            "nr_eps_lin",
            "thal_rank",
            "trainable_kv",
            "temporal_basis_k",
            "use_subspace_routing",
            "sustained_kv_mix",
            "intrinsic_noise_std",
        ):
            assert cfg_json[field] == getattr(expected_cfg, field), (
                f"Mismatch on {field}: {cfg_json[field]} != {getattr(expected_cfg, field)}"
            )
        assert ck["core__b_node"].shape == (1, 64)
        assert ck["core__prec_log_beta"].shape == (1,)
        assert np.count_nonzero(ck["core__conn_log_mult"]) == 0
        assert ck["seeg__W_audio_in"].shape == (16, 64)
        assert ck["seeg__W_seeg_y"].shape == (100, 64)
        return {
            "conn_log_mult_all_zero": True,
            "b_node_shape": list(ck["core__b_node"].shape),
            "prec_log_beta_shape": list(ck["core__prec_log_beta"].shape),
            "w_audio_in_shape": list(ck["seeg__W_audio_in"].shape),
            "w_seeg_y_shape": list(ck["seeg__W_seeg_y"].shape),
            "parked_tasks_zero_weight": True,
        }


def _core_specificity(m: np.ndarray, indices: Optional[Sequence[int]] = None, names: Sequence[str] = CORE_TASKS) -> Dict[str, Any]:
    """Compute diagonal, off-diagonal mean, delta_spec, and strict top-1 accuracy."""
    arr = np.asarray(m, dtype=float)
    ids = list(range(len(arr))) if indices is None else list(indices)
    rows = []
    for i in ids:
        diag = float(arr[i, i])
        off_arr = np.delete(arr[i], i)
        off = float(off_arr.mean())
        rows.append(
            {
                "task": names[i],
                "diag": diag,
                "offdiag": off,
                "delta_spec": diag - off,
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


def _summarize_core_ucla(mat_6x6: np.ndarray, ucla: Sequence[int] = CORE_UCLA_IDX) -> Dict[str, Any]:
    """Summarize the `3x3` active UCLA (`StopSignal`, `TaskSwitch`, `BART`) block."""
    names = tuple(CORE_TASKS[i] for i in ucla)
    u = np.asarray(mat_6x6, dtype=float)[np.ix_(ucla, ucla)]
    pair = u[1:, 1:]
    return {
        "matrix": u.tolist(),
        "all": _core_specificity(u, names=names),
        "supervised": _core_specificity(u, (0,), names=names),
        "heldout": _core_specificity(u, (1, 2), names=names),
        "heldout_taskswitch_vs_bart_2x2": {
            "tasks": [CORE_TASKS[ucla[1]], CORE_TASKS[ucla[2]]],
            "matrix": pair.tolist(),
            "diag": float(np.trace(pair) / 2.0),
            "offdiag": float((pair[0, 1] + pair[1, 0]) / 2.0),
            "delta_spec": float((pair[0, 0] + pair[1, 1] - pair[0, 1] - pair[1, 0]) / 2.0),
            "top1_accuracy": float((int(pair[0, 0] > pair[0, 1]) + int(pair[1, 1] > pair[1, 0])) / 2.0),
        },
    }


def score_core_fc_residuals(
    sim_fc_6: np.ndarray,
    tr_fc_6: np.ndarray,
    te_fc_6: np.ndarray,
    *,
    resid_fc_6: Optional[np.ndarray] = None,
    emp_bb_sup6: Optional[np.ndarray] = None,
    all9_loto_r: Optional[np.ndarray] = None,
    core_held: Sequence[int] = CORE_HELD_IDX,
    core_sup: Sequence[int] = CORE_SUP_IDX,
    core_ucla: Sequence[int] = CORE_UCLA_IDX,
) -> Dict[str, Any]:
    """Score Stage 4D 6-task HRF-BOLD FC with zero-leakage `core_sup3` backbones.

    Zero-leakage rules:
    - `emp_bb_core_sup3 = mean_{k in core_sup}(tr_fc_6[k])` (strictly supervised active core).
    - `sim_bb_core_sup3 = mean_{k in core_sup}(sim_fc_6[k])` (strictly supervised active core).
    - No held-out (`116, taskswitch, bart`) or parked (`4302, dts, 212`) FCs enter these backbones.
    - If `emp_bb_sup6` (from Stage 1B/4C) is supplied, it is reported separately as an empirical comparator.
    """
    sim = np.asarray(sim_fc_6, dtype=float)
    tr_a = np.asarray(tr_fc_6, dtype=float)
    te_a = np.asarray(te_fc_6, dtype=float)
    sup_l = list(core_sup)
    held_l = list(core_held)
    ucla_l = list(core_ucla)

    emp_bb_core = tr_a[sup_l].mean(axis=0)
    sim_bb_core = sim[sup_l].mean(axis=0)

    raw_m = corr_matrix(sim, te_a)
    emp_core_m = corr_matrix(sim - emp_bb_core[None, :], te_a - emp_bb_core[None, :])
    model_core_m = corr_matrix(sim - sim_bb_core[None, :], te_a - emp_bb_core[None, :])

    z_sim = zscore_rows(sim)
    z_tr = zscore_rows(tr_a)
    z_te = zscore_rows(te_a)
    z_sim_bb = z_sim[sup_l].mean(axis=0)
    z_emp_bb = z_tr[sup_l].mean(axis=0)
    z_model_m = corr_matrix(z_sim - z_sim_bb[None, :], z_te - z_emp_bb[None, :])

    sim_diff_std_all = float(np.std(sim - sim_bb_core[None, :], axis=-1).mean())
    sim_diff_std_ucla = float(np.std(sim[ucla_l] - sim_bb_core[None, :], axis=-1).mean())
    emp_diff_std_all = float(np.std(te_a - emp_bb_core[None, :], axis=-1).mean())
    emp_diff_std_ucla = float(np.std(te_a[ucla_l] - emp_bb_core[None, :], axis=-1).mean())

    def _pack(m):
        return {
            "matrix": m.tolist(),
            "all": _core_specificity(m),
            "supervised": _core_specificity(m, sup_l),
            "heldout": _core_specificity(m, held_l),
        }

    out: Dict[str, Any] = {
        "raw_FC": _pack(raw_m),
        "raw_fc_mean_supervised": float(np.diag(raw_m)[sup_l].mean()),
        "raw_fc_mean_holdout": float(np.diag(raw_m)[held_l].mean()),
        "residual_FC_core_emp_bb": _pack(emp_core_m),
        "model_backbone_residual_FC": _pack(model_core_m),
        "zscore_backbone_residual_FC": _pack(z_model_m),
        "within_UCLA_core_emp_bb": _summarize_core_ucla(emp_core_m, ucla=ucla_l),
        "within_UCLA_model_backbone": _summarize_core_ucla(model_core_m, ucla=ucla_l),
        "within_UCLA_zscore_backbone": _summarize_core_ucla(z_model_m, ucla=ucla_l),
        "residual_fc_scale_diagnostic": {
            "sim_diff_std_all": sim_diff_std_all,
            "sim_diff_std_ucla": sim_diff_std_ucla,
            "emp_diff_std_all": emp_diff_std_all,
            "emp_diff_std_ucla": emp_diff_std_ucla,
            "sim_to_emp_std_ratio_all": float(sim_diff_std_all / max(emp_diff_std_all, 1e-12)),
            "sim_to_emp_std_ratio_ucla": float(sim_diff_std_ucla / max(emp_diff_std_ucla, 1e-12)),
        },
    }
    if resid_fc_6 is not None:
        out["task_regressed_FC_vs_empirical_total"] = _pack(corr_matrix(np.asarray(resid_fc_6, dtype=float), te_a))
    if emp_bb_sup6 is not None:
        emp6 = np.asarray(emp_bb_sup6, dtype=float)
        emp6_m = corr_matrix(sim - emp6[None, :], te_a - emp6[None, :])
        out["residual_FC_stage1b_emp_bb_sup6_comparator"] = _pack(emp6_m)
        out["within_UCLA_stage1b_emp_bb_sup6_comparator"] = _summarize_core_ucla(emp6_m, ucla=ucla_l)
    if all9_loto_r is not None:
        gain = np.arctanh(np.clip(np.diag(raw_m), -0.999999, 0.999999)) - np.arctanh(
            np.clip(np.asarray(all9_loto_r, dtype=float), -0.999999, 0.999999)
        )
        out["mean_heldout_fisher_z_gain_over_all9_LOTO"] = float(gain[held_l].mean())
    return out


def _score_core_glm_contrasts(
    z_rollout: Any,
    openneuro_data: Dict[str, np.ndarray],
    E_harm10: np.ndarray,
    pinv_harm10: np.ndarray,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Score the active core GLM contrasts (`6` supervised, `7` held-out, `1` dropped exploratory)."""
    glm: Dict[str, Any] = {}
    map_keys = [
        k.removeprefix("map__")
        for k in z_rollout.files
        if k.startswith("map__")
        and k.removeprefix("map__") in openneuro_data
        and k.removeprefix("map__").replace("_train_", "_test_") in openneuro_data
    ]
    for train_key in sorted(map_keys):
        test_key = train_key.replace("_train_", "_test_")
        pred = np.asarray(z_rollout["map__" + train_key])
        t_tr = openneuro_data[train_key]
        t_te = openneuro_data[test_key]
        ti = next(
            i for i, pre in sorted(enumerate(CORE_PREFIX), key=lambda x: -len(x[1])) if train_key.startswith(pre + "_")
        )
        dropped = train_key == "d3500_train_glm_conj_feat"
        supervised = (ti in CORE_SUP_IDX) and (not dropped)
        tr_sc = score_map(pred, t_tr)
        te_sc = score_map(pred, t_te)
        glm[test_key] = {
            "task": CORE_TASKS[ti],
            "supervised": supervised,
            "exploratory_dropped": dropped,
            "train_glm_cos": tr_sc["cosine"],
            "test_glm_cos": te_sc["cosine"],
            "train_test_cos_gap": tr_sc["cosine"] - te_sc["cosine"],
            "train": tr_sc,
            "test": te_sc,
        }
    groups = {}
    for gname, fn in (
        ("supervised", lambda x: x["supervised"]),
        ("heldout", lambda x: (not x["supervised"]) and (not x["exploratory_dropped"])),
        ("dropped_exploratory", lambda x: x["exploratory_dropped"]),
    ):
        keys = [k for k, v in glm.items() if fn(v)]
        groups[gname] = {
            "n_contrasts": len(keys),
            "mean_train_glm_cos": float(np.mean([glm[k]["train_glm_cos"] for k in keys])) if keys else None,
            "mean_test_glm_cos": float(np.mean([glm[k]["test_glm_cos"] for k in keys])) if keys else None,
            "mean_train_test_cos_gap": float(np.mean([glm[k]["train_test_cos_gap"] for k in keys])) if keys else None,
        }
    return glm, groups


def capture_core_evaluation(
    evaluate_fn,
    out_path: Path | str,
    *args,
    **kwargs,
) -> Dict[str, Any]:
    """Run exact `evaluate_multitask` on the 6 active core OpenNeuro tasks while capturing HRF/GLM outputs."""
    original = tr._bold_from_trials
    arrays: Dict[str, Any] = {}
    local: Dict[str, Any] = {}

    def bold(*a, **k):
        result = original(*a, **k)
        seed = k.get("seed", a[4] if len(a) > 4 else None)
        idx = CORE_EV_SEEDS.index(seed)
        for name in ("fc_total", "fc_residual", "glm_betas"):
            arrays[f"{CORE_TASKS[idx]}__{name}"] = np.asarray(result[name])
        return result

    def profile(frame, event, arg):
        if event == "return" and frame.f_code is evaluate_fn.__code__:
            local.update(frame.f_locals)

    old_profile = sys.getprofile()
    tr._bold_from_trials = bold
    sys.setprofile(profile)
    try:
        metrics = evaluate_fn(*args, **kwargs)
    finally:
        sys.setprofile(old_profile)
        tr._bold_from_trials = original

    for key, var_name in CORE_MAP_VARS:
        arrays["map__" + key] = np.asarray(local[var_name])

    mask = (np.asarray(local["arr3"]) > 0.5) & (np.asarray(local["conj3"]) > 0.5)
    metrics["ds003500_test"]["beh_array_conjunction_auroc"] = _compute_auroc_np(
        np.asarray(local["p3"])[mask], np.asarray(local["t3"])[mask]
    )
    open_d = kwargs.get("openneuro_data", args[5])
    ev_open = kwargs.get("eval_batches_open", args[8])
    target_p300 = np.asarray(open_d["d116_test_p300"])
    metrics["ds000116_test"]["late_p300_topo_pearson_r"] = pearson_corr(
        np.asarray(local["p300_s"]), target_p300
    )

    # Verify pooled-V1 linear shortcut chance (= 0.5000) on identical ds003500 eval batch.
    ev3 = ev_open[2]
    b_ac_ok = verify_pooled_v1_shortcut_invariance(ev3[0], ev3[1], ev3[2], ev3[3], n_regions=int(ev3[0].shape[-2]))
    metrics["ds003500_test"]["pooled_v1_linear_ac_auroc"] = float(b_ac_ok["pooled_v1_linear_ac_auroc"])

    arrays["meta__metrics_json"] = np.array(json.dumps(metrics))
    arrays["meta__eval_batch_sizes"] = np.array([int(x[0].shape[1]) for x in ev_open], dtype=np.int32)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    return metrics


def eval_ds003500_b256(
    checkpoint: Path | str,
    seed_eval: int = 7777,
    batch_size: int = 256,
) -> Dict[str, Any]:
    """Evaluate checkpoint on a 256-epoch `ds003500` batch for precision subcondition AUROCs."""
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
    core_mat = _materialize_core_params(
        p,
        hp.n_regions,
        freeze_region_embed=(cfg.region_basis_mode == "harmonic"),
        freeze_conn_mult=cfg.freeze_conn_mult,
        tie_node_bias=cfg.tie_node_bias,
        tie_prec_beta=cfg.tie_prec_beta,
    )
    ext_b, lbl_b, arr_b, conj_b = tr.sample_ds003500_batch(
        np.random.default_rng(seed_eval), batch_size, cfg.d_model
    )
    m1_idx = jnp.asarray([i for i in M1_NODES if i < hp.n_regions] or [0], dtype=jnp.int32)
    win_idx = jnp.asarray(
        [np.arange(T_CUE + j * T_TRIAL + 2, T_CUE + j * T_TRIAL + 7) for j in range(N_TRIALS)]
    )
    probs_chunks = []
    bs = 64
    with jax.default_matmul_precision(cfg.matmul_precision):
        for s in range(0, batch_size, bs):
            eb = ext_b[:, s : s + bs]
            _, diag = rollout_multitask(core_mat, st, make_zero_state(eb.shape[1], hp, lag), eb, hp, use_checkpoint=False)
            m1 = jnp.mean(diag.y[:, :, m1_idx, 0], axis=-1)
            lg = core_mat.readout_scale * jnp.mean(m1[win_idx, :], axis=1).T + core_mat.readout_bias
            probs_chunks.append(np.asarray(jax.nn.sigmoid(lg)[:, 2:], dtype=float))
    p_np = np.concatenate(probs_chunks, axis=0)
    t_np = np.asarray(lbl_b)[:, 2:]
    a_np = np.asarray(arr_b)[:, 2:] > 0.5
    c_np = np.asarray(conj_b)[:, 2:] > 0.5
    sc_ok = verify_pooled_v1_shortcut_invariance(ext_b, lbl_b, arr_b, conj_b, n_regions=hp.n_regions)
    sub = {}
    for label, m in (
        ("Single-Feature", (~a_np) & (~c_np)),
        ("Single-Conjunction", (~a_np) & c_np),
        ("Array-Feature", a_np & (~c_np)),
        ("Array-Conjunction", a_np & c_np),
    ):
        sub[label] = float(_compute_auroc_np(p_np[m], t_np[m]))
    return {
        "n_epochs": int(batch_size),
        "n_array_conj_trials": int(sc_ok["n_array_conj_trials"]),
        "overall_auroc": float(_compute_auroc_np(p_np.ravel(), t_np.ravel())),
        "subconditions": sub,
        "pooled_v1_linear_ac_auroc": float(sc_ok["pooled_v1_linear_ac_auroc"]),
    }


def rollout_core_openneuro_checkpoint(
    checkpoint: Path | str,
    openneuro_data: Dict[str, np.ndarray],
    seeg_data: Dict[str, np.ndarray],
    out_path: Path | str,
) -> Dict[str, Any]:
    """Rebuild checkpoint and capture exact core 6-task `evaluate_multitask` HRF/BOLD rollout."""
    p, cfg, _, saved = load_multitask_checkpoint(str(checkpoint))
    assert cfg.w_4302 == 0.0 and cfg.w_dts == 0.0 and cfg.w_212 == 0.0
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
    # Pass ONLY active core UCLA external batches (park P4 DTS & P6 ds212, and keep w_4302=0.0).
    ext = {
        "stopsignal": tr.sample_ds000030_stopsignal_batch(rng, max(b, 32), cfg.d_model),
        "taskswitch": tr.sample_ds000030_taskswitch_batch(rng, max(b, 32), cfg.d_model),
        "bart": tr.sample_ds000030_bart_batch(rng, b, cfg.d_model),
    }
    return capture_core_evaluation(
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


def compute_v4_trf_references(
    seeg_data: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Compute strictly causal 500 ms linear TRF baselines & OOF train preds on `v4` fast16."""
    out: Dict[str, Any] = {}
    for cond in ("speech", "music"):
        st_tr = tr._slice_stim_features(np.asarray(seeg_data[f"{cond}_stim_train"], dtype=np.float32), False)
        st_va = tr._slice_stim_features(np.asarray(seeg_data[f"{cond}_stim_val"], dtype=np.float32), False)
        y_tr = np.asarray(seeg_data[f"{cond}_hga_train"], dtype=np.float32)
        y_un = np.asarray(seeg_data[f"{cond}_hga_val_unseencohort"], dtype=np.float32)
        y_tc = np.asarray(seeg_data[f"{cond}_hga_val_traincohort"], dtype=np.float32)
        mask = np.asarray(seeg_data[f"{cond}_parcel_cov_eval"], dtype=bool)
        pw = np.asarray(seeg_data[f"{cond}_parcel_weight"], dtype=np.float32)
        top10 = np.asarray(seeg_data[f"{cond}_top10_train_idx"], dtype=np.int32)
        score_fn = make_seeg_scorer(mask, pw, top10, warmup_steps=SEEG_WARMUP_STEPS)

        x_trf_tr = lagged_causal(st_tr, TRF_TAPS_500MS)
        x_trf_va = lagged_causal(st_va, TRF_TAPS_500MS)
        trf_val, trf_oof, trf_meta = ridge_predict_seeg(
            x_trf_tr, x_trf_va, y_tr, mask, warmup_steps=SEEG_WARMUP_STEPS, oof=True
        )
        trf_scores = score_both_cohorts(trf_val, y_un, y_tc, score_fn)
        out[cond] = {
            "fit": trf_meta,
            "scores": trf_scores,
            "trf_val": trf_val,
            "trf_oof": trf_oof,
            "y_tr": y_tr,
            "y_unseen": y_un,
            "y_traincohort": y_tc,
            "mask": mask,
            "score_fn": score_fn,
        }
    return out


def _paired_t_ci95(vals_a: Sequence[float], vals_b: Sequence[float], lower_is_better: bool = False) -> Dict[str, Any]:
    return paired_seed_t_ci95_from_vectors(vals_a, vals_b, lower_is_better=lower_is_better)


def assemble_stage4d_report(
    runs_dir: Path,
    openneuro_npz: Path,
    seeg_npz: Path,
    colab_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble and validate Stage 4D JSON artifact across OpenNeuro BOLD/behavior + causal v4 sEEG."""
    open_d = dict(np.load(openneuro_npz, allow_pickle=False))
    assert all(v.dtype.kind in "biufc" for v in open_d.values()), "OpenNeuro bundle must be numeric"
    assert sha256_file(openneuro_npz) == OPENNEURO_V3_SHA256
    seeg_raw = dict(np.load(seeg_npz, allow_pickle=False))
    anatomy = load_schaefer100_anatomy("vbjax/app/visual_search/schaefer100_hcp.npz")
    E_harm10 = np.asarray(tr.compute_connectome_harmonics(anatomy["c_anat"], 10), dtype=float)
    pinv_harm10 = np.linalg.pinv(E_harm10)

    tri = np.triu_indices(100, 1)
    tr_core = np.stack([open_d[p + "_train_fc"][tri] for p in CORE_PREFIX]).astype(float)
    te_core = np.stack([open_d[p + "_test_fc"][tri] for p in CORE_PREFIX]).astype(float)
    tr_all9 = np.stack([open_d[p + "_train_fc"][tri] for p in ALL9_PREFIX]).astype(float)
    te_all9 = np.stack([open_d[p + "_test_fc"][tri] for p in ALL9_PREFIX]).astype(float)
    emp_bb_sup6 = tr_all9[list(ALL9_SUP_IDX)].mean(axis=0)
    loto_all9 = (tr_all9.sum(axis=0)[None, :] - tr_all9) / 8.0
    loto_core6_r = np.array(
        [pearson_corr(loto_all9[idx], te_all9[idx]) for idx in (0, 1, 2, 3, 5, 7)], dtype=float
    )

    trf_refs = compute_v4_trf_references(seeg_raw)

    runs_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    arm_summaries: Dict[str, Any] = {}
    seeg_preds_by_arm_cond: Dict[Tuple[str, str], Dict[str, List[np.ndarray]]] = {}

    for arm_name in STAGE4D_ARMS:
        seed_records: List[Dict[str, Any]] = []
        for cond in ("speech", "music"):
            seeg_preds_by_arm_cond[(arm_name, cond)] = {
                "val_native": [],
                "train_native": [],
                "val_y": [],
                "train_y": [],
                "native_entries": [],
                "y_ridge_entries": [],
                "y_only_native_entries": [],
            }
        for seed in STAGE4D_SEEDS:
            run_tag = f"{arm_name}_s{seed}"
            ckpt_path = runs_dir / f"{run_tag}_ckpt.npz"
            rep_path = runs_dir / f"{run_tag}_report.json"
            roll_path = runs_dir / f"{run_tag}_core_rollout.npz"
            exp_cfg = build_stage4d_config(arm_name=arm_name, seed=seed, n_steps=500)
            locks = verify_stage4d_checkpoint_locks(ckpt_path, exp_cfg)
            report = json.loads(rep_path.read_text())

            # 1. Core 6-task HRF-BOLD + behavioral rollout
            with np.load(roll_path, allow_pickle=False) as z:
                nonfinite_r = [k for k in z.files if z[k].dtype.kind in "biufc" and not np.isfinite(z[k]).all()]
                if nonfinite_r:
                    raise ValueError(f"Nonfinite core rollout in {roll_path}: {nonfinite_r}")
                sim_fc = np.stack([z[t + "__fc_total"][tri] for t in CORE_TASKS]).astype(float)
                resid_fc = np.stack([z[t + "__fc_residual"][tri] for t in CORE_TASKS]).astype(float)
                fc_metrics = score_core_fc_residuals(
                    sim_fc, tr_core, te_core, resid_fc_6=resid_fc, emp_bb_sup6=emp_bb_sup6, all9_loto_r=loto_core6_r
                )
                glm_maps, glm_groups = _score_core_glm_contrasts(z, open_d, E_harm10, pinv_harm10)
                raw_beh = json.loads(str(z["meta__metrics_json"]))
                eval_sizes = [int(x) for x in np.asarray(z["meta__eval_batch_sizes"]).tolist()]

            beh = {k: v for k, v in raw_beh.items() if k.startswith("ds")}
            assert abs(float(beh["ds003500_test"]["pooled_v1_linear_ac_auroc"]) - 0.5) < 1e-6

            # 2. Causal v4 Speech & Music sEEG rollout (exact same checkpoint!)
            seeg_seed_out: Dict[str, Any] = {}
            for cond in ("speech", "music"):
                seeg_cache = runs_dir / f"{run_tag}_seeg_{cond}_rollout.npz"
                if seeg_cache.exists():
                    with np.load(seeg_cache, allow_pickle=False) as sz:
                        roll_s = {k: np.asarray(sz[k]) for k in sz.files}
                else:
                    roll_s, _, _ = rollout_seeg_checkpoint(
                        ckpt_path, cond, seeg_raw, anatomy, batch_size=8, clear_cache=False
                    )
                    np.savez_compressed(seeg_cache, **roll_s)
                ref = trf_refs[cond]
                native_sc = score_both_cohorts(roll_s["val_native"], ref["y_unseen"], ref["y_traincohort"], ref["score_fn"])
                y_only_sc = score_both_cohorts(roll_s["val_y_only_native"], ref["y_unseen"], ref["y_traincohort"], ref["score_fn"])
                pred_yr, _, _ = fit_y_only_ridge(
                    roll_s["train_y"], ref["y_tr"], roll_s["val_y"], ref["mask"], c_ridge=100.0, warmup_steps=SEEG_WARMUP_STEPS
                )
                yr_sc = score_both_cohorts(pred_yr, ref["y_unseen"], ref["y_traincohort"], ref["score_fn"])
                seeg_seed_out[cond] = {
                    "native": native_sc,
                    "y_only_native": y_only_sc,
                    "y_ridge100": yr_sc,
                }
                bucket = seeg_preds_by_arm_cond[(arm_name, cond)]
                bucket["val_native"].append(roll_s["val_native"])
                bucket["train_native"].append(roll_s["train_native"])
                bucket["val_y"].append(roll_s["val_y"])
                bucket["train_y"].append(roll_s["train_y"])
                bucket["native_entries"].append(native_sc)
                bucket["y_ridge_entries"].append(yr_sc)
                bucket["y_only_native_entries"].append(y_only_sc)

            b256_path = runs_dir / f"{run_tag}_ds3500_b256.json"
            if b256_path.exists():
                b256 = json.loads(b256_path.read_text())
            else:
                b256 = eval_ds003500_b256(ckpt_path)
            assert abs(float(b256["pooled_v1_linear_ac_auroc"]) - 0.5) < 1e-6

            endpoints = {
                "ds000116_auroc": float(beh["ds000116_test"]["beh_auroc"]),
                "ds000116_late_p300_r": float(beh["ds000116_test"]["late_p300_topo_pearson_r"]),
                "ds000148_auroc": float(beh["ds000148_test"]["beh_auroc"]),
                "ds000148_tgt_vs_lure": float(beh["ds000148_test"]["beh_tgt_vs_lure_auroc"]),
                "ds003500_b24_overall_auroc": float(beh["ds003500_test"]["beh_auroc"]),
                "ds003500_b24_array_conjunction_auroc": float(beh["ds003500_test"]["beh_array_conjunction_auroc"]),
                "ds003500_overall_auroc": float(b256["overall_auroc"]),
                "ds003500_array_conjunction_auroc": float(b256["subconditions"]["Array-Conjunction"]),
                "pooled_v1_linear_ac_auroc": float(b256["pooled_v1_linear_ac_auroc"]),
                "p1_stopsignal_go_auroc": float(beh["ds000030_stopsignal_test"]["go_auroc"]),
                "p1_stopsignal_stop_post_inh_acc": float(beh["ds000030_stopsignal_test"]["stop_post_inh_acc"]),
                "p3_taskswitch_auroc": float(beh["ds000030_taskswitch_test"]["beh_auroc"]),
                "p5_bart_auroc": float(beh["ds000030_bart_test"]["beh_cash_vs_pump_auroc"]),
                "raw_fc_core_sup3": float(fc_metrics["raw_fc_mean_supervised"]),
                "raw_fc_core_hold3": float(fc_metrics["raw_fc_mean_holdout"]),
                "model_bb_core_hold3_delta_spec": float(fc_metrics["model_backbone_residual_FC"]["heldout"]["delta_spec"]),
                "model_bb_within_ucla_all_delta_spec": float(fc_metrics["within_UCLA_model_backbone"]["all"]["delta_spec"]),
                "model_bb_within_ucla_hold2_delta_spec": float(fc_metrics["within_UCLA_model_backbone"]["heldout"]["delta_spec"]),
                "model_bb_within_ucla_2x2_delta_spec": float(fc_metrics["within_UCLA_model_backbone"]["heldout_taskswitch_vs_bart_2x2"]["delta_spec"]),
                "emp_core_bb_within_ucla_hold2_delta_spec": float(fc_metrics["within_UCLA_core_emp_bb"]["heldout"]["delta_spec"]),
                "stage1b_emp_sup6_within_ucla_hold2_delta_spec": float(fc_metrics["within_UCLA_stage1b_emp_bb_sup6_comparator"]["heldout"]["delta_spec"]),
                "zscore_bb_within_ucla_hold2_delta_spec": float(fc_metrics["within_UCLA_zscore_backbone"]["heldout"]["delta_spec"]),
                "sim_diff_std_ucla": float(fc_metrics["residual_fc_scale_diagnostic"]["sim_diff_std_ucla"]),
                "glm_core_supervised_test_cos": float(glm_groups["supervised"]["mean_test_glm_cos"]),
                "glm_core_heldout_test_cos": float(glm_groups["heldout"]["mean_test_glm_cos"]),
                "seeg_speech_top10_r": float(seeg_seed_out["speech"]["native"]["unseencohort"]["top10"]["r"]),
                "seeg_speech_auditory_r": float(seeg_seed_out["speech"]["native"]["unseencohort"]["auditory"]["r"]),
                "seeg_speech_covered_r": float(seeg_seed_out["speech"]["native"]["unseencohort"]["covered"]["r"]),
                "seeg_speech_top10_y_ridge100_r": float(seeg_seed_out["speech"]["y_ridge100"]["unseencohort"]["top10"]["r"]),
                "seeg_music_top10_r": float(seeg_seed_out["music"]["native"]["unseencohort"]["top10"]["r"]),
                "seeg_music_auditory_r": float(seeg_seed_out["music"]["native"]["unseencohort"]["auditory"]["r"]),
                "seeg_music_covered_r": float(seeg_seed_out["music"]["native"]["unseencohort"]["covered"]["r"]),
                "seeg_music_top10_y_ridge100_r": float(seeg_seed_out["music"]["y_ridge100"]["unseencohort"]["top10"]["r"]),
            }

            seed_records.append(
                {
                    "arm": arm_name,
                    "seed": int(seed),
                    "config": report["config"],
                    "checkpoint_sha256": sha256_file(ckpt_path),
                    "rollout_sha256": sha256_file(roll_path),
                    "param_counts": report["param_counts"],
                    "wall_s": float(report["wall_s"]),
                    "step_median_ms": float(report["step_median_ms"]),
                    "device": report.get("device"),
                    "peak_vram_mb": float(report.get("peak_vram_mb", 0.0)),
                    "eval_batch_sizes": eval_sizes,
                    "parameter_lock_checks": locks,
                    "behavior": beh,
                    "fc_metrics": fc_metrics,
                    "glm_maps": glm_maps,
                    "glm_group_summary": glm_groups,
                    "ds003500_b256": b256,
                    "seeg": seeg_seed_out,
                    "loss_trace": report["loss_trace"],
                    "key_endpoints": endpoints,
                }
            )
        runs_by_arm[arm_name] = seed_records

        ep_summary = {}
        for k in seed_records[0]["key_endpoints"]:
            vals = np.array([r["key_endpoints"][k] for r in seed_records], dtype=float)
            ep_summary[k] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "per_seed": {str(r["seed"]): float(r["key_endpoints"][k]) for r in seed_records},
            }

        seeg_summary: Dict[str, Any] = {}
        for cond in ("speech", "music"):
            bkt = seeg_preds_by_arm_cond[(arm_name, cond)]
            ref = trf_refs[cond]
            mean_val_native = np.mean(np.stack(bkt["val_native"], axis=0), axis=0)
            mean_train_native = np.mean(np.stack(bkt["train_native"], axis=0), axis=0)
            mean_val_y = np.mean(np.stack(bkt["val_y"], axis=0), axis=0)
            mean_train_y = np.mean(np.stack(bkt["train_y"], axis=0), axis=0)
            ens_sc = score_both_cohorts(mean_val_native, ref["y_unseen"], ref["y_traincohort"], ref["score_fn"])
            res_trf = residual_to_trf_analysis(
                train_native=mean_train_native,
                val_native=mean_val_native,
                train_y=mean_train_y,
                val_y=mean_val_y,
                trf_oof_pred=ref["trf_oof"],
                trf_val_pred=ref["trf_val"],
                y_train=ref["y_tr"],
                y_val_unseen=ref["y_unseen"],
                eval_mask=ref["mask"],
                score_fn=ref["score_fn"],
                trf_base_unseen=ref["scores"]["unseencohort"],
            )
            seeg_summary[cond] = {
                "native_seed_summary": summarize_seeds(bkt["native_entries"]),
                "y_ridge100_seed_summary": summarize_seeds(bkt["y_ridge_entries"]),
                "y_only_native_seed_summary": summarize_seeds(bkt["y_only_native_entries"]),
                "three_seed_mean_ensemble": ens_sc,
                "residual_to_trf_mean3": res_trf,
                "vs_trf500ms_seed_paired_t": summarize_seed_vs_scalar_baseline(
                    bkt["native_entries"], ref["scores"]
                ),
            }

        arm_summaries[arm_name] = {
            "n_seeds": len(seed_records),
            "seeds": list(STAGE4D_SEEDS),
            "param_counts": seed_records[0]["param_counts"],
            "mean_wall_s": float(np.mean([r["wall_s"] for r in seed_records])),
            "endpoints": ep_summary,
            "seeg": seeg_summary,
        }

    # Paired statistical comparison: core_stage4_unified - core_static_base
    runs_u = sorted(runs_by_arm["core_stage4_unified"], key=lambda r: r["seed"])
    runs_b = sorted(runs_by_arm["core_static_base"], key=lambda r: r["seed"])
    paired_endpoints = {
        k: _paired_t_ci95(
            [r["key_endpoints"][k] for r in runs_u],
            [r["key_endpoints"][k] for r in runs_b],
            lower_is_better=(k == "sim_diff_std_ucla"),
        )
        for k in runs_u[0]["key_endpoints"]
    }
    paired_seeg: Dict[str, Any] = {}
    for cond in ("speech", "music"):
        bu = seeg_preds_by_arm_cond[("core_stage4_unified", cond)]
        bb = seeg_preds_by_arm_cond[("core_static_base", cond)]
        ref = trf_refs[cond]
        paired_seeg[cond] = {
            "seed_paired_t_native": summarize_paired_seed_diffs(bu["native_entries"], bb["native_entries"]),
            "paired_epoch_bootstrap_mean3_vs_base": paired_seed_mean_bootstrap_ci(
                bb["val_native"], bu["val_native"], ref["y_unseen"], ref["score_fn"], nboot=2000, seed=20261212
            ),
            "paired_epoch_bootstrap_mean3_vs_trf500ms": paired_seed_mean_bootstrap_ci(
                [ref["trf_val"]] * len(STAGE4D_SEEDS),
                bu["val_native"],
                ref["y_unseen"],
                ref["score_fn"],
                nboot=2000,
                seed=20261212,
            ),
        }

    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        git_head = "unknown"
    sessions_out = subprocess.check_output(
        [str(Path.home() / ".local/bin/colab"), "sessions"], text=True, stderr=subprocess.STDOUT
    ).strip()

    result: Dict[str, Any] = {
        "schema_version": "stage4d_unified_core_triad_v1",
        "provenance": {
            "git_head": git_head,
            "openneuro_v3_sha256": sha256_file(openneuro_npz),
            "anonymized_seeg_v4_sha256": sha256_file(seeg_npz),
            "active_core_tasks": list(CORE_TASKS),
            "core_supervised_neural_tasks": [CORE_TASKS[i] for i in CORE_SUP_IDX],
            "core_heldout_neural_tasks": [CORE_TASKS[i] for i in CORE_HELD_IDX],
            "parked_tasks_zero_weight": list(PARKED_TASKS),
            "seeg_conditions": ["speech_v4_fast16", "music_v4_fast16"],
            "seeg_readout_mode": "linear_y",
            "precision_mode": "static_gain",
            "b_node_init": -0.35,
            "seeds": list(STAGE4D_SEEDS),
            "n_steps": 500,
        },
        "v4_trf500ms_baselines": {
            cond: {"fit": trf_refs[cond]["fit"], "scores": trf_refs[cond]["scores"]}
            for cond in ("speech", "music")
        },
        "arm_summaries": arm_summaries,
        "runs_by_arm": runs_by_arm,
        "paired_stage4_unified_minus_base": {
            "endpoints": paired_endpoints,
            "seeg": paired_seeg,
        },
        "colab_session_cleanup": {
            "owned_session": "c4-unified",
            "session_status": sessions_out,
            "c4_unified_stopped": "c4-unified" not in sessions_out,
            **(colab_info or {}),
        },
    }
    text = json.dumps(result, indent=2, allow_nan=False)
    hits = [name for name, pat in PRIVACY_FORBIDDEN_PATTERNS if re.search(pat, text)]
    if hits:
        raise ValueError(f"Privacy scan failed: {hits}")
    result["privacy_scan"] = {"hits": 0, "pattern_names": [n for n, _ in PRIVACY_FORBIDDEN_PATTERNS]}
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Score Stage 4D unified core runs into JSON.")
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--openneuro-npz", type=Path, required=True)
    ap.add_argument("--seeg-npz", type=Path, required=True)
    ap.add_argument("--colab-info-json", type=Path, default=None)
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("docs/multitask/results/stage4d_unified_core_triad.json"),
    )
    args = ap.parse_args()
    colab_info = (
        json.loads(args.colab_info_json.read_text()) if args.colab_info_json and args.colab_info_json.exists() else None
    )
    res = assemble_stage4d_report(
        runs_dir=args.runs_dir,
        openneuro_npz=args.openneuro_npz,
        seeg_npz=args.seeg_npz,
        colab_info=colab_info,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {args.output} (PRIVACY_SCAN_HITS=0)")


if __name__ == "__main__":
    main()
