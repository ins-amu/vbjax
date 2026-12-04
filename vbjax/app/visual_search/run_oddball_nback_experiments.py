#!/usr/bin/env python3
"""5-Experiment Empirical & Mechanistic Suite for OpenNeuro ds000116 (Visual Oddball EEG-fMRI)
and ds000148 (Figural 2-Back with 1-Back Lures).

Experiments:
- Exp 1: Multimodal ds000116 Oddball fitting (Reset M=0 vs Beh Stream vs Joint EEG+BOLD+RT)
- Exp 2: Mechanistic Oddball Surprise Dissection (Preceding-Std Curve, Size/Rarity Controls, Ablations)
- Exp 3: Figural 2-Back with 1-Back Lures (Reset M=0 vs Flat Stream vs PFCDL 2-Slot Binding)
- Exp 4: Human HCP Schaefer-100 vs CoCoMac-76 (s_new=0.0 vs 0.20) on Foveal Streams
- Exp 5: Neural Efficiency & Self-Control (49-Subject RPM/AS36 + 2D Slot-Gain x Cortical-Noise Grid)
"""

import argparse
import json
import os
import time
from typing import Any, Dict, List

import jax
import jax.numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as onp

from vbjax.app.visual_search.fit_ds000116 import (
    TARGETS_116_JSON,
    TARGETS_116_NPZ,
    _compute_eeg_dipole_from_mode,
    _render_oddball_pair,
    evaluate_ds000116_arm,
    fit_ds000116_arm,
    make_ds000116_stream_batch,
)
from vbjax.app.visual_search.fit_ds000148 import (
    TARGETS_148_JSON,
    TARGETS_148_NPZ,
    evaluate_ds000148_arm,
    fit_ds000148_arm,
)
from vbjax.app.visual_search.forward_monitors import (
    build_custom_eeg_leadfield,
    build_schaefer100_eeg_leadfield,
)
from vbjax.app.visual_search.model import (
    _REGION_NAMES_76,
    init_visual_search,
    load_checkpoint,
    load_right_connectome,
    make_fresh_state,
    save_checkpoint,
    summarize_connectome_posterior,
)
from vbjax.app.visual_search.run_next_experiments import _corr
from vbjax.app.visual_search.schaefer100_connectome import load_schaefer100_connectome
from vbjax.app.visual_search.train import make_stream_rollout


def _save_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


# =============================================================================
# Experiment 1: ds000116 Multimodal Visual Oddball (EEG + fMRI + RT)
# =============================================================================


def run_exp1(out_dir: str, smoke: bool = False) -> Dict[str, Any]:
    print("\n================ EXP 1: ds000116 Multimodal Oddball (EEG+fMRI+RT) ================", flush=True)
    emp = onp.load(TARGETS_116_NPZ)
    emp_json = json.load(open(TARGETS_116_JSON, "r", encoding="utf-8"))

    arms_spec = [
        ("arm1_0_reset_m0", True, False),
        ("arm1_1_beh_stream", False, False),
        ("arm1_2_joint_multimodal", False, True),
    ]
    arms_out: Dict[str, Any] = {}
    ckpts: Dict[str, str] = {}
    for name, rst, neuro in arms_spec:
        prm, hp, lgs, info = fit_ds000116_arm(
            name, atlas_mode="cocomac76", reset_each_trial=rst, use_neuro_loss=neuro,
            s_new_end=0.20, steps_stage1=160, steps_stage2=120, seed=116, smoke=smoke,
        )
        cpath = os.path.join(out_dir, f"ckpt_{name}.pkl")
        save_checkpoint(cpath, prm, hp, lgs, extra=info)
        ckpts[name] = cpath
        ev = evaluate_ds000116_arm(
            prm, hp, lgs, s_new_val=0.20, reset_each_trial=rst, smoke=smoke
        )
        arms_out[name] = ev

    ceilings = emp_json["noise_ceilings_train_vs_test"]
    test_beh = emp_json["cohorts"]["test"]["behavior"]
    emp_test_beh = {
        "tgt_hit": test_beh["tgt_hit"]["mean"],
        "std_fa": test_beh["std_fa"]["mean"],
        "tgt_rt_mean": test_beh["tgt_rt"]["mean"],
    }

    # Plot 4-panel multimodal summary
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    ch_names = [str(x) for x in emp["eeg_ch_names_34"]]
    pz_i, cz_i = ch_names.index("PZ"), ch_names.index("CZ")
    t_sim = onp.arange(15, 60) * 10.0 + 5.0

    def _znorm(v):
        v = onp.asarray(v, dtype=onp.float64)
        return (v - onp.mean(v)) / (onp.std(v) + 1e-8)

    # Panel A: PZ & CZ oddball P300 ERP wave
    ax = axes[0, 0]
    sim_diff_12 = onp.asarray(arms_out["arm1_2_joint_multimodal"]["eeg"]["sim_erp_diff_34x60"])
    emp_diff_t = onp.asarray(emp["test_erp_diff"])
    ax.plot(t_sim, _znorm(emp_diff_t[pz_i, 25:70]), "k-", lw=2.2, label="Empirical Test PZ")
    ax.plot(t_sim, _znorm(sim_diff_12[pz_i, 15:60]), "r--", lw=2.0,
            label=f"Arm 1.2 PZ (r={arms_out['arm1_2_joint_multimodal']['eeg']['pz_diff_wave_r']:+.2f})")
    ax.plot(t_sim, _znorm(emp_diff_t[cz_i, 25:70]), color="0.45", ls="-", lw=1.6, label="Empirical Test CZ")
    ax.plot(t_sim, _znorm(sim_diff_12[cz_i, 15:60]), color="#1f77b4", ls=":", lw=2.0,
            label=f"Arm 1.2 CZ (r={arms_out['arm1_2_joint_multimodal']['eeg']['cz_diff_wave_r']:+.2f})")
    ax.axvspan(300, 500, color="gold", alpha=0.14, label="P300 Window")
    ax.set_title("A. Oddball ERP Difference (Target - Standard)")
    ax.set_xlabel("Time Post-Stimulus (ms)")
    ax.set_ylabel("Z-Scored Voltage")
    ax.legend(fontsize=7.5)

    # Panel B: 34-channel P300 scalp topography scatter
    ax = axes[0, 1]
    e_topo = _znorm(emp["test_p300_topo_34"])
    s_topo = _znorm(arms_out["arm1_2_joint_multimodal"]["eeg"]["sim_p300_topo_34"])
    ax.scatter(e_topo, s_topo, c="#d62728", alpha=0.8, s=42)
    for cname in ("FZ", "CZ", "CP1", "PZ", "OZ", "PO8"):
        ci = ch_names.index(cname)
        ax.annotate(cname, (e_topo[ci], s_topo[ci]), fontsize=8, xytext=(4, 3), textcoords="offset points")
    ax.plot([-2.5, 2.5], [-2.5, 2.5], "k--", alpha=0.4)
    ax.set_title(f"B. 34-Ch P300 Topography (r = {arms_out['arm1_2_joint_multimodal']['eeg']['p300_topo_34_r']:+.3f})")
    ax.set_xlabel("Empirical Test 34-Ch P300 (Z)")
    ax.set_ylabel("Model Arm 1.2 34-Ch P300 (Z)")

    # Panel C: Multimodal Held-Out Test Correlations across Arms vs Ceilings
    ax = axes[1, 0]
    m_keys = ["Test FC", "GLM All-100", "GLM NonVis-87", "P300 Topo-34", "PZ Wave"]
    def _vec(a):
        return [
            a["fmri"]["test_fc_r"],
            a["fmri"]["tgt_minus_std_quasiraw"]["r_all_100"],
            a["fmri"]["tgt_minus_std_quasiraw"]["r_nonvis_87"],
            a["eeg"]["p300_topo_34_r"],
            a["eeg"]["pz_diff_wave_r"],
        ]
    c_vals = [
        ceilings["fc_pearson_r"],
        ceilings["tgt_minus_std_quasiraw_all_r"],
        ceilings["tgt_minus_std_quasiraw_nonvis_r"],
        ceilings["p300_topo_34_r"],
        ceilings["pz_diff_wave_r"],
    ]
    x = onp.arange(len(m_keys))
    w = 0.20
    ax.bar(x - 1.5 * w, _vec(arms_out["arm1_0_reset_m0"]), w, label="Arm 1.0 Reset M=0", color="#999999")
    ax.bar(x - 0.5 * w, _vec(arms_out["arm1_1_beh_stream"]), w, label="Arm 1.1 Beh Stream", color="#1f77b4")
    ax.bar(x + 0.5 * w, _vec(arms_out["arm1_2_joint_multimodal"]), w, label="Arm 1.2 Joint", color="#d62728")
    ax.bar(x + 1.5 * w, c_vals, w, label="Train-Test Ceiling", color="#2ca02c", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(m_keys, rotation=15, fontsize=8.5)
    ax.set_ylim(-0.35, 1.05)
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_title("C. Held-Out Test EEG + fMRI Alignment")
    ax.set_ylabel("Pearson r")
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel D: Behavior Hit / 1-FA / RT
    ax = axes[1, 1]
    b_labels = ["Tgt Hit", "1 - Std FA", "Tgt RT (s)"]
    x_b = onp.arange(len(b_labels))
    def _bvec(d):
        return [d["tgt_hit"], 1.0 - d["std_fa"], d["tgt_rt_mean"]]
    ax.bar(x_b - 1.5 * w, _bvec(arms_out["arm1_0_reset_m0"]["behavior"]), w, label="Arm 1.0 Reset M=0", color="#999999")
    ax.bar(x_b - 0.5 * w, _bvec(arms_out["arm1_1_beh_stream"]["behavior"]), w, label="Arm 1.1 Beh Stream", color="#1f77b4")
    ax.bar(x_b + 0.5 * w, _bvec(arms_out["arm1_2_joint_multimodal"]["behavior"]), w, label="Arm 1.2 Joint", color="#d62728")
    ax.bar(x_b + 1.5 * w, _bvec(emp_test_beh), w, label="Empirical Test", color="#2ca02c")
    ax.set_xticks(x_b)
    ax.set_xticklabels(b_labels)
    ax.set_ylim(0.0, 1.12)
    ax.set_title("D. Held-Out Oddball Behavior & Button RT")
    ax.legend(fontsize=7.5)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp1_ds000116_multimodal.png"), dpi=160)
    plt.close(fig)

    res = {
        "ceilings": ceilings,
        "empirical_test_behavior": emp_test_beh,
        "arms": {
            k: {
                "behavior": v["behavior"],
                "train_length_curve": v["train_length_curve"],
                "eeg": {ek: ev for ek, ev in v["eeg"].items() if not isinstance(ev, list)},
                "fmri": {fk: fv for fk, fv in v["fmri"].items() if not isinstance(fv, list)},
            }
            for k, v in arms_out.items()
        },
        "checkpoints": ckpts,
    }
    _save_json(res, os.path.join(out_dir, "exp1_results.json"))
    print("EXP 1 Summary:", json.dumps(res["arms"], indent=2), flush=True)
    return res


# =============================================================================
# Experiment 2: Oddball Surprise Mechanics (Train-Length, Size/Rarity, Ablation)
# =============================================================================


def _measure_rarity_matched_probe(
    params: Any, hp: Any, lags: Any, reset_each_trial: bool = False, seed: int = 999
) -> Dict[str, Any]:
    """Compare pixel-identical Green (r=5) & Red (r=14) items when Frequent (80%) vs Rare (20%)."""
    if getattr(hp, "atlas_mode", "cocomac76") == "schaefer100":
        c_i, l_i, _, _ = load_schaefer100_connectome(sym_deg_normalize=True)
    else:
        c_i, l_i, _ = load_right_connectome(hp.mhsa.n_regions)
    _, st_proto, _ = init_visual_search(hp, jax.random.PRNGKey(0), c_i, l_i)
    rng = onp.random.default_rng(seed)
    b_can = make_ds000116_stream_batch(rng, 24, seq_len=16, p_target=0.20, stim_mode="canonical", force_min_targets=2)
    rng = onp.random.default_rng(seed)
    b_swp = make_ds000116_stream_batch(rng, 24, seq_len=16, p_target=0.20, stim_mode="color_size_swapped", force_min_targets=2)

    roll = make_stream_rollout(hp, post_blank_steps=40, deterministic_conn=True, return_traces=True, reset_each_trial=reset_each_trial)
    st = make_fresh_state(st_proto, 24)
    jit_r = jax.jit(lambda imgs, tids: roll(params, st, lags, imgs, tids, None, 1.0, new_edge_scale_override=np.array(0.20, np.float32)))

    _, _, _, surp_can, _, x_c, y_c = jit_r(b_can["images_seq"], b_can["task_ids_seq"])
    _, _, _, surp_swp, _, x_s, y_s = jit_r(b_swp["images_seq"], b_swp["task_ids_seq"])

    sc = onp.mean(onp.sum(onp.asarray(surp_can), axis=-1), axis=(2, 3))
    ss = onp.mean(onp.sum(onp.asarray(surp_swp), axis=-1), axis=(2, 3))
    valid_c = (b_can["labels"][:, 2:] == 0)
    valid_s_rare_green = (b_swp["labels"][:, 2:] == 1)
    valid_c_rare_red = (b_can["labels"][:, 2:] == 1)
    valid_s_freq_red = (b_swp["labels"][:, 2:] == 0)

    green_freq = float(onp.mean(sc[:, 2:][valid_c]))
    green_rare = float(onp.mean(ss[:, 2:][valid_s_rare_green]))
    red_rare = float(onp.mean(sc[:, 2:][valid_c_rare_red]))
    red_freq = float(onp.mean(ss[:, 2:][valid_s_freq_red]))

    return {
        "green_r5_freq80_surp": green_freq,
        "green_r5_rare20_surp": green_rare,
        "green_rare_minus_freq": green_rare - green_freq,
        "red_r14_freq80_surp": red_freq,
        "red_r14_rare20_surp": red_rare,
        "red_rare_minus_freq": red_rare - red_freq,
    }


def run_exp2(out_dir: str, smoke: bool = False) -> Dict[str, Any]:
    print("\n================ EXP 2: ds000116 Surprise Mechanisms ================", flush=True)
    emp_json = json.load(open(TARGETS_116_JSON, "r", encoding="utf-8"))
    c12 = os.path.join(out_dir, "ckpt_arm1_2_joint_multimodal.pkl")
    c10 = os.path.join(out_dir, "ckpt_arm1_0_reset_m0.pkl")
    if os.path.exists(c12):
        p12, hp12, l12, _ = load_checkpoint(c12)
    else:
        p12, hp12, l12, _ = fit_ds000116_arm("arm1_2_joint_multimodal", smoke=smoke)
    if os.path.exists(c10):
        p10, hp10, l10, _ = load_checkpoint(c10)
    else:
        p10, hp10, l10, _ = fit_ds000116_arm("arm1_0_reset_m0", reset_each_trial=True, use_neuro_loss=False, smoke=smoke)

    # 2A: Train-length curves (Canonical) for Continuous M vs Reset M=0
    ev12 = evaluate_ds000116_arm(p12, hp12, l12, s_new_val=0.20, reset_each_trial=False, smoke=smoke)
    ev10 = evaluate_ds000116_arm(p10, hp10, l10, s_new_val=0.20, reset_each_trial=True, smoke=smoke)

    # 2B: Size-Equated behavioral+fMRI+EEG zero-shot & Matched-Stimulus Rarity Control
    ev_eq = evaluate_ds000116_arm(p12, hp12, l12, s_new_val=0.20, stim_mode="size_equated", smoke=smoke)
    rarity_ctrl_cont = _measure_rarity_matched_probe(p12, hp12, l12, reset_each_trial=False)
    rarity_ctrl_reset = _measure_rarity_matched_probe(p10, hp10, l10, reset_each_trial=True)

    # 2C: Forward-monitor dipole & BOLD component ablations
    ablations = {}
    for label, d_mode, b_mode in [
        ("combined_metabolic", "combined", "metabolic"),
        ("surprise_only", "surprise_only", "surprise_only"),
        ("firing_only", "firing_only", "firing_only"),
    ]:
        ev_ab = evaluate_ds000116_arm(
            p12, hp12, l12, s_new_val=0.20, dipole_mode=d_mode, bold_mode=b_mode, smoke=smoke
        )
        tl = ev_ab["train_length_curve"]
        pz_s = tl.get("tgt_short", {}).get("pz_p300", 0.0)
        pz_l = tl.get("tgt_long", {}).get("pz_p300", 0.0)
        ablations[label] = {
            "p300_topo_34_r": ev_ab["eeg"]["p300_topo_34_r"],
            "pz_diff_wave_r": ev_ab["eeg"]["pz_diff_wave_r"],
            "pz_long_minus_short": pz_l - pz_s,
            "test_fc_r": ev_ab["fmri"]["test_fc_r"],
            "nonvis_87_r": ev_ab["fmri"]["tgt_minus_std_quasiraw"]["r_nonvis_87"],
            "all_100_r": ev_ab["fmri"]["tgt_minus_std_quasiraw"]["r_all_100"],
        }

    # Plot 3-panel mechanistic figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    t_beh = emp_json["cohorts"]["test"]["behavior"]
    t_eeg = emp_json["cohorts"]["test"]["eeg_p300_uv"]

    # Panel A: Train-length curve on Delta M / P300 / Empirical PZ
    ax = axes[0]
    cats = ["tgt_short", "tgt_med", "tgt_long"]
    xlabs = ["Short (1-2)", "Med (3-4)", "Long (5+)"]
    e_p3 = [t_eeg["PZ_tgt_short"], t_eeg["PZ_tgt_med"], t_eeg["PZ_tgt_long"]]
    m12_s = [ev12["train_length_curve"].get(c, {}).get("surprise", 0.0) for c in cats]
    m10_s = [ev10["train_length_curve"].get(c, {}).get("surprise", 0.0) for c in cats]
    ax2 = ax.twinx()
    ax.plot(xlabs, e_p3, "ko-", lw=2.2, label="Empirical Test PZ P300 (uV)")
    ax2.plot(xlabs, m12_s, "rs--", lw=2.0, label="Arm 1.2 ||Delta M|| (Continuous)")
    ax2.plot(xlabs, m10_s, "b^:", lw=1.8, label="Arm 1.0 ||Delta M|| (Reset M=0)")
    ax.set_title("A. Preceding-Standard Expectancy Curve")
    ax.set_ylabel("Empirical PZ P300 (uV)")
    ax2.set_ylabel("Simulated Target ||Delta M||_F")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="upper left")

    # Panel B: Pixel-Identical Stimulus Rare (20%) vs Frequent (80%) Surprise
    ax = axes[1]
    lbls_b = ["Green r=5\nFreq (80%)", "Green r=5\nRare (20%)", "Red r=14\nFreq (80%)", "Red r=14\nRare (20%)"]
    v_cont = [
        rarity_ctrl_cont["green_r5_freq80_surp"], rarity_ctrl_cont["green_r5_rare20_surp"],
        rarity_ctrl_cont["red_r14_freq80_surp"], rarity_ctrl_cont["red_r14_rare20_surp"],
    ]
    v_rst = [
        rarity_ctrl_reset["green_r5_freq80_surp"], rarity_ctrl_reset["green_r5_rare20_surp"],
        rarity_ctrl_reset["red_r14_freq80_surp"], rarity_ctrl_reset["red_r14_rare20_surp"],
    ]
    xb = onp.arange(4)
    ax.bar(xb - 0.18, v_cont, 0.35, color=["#74c476", "#238b45", "#fb6a4a", "#cb181d"], label="Continuous M (Arm 1.2)")
    ax.bar(xb + 0.18, v_rst, 0.35, color="#bbbbbb", hatch="//", label="Reset M=0 (Arm 1.0)")
    ax.set_xticks(xb)
    ax.set_xticklabels(lbls_b, fontsize=8)
    ax.set_title("B. Identical-Stimulus Rarity Control (20% vs 80%)")
    ax.set_ylabel("Mean ||Delta M||_F Surprise")
    ax.legend(fontsize=7.5)

    # Panel C: Forward Monitor Ablations
    ax = axes[2]
    ak = ["combined_metabolic", "surprise_only", "firing_only"]
    anames = ["Combined\n(25/50/25)", "Surprise\nOnly", "Firing\nOnly"]
    xc = onp.arange(3)
    w = 0.25
    ax.bar(xc - w, [ablations[k]["p300_topo_34_r"] for k in ak], w, label="P300 Topo r", color="#d62728")
    ax.bar(xc, [ablations[k]["test_fc_r"] for k in ak], w, label="Test FC r", color="#1f77b4")
    ax.bar(xc + w, [ablations[k]["nonvis_87_r"] for k in ak], w, label="NonVis-87 GLM r", color="#2ca02c")
    ax.set_xticks(xc)
    ax.set_xticklabels(anames, fontsize=8.5)
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_title("C. Forward-Monitor Component Ablations")
    ax.set_ylabel("Held-Out Test r")
    ax.legend(fontsize=7.5)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp2_ds000116_surprise_mechanisms.png"), dpi=160)
    plt.close(fig)

    res = {
        "empirical_test_rt_by_train": {
            "short": t_beh.get("tgt_rt_short", {}).get("mean"),
            "med": t_beh.get("tgt_rt_med", {}).get("mean"),
            "long": t_beh.get("tgt_rt_long", {}).get("mean"),
        },
        "empirical_test_pz_by_train_uv": {
            "short": t_eeg["PZ_tgt_short"], "med": t_eeg["PZ_tgt_med"], "long": t_eeg["PZ_tgt_long"]
        },
        "train_length_cont_arm1_2": ev12["train_length_curve"],
        "train_length_reset_arm1_0": ev10["train_length_curve"],
        "size_equated_zeroshot": {
            "behavior": ev_eq["behavior"],
            "eeg": {k: v for k, v in ev_eq["eeg"].items() if not isinstance(v, list)},
            "fmri": {k: v for k, v in ev_eq["fmri"].items() if not isinstance(v, list)},
        },
        "rarity_matched_continuous": rarity_ctrl_cont,
        "rarity_matched_reset": rarity_ctrl_reset,
        "component_ablations": ablations,
    }
    _save_json(res, os.path.join(out_dir, "exp2_results.json"))
    print("EXP 2 Summary:", json.dumps(res, indent=2), flush=True)
    return res


# =============================================================================
# Experiment 3: ds000148 Figural 2-Back with 1-Back Lures
# =============================================================================


def run_exp3(out_dir: str, smoke: bool = False) -> Dict[str, Any]:
    print("\n================ EXP 3: ds000148 Figural 2-Back + Lures ================", flush=True)
    emp_json = json.load(open(TARGETS_148_JSON, "r", encoding="utf-8"))
    arms_spec = [
        ("arm3_0_reset_m0", "pfc_2slot", "hierarchical", True, True, False),
        ("arm3_1_flat_stream", "flat", "uniform", False, False, True),
        ("arm3_2_slot_wm", "pfc_2slot", "hierarchical", True, False, True),
    ]
    arms_out: Dict[str, Any] = {}
    ckpts: Dict[str, str] = {}
    for name, smode, tmode, tdgain, rst, neuro in arms_spec:
        prm, hp, lgs, info = fit_ds000148_arm(
            name, atlas_mode="cocomac76", slot_mode=smode, timescale_mode=tmode,
            use_topdown_gain=tdgain, reset_each_trial=rst, use_neuro_loss=neuro,
            s_new_end=0.20, steps_stage1=300, steps_stage2=120, seed=148, smoke=smoke,
        )
        cpath = os.path.join(out_dir, f"ckpt_{name}.pkl")
        save_checkpoint(cpath, prm, hp, lgs, extra=info)
        ckpts[name] = cpath
        ev = evaluate_ds000148_arm(
            prm, hp, lgs, s_new_val=0.20, slot_mode=smode, reset_each_trial=rst,
            comp_params=info.get("comp_params"), smoke=smoke,
        )
        arms_out[name] = ev

    ceilings = emp_json["noise_ceilings_train_vs_test"]
    tb = emp_json["cohorts"]["test"]["behavior"]
    emp_test_beh = {
        "target_hit": tb["target_hit"]["mean"],
        "lure_fa": tb["lure_fa"]["mean"],
        "distractor_fa": tb["distractor_fa"]["mean"],
        "d_prime_tgt_dist": tb["d_prime_tgt_dist"]["mean"],
        "d_prime_tgt_lure": tb["d_prime_tgt_lure"]["mean"],
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    akeys = ["arm3_0_reset_m0", "arm3_1_flat_stream", "arm3_2_slot_wm"]
    alabels = ["Arm 3.0 Reset M=0", "Arm 3.1 Flat Stream", "Arm 3.2 PFCDL 2-Slot", "Empirical Test"]
    cols = ["#999999", "#ff7f0e", "#d62728", "#2ca02c"]
    w = 0.20

    # Panel A: Behavioral rates
    ax = axes[0, 0]
    m1 = ["Target Hit", "1-Back Lure FA", "Distractor FA"]
    x1 = onp.arange(3)
    for idx, (lbl, col) in enumerate(zip(alabels, cols)):
        src = emp_test_beh if idx == 3 else arms_out[akeys[idx]]["behavior"]
        vals = [src["target_hit"], src["lure_fa"], src["distractor_fa"]]
        ax.bar(x1 + (idx - 1.5) * w, vals, w, label=lbl, color=col)
    ax.set_xticks(x1)
    ax.set_xticklabels(m1)
    ax.set_ylim(0, 1.08)
    ax.set_title("A. 2-Back Target Hit vs. 1-Back Lure Interference")
    ax.legend(fontsize=7.5)

    # Panel B: Signal Detection d' (Target vs Dist and Target vs 1-Back Lure)
    ax = axes[0, 1]
    m2 = ["d' (Tgt vs Dist)", "d' (Tgt vs 1-Back Lure)"]
    x2 = onp.arange(2)
    for idx, (lbl, col) in enumerate(zip(alabels, cols)):
        src = emp_test_beh if idx == 3 else arms_out[akeys[idx]]["behavior"]
        vals = [src["d_prime_tgt_dist"], src["d_prime_tgt_lure"]]
        ax.bar(x2 + (idx - 1.5) * w, vals, w, label=lbl, color=col)
    ax.set_xticks(x2)
    ax.set_xticklabels(m2)
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_title("B. Memory Sensitivity (d') Across Conditions")
    ax.legend(fontsize=7.5)

    # Panel C: Held-Out Test fMRI FC & Luminance-Equated GLM
    ax = axes[1, 0]
    m3 = ["Test FC", "Tgt>Dist\nNonVis-87", "Tgt>Dist\nExec", "Lure>Dist\nNonVis-87", "Lure>Dist\nExec"]
    x3 = onp.arange(len(m3))
    c3 = [
        ceilings["fc_pearson_r"],
        ceilings["tgt_minus_dist_quasiraw_nonvis_r"],
        ceilings["tgt_minus_dist_quasiraw_all_r"],
        ceilings["lure_minus_dist_quasiraw_nonvis_r"],
        ceilings["lure_minus_dist_quasiraw_all_r"],
    ]
    for idx, (lbl, col) in enumerate(zip(alabels, cols)):
        if idx == 3:
            vals = c3
        else:
            fm = arms_out[akeys[idx]]["fmri"]
            vals = [
                fm["test_fc_r"],
                fm["tgt_minus_dist_quasiraw"]["r_nonvis_87"],
                fm["tgt_minus_dist_quasiraw"]["r_exec"],
                fm["lure_minus_dist_quasiraw"]["r_nonvis_87"],
                fm["lure_minus_dist_quasiraw"]["r_exec"],
            ]
        ax.bar(x3 + (idx - 1.5) * w, vals, w, label=lbl, color=col)
    ax.set_xticks(x3)
    ax.set_xticklabels(m3, fontsize=8)
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_title("C. Visual-Confound-Free Non-Visual BOLD Alignment")
    ax.set_ylabel("Pearson r")
    ax.legend(fontsize=7.5)

    # Panel D: Cross-trial surprise hierarchy in Arm 3.2 vs Arm 3.1
    ax = axes[1, 1]
    conds_s = ["Distractor", "1-Back Lure", "2-Back Target"]
    xs = onp.arange(3)
    for idx, k in enumerate(["arm3_0_reset_m0", "arm3_1_flat_stream", "arm3_2_slot_wm"]):
        bh = arms_out[k]["behavior"]
        ax.bar(xs + (idx - 1) * 0.25, [bh["surp_dist"], bh["surp_lure"], bh["surp_tgt"]], 0.25, label=alabels[idx], color=cols[idx])
    ax.set_xticks(xs)
    ax.set_xticklabels(conds_s)
    ax.set_title("D. Trial-Type Fast-Weight Update ||Delta M||_F")
    ax.set_ylabel("Mean ||Delta M||_F")
    ax.legend(fontsize=7.5)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp3_ds000148_2back_lures.png"), dpi=160)
    plt.close(fig)

    res = {
        "ceilings": ceilings,
        "empirical_test_behavior": emp_test_beh,
        "arms": {
            k: {
                "behavior": v["behavior"],
                "fmri": {fk: fv for fk, fv in v["fmri"].items() if not isinstance(fv, list)},
            }
            for k, v in arms_out.items()
        },
        "checkpoints": ckpts,
    }
    _save_json(res, os.path.join(out_dir, "exp3_results.json"))
    print("EXP 3 Summary:", json.dumps(res["arms"], indent=2), flush=True)
    return res


# =============================================================================
# Experiment 4: Native HCP Schaefer-100 vs CoCoMac-76 on Foveal Streams
# =============================================================================


def run_exp4(out_dir: str, smoke: bool = False) -> Dict[str, Any]:
    print("\n================ EXP 4: Schaefer-100 vs CoCoMac-76 on Foveal Streams ================", flush=True)
    _, _, s100_labels, _ = load_schaefer100_connectome()
    c76_labels = list(_REGION_NAMES_76)

    out_116, out_148 = {}, {}
    post_s100 = {}
    for atlas, s_new in [("cocomac76", 0.0), ("cocomac76", 0.20), ("schaefer100", 0.0), ("schaefer100", 0.20)]:
        tag = f"{atlas}_snew{str(s_new).replace('.','')}"
        prm116, hp116, lgs116, _ = fit_ds000116_arm(
            f"exp4_116_{tag}", atlas_mode=atlas, reset_each_trial=False, use_neuro_loss=True,
            s_new_end=s_new, steps_stage1=150, steps_stage2=110, seed=416, smoke=smoke,
        )
        ev116 = evaluate_ds000116_arm(prm116, hp116, lgs116, s_new_val=s_new, smoke=smoke)
        out_116[tag] = {
            "behavior": ev116["behavior"],
            "eeg": {k: v for k, v in ev116["eeg"].items() if not isinstance(v, list)},
            "fmri": {k: v for k, v in ev116["fmri"].items() if not isinstance(v, list)},
        }

        prm148, hp148, lgs148, info148 = fit_ds000148_arm(
            f"exp4_148_{tag}", atlas_mode=atlas, slot_mode="pfc_2slot", reset_each_trial=False,
            use_neuro_loss=True, s_new_end=s_new, steps_stage1=280, steps_stage2=100, seed=448, smoke=smoke,
        )
        ev148 = evaluate_ds000148_arm(
            prm148, hp148, lgs148, s_new_val=s_new, comp_params=info148.get("comp_params"), smoke=smoke
        )
        out_148[tag] = {
            "behavior": ev148["behavior"],
            "fmri": {k: v for k, v in ev148["fmri"].items() if not isinstance(v, list)},
        }
        names = s100_labels if atlas == "schaefer100" else c76_labels
        if atlas == "schaefer100" and s_new == 0.0:
            post_s100["ds000116"] = summarize_connectome_posterior(prm116, hp116, names, top_k=8)["top_modified_anatomical"][:8]
            post_s100["ds000148"] = summarize_connectome_posterior(prm148, hp148, names, top_k=8)["top_modified_anatomical"][:8]

    tags = ["cocomac76_snew00", "cocomac76_snew02", "schaefer100_snew00", "schaefer100_snew02"]
    xlabs = ["CoCoMac\ns_new=0.0", "CoCoMac\ns_new=0.20", "Schaefer-100\ns_new=0.0", "Schaefer-100\ns_new=0.20"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = onp.arange(4)
    w = 0.20

    ax = axes[0]
    ax.bar(x - 1.5 * w, [out_116[t]["behavior"]["d_prime"] / 4.0 for t in tags], w, label="d'/4", color="#9467bd")
    ax.bar(x - 0.5 * w, [out_116[t]["eeg"]["p300_topo_34_r"] for t in tags], w, label="P300 Topo r", color="#d62728")
    ax.bar(x + 0.5 * w, [out_116[t]["fmri"]["test_fc_r"] for t in tags], w, label="Test FC r", color="#1f77b4")
    ax.bar(x + 1.5 * w, [out_116[t]["fmri"]["tgt_minus_std_quasiraw"]["r_nonvis_87"] for t in tags], w, label="NonVis-87 GLM r", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabs)
    ax.set_title("A. ds000116 Oddball: CoCoMac-76 vs. HCP Schaefer-100")
    ax.set_ylabel("Score / Correlation")
    ax.axhline(0.0, color="k", lw=0.7)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.bar(x - 1.5 * w, [out_148[t]["behavior"]["d_prime_tgt_lure"] / 3.0 for t in tags], w, label="d'_lure/3", color="#9467bd")
    ax.bar(x - 0.5 * w, [1.0 - out_148[t]["behavior"]["lure_fa"] for t in tags], w, label="1 - Lure FA", color="#ff7f0e")
    ax.bar(x + 0.5 * w, [out_148[t]["fmri"]["test_fc_r"] for t in tags], w, label="Test FC r", color="#1f77b4")
    ax.bar(x + 1.5 * w, [out_148[t]["fmri"]["lure_minus_dist_quasiraw"]["r_nonvis_87"] for t in tags], w, label="Lure>Dist NV-87 r", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabs)
    ax.set_title("B. ds000148 2-Back: CoCoMac-76 vs. HCP Schaefer-100")
    ax.set_ylabel("Score / Correlation")
    ax.axhline(0.0, color="k", lw=0.7)
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp4_schaefer100_foveal_streams.png"), dpi=160)
    plt.close(fig)

    res = {"ds000116": out_116, "ds000148": out_148, "schaefer100_snew0_top_edges": post_s100}
    _save_json(res, os.path.join(out_dir, "exp4_results.json"))
    print("EXP 4 Summary done.", flush=True)
    return res


# =============================================================================
# Experiment 5: Empirical 49-Subject Individual Differences & 2D Neural Efficiency
# =============================================================================


def run_exp5(out_dir: str, smoke: bool = False) -> Dict[str, Any]:
    print("\n================ EXP 5: ds000148 Neural Efficiency & Individual Differences ================", flush=True)
    emp = onp.load(TARGETS_148_NPZ)
    emp_json = json.load(open(TARGETS_148_JSON, "r", encoding="utf-8"))

    def _valid_corr(u, v):
        m = onp.isfinite(u) & onp.isfinite(v)
        return _corr(u[m], v[m])

    sub_rpm = emp["sub_rpm"]
    sub_ctrl = emp["sub_inh"] + emp["sub_mon"]
    sub_dp = emp["sub_dprime"]
    sub_lfa = emp["sub_lure_fa"]
    sub_exec = emp["sub_exec_bold_amp"]
    sub_dacc_l = emp["sub_dacc_lure_amp"]
    emp_corrs = {
        "n_valid_subs": int(onp.sum(onp.isfinite(sub_rpm) & onp.isfinite(sub_dp))),
        "rpm_vs_dprime": _valid_corr(sub_rpm, sub_dp),
        "rpm_vs_lure_fa": _valid_corr(sub_rpm, sub_lfa),
        "rpm_vs_exec_bold": _valid_corr(sub_rpm, sub_exec),
        "ctrl_vs_lure_fa": _valid_corr(sub_ctrl, sub_lfa),
        "lure_fa_vs_dacc_lure_bold": _valid_corr(sub_lfa, sub_dacc_l),
        "cohorts_high_vs_low_rpm": {
            "high_rpm": emp_json["cohorts"]["high_rpm"]["behavior"],
            "low_rpm": emp_json["cohorts"]["low_rpm"]["behavior"],
        },
        "cohorts_high_vs_low_ctrl": {
            "high_inh": emp_json["cohorts"]["high_inh"]["behavior"],
            "low_inh": emp_json["cohorts"]["low_inh"]["behavior"],
        },
    }

    c32 = os.path.join(out_dir, "ckpt_arm3_2_slot_wm.pkl")
    if os.path.exists(c32):
        prm, hp, lgs, extra = load_checkpoint(c32)
    else:
        prm, hp, lgs, extra = fit_ds000148_arm("arm3_2_slot_wm", smoke=smoke)
    comp_p = extra.get("comp_params")

    slot_gains = [1.0, 0.65, 0.30]
    noise_stds = [0.02, 0.12, 0.24]
    grid_rows: List[Dict[str, Any]] = []
    dp_mat = onp.zeros((3, 3), dtype=onp.float32)
    lfa_mat = onp.zeros((3, 3), dtype=onp.float32)
    eff_mat = onp.zeros((3, 3), dtype=onp.float32)
    for i, sg in enumerate(slot_gains):
        for j, ns in enumerate(noise_stds):
            ev = evaluate_ds000148_arm(
                prm, hp, lgs, s_new_val=0.20, slot_mode="pfc_2slot", reset_each_trial=False,
                cue_scale=sg, cortical_noise_std=ns, comp_params=comp_p, eval_episodes=24, eval_fmri=True,
                seed=500 + 10 * i + j, smoke=smoke,
            )
            bh = ev["behavior"]
            dp_mat[i, j] = bh["d_prime_tgt_lure"]
            lfa_mat[i, j] = bh["lure_fa"]
            eff_mat[i, j] = bh["efficiency_ratio"]
            grid_rows.append({
                "slot_gain": sg,
                "cortical_noise_std": ns,
                **bh,
                "dacc_lure_amp_sim": ev["fmri"]["dacc_lure_amp_sim"],
            })

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # Panel A: Empirical RPM vs d' & Cohort comparison
    ax = axes[0]
    m_v = onp.isfinite(sub_rpm) & onp.isfinite(sub_dp)
    ax.scatter(sub_rpm[m_v], sub_dp[m_v], c=sub_lfa[m_v], cmap="coolwarm", s=48, edgecolors="k", lw=0.4)
    if int(onp.sum(m_v)) > 4:
        pfit = onp.polyfit(sub_rpm[m_v], sub_dp[m_v], 1)
        xr = onp.linspace(onp.min(sub_rpm[m_v]), onp.max(sub_rpm[m_v]), 50)
        ax.plot(xr, pfit[0] * xr + pfit[1], "k--", lw=1.6)
    ax.set_title(f"A. Empirical n={emp_corrs['n_valid_subs']} RPM vs. d' (r={emp_corrs['rpm_vs_dprime']:+.2f})")
    ax.set_xlabel("Raven's Progressive Matrices (RPM)")
    ax.set_ylabel("2-Back d' (color = 1-back Lure FA)")

    # Panel B: 2D Grid Heatmap of 1-Back Lure False Alarms
    ax = axes[1]
    im = ax.imshow(lfa_mat, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=max(0.45, float(onp.max(lfa_mat))))
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"FA={lfa_mat[i,j]:.2f}\nd'={dp_mat[i,j]:.2f}", ha="center", va="center", fontsize=8.5, color="k")
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{x:.2f}" for x in noise_stds])
    ax.set_yticks(range(3))
    ax.set_yticklabels([f"{x:.2f}" for x in slot_gains])
    ax.set_xlabel("Cortical Noise Std")
    ax.set_ylabel("PFCDL Slot Gain")
    ax.set_title("B. 1-Back Lure FA Across Slot Gain x Noise")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Panel C: Neural Efficiency Ratio (d' / dACC effort)
    ax = axes[2]
    for i, sg in enumerate(slot_gains):
        rows_sg = [r for r in grid_rows if abs(r["slot_gain"] - sg) < 1e-4]
        ax.plot([r["cortical_noise_std"] for r in rows_sg], [r["efficiency_ratio"] for r in rows_sg], "o-", lw=2, label=f"Slot Gain={sg:.2f}")
    ax.set_title("C. Neural Efficiency (d'_lure / dACC Effort)")
    ax.set_xlabel("Cortical Noise Std")
    ax.set_ylabel("Efficiency Ratio (d' / ||y_dACC||)")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp5_ds000148_neural_efficiency.png"), dpi=160)
    plt.close(fig)

    res = {"empirical_individual_diffs": emp_corrs, "model_2d_efficiency_grid": grid_rows}
    _save_json(res, os.path.join(out_dir, "exp5_results.json"))
    print("EXP 5 Empirical Corrs:", json.dumps({k: v for k, v in emp_corrs.items() if "cohorts" not in k}, indent=2), flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="5-Experiment Suite for ds000116 & ds000148")
    p.add_argument("--exp", type=str, default="all", choices=["all", "1", "2", "3", "4", "5"])
    p.add_argument("--out-dir", type=str, default="runs/oddball_nback")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}", flush=True)
    t0 = time.time()

    all_res: Dict[str, Any] = {}
    which = ["1", "2", "3", "4", "5"] if args.exp == "all" else [args.exp]
    runners = {"1": run_exp1, "2": run_exp2, "3": run_exp3, "4": run_exp4, "5": run_exp5}
    for k in which:
        all_res[f"exp{k}"] = runners[k](args.out_dir, smoke=args.smoke)

    summary_path = os.path.join(args.out_dir, "oddball_nback_results.json")
    merged = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    merged.update(all_res)
    _save_json(merged, summary_path)
    print(f"\nCompleted {which} in {time.time() - t0:.1f}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
