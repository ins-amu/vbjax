"""Track 3: Differentiable EEG/BOLD Forward Monitors & Neurobiologically Annealed Homotopy.

Part 3.1: Characterize Fixation-Related Potentials (EEG FRP: P1/N1, N2pc, P300/CPP) and
          continuous Balloon-Windkessel BOLD / Welford FC (metabolic drive vs legacy
          rank-1 surprise_global collapse, plus Conjunction > Feature & N=8 > N=1 GLM).
Part 3.2: 3-Arm Homotopy Experiment (Unconstrained 2-Stage vs Hard-Constrained Cold-Start
          vs Progressive Annealed Neurobiological Homotopy + Hierarchical Timescales).
"""

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import jax
import jax.numpy as np
import numpy as onp
import optax

from vbjax.app.visual_search.assessment_probes import (
    probe_a_belief_update,
    probe_b_cue_vector_field,
)
from vbjax.app.visual_search.data import make_batch_generator
from vbjax.app.visual_search.forward_monitors import (
    EEG_SENSOR_NAMES,
    compute_bold_drive,
    compute_neuro_homotopy_losses,
    extract_fixation_related_potentials,
    integrate_bold_and_fc,
    load_cortical_forward_geometry,
    project_eeg,
)
from vbjax.app.visual_search.model import (
    IDX_R_CCA,
    IDX_R_FEF,
    IDX_R_PCIP,
    IDX_R_PCS,
    IDX_R_PFC,
    IDX_R_TCI,
    IDX_R_V1,
    IDX_R_V2,
    VisualSearchHyperparameters,
    VisualSearchParams,
    default_visual_search_hp,
    extract_patches,
    init_visual_search,
    load_checkpoint,
    load_right_connectome,
    make_fresh_state,
    make_optimizer,
    sample_connectome,
    save_checkpoint,
    summarize_connectome_posterior,
)
from vbjax.app.visual_search.train import (
    TrainConfig,
    calculate_gae,
    gaussian_log_prob,
    make_passive_loss_fn,
    make_passive_rollout,
    make_rollout,
    photoreceptor_cls_loss,
    sample_uniform_babbling_scanpaths,
)


def _eval_set_size_clean(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    lags: Optional[jax.Array],
    n_objects: int,
    search_mode: str = "feature",
    n_saccades: int = 6,
    num_episodes: int = 256,
    seed: int = 999,
) -> Dict[str, float]:
    c_anat, lengths, _ = load_right_connectome(hp.mhsa.n_regions)
    _, state_proto, _ = init_visual_search(hp, jax.random.PRNGKey(0), c_anat, lengths)
    gen = make_batch_generator(n_objects=n_objects, search_mode=search_mode)
    batch = gen(jax.random.PRNGKey(seed + 31 * n_objects), num_episodes)
    init_state = make_fresh_state(state_proto, num_episodes)
    rollout = jax.jit(make_rollout(hp, n_saccades=n_saccades, deterministic=True))
    logits_all, _mu, _act, pos_all, _lp, _val, _surp, _kl = rollout(
        params, init_state, lags, batch.images, batch.task_ids, None
    )
    preds_0 = onp.asarray(np.argmax(logits_all[:, 0, :], axis=-1))
    preds_T = onp.asarray(np.argmax(logits_all[:, -1, :], axis=-1))
    lbls = onp.asarray(batch.labels)
    pos_np = onp.asarray(pos_all)
    targ_np = onp.asarray(batch.target_coords)
    hit_seq = onp.max(onp.abs(pos_np - targ_np[:, None, :]), axis=-1) <= (12.0 / 64.0)
    ever_hit = onp.any(hit_seq, axis=1)
    first_steps = [
        float(onp.where(hit_seq[b])[0][0]) if onp.any(hit_seq[b]) else float(n_saccades)
        for b in range(num_episodes)
    ]
    return {
        "n_objects": int(n_objects),
        "acc_0": float(onp.mean(preds_0 == lbls)),
        "acc_T": float(onp.mean(preds_T == lbls)),
        "patch_hit_rate": float(onp.mean(ever_hit)),
        "mean_first_hit_step": float(onp.mean(first_steps)),
        "acc_on_hit": float(onp.mean((preds_T == lbls)[ever_hit])) if onp.any(ever_hit) else 0.0,
    }


def _collect_micro_traces(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    lags: Optional[jax.Array],
    n_objects: int,
    search_mode: str,
    n_saccades: int = 6,
    num_episodes: int = 200,
    chunk_size: int = 50,
    seed: int = 1234,
) -> Dict[str, Any]:
    """Run deterministic rollout with micro-step traces in chunks to keep VRAM minimal."""
    c_anat, lengths, _ = load_right_connectome(hp.mhsa.n_regions)
    _, state_proto, _ = init_visual_search(hp, jax.random.PRNGKey(0), c_anat, lengths)
    gen = make_batch_generator(n_objects=n_objects, search_mode=search_mode)
    init_state = make_fresh_state(state_proto, chunk_size)
    rollout = jax.jit(
        make_rollout(hp, n_saccades=n_saccades, deterministic=True, return_traces=True)
    )

    x_list, y_list, s_list, p_list, pr_list, l_list, tc_list, oc_list = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    n_chunks = max(1, num_episodes // chunk_size)
    for c in range(n_chunks):
        b = gen(jax.random.PRNGKey(seed + 100 * n_objects + c), chunk_size)
        logits_all, _, _, pos_all, _, _, surp_all, _, x_all, y_all = rollout(
            params, init_state, lags, b.images, b.task_ids, None
        )
        probs_all = jax.nn.softmax(logits_all, axis=-1)
        x_list.append(onp.asarray(x_all))
        y_list.append(onp.asarray(y_all))
        s_list.append(onp.asarray(surp_all))
        p_list.append(onp.asarray(pos_all))
        pr_list.append(onp.asarray(probs_all))
        l_list.append(onp.asarray(b.labels))
        tc_list.append(onp.asarray(b.target_coords))
        oc_list.append(onp.asarray(b.object_coords))

    return {
        "x_all": onp.concatenate(x_list, axis=0),
        "y_all": onp.concatenate(y_list, axis=0),
        "surp_all": onp.concatenate(s_list, axis=0),
        "pos_all": onp.concatenate(p_list, axis=0),
        "probs_all": onp.concatenate(pr_list, axis=0),
        "labels": onp.concatenate(l_list, axis=0),
        "target_coords": onp.concatenate(tc_list, axis=0),
        "object_coords": onp.concatenate(oc_list, axis=0),
    }


def characterize_forward_signals(out_dir: str) -> Dict[str, Any]:
    """Part 3.1: EEG FRP + Continuous BOLD/FC characterization on trained checkpoints."""
    geom = load_cortical_forward_geometry(38)
    c_anat_j, _, region_names = load_right_connectome(38)
    c_anat = onp.asarray(c_anat_j)
    gain = geom["gain_jax"]

    feat_ckpt = "runs/ablation_suite/vsearch_feature_v2/checkpoint.pkl"
    conj_ckpt = "runs/ablation_suite/vsearch_conjunction_v2/checkpoint.pkl"
    if not os.path.exists(feat_ckpt):
        raise FileNotFoundError(f"Expected baseline checkpoint at {feat_ckpt}")
    p_feat, hp_feat, lags_feat, _ = load_checkpoint(feat_ckpt)
    p_conj, hp_conj, lags_conj, _ = (
        load_checkpoint(conj_ckpt) if os.path.exists(conj_ckpt) else (p_feat, hp_feat, lags_feat, {})
    )

    print("=== Part 3.1a: EEG Fixation-Related Potentials (FRPs at dt=5ms, K=10 & K=20) ===")
    frp_summaries = {}
    for label_k, k_steps in (("K10_50ms", 10), ("K20_100ms", 20)):
        hp_k = hp_feat._replace(mhsa=hp_feat.mhsa._replace(steps_per_token=k_steps))
        tr = _collect_micro_traces(
            p_feat, hp_k, lags_feat, n_objects=4, search_mode="feature", num_episodes=200, chunk_size=50, seed=4100
        )
        eeg_np = onp.asarray(
            project_eeg(gain, np.array(tr["x_all"]), np.array(tr["y_all"]), np.array(tr["surp_all"]))
        )
        frp = extract_fixation_related_potentials(
            eeg_np,
            tr["pos_all"],
            tr["probs_all"],
            tr["labels"],
            tr["target_coords"],
            tr["object_coords"],
            dt_ms=hp_k.mhsa.dt,
        )
        frp_summaries[label_k] = frp
        print(
            f"  [{label_k}] hits={frp['n_hit']} dist={frp['n_dist']} empty={frp['n_empty']} | "
            f"O2 peak={frp['o2_peak_abs_ms']:.1f}ms PO8 N2pc diff peak={frp['po8_diff_peak_ms']:.1f}ms "
            f"CPz CPP(Hit-Dist)={frp['cpz_diff_late_amp']:+.4f} r(CPP, dp_true)={frp['r_cpp_belief_delta']:+.3f}"
        )

    print("\n=== Part 3.1b: Continuous Balloon-Windkessel BOLD (87.5s streams) & FC Spectrum ===")
    bold_conditions = [
        ("Feat_N1_metabolic", p_feat, hp_feat, lags_feat, "feature", 1, "metabolic"),
        ("Feat_N8_metabolic", p_feat, hp_feat, lags_feat, "feature", 8, "metabolic"),
        ("Conj_N1_metabolic", p_conj, hp_conj, lags_conj, "conjunction", 1, "metabolic"),
        ("Conj_N8_metabolic", p_conj, hp_conj, lags_conj, "conjunction", 8, "metabolic"),
        ("Feat_N4_surprise_global", p_feat, hp_feat, lags_feat, "feature", 4, "surprise_global"),
        ("Feat_N4_metabolic", p_feat, hp_feat, lags_feat, "feature", 4, "metabolic"),
    ]
    bold_results: Dict[str, Any] = {}
    for cond_name, prm, hpi, lgi, mode_s, n_obj, d_mode in bold_conditions:
        tr = _collect_micro_traces(
            prm, hpi, lgi, n_objects=n_obj, search_mode=mode_s, n_saccades=6, num_episodes=250, chunk_size=50, seed=5200
        )
        B_tr, T_f, K_m, N_r, D_m = tr["x_all"].shape
        x_seq = np.array(tr["x_all"].reshape(B_tr * T_f * K_m, N_r, D_m))
        y_seq = np.array(tr["y_all"].reshape(B_tr * T_f * K_m, N_r, D_m))
        s_seq = np.array(tr["surp_all"].reshape(B_tr * T_f * K_m, N_r, -1))
        u_bold = compute_bold_drive(x_seq, y_seq, s_seq, mode=d_mode)
        b_res = integrate_bold_and_fc(
            u_bold,
            dt_ms=hpi.mhsa.dt,
            warmup_steps=2000,
            subsample_steps=10,
            active_mask=geom["active_mask"],
            c_anat=c_anat,
        )
        assert not b_res["has_nan"], f"NaN in BOLD integration for {cond_name}"
        bold_results[cond_name] = b_res
        print(
            f"  {cond_name:<25} | r1_frac={b_res['r1_frac']:.3f} eff_rank={b_res['eff_rank']:.2f} "
            f"r(FC,Canat)={b_res['corr_fc_anat']:+.3f} top3_eig={[round(e,2) for e in b_res['eig_top5'][:3]]}"
        )

    # Dorsal/Visual/Executive ROI BOLD contrasts (N=8 - N=1, Conj - Feat)
    roi_indices = {
        "rV1": IDX_R_V1,
        "rV2": IDX_R_V2,
        "rTCI": IDX_R_TCI,
        "rPCIP": IDX_R_PCIP,
        "rPCS": IDX_R_PCS,
        "rFEF": IDX_R_FEF,
        "rPFCDL": IDX_R_PFC,
        "rCCA": IDX_R_CCA,
    }
    roi_contrasts = {}
    b_f1 = bold_results["Feat_N1_metabolic"]["mean_bold"]
    b_f8 = bold_results["Feat_N8_metabolic"]["mean_bold"]
    b_c1 = bold_results["Conj_N1_metabolic"]["mean_bold"]
    b_c8 = bold_results["Conj_N8_metabolic"]["mean_bold"]
    print("\n  ROI BOLD % Signal Contrasts:")
    for rname, idx in roi_indices.items():
        diff_set_feat = float(b_f8[idx] - b_f1[idx])
        diff_set_conj = float(b_c8[idx] - b_c1[idx])
        diff_task_n8 = float(b_c8[idx] - b_f8[idx])
        roi_contrasts[rname] = {
            "feat_n8_minus_n1": diff_set_feat,
            "conj_n8_minus_n1": diff_set_conj,
            "conj_minus_feat_n8": diff_task_n8,
            "mean_feat_n8": float(b_f8[idx]),
            "mean_conj_n8": float(b_c8[idx]),
        }
        print(
            f"    {rname:<7}: Feat(N8-N1)={diff_set_feat:+.4f}, "
            f"Conj(N8-N1)={diff_set_conj:+.4f}, (Conj-Feat)@N8={diff_task_n8:+.4f}"
        )

    # Plot 3.1a: EEG FRPs
    try:
        import matplotlib.pyplot as plt

        frp50 = frp_summaries["K10_50ms"]
        frp100 = frp_summaries["K20_100ms"]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
        channels = [("O2", "Occipital O2 (P1/N1)"), ("PO8", "Right Occipito-Parietal PO8 (N2pc)"), ("CPz", "Centro-Parietal CPz (CPP/P3)")]
        for ax, (ch, title) in zip(axes, channels):
            ci = EEG_SENSOR_NAMES.index(ch)
            t = frp100["times_ms"]
            for name, m_k, s_k, col, ls in (
                ("Target-Hit", frp100["hit_mean"], frp100["hit_sem"], "#d62728", "-"),
                ("Distractor", frp100["dist_mean"], frp100["dist_sem"], "#1f77b4", "--"),
                ("Empty", frp100["empty_mean"], frp100["empty_sem"], "#7f7f7f", ":"),
            ):
                m = m_k[:, ci]
                s = s_k[:, ci]
                ax.plot(t, m, linestyle=ls, color=col, linewidth=2.0, label=name)
                ax.fill_between(t, m - s, m + s, color=col, alpha=0.18)
            ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.5)
            ax.axvline(50.0, color="gray", linestyle="-.", linewidth=0.8, alpha=0.7)
            ax.set_title(title)
            ax.set_xlabel("Post-Saccade Latency (ms)")
            ax.set_ylabel("Scalp Potential (a.u.)")
            ax.legend(fontsize=8)
        plt.suptitle(
            f"Fixation-Related Potentials (r(CPP, belief jump) = {frp100['r_cpp_belief_delta']:+.3f})",
            fontsize=12,
        )
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "track3_eeg_frp_waveforms.png"), dpi=150)
        plt.close(fig)

        # Plot 3.1b: BOLD FC matrices + eigenvalue spectrum + ROI contrasts
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        fc_sg = bold_results["Feat_N4_surprise_global"]["fc_sub"]
        fc_met = bold_results["Feat_N4_metabolic"]["fc_sub"]
        n_act = fc_met.shape[0]
        combined = onp.where(onp.triu(onp.ones((n_act, n_act), dtype=bool), 1), fc_met, fc_sg)
        onp.fill_diagonal(combined, 1.0)
        im = axes[0].imshow(combined, cmap="RdBu_r", vmin=-0.6, vmax=1.0)
        axes[0].plot([0, n_act - 1], [0, n_act - 1], "k--", linewidth=1.0)
        axes[0].set_title("FC: Upper=Metabolic vs Lower=Z-Surprise")
        axes[0].set_xlabel("Active Cortical Regions")
        plt.colorbar(im, ax=axes[0], fraction=0.046)

        modes_x = onp.arange(1, 6)
        e_sg = onp.asarray(bold_results["Feat_N4_surprise_global"]["eig_top5"], dtype=onp.float64)
        e_met = onp.asarray(bold_results["Feat_N4_metabolic"]["eig_top5"], dtype=onp.float64)
        e_c8 = onp.asarray(bold_results["Conj_N8_metabolic"]["eig_top5"], dtype=onp.float64)
        axes[1].plot(modes_x, e_sg / (onp.sum(e_sg) + 1e-8), "o--", color="crimson", label=f"Z-Surprise (r1={bold_results['Feat_N4_surprise_global']['r1_frac']:.2f})")
        axes[1].plot(modes_x, e_met / (onp.sum(e_met) + 1e-8), "s-", color="teal", label=f"Metabolic Feat (r1={bold_results['Feat_N4_metabolic']['r1_frac']:.2f})")
        axes[1].plot(modes_x, e_c8 / (onp.sum(e_c8) + 1e-8), "^-", color="navy", label=f"Metabolic Conj N=8 (r1={bold_results['Conj_N8_metabolic']['r1_frac']:.2f})")
        axes[1].set_title("BOLD FC Normalized Eigenspectrum")
        axes[1].set_xlabel("Eigenmode Rank")
        axes[1].set_ylabel("Variance Fraction")
        axes[1].legend(fontsize=8)

        rnames = list(roi_contrasts.keys())
        x_r = onp.arange(len(rnames))
        w = 0.35
        axes[2].bar(x_r - w / 2, [roi_contrasts[r]["feat_n8_minus_n1"] for r in rnames], w, label="Feat: N=8 - N=1")
        axes[2].bar(x_r + w / 2, [roi_contrasts[r]["conj_minus_feat_n8"] for r in rnames], w, label="N=8: Conj - Feat")
        axes[2].axhline(0.0, color="black", linewidth=0.7)
        axes[2].set_xticks(x_r)
        axes[2].set_xticklabels(rnames, rotation=30, ha="right")
        axes[2].set_title("Regional BOLD Contrasts")
        axes[2].set_ylabel("Delta BOLD Signal")
        axes[2].legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "track3_bold_fc_and_glm.png"), dpi=150)
        plt.close(fig)
    except Exception as exc:
        print(f"Plot warning in 3.1: {exc}")

    return {
        "frp": {
            k: {
                "n_hit": v["n_hit"],
                "n_dist": v["n_dist"],
                "n_empty": v["n_empty"],
                "o2_peak_abs_ms": v["o2_peak_abs_ms"],
                "po8_diff_peak_ms": v["po8_diff_peak_ms"],
                "cpz_diff_late_amp": v["cpz_diff_late_amp"],
                "r_cpp_belief_delta": v["r_cpp_belief_delta"],
            }
            for k, v in frp_summaries.items()
        },
        "bold": {
            k: {
                "eig_top5": v["eig_top5"],
                "r1_frac": v["r1_frac"],
                "eff_rank": v["eff_rank"],
                "corr_fc_anat": v["corr_fc_anat"],
                "n_active_nodes": v["n_active_nodes"],
            }
            for k, v in bold_results.items()
        },
        "roi_contrasts": roi_contrasts,
    }


def run_homotopy_arm(
    arm_name: str,
    warmup_steps: int,
    rl_steps: int,
    timescale_mode: str,
    homotopy_schedule: str,
    out_dir: str,
    seed: int = 42,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Train and evaluate one arm of the progressive neurobiological homotopy experiment."""
    t0 = time.time()
    arm_dir = os.path.join(out_dir, arm_name)
    os.makedirs(arm_dir, exist_ok=True)
    c_anat, lengths, region_names = load_right_connectome(38)
    geom = load_cortical_forward_geometry(38)
    gain = geom["gain_jax"]
    c_sym = jax.device_put(0.5 * (onp.asarray(c_anat) + onp.asarray(c_anat).T))
    active_jax = jax.device_put(geom["active_mask"].astype(onp.float32))

    hp = default_visual_search_hp(
        steps_per_token=10,
        timescale_mode=timescale_mode,
        allow_new_pos_edges=True,
        prior_new_mean=-6.5,
    )
    key = jax.random.PRNGKey(seed)
    key, k_init = jax.random.split(key)
    params, state_proto, lags = init_visual_search(hp, k_init, c_anat, lengths)
    init_state = make_fresh_state(state_proto, batch_size)

    curriculum = [2, 4, 4]
    generators = {n: make_batch_generator(n_objects=n, search_mode="feature") for n in set(curriculum) | {4}}

    # Stage 1: Zero-Oracle Uniform Passive Babbling (batch=64 on N=4 for full phase convergence)
    if warmup_steps > 0:
        p_batch = 64
        p_init_state = make_fresh_state(state_proto, p_batch)
        p_roll = make_passive_rollout(hp, deterministic_conn=False)
        p_loss = make_passive_loss_fn(p_roll, hp, kl_beta=1e-4)
        p_sched = optax.warmup_cosine_decay_schedule(
            0.0, 8e-4, warmup_steps=min(150, max(1, warmup_steps // 10)), decay_steps=max(warmup_steps, 2), end_value=8e-5
        )
        p_opt = make_optimizer(params, p_sched, hp=hp)
        p_ost = p_opt.init(params)
        p_gen = generators[4]

        @jax.jit
        def p_step(p, ost, imgs, tids, lbls, scans, k_c, kl_s):
            (l, aux), g = jax.value_and_grad(p_loss, has_aux=True)(
                p, p_init_state, lags, imgs, tids, lbls, scans, k_c, kl_s
            )
            u, ost = p_opt.update(g, ost, p)
            return optax.apply_updates(p, u), ost, l, aux

        for s in range(warmup_steps):
            key, kd, ks, kc = jax.random.split(key, 4)
            b = p_gen(kd, p_batch)
            scans = sample_uniform_babbling_scanpaths(ks, p_batch, n_steps=8, bound=0.68)
            kl_s = np.array(min(1.0, float(s + 1) / 300.0), dtype=np.float32)
            params, p_ost, _, p_aux = p_step(params, p_ost, b.images, b.task_ids, b.labels, scans, kc, kl_s)
            if s % 500 == 0 or s == warmup_steps - 1:
                print(f"  [{arm_name} Stage 1 {s:04d}] Cls={float(p_aux['cls_loss']):.4f} AccT={float(p_aux['acc_T']):.3f}")

    # Stage 2: Trace-enabled Active RL with dynamic neurobiological weights
    rollout_tr = make_rollout(hp, n_saccades=6, deterministic=False, return_traces=True)
    cfg = TrainConfig(info_reward=2.0, foveate_reward=0.0, term_reward=1.5, step_cost=0.02, ent_coef=0.005, kl_beta=1.0)

    def homotopy_loss_fn(
        p: VisualSearchParams,
        imgs: jax.Array,
        tids: jax.Array,
        lbls: jax.Array,
        step_key: jax.Array,
        kl_w: jax.Array,
        new_edge_s: jax.Array,
        lambda_met: jax.Array,
        eta_neuro: jax.Array,
        min_log_std: jax.Array,
    ):
        p_eff = p._replace(saccade_log_std=np.maximum(p.saccade_log_std, min_log_std))
        (
            logits_all,
            _mu,
            actions_seq,
            pos_all,
            log_probs_seq,
            values_all,
            surp_all,
            kl_conn,
            x_tr_all,
            y_tr_all,
        ) = rollout_tr(
            p_eff,
            init_state,
            lags,
            imgs,
            tids,
            step_key,
            new_edge_scale_override=new_edge_s,
        )

        patches_next = jax.vmap(lambda p_t: extract_patches(imgs, p_t, hp.patch_size))(
            pos_all[:, 1:].transpose(1, 0, 2)
        )
        cls_loss, ever_seen = photoreceptor_cls_loss(logits_all, patches_next, lbls, hp.n_classes)

        probs_all = jax.nn.softmax(logits_all, axis=-1)
        probs_true = jax.lax.stop_gradient(np.take_along_axis(probs_all, lbls[:, None, None], axis=-1).squeeze(-1))
        info_gain = probs_true[:, 1:] - probs_true[:, :-1]
        final_correct = (np.argmax(logits_all[:, -1, :], axis=-1) == lbls).astype(np.float32)
        step_cost = np.sum(actions_seq ** 2, axis=-1)
        term_signal = (2.0 * probs_true[:, -1] - 1.0) + 0.35 * (2.0 * final_correct - 1.0) * ever_seen[:, -1]
        rewards = cfg.info_reward * info_gain - cfg.step_cost * step_cost
        rewards = rewards.at[:, -1].add(cfg.term_reward * term_signal)

        advantages, v_targets = calculate_gae(
            rewards, jax.lax.stop_gradient(values_all[:, :-1]), jax.lax.stop_gradient(values_all[:, -1]), cfg.gamma, cfg.gae_lam
        )
        norm_adv = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)
        policy_loss = -np.mean(log_probs_seq * jax.lax.stop_gradient(norm_adv))
        value_loss = 0.5 * np.mean((values_all[:, :-1] - jax.lax.stop_gradient(v_targets)) ** 2)
        log_std_clipped = np.clip(p_eff.saccade_log_std, -2.2, -0.5)
        entropy = np.sum(log_std_clipped + 0.5 * (1.0 + np.log(2.0 * np.pi)))

        met_loss, neuro_loss, n_metrics = compute_neuro_homotopy_losses(
            gain, c_sym, active_jax, x_tr_all, y_tr_all, surp_all
        )
        total = (
            cls_loss
            + cfg.pol_coef * policy_loss
            + cfg.val_coef * value_loss
            - cfg.ent_coef * entropy
            + kl_w * kl_conn
            + lambda_met * met_loss
            + eta_neuro * neuro_loss
        )
        aux = {
            "acc_0": np.mean(np.argmax(logits_all[:, 0, :], axis=-1) == lbls),
            "acc_T": np.mean(final_correct),
            "cls_loss": cls_loss,
            "kl_conn": kl_conn,
            "met_loss": met_loss,
            "neuro_loss": neuro_loss,
            "fc_div": n_metrics["fc_div_loss"],
            "sf_corr_syn": n_metrics["sf_corr_syn"],
        }
        return total, aux

    rl_sched = optax.warmup_cosine_decay_schedule(
        0.0, 6e-4, warmup_steps=min(180, rl_steps // 10), decay_steps=max(rl_steps, 2), end_value=6e-5
    )
    opt = make_optimizer(params, rl_sched, hp=hp)
    ost = opt.init(params)

    @jax.jit
    def rl_step(p, os_st, imgs, tids, lbls, rk, kl_w, nes, lmet, eneu, mls):
        (l, aux), g = jax.value_and_grad(homotopy_loss_fn, has_aux=True)(
            p, imgs, tids, lbls, rk, kl_w, nes, lmet, eneu, mls
        )
        u, os_st = opt.update(g, os_st, p)
        return optax.apply_updates(p, u), os_st, l, aux

    stage_len = max(1, rl_steps // len(curriculum))
    history = []
    for step in range(rl_steps):
        n_obj = curriculum[min(step // stage_len, len(curriculum) - 1)]
        key, kd, kr = jax.random.split(key, 3)
        b = generators[n_obj](kd, batch_size)
        prog = float(step) / max(1, rl_steps - 1)
        min_std = max(0.14, 0.36 * (1.0 - 0.61 * prog))

        if homotopy_schedule == "unconstrained":
            kl_w, new_edge_s, lmet, eneu = 1e-4, 1.0, 0.0, 0.0
        elif homotopy_schedule == "hard_cold":
            kl_w, new_edge_s, lmet, eneu = 8e-4, 0.0, 0.025, 0.20
        elif homotopy_schedule == "annealed":
            # Phase 2A (0..0.55): prune non-anatomical edges to 0 & introduce metabolic penalty
            # Phase 2B (0.55..1.0): hold pure TVB anatomy & ramp forward EEG/BOLD regularization
            p2a = min(1.0, prog / 0.55)
            p2b = max(0.0, (prog - 0.55) / 0.45)
            kl_w = 1e-4 + (8e-4 - 1e-4) * p2a
            new_edge_s = 1.0 - p2a
            lmet = 0.025 * p2a
            eneu = 0.20 * p2b
        else:
            raise ValueError(f"Unknown homotopy_schedule: {homotopy_schedule!r}")

        params, ost, l_val, aux = rl_step(
            params,
            ost,
            b.images,
            b.task_ids,
            b.labels,
            kr,
            np.array(kl_w, dtype=np.float32),
            np.array(new_edge_s, dtype=np.float32),
            np.array(lmet, dtype=np.float32),
            np.array(eneu, dtype=np.float32),
            np.array(onp.log(min_std), dtype=np.float32),
        )
        if step % 300 == 0 or step == rl_steps - 1:
            rec = {
                "step": int(step),
                "acc_0": float(aux["acc_0"]),
                "acc_T": float(aux["acc_T"]),
                "cls_loss": float(aux["cls_loss"]),
                "kl_conn": float(aux["kl_conn"]),
                "met_loss": float(aux["met_loss"]),
                "neuro_loss": float(aux["neuro_loss"]),
                "fc_div": float(aux["fc_div"]),
                "sf_corr_syn": float(aux["sf_corr_syn"]),
                "kl_w": float(kl_w),
                "new_edge_scale": float(new_edge_s),
                "lambda_met": float(lmet),
                "eta_neuro": float(eneu),
            }
            history.append(rec)
            print(
                f"  [{arm_name} RL {step:04d} N={n_obj}] AccT={rec['acc_T']:.3f} "
                f"KL={rec['kl_conn']:.1f} new_s={new_edge_s:.2f} Met={rec['met_loss']:.3f} "
                f"FCdiv={rec['fc_div']:.3f} sfR={rec['sf_corr_syn']:+.3f}"
            )

    allow_new_eval = homotopy_schedule == "unconstrained"
    hp_eval = hp._replace(allow_new_pos_edges=allow_new_eval)
    save_checkpoint(os.path.join(arm_dir, "checkpoint.pkl"), params, hp_eval, lags, extra={"history": history})

    # Post-training evaluation across N = 1, 2, 4, 8 + Neuro Forward Metrics
    eval_sets = [_eval_set_size_clean(params, hp_eval, lags, n, "feature", 6, 256) for n in (1, 2, 4, 8)]
    probe_a = probe_a_belief_update(params, hp_eval, lags, "feature", n_trials=128)
    probe_b = probe_b_cue_vector_field(params, hp_eval, lags)
    post = summarize_connectome_posterior(params, hp_eval, region_names, top_k=10)

    # Non-anatomical edge strength check
    c_det, _ = sample_connectome(params, hp_eval, None, 1, deterministic=True)
    c_det_np = onp.asarray(c_det[0])
    m_anat = onp.asarray(params.core.C) > 0
    m_new = (~onp.eye(38, dtype=bool)) & (~m_anat)
    new_edge_vals = c_det_np[m_new]
    anat_edge_vals = c_det_np[m_anat]

    # BOLD/FC + EEG verification over 200 trials (N=4)
    tr = _collect_micro_traces(
        params, hp_eval, lags, n_objects=4, search_mode="feature", n_saccades=6, num_episodes=200, chunk_size=50, seed=7100
    )
    B_tr, T_f, K_m, N_r, D_m = tr["x_all"].shape
    u_bold = compute_bold_drive(
        np.array(tr["x_all"].reshape(B_tr * T_f * K_m, N_r, D_m)),
        np.array(tr["y_all"].reshape(B_tr * T_f * K_m, N_r, D_m)),
        np.array(tr["surp_all"].reshape(B_tr * T_f * K_m, N_r, -1)),
        mode="metabolic",
    )
    bold_eval = integrate_bold_and_fc(
        u_bold, dt_ms=hp_eval.mhsa.dt, warmup_steps=2000, subsample_steps=10, active_mask=geom["active_mask"], c_anat=onp.asarray(c_anat)
    )
    eeg_np = onp.asarray(project_eeg(gain, np.array(tr["x_all"]), np.array(tr["y_all"]), np.array(tr["surp_all"])))
    frp_eval = extract_fixation_related_potentials(
        eeg_np, tr["pos_all"], tr["probs_all"], tr["labels"], tr["target_coords"], tr["object_coords"], dt_ms=hp_eval.mhsa.dt
    )

    elapsed = time.time() - t0
    print(
        f"  => [{arm_name} DONE in {elapsed:.1f}s] N=4 AccT={eval_sets[2]['acc_T']:.3f} Hit12={eval_sets[2]['patch_hit_rate']:.3f} | "
        f"N=8 AccT={eval_sets[3]['acc_T']:.3f} | max_new_edge={float(onp.max(new_edge_vals)):.2e} "
        f"| mean|y|={float(onp.mean(onp.abs(tr['y_all']))):.4f} | BOLD r1={bold_eval['r1_frac']:.3f} effR={bold_eval['eff_rank']:.2f} "
        f"r(FC,Canat)={bold_eval['corr_fc_anat']:+.3f}"
    )

    return {
        "arm_name": arm_name,
        "timescale_mode": timescale_mode,
        "homotopy_schedule": homotopy_schedule,
        "elapsed_s": elapsed,
        "history": history,
        "eval_sets": eval_sets,
        "probe_a_target_acc": float(probe_a["acc_trace"][2]),
        "probe_a_mem_acc": float(probe_a["acc_trace"][3]),
        "probe_b_cos": float(probe_b["mean_cos_sim"]),
        "max_new_edge_weight": float(onp.max(new_edge_vals)),
        "mean_new_edge_weight": float(onp.mean(new_edge_vals)),
        "mean_anat_edge_weight": float(onp.mean(anat_edge_vals)),
        "mean_abs_y": float(onp.mean(onp.abs(tr["y_all"]))),
        "mean_surprise": float(onp.mean(tr["surp_all"])),
        "bold_r1_frac": float(bold_eval["r1_frac"]),
        "bold_eff_rank": float(bold_eval["eff_rank"]),
        "bold_corr_fc_anat": float(bold_eval["corr_fc_anat"]),
        "r_cpp_belief_delta": float(frp_eval["r_cpp_belief_delta"]),
        "max_anat_snr": float(post["max_anat_snr"]),
        "max_new_snr": float(post["max_new_snr"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Track 3 Neuro Forward Monitors & Homotopy")
    parser.add_argument("--part32-only", action="store_true", help="Reuse existing Part 3.1 results if present")
    args = parser.parse_args()

    out_dir = "runs/track3_neuro"
    os.makedirs(out_dir, exist_ok=True)
    print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")

    results_path = os.path.join(out_dir, "track3_results.json")
    if args.part32_only and os.path.exists(results_path):
        print(f"Loading existing Part 3.1 forward signal results from {results_path}")
        with open(results_path, "r") as f:
            part31 = json.load(f)["part31_forward_signals"]
    else:
        part31 = characterize_forward_signals(out_dir)

    print("\n=== Part 3.2: Progressive Neurobiological Homotopy (3-Arm Comparison) ===")
    arms = [
        ("arm3a_unconstrained_2stage", 1500, 2400, "uniform", "unconstrained"),
        ("arm3b_hard_constrained_cold", 0, 3000, "hierarchical", "hard_cold"),
        ("arm3c_annealed_homotopy", 1500, 2400, "hierarchical", "annealed"),
    ]
    part32 = []
    for name, w_steps, r_steps, t_mode, sched in arms:
        part32.append(
            run_homotopy_arm(name, w_steps, r_steps, t_mode, sched, out_dir, seed=42, batch_size=32)
        )

    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
        short_lbls = ["Unconstrained\n2-Stage", "Hard Cold-Start\nNo Homotopy", "Annealed Neuro\nHomotopy"]
        cols = ["#7f7f7f", "#d62728", "#2ca02c"]
        x_a = onp.arange(len(part32))

        acc_n4 = [r["eval_sets"][2]["acc_T"] for r in part32]
        acc_n8 = [r["eval_sets"][3]["acc_T"] for r in part32]
        hit_n4 = [r["eval_sets"][2]["patch_hit_rate"] for r in part32]
        w = 0.25
        axes[0].bar(x_a - w, acc_n4, w, label="Acc N=4")
        axes[0].bar(x_a, hit_n4, w, label="Hit12 N=4")
        axes[0].bar(x_a + w, acc_n8, w, label="Acc N=8")
        axes[0].axhline(0.5, color="gray", linestyle=":")
        axes[0].set_ylim(0, 1.08)
        axes[0].set_xticks(x_a)
        axes[0].set_xticklabels(short_lbls)
        axes[0].set_title("Behavioral Competence Preserved")
        axes[0].legend(fontsize=8)

        max_new = [max(r["max_new_edge_weight"], 1e-8) for r in part32]
        mean_y = [r["mean_abs_y"] for r in part32]
        ax1_r = axes[1].twinx()
        axes[1].bar(x_a - 0.18, max_new, 0.35, color=cols, alpha=0.85, label="Max Non-Anat Edge")
        axes[1].set_yscale("log")
        axes[1].set_ylim(1e-7, 1e-1)
        axes[1].set_ylabel("Max Non-Anatomical Weight (log)")
        ax1_r.plot(x_a + 0.18, mean_y, "D-", color="navy", linewidth=2, label="Mean |y| Activity")
        ax1_r.set_ylabel("Mean |y| Metabolic Energy", color="navy")
        axes[1].set_xticks(x_a)
        axes[1].set_xticklabels(short_lbls)
        axes[1].set_title("Structural Pruning & Metabolic Economy")

        eff_r = [r["bold_eff_rank"] for r in part32]
        sf_r = [r["bold_corr_fc_anat"] for r in part32]
        axes[2].bar(x_a - 0.18, eff_r, 0.35, color="#1f77b4", label="BOLD Eff Rank")
        ax2_r = axes[2].twinx()
        ax2_r.plot(x_a + 0.18, sf_r, "o-", color="darkorange", linewidth=2, label="r(FC, C_anat)")
        axes[2].set_xticks(x_a)
        axes[2].set_xticklabels(short_lbls)
        axes[2].set_ylabel("BOLD FC Effective Rank", color="#1f77b4")
        ax2_r.set_ylabel("Structure-Function r", color="darkorange")
        axes[2].set_title("Biophysical BOLD FC Alignment")

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "track3_homotopy_comparison.png"), dpi=150)
        plt.close(fig)
    except Exception as exc:
        print(f"Plot warning in 3.2: {exc}")

    results = {"part31_forward_signals": part31, "part32_homotopy_arms": part32}
    with open(os.path.join(out_dir, "track3_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Track 3 results and plots to {out_dir}")


if __name__ == "__main__":
    main()
