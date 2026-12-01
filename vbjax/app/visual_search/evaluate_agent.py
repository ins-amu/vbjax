"""Evaluation, set-size generalization, and posterior connectome reporting."""

import argparse
import json
import os
from typing import Dict, List
import jax
import jax.numpy as np
import numpy as onp

from vbjax.app.visual_search.assessment_probes import (
    probe_0_zero_leakage,
    probe_a_belief_update,
    probe_b_cue_vector_field,
)
from vbjax.app.visual_search.data import COLOR_NAMES, LABEL_NAMES, SHAPE_NAMES, make_batch_generator
from vbjax.app.visual_search.model import (
    init_visual_search,
    load_checkpoint,
    load_right_connectome,
    make_fresh_state,
    summarize_connectome_posterior,
)
from vbjax.app.visual_search.train import make_rollout


def evaluate_set_size(
    params,
    hp,
    lags,
    state_proto,
    n_objects: int,
    n_saccades: int,
    search_mode: str,
    num_episodes: int,
    k_ens: int = 8,
    seed: int = 999,
) -> Dict[str, float]:
    """Evaluate accuracy, foveation latency, and posterior spread on set size N."""
    gen = make_batch_generator(n_objects=n_objects, search_mode=search_mode)
    batch = gen(jax.random.PRNGKey(seed + n_objects * 31), num_episodes)
    init_state = make_fresh_state(state_proto, num_episodes)

    rollout_det = jax.jit(make_rollout(hp, n_saccades=n_saccades, deterministic=True))
    logits_all, _mu, _act, pos_all, _lp, _val, _surp, _kl = rollout_det(
        params, init_state, lags, batch.images, batch.task_ids, None
    )

    probs_all = jax.nn.softmax(logits_all, axis=-1)
    preds_0 = np.argmax(logits_all[:, 0, :], axis=-1)
    preds_T = np.argmax(logits_all[:, -1, :], axis=-1)

    acc_0 = float(np.mean(preds_0 == batch.labels))
    acc_T = float(np.mean(preds_T == batch.labels))
    conf_0 = float(np.mean(np.max(probs_all[:, 0, :], axis=-1)))
    conf_T = float(np.mean(np.max(probs_all[:, -1, :], axis=-1)))

    # Strict inner-bar foveation threshold: bar fits cleanly in 24x24 crop (<= 9px = 0.1406)
    # Patch hit threshold: object center inside 24x24 crop (<= 12px = 0.1875)
    pos_np = onp.asarray(pos_all)          # (B, T+1, 2)
    targ_np = onp.asarray(batch.target_coords)  # (B, 2)
    objs_np = onp.asarray(batch.object_coords)  # (B, N_obj, 2)
    correct_np = onp.asarray(preds_T == batch.labels)

    linf_target = onp.max(onp.abs(pos_np - targ_np[:, None, :]), axis=-1)  # (B, T+1)
    strict_hit_seq = linf_target <= (9.0 / 64.0)
    patch_hit_seq = linf_target <= (12.0 / 64.0)

    ever_strict_hit = onp.any(strict_hit_seq, axis=1)
    ever_patch_hit = onp.any(patch_hit_seq, axis=1)
    final_hit = patch_hit_seq[:, -1]

    # First saccade step (1..T) reaching target on hit trials
    hit_steps = []
    for b in range(num_episodes):
        idx = onp.where(patch_hit_seq[b])[0]
        if len(idx) > 0:
            hit_steps.append(float(idx[0]))
    mean_first_hit_step = float(onp.mean(hit_steps)) if hit_steps else float(n_saccades)

    # Accuracy conditioned on hitting vs missing target
    acc_on_hit = float(onp.mean(correct_np[ever_patch_hit])) if onp.any(ever_patch_hit) else 0.0
    acc_on_miss = float(onp.mean(correct_np[~ever_patch_hit])) if onp.any(~ever_patch_hit) else 0.0

    # Distractor visits (unique distractors foveated per episode)
    dist_coords = objs_np[:, 1:, :]  # (B, N_obj - 1, 2)
    if dist_coords.shape[1] > 0:
        linf_dist = onp.max(onp.abs(pos_np[:, :, None, :] - dist_coords[:, None, :, :]), axis=-1)
        dist_visited = onp.any(linf_dist <= (12.0 / 64.0), axis=1)  # (B, N_obj - 1)
        mean_distractor_visits = float(onp.mean(onp.sum(dist_visited, axis=1)))
    else:
        mean_distractor_visits = 0.0

    # Variational connectome posterior ensemble spread (deterministic saccade policy, sampled C)
    ens_accs = []
    ens_probs = []
    rollout_ens_fn = make_rollout(
        hp, n_saccades=n_saccades, deterministic=True, deterministic_conn=False
    )
    rollout_ens = jax.jit(
        lambda k: rollout_ens_fn(params, init_state, lags, batch.images, batch.task_ids, k)
    )
    # Sample C while evaluating deterministic saccade policy by averaging deterministic=True vs sampled runs:
    # We run rollout_det with explicit sampled keys via sample_connectome helper or stochastic rollouts:
    for m in range(k_ens):
        k_m = jax.random.PRNGKey(5000 + m + 100 * n_objects)
        lg_m, _, _, _, _, _, _, _ = rollout_ens(k_m)
        p_m = onp.asarray(jax.nn.softmax(lg_m[:, -1, :], axis=-1))
        ens_probs.append(p_m)
        ens_accs.append(float(onp.mean(onp.argmax(p_m, axis=-1) == onp.asarray(batch.labels))))
    ens_probs_arr = onp.stack(ens_probs, axis=0)  # (K_ens, B, 2)
    mean_prob_std = float(onp.mean(onp.std(ens_probs_arr[:, :, 1], axis=0)))

    return {
        "n_objects": n_objects,
        "num_episodes": num_episodes,
        "acc_0": acc_0,
        "acc_T": acc_T,
        "conf_0": conf_0,
        "conf_T": conf_T,
        "strict_hit_rate": float(onp.mean(ever_strict_hit)),
        "patch_hit_rate": float(onp.mean(ever_patch_hit)),
        "final_hit_rate": float(onp.mean(final_hit)),
        "mean_first_hit_step": mean_first_hit_step,
        "mean_distractor_visits": mean_distractor_visits,
        "acc_on_hit": acc_on_hit,
        "acc_on_miss": acc_on_miss,
        "ens_acc_mean": float(onp.mean(ens_accs)),
        "ens_acc_std": float(onp.std(ens_accs)),
        "ens_prob_std": mean_prob_std,
        "sample_batch": batch,
        "sample_pos": pos_np,
        "sample_probs": onp.asarray(probs_all),
        "sample_correct": correct_np,
    }


def _save_eval_figures(
    set_results: List[Dict],
    probe_a: Dict,
    post_summary: Dict,
    out_dir: str,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    ns = [r["n_objects"] for r in set_results]
    acc0 = [r["acc_0"] for r in set_results]
    accT = [r["acc_T"] for r in set_results]
    hits = [r["patch_hit_rate"] for r in set_results]
    lat = [r["mean_first_hit_step"] for r in set_results]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # (a) Accuracy & Target Foveation vs Set Size
    axes[0, 0].plot(ns, acc0, "o--", label="Step-0 Acc (No Leak)")
    axes[0, 0].plot(ns, accT, "s-", label="Final Acc")
    axes[0, 0].plot(ns, hits, "^-", label="Target Foveation Rate")
    axes[0, 0].axhline(0.5, color="gray", linestyle=":")
    axes[0, 0].set_ylim(0.0, 1.05)
    axes[0, 0].set_xlabel("Set Size (N objects)")
    axes[0, 0].set_ylabel("Rate")
    axes[0, 0].set_title("Set-Size Generalization")
    axes[0, 0].legend()

    # (b) Reaction Time Proxy (First Fixation Step)
    axes[0, 1].plot(ns, lat, "o-", color="darkorange")
    axes[0, 1].set_xlabel("Set Size (N objects)")
    axes[0, 1].set_ylabel("Mean First Target Fixation Step")
    axes[0, 1].set_title("Search Latency vs Set Size")

    # (c) Probe A Belief Update
    pa_x = range(len(probe_a["labels"]))
    axes[1, 0].plot(pa_x, probe_a["p_true_trace"], "o-", label="Mean p(true)")
    axes[1, 0].plot(pa_x, probe_a["acc_trace"], "s--", label="Accuracy")
    axes[1, 0].axhline(0.5, color="gray", linestyle=":")
    axes[1, 0].set_xticks(list(pa_x))
    axes[1, 0].set_xticklabels(probe_a["labels"])
    axes[1, 0].set_ylim(0.0, 1.05)
    axes[1, 0].set_title("Probe A: Forced Scanpath Belief Update")
    axes[1, 0].legend()

    # (d) Top Variational Connectome Anatomical Shifts by Certainty SNR
    top_anat = post_summary["top_modified_anatomical"][:8]
    if top_anat:
        edge_lbls = [f"{r['src']}->{r['dst']}" for r in top_anat][::-1]
        snrs = [r["snr"] for r in top_anat][::-1]
        axes[1, 1].barh(edge_lbls, snrs, color="teal")
        axes[1, 1].set_xlabel("Posterior Certainty SNR |mu| / std")
        axes[1, 1].set_title("Top Modified Anatomical Tracts")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "eval_diagnostics.png"), dpi=150)
    plt.close(fig)

    # Sample Scanpaths from largest trained/typical N (prefer N=4 if present)
    chosen = next((r for r in set_results if r["n_objects"] == 4), set_results[-1])
    batch = chosen["sample_batch"]
    pos_np = chosen["sample_pos"]
    probs_np = chosen["sample_probs"]
    corr_np = chosen["sample_correct"]

    fig2, axes2 = plt.subplots(2, 2, figsize=(9, 9))
    imgs_np = onp.asarray(batch.images)
    targs_np = onp.asarray(batch.target_coords)
    tasks_np = onp.asarray(batch.task_ids)
    lbls_np = onp.asarray(batch.labels)

    for idx, ax in enumerate(axes2.flat):
        ax.imshow(onp.clip(imgs_np[idx], 0.0, 1.0))
        px_path = (pos_np[idx] + 1.0) / 2.0 * 128.0
        px_targ = (targs_np[idx] + 1.0) / 2.0 * 128.0
        ax.plot(px_path[:, 0], px_path[:, 1], "o-", color="yellow", linewidth=1.8, markersize=5)
        ax.plot(px_path[0, 0], px_path[0, 1], "s", color="white", markersize=7, label="Start")
        ax.plot(px_targ[0], px_targ[1], "*", color="cyan", markersize=11, label="Target")
        t_id = int(tasks_np[idx])
        c_name = COLOR_NAMES[t_id // 2]
        s_name = SHAPE_NAMES[t_id % 2]
        l_name = LABEL_NAMES[int(lbls_np[idx])]
        p_final = probs_np[idx, -1, int(lbls_np[idx])]
        status = "OK" if corr_np[idx] else "ERR"
        ax.set_title(f"Ep {idx} [{status}] {c_name} {s_name} ({l_name}) p={p_final:.2f}", fontsize=9)
        ax.set_xlim(0, 128)
        ax.set_ylim(128, 0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "sample_scanpaths.png"), dpi=150)
    plt.close(fig2)


def evaluate_visual_search():
    parser = argparse.ArgumentParser(description="Evaluate trained visual search agent")
    parser.add_argument("--checkpoint", type=str, default="runs/vsearch_restart/checkpoint.pkl")
    parser.add_argument("--set-sizes", type=str, default="1,2,4,8")
    parser.add_argument("--num-episodes", type=int, default=512)
    parser.add_argument("--n-saccades", type=int, default=6)
    parser.add_argument("--search-mode", type=str, default="feature", choices=["feature", "conjunction"])
    parser.add_argument("--k-ens", type=int, default=8)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    out_dir = args.out or os.path.dirname(os.path.abspath(args.checkpoint))
    os.makedirs(out_dir, exist_ok=True)

    probe_0_zero_leakage()
    params, hp, lags, _extra = load_checkpoint(args.checkpoint)
    c_anat, lengths, region_names = load_right_connectome(hp.mhsa.n_regions)
    _, state_proto, _ = init_visual_search(hp, jax.random.PRNGKey(0), c_anat, lengths)

    probe_a = probe_a_belief_update(params, hp, lags, search_mode=args.search_mode)
    probe_b = probe_b_cue_vector_field(params, hp, lags)

    set_sizes = [int(x.strip()) for x in args.set_sizes.split(",") if x.strip()]
    set_results = []
    print("\n=== Set-Size Generalization Evaluation ===")
    print(
        f"{'N':>3} | {'Acc0':>6} | {'AccT':>6} | {'Conf0':>6} | {'ConfT':>6} | "
        f"{'Hit12':>6} | {'Hit9':>6} | {'Step1':>6} | {'AccHit':>6} | {'AccMiss':>7} | {'EnsAcc':>12}"
    )
    print("-" * 100)
    for n_obj in set_sizes:
        res = evaluate_set_size(
            params,
            hp,
            lags,
            state_proto,
            n_objects=n_obj,
            n_saccades=args.n_saccades,
            search_mode=args.search_mode,
            num_episodes=args.num_episodes,
            k_ens=args.k_ens,
        )
        set_results.append(res)
        print(
            f"{n_obj:>3} | {res['acc_0']:>6.3f} | {res['acc_T']:>6.3f} | "
            f"{res['conf_0']:>6.3f} | {res['conf_T']:>6.3f} | "
            f"{res['patch_hit_rate']:>6.3f} | {res['strict_hit_rate']:>6.3f} | "
            f"{res['mean_first_hit_step']:>6.2f} | {res['acc_on_hit']:>6.3f} | "
            f"{res['acc_on_miss']:>7.3f} | {res['ens_acc_mean']:.3f}+-{res['ens_acc_std']:.3f}"
        )

    post_summary = summarize_connectome_posterior(params, hp, region_names, top_k=10)
    print("\n=== Variational Connectome Posterior (Top Modified Anatomical Tracts) ===")
    for row in post_summary["top_modified_anatomical"][:8]:
        lo, hi = row["ci95_mult"]
        print(
            f"  {row['src']:>8} -> {row['dst']:<8} | C_anat={row['c_anat']:.4f} | "
            f"mult={row['med_mult']:.3f} [{lo:.3f}, {hi:.3f}] | SNR={row['snr']:.2f}"
        )
    if post_summary["top_new_positive_edges"]:
        print("\n=== Variational Connectome Posterior (Top Non-Anatomical Positive Edges) ===")
        for row in post_summary["top_new_positive_edges"][:5]:
            lo, hi = row["ci95_weight"]
            print(
                f"  {row['src']:>8} -> {row['dst']:<8} | weight={row['med_weight']:.5f} "
                f"[{lo:.5f}, {hi:.5f}] | SNR={row['snr']:.2f}"
            )

    _save_eval_figures(set_results, probe_a, post_summary, out_dir)

    serializable_sets = [
        {k: v for k, v in r.items() if not k.startswith("sample_")}
        for r in set_results
    ]
    summary = {
        "set_sizes": serializable_sets,
        "probe_a": {
            "labels": probe_a["labels"],
            "p_true_trace": probe_a["p_true_trace"].tolist(),
            "acc_trace": probe_a["acc_trace"].tolist(),
        },
        "probe_b": probe_b,
        "connectome_posterior": post_summary,
    }
    with open(os.path.join(out_dir, "eval_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved evaluation report and figures to {out_dir}")


if __name__ == "__main__":
    evaluate_visual_search()
