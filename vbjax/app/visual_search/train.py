"""Pure on-policy RL training for the CT-MHSA visual search agent.

Zero-oracle guarantee:
- Neither target coordinates nor object masks enter `loss_fn` or reward shaping.
- Saccades are trained purely via Gaussian score-function policy gradients with
  GAE over epistemic belief-gain shaping, action cost, and terminal correctness.
- Core (W_K, W_V, C_anat, A, ln_*) remain frozen per the 2026 paper; variational
  connectome parameters (conn_mu, conn_logvar) are optimized via reparameterized
  sampling and an analytic Gaussian KL shrinkage prior.
"""

import argparse
import json
import os
from typing import List, NamedTuple, Optional, Tuple
import jax
import jax.numpy as np
import numpy as onp
import optax

from vbjax.app.visual_search.data import make_batch_generator
from vbjax.app.visual_search.model import (
    VisualSearchHyperparameters,
    VisualSearchParams,
    agent_step,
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
from vbjax.ct_mhsa import NetworkState


class TrainConfig(NamedTuple):
    info_reward: float = 2.0
    foveate_reward: float = 0.25
    term_reward: float = 1.5
    step_cost: float = 0.02
    pol_coef: float = 1.0
    val_coef: float = 0.25
    ent_coef: float = 0.005
    kl_beta: float = 1e-4
    gamma: float = 0.99
    gae_lam: float = 0.95


def gaussian_log_prob(
    action: jax.Array, mean: jax.Array, log_std: jax.Array
) -> jax.Array:
    """Isotropic/diagonal Gaussian log-probability summed over action dims."""
    std = np.exp(log_std)[None, :]
    z = (action - mean) / std
    return -0.5 * np.sum(z * z + 2.0 * log_std[None, :] + np.log(2.0 * np.pi), axis=-1)


def calculate_gae(
    rewards: jax.Array,
    values: jax.Array,
    bootstrap_value: jax.Array,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[jax.Array, jax.Array]:
    """Compute GAE advantages and critic targets for (B, T) trajectories."""
    rewards_T = rewards.T  # (T, B)
    values_T = values.T    # (T, B)
    next_values_T = np.concatenate([values_T[1:], bootstrap_value[None, :]], axis=0)
    deltas = rewards_T + gamma * next_values_T - values_T

    def scan_body(next_adv, delta):
        adv = delta + gamma * lam * next_adv
        return adv, adv

    _, advantages_T = jax.lax.scan(
        scan_body, np.zeros_like(rewards_T[0]), deltas, reverse=True
    )
    targets_T = advantages_T + values_T
    return advantages_T.T, targets_T.T


def make_rollout(
    hp: VisualSearchHyperparameters,
    n_saccades: int = 6,
    deterministic: bool = False,
    deterministic_conn: Optional[bool] = None,
):
    """Build JIT-friendly active rollout function over T saccades + final fixation."""
    det_conn = deterministic if deterministic_conn is None else deterministic_conn

    def rollout_fn(
        params: VisualSearchParams,
        init_state: NetworkState,
        lags: Optional[jax.Array],
        images: jax.Array,
        task_ids: jax.Array,
        key: Optional[jax.Array],
    ):
        B = images.shape[0]
        if key is None:
            k_conn = None
            k_scan = jax.random.PRNGKey(0)
        else:
            k_conn, k_scan = jax.random.split(key, 2)

        c_batch, kl_conn = sample_connectome(
            params, hp, k_conn, B, deterministic=det_conn
        )
        pos_init = np.zeros((B, 2), dtype=np.float32)
        cell_w = images.shape[2] // hp.periph_grid
        coords_1d = (
            (np.arange(hp.periph_grid, dtype=np.float32) * cell_w + cell_w * 0.5 + 0.5)
            / float(images.shape[2])
        ) * 2.0 - 1.0
        gy, gx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
        visited_init = np.zeros((B, hp.periph_grid, hp.periph_grid, 1), dtype=np.float32)
        log_std = np.clip(params.saccade_log_std, -2.2, -0.5)
        std = np.exp(log_std)

        def step_body(carry, _step_idx):
            state, pos, visited, k = carry
            cur_foot = np.exp(
                -12.0
                * (
                    (gx[None, :, :, None] - pos[:, 0, None, None, None]) ** 2
                    + (gy[None, :, :, None] - pos[:, 1, None, None, None]) ** 2
                )
            )
            visited_now = jax.lax.stop_gradient(np.maximum(visited, cur_foot))
            patches = extract_patches(images, pos, hp.patch_size)
            new_state, (logits, mu, value, surprise) = agent_step(
                params, state, images, patches, pos, task_ids, c_batch, lags, hp, visited_mask=visited_now
            )

            if deterministic:
                action = mu
                log_prob = np.zeros((B,), dtype=np.float32)
            else:
                k, k_eps = jax.random.split(k)
                eps = jax.random.normal(k_eps, shape=mu.shape)
                action = jax.lax.stop_gradient(mu + std[None, :] * eps)
                log_prob = gaussian_log_prob(action, mu, log_std)

            next_pos = jax.lax.stop_gradient(np.clip(pos + action, -0.75, 0.75))
            return (new_state, next_pos, visited_now, k), (
                logits,
                mu,
                action,
                pos,
                log_prob,
                value,
                surprise,
            )

        (state_T, pos_T, visited_end, _), (
            logits_seq,
            mu_seq,
            actions_seq,
            pos_seq,
            log_probs_seq,
            values_seq,
            surprise_seq,
        ) = jax.lax.scan(
            step_body, (init_state, pos_init, visited_init, k_scan), np.arange(n_saccades)
        )

        # Final observation fixation at pos_T (no subsequent saccade taken)
        foot_T = np.exp(
            -12.0
            * (
                (gx[None, :, :, None] - pos_T[:, 0, None, None, None]) ** 2
                + (gy[None, :, :, None] - pos_T[:, 1, None, None, None]) ** 2
            )
        )
        visited_T = jax.lax.stop_gradient(np.maximum(visited_end, foot_T))
        patches_T = extract_patches(images, pos_T, hp.patch_size)
        _, (logits_T, _, value_T, surprise_T) = agent_step(
            params, state_T, images, patches_T, pos_T, task_ids, c_batch, lags, hp, visited_mask=visited_T
        )

        # Transpose (T, B, ...) -> (B, T, ...)
        logits_seq = np.transpose(logits_seq, (1, 0, 2))
        mu_seq = np.transpose(mu_seq, (1, 0, 2))
        actions_seq = np.transpose(actions_seq, (1, 0, 2))
        pos_seq = np.transpose(pos_seq, (1, 0, 2))
        log_probs_seq = np.transpose(log_probs_seq, (1, 0))
        values_seq = np.transpose(values_seq, (1, 0))
        surprise_seq = np.transpose(surprise_seq, (1, 0, 2, 3, 4))

        logits_all = np.concatenate([logits_seq, logits_T[:, None, :]], axis=1)
        pos_all = np.concatenate([pos_seq, pos_T[:, None, :]], axis=1)
        values_all = np.concatenate([values_seq, value_T[:, None]], axis=1)
        surprise_all = np.concatenate([surprise_seq, surprise_T[:, None, :, :, :]], axis=1)

        return (
            logits_all,
            mu_seq,
            actions_seq,
            pos_all,
            log_probs_seq,
            values_all,
            surprise_all,
            kl_conn,
        )

    return rollout_fn


def make_loss_fn(rollout_fn, hp: VisualSearchHyperparameters, cfg: TrainConfig):
    """Build pure zero-oracle RL + classification + variational KL loss function."""

    def loss_fn(
        params: VisualSearchParams,
        init_state: NetworkState,
        lags: Optional[jax.Array],
        images: jax.Array,
        task_ids: jax.Array,
        labels: jax.Array,
        key: jax.Array,
        kl_scale: jax.Array,
        min_log_std: Optional[jax.Array] = None,
    ):
        params_eff = (
            params._replace(saccade_log_std=np.maximum(params.saccade_log_std, min_log_std))
            if min_log_std is not None
            else params
        )
        (
            logits_all,
            _mu_seq,
            actions_seq,
            pos_all,
            log_probs_seq,
            values_all,
            _surprise_all,
            kl_conn,
        ) = rollout_fn(params_eff, init_state, lags, images, task_ids, key)

        # Extract retinal patches strictly along executed gaze trajectory (no oracle)
        patches_next = jax.vmap(
            lambda p_t: extract_patches(images, p_t, hp.patch_size)
        )(pos_all[:, 1:].transpose(1, 0, 2))  # (T, B, P, P, 3)
        patch_energy = np.mean(patches_next, axis=(2, 3, 4)).T  # (B, T)
        ever_seen = jax.lax.stop_gradient(
            np.maximum.accumulate((patch_energy > 0.01).astype(np.float32), axis=1)
        )  # (B, T)

        # 1. Photoreceptor-gated classification loss strictly after t=0 (prevents blind memorization)
        one_hot = jax.nn.one_hot(labels, hp.n_classes)
        one_hot_seq = np.broadcast_to(one_hot[:, None, :], logits_all.shape)
        ce = optax.softmax_cross_entropy(logits=logits_all, labels=one_hot_seq)
        ce_post = ce[:, 1:]  # (B, T)
        w_end = 0.15 + 1.85 * ever_seen[:, -1:]
        if ce_post.shape[1] > 1:
            w_mid = 0.05 + 0.45 * ever_seen[:, :-1]
            w_post = np.concatenate([w_mid, w_end], axis=1)
        else:
            w_post = w_end
        blind_reg = (
            0.02 * np.mean(logits_all[:, 0, :] ** 2)
            + 0.02 * np.mean((1.0 - ever_seen[:, :, None]) * (logits_all[:, 1:, :] ** 2))
        )
        cls_loss = np.sum(ce_post * w_post) / (np.sum(w_post) + 1e-6) + blind_reg

        acc_0 = np.mean(np.argmax(logits_all[:, 0, :], axis=-1) == labels)
        final_correct = (np.argmax(logits_all[:, -1, :], axis=-1) == labels).astype(np.float32)
        acc_T = np.mean(final_correct)

        # 2. Pure non-oracle rewards (belief-gain + novel-visit foveola + calibrated terminal)
        probs_all = jax.nn.softmax(logits_all, axis=-1)
        probs_true = jax.lax.stop_gradient(
            np.take_along_axis(probs_all, labels[:, None, None], axis=-1).squeeze(-1)
        )  # (B, T+1)
        info_gain = probs_true[:, 1:] - probs_true[:, :-1]  # (B, T)

        center_foveation = jax.lax.stop_gradient(
            np.clip(np.mean(patches_next[:, :, 6:18, 6:18, :], axis=(2, 3, 4)).T * 8.0, 0.0, 1.0)
        )  # (B, T)
        diff_hist = np.max(np.abs(pos_all[:, 1:, None, :] - pos_all[:, None, :-1, :]), axis=-1)  # (B, T, T)
        t_idx = np.arange(pos_all.shape[1] - 1)
        valid_prev = (t_idx[None, :] <= t_idx[:, None])[None, :, :]
        min_prev_dist = np.min(np.where(valid_prev, diff_hist, 10.0), axis=-1)  # (B, T)
        novel_visit = jax.lax.stop_gradient((min_prev_dist > 0.16).astype(np.float32))
        foveal_salience = center_foveation * novel_visit

        step_cost = np.sum(actions_seq ** 2, axis=-1)
        term_signal = (2.0 * probs_true[:, -1] - 1.0) + 0.35 * (2.0 * final_correct - 1.0) * ever_seen[:, -1]

        rewards = (
            cfg.info_reward * info_gain
            + cfg.foveate_reward * foveal_salience
            - cfg.step_cost * step_cost
        )
        rewards = rewards.at[:, -1].add(cfg.term_reward * term_signal)

        # 3. GAE Actor-Critic losses
        values_sg = jax.lax.stop_gradient(values_all[:, :-1])
        bootstrap_sg = jax.lax.stop_gradient(values_all[:, -1])
        advantages, v_targets = calculate_gae(
            rewards, values_sg, bootstrap_sg, gamma=cfg.gamma, lam=cfg.gae_lam
        )
        norm_adv = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)

        policy_loss = -np.mean(log_probs_seq * jax.lax.stop_gradient(norm_adv))
        value_loss = 0.5 * np.mean((values_all[:, :-1] - jax.lax.stop_gradient(v_targets)) ** 2)

        log_std_clipped = np.clip(params_eff.saccade_log_std, -2.2, -0.5)
        entropy = np.sum(log_std_clipped + 0.5 * (1.0 + np.log(2.0 * np.pi)))

        # 4. Variational connectome KL shrinkage loss
        kl_loss = (kl_scale * cfg.kl_beta) * kl_conn

        total_loss = (
            cls_loss
            + cfg.pol_coef * policy_loss
            + cfg.val_coef * value_loss
            - cfg.ent_coef * entropy
            + kl_loss
        )
        aux = {
            "cls_loss": cls_loss,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "kl_conn": kl_conn,
            "kl_loss": kl_loss,
            "acc_0": acc_0,
            "acc_T": acc_T,
            "seen_rate": np.mean(ever_seen[:, -1]),
            "p_true_0": np.mean(probs_true[:, 0]),
            "p_true_T": np.mean(probs_true[:, -1]),
            "mean_reward": np.mean(np.sum(rewards, axis=1)),
            "mean_step_norm": np.mean(np.sqrt(step_cost + 1e-8)),
        }
        return total_loss, aux

    return loss_fn


def _parse_curriculum(curriculum_str: str, default_n: int) -> List[int]:
    if not curriculum_str:
        return [default_n]
    vals = [int(x.strip()) for x in curriculum_str.split(",") if x.strip()]
    if not vals:
        raise ValueError("Empty --curriculum specification")
    return vals


def _save_training_plot(history: List[dict], out_dir: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    steps = [h["step"] for h in history]
    acc0 = [h["acc_0"] for h in history]
    accT = [h["acc_T"] for h in history]
    cls_l = [h["cls_loss"] for h in history]
    kl_c = [h["kl_conn"] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].plot(steps, acc0, label="Step-0 Acc", alpha=0.7)
    axes[0].plot(steps, accT, label="Final Acc")
    axes[0].axhline(0.5, color="gray", linestyle="--", label="Chance (0.5)")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_title("Accuracy (Zero Step-0 Leakage)")
    axes[0].set_xlabel("Step")
    axes[0].legend()

    axes[1].plot(steps, cls_l, label="Cls Loss")
    axes[1].set_title("Post-Saccade Classification Loss")
    axes[1].set_xlabel("Step")
    axes[1].legend()

    axes[2].plot(steps, kl_c, label="KL(q || p)", color="purple")
    axes[2].set_title("Variational Connectome KL")
    axes[2].set_xlabel("Step")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "training_curves.png"), dpi=150)
    plt.close(fig)


def train_visual_search():
    parser = argparse.ArgumentParser(description="Pure-RL CT-MHSA Visual Search Trainer")
    parser.add_argument("--train-steps", type=int, default=4200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-saccades", type=int, default=6)
    parser.add_argument("--n-objects", type=int, default=4)
    parser.add_argument("--curriculum", type=str, default="1,2,2,4,4,4")
    parser.add_argument("--search-mode", type=str, default="feature", choices=["feature", "conjunction"])
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--kl-beta", type=float, default=1e-4)
    parser.add_argument("--info-reward", type=float, default=2.0)
    parser.add_argument("--foveate-reward", type=float, default=0.25)
    parser.add_argument("--term-reward", type=float, default=1.5)
    parser.add_argument("--step-cost", type=float, default=0.02)
    parser.add_argument("--ent-coef", type=float, default=0.005)
    parser.add_argument("--coupling-g", type=float, default=0.7)
    parser.add_argument("--allow-new-pos-edges", type=int, default=1)
    parser.add_argument("--steps-per-token", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--out", type=str, default="runs/vsearch_restart")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")

    c_anat, lengths, region_names = load_right_connectome(38)
    key = jax.random.PRNGKey(args.seed)
    key, k_init = jax.random.split(key)

    if args.checkpoint is not None:
        print(f"Resuming from checkpoint: {args.checkpoint}")
        params, hp, lags, _ = load_checkpoint(args.checkpoint)
        _, state_proto, _ = init_visual_search(hp, k_init, c_anat, lengths)
    else:
        hp = default_visual_search_hp(
            coupling_g=args.coupling_g,
            allow_new_pos_edges=bool(args.allow_new_pos_edges),
            steps_per_token=args.steps_per_token,
        )
        params, state_proto, lags = init_visual_search(hp, k_init, c_anat, lengths)

    init_state = make_fresh_state(state_proto, args.batch_size)
    cfg = TrainConfig(
        info_reward=args.info_reward,
        foveate_reward=args.foveate_reward,
        term_reward=args.term_reward,
        step_cost=args.step_cost,
        ent_coef=args.ent_coef,
        kl_beta=args.kl_beta,
    )

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=args.lr,
        warmup_steps=min(200, max(1, args.train_steps // 10)),
        decay_steps=max(args.train_steps, 2),
        end_value=args.lr * 0.1,
    )
    optimizer = make_optimizer(params, schedule)
    opt_state = optimizer.init(params)

    rollout_fn = make_rollout(hp, n_saccades=args.n_saccades, deterministic=False)
    loss_fn = make_loss_fn(rollout_fn, hp, cfg)

    @jax.jit
    def train_step(params, opt_state, images, task_ids, labels, step_key, kl_scale, min_log_std):
        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            params, init_state, lags, images, task_ids, labels, step_key, kl_scale, min_log_std
        )
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss, aux

    stages = _parse_curriculum(args.curriculum, args.n_objects)
    generators = {n: make_batch_generator(n_objects=n, search_mode=args.search_mode) for n in set(stages)}
    steps_per_stage = max(1, args.train_steps // len(stages))

    print(
        f"Training Pure-RL Visual Search ({args.search_mode}): "
        f"steps={args.train_steps}, batch={args.batch_size}, saccades={args.n_saccades}, "
        f"curriculum={stages} ({steps_per_stage}/stage)"
    )

    history = []
    for step in range(args.train_steps):
        stage_idx = min(step // steps_per_stage, len(stages) - 1)
        curr_n_obj = stages[stage_idx]
        key, k_data, k_rl = jax.random.split(key, 3)

        batch = generators[curr_n_obj](k_data, args.batch_size)
        kl_scale = np.array(min(1.0, float(step + 1) / 300.0), dtype=np.float32)
        progress = float(step) / max(1, args.train_steps - 1)
        min_std_val = max(0.14, 0.40 * (1.0 - 0.65 * progress))
        min_log_std = np.array(onp.log(min_std_val), dtype=np.float32)

        params, opt_state, loss, aux = train_step(
            params, opt_state, batch.images, batch.task_ids, batch.labels, k_rl, kl_scale, min_log_std
        )

        if step % args.log_every == 0 or step == args.train_steps - 1:
            std_eff_log = onp.maximum(onp.asarray(params.saccade_log_std), onp.log(min_std_val))
            std_vals = onp.exp(onp.clip(std_eff_log, -2.2, -0.5))
            rec = {
                "step": step,
                "n_objects": curr_n_obj,
                "loss": float(loss),
                "cls_loss": float(aux["cls_loss"]),
                "policy_loss": float(aux["policy_loss"]),
                "value_loss": float(aux["value_loss"]),
                "kl_conn": float(aux["kl_conn"]),
                "acc_0": float(aux["acc_0"]),
                "acc_T": float(aux["acc_T"]),
                "seen_rate": float(aux["seen_rate"]),
                "p_true_0": float(aux["p_true_0"]),
                "p_true_T": float(aux["p_true_T"]),
                "mean_reward": float(aux["mean_reward"]),
                "step_norm": float(aux["mean_step_norm"]),
                "std_x": float(std_vals[0]),
                "std_y": float(std_vals[1]),
            }
            history.append(rec)
            print(
                f"Step {step:04d} [N={curr_n_obj}]: "
                f"Loss={rec['loss']:.4f} Cls={rec['cls_loss']:.4f} Pol={rec['policy_loss']:.4f} "
                f"Val={rec['value_loss']:.4f} KL={rec['kl_conn']:.1f} | "
                f"Acc0={rec['acc_0']:.3f} AccT={rec['acc_T']:.3f} Seen={rec['seen_rate']:.3f} "
                f"p0={rec['p_true_0']:.3f}->pT={rec['p_true_T']:.3f} "
                f"|a|={rec['step_norm']:.3f} std=({rec['std_x']:.2f},{rec['std_y']:.2f})"
            )

    ckpt_path = os.path.join(args.out, "checkpoint.pkl")
    save_checkpoint(
        ckpt_path,
        params,
        hp,
        lags,
        extra={"args": vars(args), "history": history},
    )
    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    _save_training_plot(history, args.out)

    post_summary = summarize_connectome_posterior(params, hp, region_names, top_k=10)
    with open(os.path.join(args.out, "connectome_posterior.json"), "w") as f:
        json.dump(post_summary, f, indent=2)

    print(f"\nSaved checkpoint to {ckpt_path}")
    print(
        f"Connectome Posterior Summary: mean_anat_snr={post_summary['mean_anat_snr']:.2f}, "
        f"max_anat_snr={post_summary['max_anat_snr']:.2f}, "
        f"max_new_snr={post_summary['max_new_snr']:.2f}"
    )


if __name__ == "__main__":
    train_visual_search()
