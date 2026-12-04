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
from typing import Any, List, NamedTuple, Optional, Tuple
import jax
import jax.numpy as np
import numpy as onp
import optax

from vbjax.app.visual_search.data import make_batch_generator
from vbjax.app.visual_search.model import (
    IDX_R_PFC,
    IDX_R_TCI,
    VisualSearchHyperparameters,
    VisualSearchParams,
    _get_bilateral_anchors,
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
    lesion_mask: Optional[jax.Array] = None,
    return_traces: bool = False,
):
    """Build JIT-friendly active rollout function over T saccades + final fixation."""
    det_conn = deterministic if deterministic_conn is None else deterministic_conn
    is_precue = getattr(hp, "cue_mode", "persistent") == "transient_precue"

    def rollout_fn(
        params: VisualSearchParams,
        init_state: NetworkState,
        lags: Optional[jax.Array],
        images: jax.Array,
        task_ids: jax.Array,
        key: Optional[jax.Array],
        prior_new_mean_override: Optional[jax.Array] = None,
        new_edge_scale_override: Optional[jax.Array] = None,
    ):
        B = images.shape[0]
        has_key = key is not None
        if not has_key:
            k_conn = None
            k_scan = jax.random.PRNGKey(0)
            k_fin_noise = None
        else:
            k_conn, k_scan, k_fin_noise = jax.random.split(key, 3)

        c_batch, kl_conn = sample_connectome(
            params,
            hp,
            k_conn,
            B,
            deterministic=det_conn,
            prior_new_mean_override=prior_new_mean_override,
            new_edge_scale_override=new_edge_scale_override,
        )
        pos_init = np.zeros((B, 2), dtype=np.float32)
        state_start = init_state
        if is_precue:
            blank_imgs = np.zeros_like(images)
            blank_patches = np.zeros((B, hp.patch_size, hp.patch_size, 3), dtype=np.float32)
            state_start, _ = agent_step(
                params,
                init_state,
                blank_imgs,
                blank_patches,
                pos_init,
                task_ids,
                c_batch,
                lags,
                hp,
                visited_mask=None,
                cue_scale=1.0,
                lesion_mask=lesion_mask,
                return_traces=False,
            )
        cue_search = 0.0 if is_precue else 1.0

        cell_w = images.shape[2] // hp.periph_grid
        coords_1d = (
            (np.arange(hp.periph_grid, dtype=np.float32) * cell_w + cell_w * 0.5 + 0.5)
            / float(images.shape[2])
        ) * 2.0 - 1.0
        gy, gx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
        grid_xy_flat = np.stack([gx.ravel(), gy.ravel()], axis=-1)
        visited_init = np.zeros((B, hp.periph_grid, hp.periph_grid, 1), dtype=np.float32)
        use_dorsal_ior = (float(getattr(hp, "ior_suppression", 0.0)) > 0.0) and (hp.action_mode == "delta")
        if use_dorsal_ior:
            g16_1d = ((np.arange(16, dtype=np.float32) * 8.0 + 4.0) / float(images.shape[2])) * 2.0 - 1.0
            gy16, gx16 = np.meshgrid(g16_1d, g16_1d, indexing="ij")
            grid16_xy = np.stack([gx16.ravel(), gy16.ravel()], axis=-1)
            ch16 = images.shape[1] // 16
            cw16 = images.shape[2] // 16
            sal16_base = np.mean(np.sum(images.reshape(B, 16, ch16, 16, cw16, 3), axis=-1), axis=(2, 4))
            vis16_init = np.zeros((B, 16, 16), dtype=np.float32)
        else:
            vis16_init = np.zeros((B, 1, 1), dtype=np.float32)
        log_std = np.clip(params.saccade_log_std, -2.2, -0.5)
        std = np.exp(log_std)

        def step_body(carry, _step_idx):
            state, pos, visited, vis16, k = carry
            cur_foot = np.exp(
                -12.0
                * (
                    (gx[None, :, :, None] - pos[:, 0, None, None, None]) ** 2
                    + (gy[None, :, :, None] - pos[:, 1, None, None, None]) ** 2
                )
            )
            visited_now = jax.lax.stop_gradient(np.maximum(visited, cur_foot))
            if use_dorsal_ior:
                foot16 = np.exp(
                    -10.0
                    * (
                        (gx16[None, :, :] - pos[:, 0, None, None]) ** 2
                        + (gy16[None, :, :] - pos[:, 1, None, None]) ** 2
                    )
                )
                vis16_now = jax.lax.stop_gradient(np.maximum(vis16, foot16))
            else:
                vis16_now = vis16
            patches = extract_patches(images, pos, hp.patch_size)
            if has_key:
                k, k_step_noise = jax.random.split(k)
            else:
                k_step_noise = None
            step_res = agent_step(
                params,
                state,
                images,
                patches,
                pos,
                task_ids,
                c_batch,
                lags,
                hp,
                visited_mask=visited_now,
                cue_scale=cue_search,
                lesion_mask=lesion_mask,
                return_traces=return_traces,
                noise_key=k_step_noise,
            )
            if return_traces:
                new_state, (logits, mu, value, surprise), (x_tr, y_tr) = step_res
            else:
                new_state, (logits, mu, value, surprise) = step_res

            if hp.action_mode == "delta":
                if use_dorsal_ior:
                    fef_bias = 1.0 + 0.25 * np.tanh(
                        mu[:, 0, None, None] * gx16[None, :, :] + mu[:, 1, None, None] * gy16[None, :, :]
                    )
                    pri_map = sal16_base * np.maximum(1.0 - float(hp.ior_suppression) * vis16_now, 0.02) * fef_bias
                    pri_flat = pri_map.reshape(B, -1)
                    p_max = np.max(pri_flat, axis=-1, keepdims=True)
                    w_peak = np.exp((pri_flat - p_max) / 0.008) * (pri_flat > 1e-4).astype(np.float32)
                    w_sum = np.sum(w_peak, axis=-1, keepdims=True)
                    peak_xy = np.where(w_sum > 1e-6, (w_peak @ grid16_xy) / (w_sum + 1e-8), pos)
                    if deterministic:
                        next_pos = jax.lax.stop_gradient(np.clip(peak_xy, -0.75, 0.75))
                        action = jax.lax.stop_gradient(next_pos - pos)
                        log_prob = np.zeros((B,), dtype=np.float32)
                    else:
                        k, k_eps = jax.random.split(k)
                        eps = jax.random.normal(k_eps, shape=mu.shape)
                        next_pos = jax.lax.stop_gradient(np.clip(peak_xy + 0.03 * eps, -0.75, 0.75))
                        action = jax.lax.stop_gradient(next_pos - pos)
                        log_prob = gaussian_log_prob(action, mu, log_std)
                    mu_out = mu
                else:
                    if deterministic:
                        action = mu
                        log_prob = np.zeros((B,), dtype=np.float32)
                    else:
                        k, k_eps = jax.random.split(k)
                        eps = jax.random.normal(k_eps, shape=mu.shape)
                        action = jax.lax.stop_gradient(mu + std[None, :] * eps)
                        log_prob = gaussian_log_prob(action, mu, log_std)
                    next_pos = jax.lax.stop_gradient(np.clip(pos + action, -0.75, 0.75))
                    mu_out = mu
            elif hp.action_mode == "tanh_abs":
                if deterministic:
                    squashed = np.tanh(mu)
                    next_pos = jax.lax.stop_gradient(0.70 * squashed)
                    log_prob = np.zeros((B,), dtype=np.float32)
                else:
                    k, k_eps = jax.random.split(k)
                    eps = jax.random.normal(k_eps, shape=mu.shape)
                    u_sg = jax.lax.stop_gradient(mu + std[None, :] * eps)
                    sq_sg = np.tanh(u_sg)
                    next_pos = 0.70 * sq_sg
                    log_prob = gaussian_log_prob(u_sg, mu, log_std) - np.sum(
                        np.log(1.0 - sq_sg ** 2 + 1e-5), axis=-1
                    )
                action = jax.lax.stop_gradient(next_pos - pos)
                mu_out = mu
            elif hp.action_mode == "grid64":
                eff_logits = mu - 5.0 * visited_now.reshape(B, -1)
                if deterministic:
                    idx = np.argmax(eff_logits, axis=-1)
                    log_prob = np.zeros((B,), dtype=np.float32)
                else:
                    k, k_eps = jax.random.split(k)
                    idx = jax.random.categorical(k_eps, eff_logits, axis=-1)
                    lp_all = jax.nn.log_softmax(eff_logits, axis=-1)
                    log_prob = np.take_along_axis(lp_all, idx[:, None], axis=-1).squeeze(-1)
                next_pos = jax.lax.stop_gradient(grid_xy_flat[idx])
                action = jax.lax.stop_gradient(next_pos - pos)
                mu_out = eff_logits
            else:
                raise ValueError(f"Unknown action_mode: {hp.action_mode!r}")

            base_out = (
                logits,
                mu_out,
                action,
                pos,
                log_prob,
                value,
                surprise,
            )
            if return_traces:
                return (new_state, next_pos, visited_now, vis16_now, k), base_out + (x_tr, y_tr)
            return (new_state, next_pos, visited_now, vis16_now, k), base_out

        (state_T, pos_T, visited_end, _, _), scan_seq = jax.lax.scan(
            step_body, (state_start, pos_init, visited_init, vis16_init, k_scan), np.arange(n_saccades)
        )
        if return_traces:
            (
                logits_seq,
                mu_seq,
                actions_seq,
                pos_seq,
                log_probs_seq,
                values_seq,
                surprise_seq,
                x_tr_seq,
                y_tr_seq,
            ) = scan_seq
        else:
            (
                logits_seq,
                mu_seq,
                actions_seq,
                pos_seq,
                log_probs_seq,
                values_seq,
                surprise_seq,
            ) = scan_seq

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
        fin_res = agent_step(
            params,
            state_T,
            images,
            patches_T,
            pos_T,
            task_ids,
            c_batch,
            lags,
            hp,
            visited_mask=visited_T,
            cue_scale=cue_search,
            lesion_mask=lesion_mask,
            return_traces=return_traces,
            noise_key=k_fin_noise,
        )
        if return_traces:
            _, (logits_T, _, value_T, surprise_T), (x_tr_T, y_tr_T) = fin_res
        else:
            _, (logits_T, _, value_T, surprise_T) = fin_res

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

        out = (
            logits_all,
            mu_seq,
            actions_seq,
            pos_all,
            log_probs_seq,
            values_all,
            surprise_all,
            kl_conn,
        )
        if return_traces:
            x_tr_seq = np.transpose(x_tr_seq, (1, 0, 2, 3, 4))
            y_tr_seq = np.transpose(y_tr_seq, (1, 0, 2, 3, 4))
            x_all = np.concatenate([x_tr_seq, x_tr_T[:, None, :, :, :]], axis=1)
            y_all = np.concatenate([y_tr_seq, y_tr_T[:, None, :, :, :]], axis=1)
            return out + (x_all, y_all)
        return out

    return rollout_fn


def make_passive_rollout(
    hp: VisualSearchHyperparameters,
    deterministic_conn: bool = False,
    lesion_mask: Optional[jax.Array] = None,
    return_traces: bool = False,
    return_saccades: bool = False,
):
    """Build JIT-friendly forced-scanpath passive rollout over scanpaths (B, T+1, 2)."""
    is_precue = getattr(hp, "cue_mode", "persistent") == "transient_precue"

    def passive_rollout_fn(
        params: VisualSearchParams,
        init_state: NetworkState,
        lags: Optional[jax.Array],
        images: jax.Array,
        task_ids: jax.Array,
        scanpaths: jax.Array,
        key: Optional[jax.Array],
        prior_new_mean_override: Optional[jax.Array] = None,
    ):
        B = images.shape[0]
        c_batch, kl_conn = sample_connectome(
            params,
            hp,
            key,
            B,
            deterministic=deterministic_conn,
            prior_new_mean_override=prior_new_mean_override,
        )
        state_start = init_state
        if is_precue:
            blank_imgs = np.zeros_like(images)
            blank_patches = np.zeros((B, hp.patch_size, hp.patch_size, 3), dtype=np.float32)
            pos_zero = np.zeros((B, 2), dtype=np.float32)
            state_start, _ = agent_step(
                params,
                init_state,
                blank_imgs,
                blank_patches,
                pos_zero,
                task_ids,
                c_batch,
                lags,
                hp,
                visited_mask=None,
                cue_scale=1.0,
                lesion_mask=lesion_mask,
                return_traces=False,
            )
        cue_search = 0.0 if is_precue else 1.0

        cell_w = images.shape[2] // hp.periph_grid
        coords_1d = (
            (np.arange(hp.periph_grid, dtype=np.float32) * cell_w + cell_w * 0.5 + 0.5)
            / float(images.shape[2])
        ) * 2.0 - 1.0
        gy, gx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
        visited_init = np.zeros((B, hp.periph_grid, hp.periph_grid, 1), dtype=np.float32)

        def step_body(carry, pos_t):
            state, visited = carry
            cur_foot = np.exp(
                -12.0
                * (
                    (gx[None, :, :, None] - pos_t[:, 0, None, None, None]) ** 2
                    + (gy[None, :, :, None] - pos_t[:, 1, None, None, None]) ** 2
                )
            )
            visited_now = jax.lax.stop_gradient(np.maximum(visited, cur_foot))
            patches = extract_patches(images, pos_t, hp.patch_size)
            step_res = agent_step(
                params,
                state,
                images,
                patches,
                pos_t,
                task_ids,
                c_batch,
                lags,
                hp,
                visited_mask=visited_now,
                cue_scale=cue_search,
                lesion_mask=lesion_mask,
                return_traces=return_traces,
            )
            if return_traces:
                new_state, (logits, sac_out, _, surprise), (x_tr, y_tr) = step_res
                if return_saccades:
                    return (new_state, visited_now), (logits, surprise, x_tr, y_tr, sac_out)
                return (new_state, visited_now), (logits, surprise, x_tr, y_tr)
            new_state, (logits, sac_out, _, _) = step_res
            if return_saccades:
                return (new_state, visited_now), (logits, sac_out)
            return (new_state, visited_now), logits

        scan_prefix = np.transpose(scanpaths[:, :-1, :], (1, 0, 2))
        (state_T, visited_end), scan_out = jax.lax.scan(
            step_body, (state_start, visited_init), scan_prefix
        )
        sac_seq = None
        if return_traces:
            if return_saccades:
                logits_seq, surprise_seq, x_tr_seq, y_tr_seq, sac_seq = scan_out
                sac_seq = np.transpose(sac_seq, (1, 0, 2))
            else:
                logits_seq, surprise_seq, x_tr_seq, y_tr_seq = scan_out
        else:
            if return_saccades:
                logits_seq, sac_seq = scan_out
                sac_seq = np.transpose(sac_seq, (1, 0, 2))
            else:
                logits_seq = scan_out

        pos_T = scanpaths[:, -1, :]
        foot_T = np.exp(
            -12.0
            * (
                (gx[None, :, :, None] - pos_T[:, 0, None, None, None]) ** 2
                + (gy[None, :, :, None] - pos_T[:, 1, None, None, None]) ** 2
            )
        )
        visited_T = jax.lax.stop_gradient(np.maximum(visited_end, foot_T))
        patches_T = extract_patches(images, pos_T, hp.patch_size)
        fin_res = agent_step(
            params,
            state_T,
            images,
            patches_T,
            pos_T,
            task_ids,
            c_batch,
            lags,
            hp,
            visited_mask=visited_T,
            cue_scale=cue_search,
            lesion_mask=lesion_mask,
            return_traces=return_traces,
            noise_key=None,
        )
        if return_traces:
            _, (logits_T, _, _, surprise_T), (x_tr_T, y_tr_T) = fin_res
            logits_all = np.concatenate([np.transpose(logits_seq, (1, 0, 2)), logits_T[:, None, :]], axis=1)
            surprise_all = np.concatenate(
                [np.transpose(surprise_seq, (1, 0, 2, 3, 4)), surprise_T[:, None, :, :, :]], axis=1
            )
            x_all = np.concatenate(
                [np.transpose(x_tr_seq, (1, 0, 2, 3, 4)), x_tr_T[:, None, :, :, :]], axis=1
            )
            y_all = np.concatenate(
                [np.transpose(y_tr_seq, (1, 0, 2, 3, 4)), y_tr_T[:, None, :, :, :]], axis=1
            )
            if return_saccades:
                return logits_all, kl_conn, surprise_all, x_all, y_all, sac_seq
            return logits_all, kl_conn, surprise_all, x_all, y_all

        _, (logits_T, _, _, _) = fin_res
        logits_seq = np.transpose(logits_seq, (1, 0, 2))
        logits_all = np.concatenate([logits_seq, logits_T[:, None, :]], axis=1)
        if return_saccades:
            return logits_all, kl_conn, sac_seq
        return logits_all, kl_conn

    return passive_rollout_fn


def _readout_step_logits(
    params: VisualSearchParams, hp: VisualSearchHyperparameters, y_steps: jax.Array
) -> jax.Array:
    """Apply cortical TCI+PFCDL answer readout across micro-steps (B, K, N, D) -> (B, K, C)."""

    def _norm_vec(v: jax.Array) -> jax.Array:
        m = np.mean(v, axis=-1, keepdims=True)
        s = np.sqrt(np.var(v, axis=-1, keepdims=True) + 1e-5)
        return (v - m) / s

    anc = _get_bilateral_anchors(hp)
    if getattr(hp, "bilateral_mode", False):
        tci_act = np.concatenate(
            [_norm_vec(y_steps[:, :, anc["r_tci"], :]), _norm_vec(y_steps[:, :, anc["l_tci"], :])],
            axis=-1,
        )
        pfc_act = np.concatenate(
            [_norm_vec(y_steps[:, :, anc["r_pfc"], :]), _norm_vec(y_steps[:, :, anc["l_pfc"], :])],
            axis=-1,
        )
    else:
        tci_act = _norm_vec(y_steps[:, :, IDX_R_TCI, :])
        pfc_act = _norm_vec(y_steps[:, :, IDX_R_PFC, :])
    ans_act = np.concatenate([tci_act, pfc_act], axis=-1)
    return ans_act @ params.head_answer_w + params.head_answer_b


def make_stream_rollout(
    hp: VisualSearchHyperparameters,
    post_blank_steps: int = 0,
    deterministic_conn: bool = False,
    lesion_mask: Optional[jax.Array] = None,
    return_traces: bool = False,
    reset_each_trial: bool = False,
):
    """Build JIT-friendly continuous multi-trial foveal stream rollout over (B, L_seq, H, W, 3).

    When reset_each_trial=False, CT-MHSA fast associative weights M and cortical state
    persist across consecutive trials so oddball surprise and n-back working memory emerge
    directly from cross-trial synaptic recurrence.
    """
    hp_post = (
        hp._replace(mhsa=hp.mhsa._replace(steps_per_token=post_blank_steps))
        if post_blank_steps > 0
        else None
    )

    def stream_rollout_fn(
        params: VisualSearchParams,
        init_state: NetworkState,
        lags: Optional[jax.Array],
        images_seq: jax.Array,
        task_ids_seq: jax.Array,
        key: Optional[jax.Array] = None,
        cue_scale: Any = 1.0,
        prior_new_mean_override: Optional[jax.Array] = None,
        new_edge_scale_override: Optional[jax.Array] = None,
    ):
        B, L_seq = images_seq.shape[0], images_seq.shape[1]
        init_b = init_state if init_state.M.shape[0] == B else make_fresh_state(init_state, B)
        if key is None:
            k_conn = None
            k_trials = None
        else:
            k_conn, k_seq = jax.random.split(key, 2)
            k_trials = jax.random.split(k_seq, L_seq)

        c_batch, kl_conn = sample_connectome(
            params,
            hp,
            k_conn,
            B,
            deterministic=deterministic_conn,
            prior_new_mean_override=prior_new_mean_override,
            new_edge_scale_override=new_edge_scale_override,
        )
        pos0 = np.zeros((B, 2), dtype=np.float32)
        visited_zero = np.zeros((B, hp.periph_grid, hp.periph_grid, 1), dtype=np.float32)
        if post_blank_steps > 0:
            blank_imgs = np.zeros_like(images_seq[:, 0])
            blank_patches = np.zeros((B, hp.patch_size, hp.patch_size, 3), dtype=np.float32)
        else:
            blank_imgs = None
            blank_patches = None

        tids_seq = (
            np.broadcast_to(task_ids_seq[:, None], (B, L_seq))
            if task_ids_seq.ndim == 1
            else task_ids_seq
        )

        def step_body(state, xs):
            if k_trials is not None:
                imgs_t, tids_t, k_step = xs
            else:
                imgs_t, tids_t = xs
                k_step = None
            state_in = init_b if reset_each_trial else state
            patches_t = extract_patches(imgs_t, pos0, hp.patch_size)
            if k_step is not None and post_blank_steps > 0:
                k_stim, k_blank = jax.random.split(k_step, 2)
            else:
                k_stim, k_blank = k_step, None

            st1, (logits1, _, value1, surp1), (x1, y1) = agent_step(
                params,
                state_in,
                imgs_t,
                patches_t,
                pos0,
                tids_t,
                c_batch,
                lags,
                hp,
                visited_mask=visited_zero,
                cue_scale=cue_scale,
                lesion_mask=lesion_mask,
                return_traces=True,
                noise_key=k_stim,
            )
            if post_blank_steps > 0:
                st2, (logits2, _, value2, surp2), (x2, y2) = agent_step(
                    params,
                    st1,
                    blank_imgs,
                    blank_patches,
                    pos0,
                    tids_t,
                    c_batch,
                    lags,
                    hp_post,
                    visited_mask=visited_zero,
                    cue_scale=cue_scale,
                    lesion_mask=lesion_mask,
                    return_traces=True,
                    noise_key=k_blank,
                )
                state_out = st2
                logits_t = logits2
                value_t = value2
                surp_t = np.concatenate([surp1, surp2], axis=1)
                x_t = np.concatenate([x1, x2], axis=1)
                y_t = np.concatenate([y1, y2], axis=1)
            else:
                state_out = st1
                logits_t = logits1
                value_t = value1
                surp_t = surp1
                x_t = x1
                y_t = y1

            step_logits_t = _readout_step_logits(params, hp, y_t)
            if return_traces:
                return state_out, (logits_t, step_logits_t, value_t, surp_t, x_t, y_t)
            return state_out, (logits_t, step_logits_t, value_t, surp_t)

        imgs_T = np.transpose(images_seq, (1, 0, 2, 3, 4))
        tids_T = np.transpose(tids_seq, (1, 0))
        scan_xs = (imgs_T, tids_T, k_trials) if k_trials is not None else (imgs_T, tids_T)
        _, seq_out = jax.lax.scan(step_body, init_b, scan_xs)

        if return_traces:
            logits_s, step_logits_s, values_s, surp_s, x_s, y_s = seq_out
            return (
                np.transpose(logits_s, (1, 0, 2)),
                np.transpose(step_logits_s, (1, 0, 2, 3)),
                np.transpose(values_s, (1, 0)),
                np.transpose(surp_s, (1, 0, 2, 3, 4)),
                kl_conn,
                np.transpose(x_s, (1, 0, 2, 3, 4)),
                np.transpose(y_s, (1, 0, 2, 3, 4)),
            )
        logits_s, step_logits_s, values_s, surp_s = seq_out
        return (
            np.transpose(logits_s, (1, 0, 2)),
            np.transpose(step_logits_s, (1, 0, 2, 3)),
            np.transpose(values_s, (1, 0)),
            np.transpose(surp_s, (1, 0, 2, 3, 4)),
            kl_conn,
        )

    return stream_rollout_fn


def photoreceptor_cls_loss(
    logits_all: jax.Array,
    patches_next: jax.Array,
    labels: jax.Array,
    n_classes: int,
) -> Tuple[jax.Array, jax.Array]:
    """Compute photoreceptor-gated post-saccade CE loss without any oracle labels."""
    patch_energy = np.mean(patches_next, axis=(2, 3, 4)).T  # (B, T)
    ever_seen = jax.lax.stop_gradient(
        np.maximum.accumulate((patch_energy > 0.01).astype(np.float32), axis=1)
    )  # (B, T)
    one_hot = jax.nn.one_hot(labels, n_classes)
    one_hot_seq = np.broadcast_to(one_hot[:, None, :], logits_all.shape)
    ce_post = optax.softmax_cross_entropy(logits=logits_all, labels=one_hot_seq)[:, 1:]
    end_boost = 2.35 if n_classes > 2 else 1.85
    mid_boost = 0.15 if n_classes > 2 else 0.45
    w_end = 0.15 + end_boost * ever_seen[:, -1:]
    if ce_post.shape[1] > 1:
        w_mid = 0.05 + mid_boost * ever_seen[:, :-1]
        w_post = np.concatenate([w_mid, w_end], axis=1)
    else:
        w_post = w_end
    blind_reg = (
        0.02 * np.mean(logits_all[:, 0, :] ** 2)
        + 0.02 * np.mean((1.0 - ever_seen[:, :, None]) * (logits_all[:, 1:, :] ** 2))
    )
    cls_loss = np.sum(ce_post * w_post) / (np.sum(w_post) + 1e-6) + blind_reg
    return cls_loss, ever_seen


def sample_uniform_babbling_scanpaths(
    key: jax.Array, batch_size: int, n_steps: int = 8, bound: float = 0.68
) -> jax.Array:
    """Sample 100% zero-oracle uniform scanpaths after blank center pos_0=(0, 0)."""
    pos0 = np.zeros((batch_size, 1, 2), dtype=np.float32)
    rand_pos = jax.random.uniform(
        key, (batch_size, n_steps, 2), minval=-bound, maxval=bound, dtype=np.float32
    )
    return np.concatenate([pos0, rand_pos], axis=1)


def make_passive_loss_fn(
    passive_rollout_fn, hp: VisualSearchHyperparameters, kl_beta: float = 1e-4
):
    """Build zero-oracle Stage-1 passive babbling loss function."""

    def passive_loss_fn(
        params: VisualSearchParams,
        init_state: NetworkState,
        lags: Optional[jax.Array],
        images: jax.Array,
        task_ids: jax.Array,
        labels: jax.Array,
        scanpaths: jax.Array,
        key: jax.Array,
        kl_scale: jax.Array,
        prior_new_mean_override: Optional[jax.Array] = None,
    ):
        if prior_new_mean_override is not None:
            logits_all, kl_conn = passive_rollout_fn(
                params, init_state, lags, images, task_ids, scanpaths, key, prior_new_mean_override
            )
        else:
            logits_all, kl_conn = passive_rollout_fn(
                params, init_state, lags, images, task_ids, scanpaths, key
            )
        patches_next = jax.vmap(lambda p_t: extract_patches(images, p_t, hp.patch_size))(
            scanpaths[:, 1:].transpose(1, 0, 2)
        )
        cls_loss, ever_seen = photoreceptor_cls_loss(
            logits_all, patches_next, labels, hp.n_classes
        )
        loss = cls_loss + (kl_scale * kl_beta) * kl_conn
        aux = {
            "cls_loss": cls_loss,
            "acc_0": np.mean(np.argmax(logits_all[:, 0, :], axis=-1) == labels),
            "acc_T": np.mean(np.argmax(logits_all[:, -1, :], axis=-1) == labels),
            "seen_rate": np.mean(ever_seen[:, -1]),
            "kl_conn": kl_conn,
        }
        return loss, aux

    return passive_loss_fn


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
        prior_new_mean_override: Optional[jax.Array] = None,
    ):
        params_eff = (
            params._replace(saccade_log_std=np.maximum(params.saccade_log_std, min_log_std))
            if min_log_std is not None
            else params
        )
        if prior_new_mean_override is not None:
            rollout_res = rollout_fn(
                params_eff, init_state, lags, images, task_ids, key, prior_new_mean_override
            )
        else:
            rollout_res = rollout_fn(params_eff, init_state, lags, images, task_ids, key)
        (
            logits_all,
            _mu_seq,
            actions_seq,
            pos_all,
            log_probs_seq,
            values_all,
            _surprise_all,
            kl_conn,
        ) = rollout_res[:8]

        # Extract retinal patches strictly along executed gaze trajectory (no oracle)
        patches_next = jax.vmap(
            lambda p_t: extract_patches(images, p_t, hp.patch_size)
        )(pos_all[:, 1:].transpose(1, 0, 2))  # (T, B, P, P, 3)

        # 1. Photoreceptor-gated classification loss strictly after t=0 (prevents blind memorization)
        cls_loss, ever_seen = photoreceptor_cls_loss(
            logits_all, patches_next, labels, hp.n_classes
        )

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

        if hp.action_mode == "grid64":
            probs_pi = jax.nn.softmax(_mu_seq, axis=-1)
            log_probs_pi = jax.nn.log_softmax(_mu_seq, axis=-1)
            entropy = -np.mean(np.sum(probs_pi * log_probs_pi, axis=-1))
        else:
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
    parser.add_argument("--passive-warmup-steps", type=int, default=1200)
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
    parser.add_argument("--action-mode", type=str, default="delta", choices=["delta", "tanh_abs", "grid64"])
    parser.add_argument("--use-topdown-gain", type=int, default=0)
    parser.add_argument("--freeze-kv", type=int, default=1)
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
            action_mode=args.action_mode,
            use_topdown_gain=bool(args.use_topdown_gain),
            freeze_kv=bool(args.freeze_kv),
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

    stages = _parse_curriculum(args.curriculum, args.n_objects)
    generators = {n: make_batch_generator(n_objects=n, search_mode=args.search_mode) for n in set(stages)}

    if args.passive_warmup_steps > 0 and args.checkpoint is None:
        passive_rollout = make_passive_rollout(hp, deterministic_conn=False)
        passive_loss_fn = make_passive_loss_fn(passive_rollout, hp, kl_beta=args.kl_beta)
        p_sched = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=8e-4,
            warmup_steps=min(150, max(1, args.passive_warmup_steps // 10)),
            decay_steps=max(args.passive_warmup_steps, 2),
            end_value=8e-5,
        )
        p_opt = make_optimizer(params, p_sched, hp=hp)
        p_ost = p_opt.init(params)
        p_n_obj = max(stages)
        p_gen = generators[p_n_obj]

        @jax.jit
        def passive_step(p, ost, imgs, tids, lbls, scans, step_key, kl_s):
            (l, aux), g = jax.value_and_grad(passive_loss_fn, has_aux=True)(
                p, init_state, lags, imgs, tids, lbls, scans, step_key, kl_s
            )
            u, ost = p_opt.update(g, ost, p)
            return optax.apply_updates(p, u), ost, l, aux

        print(
            f"Stage 1 — Zero-Oracle Passive Babbling ({args.search_mode}, N={p_n_obj}): "
            f"steps={args.passive_warmup_steps}, T=8 uniform scanpaths"
        )
        for p_step in range(args.passive_warmup_steps):
            key, k_d, k_s, k_c = jax.random.split(key, 4)
            batch = p_gen(k_d, args.batch_size)
            scans = sample_uniform_babbling_scanpaths(k_s, args.batch_size, n_steps=8, bound=0.68)
            kl_s = np.array(min(1.0, float(p_step + 1) / 300.0), dtype=np.float32)
            params, p_ost, _, p_aux = passive_step(
                params, p_ost, batch.images, batch.task_ids, batch.labels, scans, k_c, kl_s
            )
            if p_step % max(100, args.log_every) == 0 or p_step == args.passive_warmup_steps - 1:
                print(
                    f"  Warmup {p_step:04d} [N={p_n_obj}]: Cls={float(p_aux['cls_loss']):.4f} "
                    f"Acc0={float(p_aux['acc_0']):.3f} AccT={float(p_aux['acc_T']):.3f} "
                    f"Seen={float(p_aux['seen_rate']):.3f}"
                )

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=args.lr,
        warmup_steps=min(200, max(1, args.train_steps // 10)),
        decay_steps=max(args.train_steps, 2),
        end_value=args.lr * 0.1,
    )
    optimizer = make_optimizer(params, schedule, hp=hp)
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
