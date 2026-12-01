"""Diagnostic probes (oracle-enabled) for the restarted CT-MHSA visual search agent.

These probes inspect internal perception, memory retention, and cue-conditioned
motor targeting after training. Oracles / target coordinates are used solely here
for post-hoc diagnostics, never during training.
"""

import argparse
from typing import Dict
import jax
import jax.numpy as np
import numpy as onp

from vbjax.app.visual_search.data import (
    CELL_SIZE,
    IMAGE_SIZE,
    _render_cell_tile,
    make_batch_generator,
)
from vbjax.app.visual_search.model import (
    VisualSearchHyperparameters,
    VisualSearchParams,
    agent_step,
    extract_patches,
    init_visual_search,
    load_checkpoint,
    load_right_connectome,
    make_fresh_state,
    sample_connectome,
)


def probe_0_zero_leakage(batch_size: int = 128, n_objects: int = 4) -> Dict[str, float]:
    """Verify zero Step-0 foveal overlap and zero peripheral mutual information."""
    gen = make_batch_generator(n_objects=n_objects, search_mode="feature")
    batch = gen(jax.random.PRNGKey(101), batch_size)

    pos0 = np.zeros((batch_size, 2), dtype=np.float32)
    fovea0 = extract_patches(batch.images, pos0, patch_size=24)
    max_fovea0 = float(np.max(np.abs(fovea0)))

    target_patches = extract_patches(batch.images, batch.target_coords, patch_size=24)
    min_target_sum = float(np.min(np.sum(target_patches, axis=(1, 2, 3))))

    # Matched counterfactual pair differing ONLY in target bar orientation (0 vs 1)
    tile_h = _render_cell_tile(np.int32(0), np.int32(1), np.int32(0), np.int32(0), np.int32(0))
    tile_v = _render_cell_tile(np.int32(0), np.int32(1), np.int32(1), np.int32(0), np.int32(0))
    grid_h = np.zeros((8, 8, CELL_SIZE, CELL_SIZE, 3), dtype=np.float32).at[1, 1].set(tile_h)
    grid_v = np.zeros((8, 8, CELL_SIZE, CELL_SIZE, 3), dtype=np.float32).at[1, 1].set(tile_v)
    img_h = grid_h.transpose(0, 2, 1, 3, 4).reshape(1, IMAGE_SIZE, IMAGE_SIZE, 3)
    img_v = grid_v.transpose(0, 2, 1, 3, 4).reshape(1, IMAGE_SIZE, IMAGE_SIZE, 3)

    periph_h = img_h.reshape(1, 8, 16, 8, 16, 3).mean(axis=(2, 4))
    periph_v = img_v.reshape(1, 8, 16, 8, 16, 3).mean(axis=(2, 4))
    max_periph_diff = float(np.max(np.abs(periph_h - periph_v)))

    assert max_fovea0 == 0.0, f"Step-0 fovea leaked pixels: {max_fovea0}"
    assert max_periph_diff == 0.0, f"Peripheral leakage detected: {max_periph_diff}"
    assert min_target_sum > 0.0, "Target patch contains no object pixels"

    print(
        f"[Probe 0 PASS] max|fovea_0|={max_fovea0:.6f}, "
        f"max|periph(H)-periph(V)|={max_periph_diff:.6f}, "
        f"min_target_patch_sum={min_target_sum:.1f}"
    )
    return {
        "max_fovea0": max_fovea0,
        "max_periph_diff": max_periph_diff,
        "min_target_patch_sum": min_target_sum,
    }


def probe_a_belief_update(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    lags,
    search_mode: str = "feature",
    n_trials: int = 128,
) -> Dict[str, onp.ndarray]:
    """Forced scanpath: Empty -> Distractor -> Target -> Empty (memory retention)."""
    c_anat, lengths, _ = load_right_connectome(hp.mhsa.n_regions)
    _, state_proto, _ = init_visual_search(hp, jax.random.PRNGKey(0), c_anat, lengths)
    state = make_fresh_state(state_proto, n_trials)

    gen = make_batch_generator(n_objects=4, search_mode=search_mode)
    batch = gen(jax.random.PRNGKey(202), n_trials)
    c_batch, _ = sample_connectome(params, hp, None, n_trials, deterministic=True)

    empty_pos = np.zeros((n_trials, 2), dtype=np.float32)
    dist_pos = batch.object_coords[:, 1, :]
    targ_pos = batch.target_coords
    scanpath = [empty_pos, dist_pos, targ_pos, empty_pos]
    names = ["Empty(0)", "Distractor", "Target", "Empty(mem)"]

    @jax.jit
    def run_forced_step(st, pos_t):
        patches = extract_patches(batch.images, pos_t, hp.patch_size)
        return agent_step(
            params, st, batch.images, patches, pos_t, batch.task_ids, c_batch, lags, hp
        )

    p_true_trace = []
    acc_trace = []
    for pos_t in scanpath:
        state, (logits, _, _, _) = run_forced_step(state, pos_t)
        probs = jax.nn.softmax(logits, axis=-1)
        p_true = np.take_along_axis(probs, batch.labels[:, None], axis=-1).squeeze(-1)
        acc = (np.argmax(logits, axis=-1) == batch.labels).astype(np.float32)
        p_true_trace.append(float(np.mean(p_true)))
        acc_trace.append(float(np.mean(acc)))

    print("\n=== Probe A: Forced Belief Update (Empty -> Distractor -> Target -> Empty) ===")
    for name, p_val, a_val in zip(names, p_true_trace, acc_trace):
        print(f"  {name:<12} | mean p(true)={p_val:.3f} | acc={a_val:.3f}")

    return {
        "labels": names,
        "p_true_trace": onp.array(p_true_trace),
        "acc_trace": onp.array(acc_trace),
    }


def probe_b_cue_vector_field(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    lags,
) -> Dict[str, float]:
    """Place Red Ring and Green Square at opposite outer quadrants and flip task cue."""
    c_anat, lengths, _ = load_right_connectome(hp.mhsa.n_regions)
    _, state_proto, _ = init_visual_search(hp, jax.random.PRNGKey(0), c_anat, lengths)

    # Pairs of opposing cell coords: (kx_a, ky_a) vs (kx_b, ky_b)
    cell_pairs = [
        ((1, 1), (6, 6)),
        ((6, 1), (1, 6)),
        ((1, 3), (6, 4)),
        ((3, 1), (4, 6)),
    ]
    tiles_r = _render_cell_tile(np.int32(0), np.int32(0), np.int32(0), np.int32(0), np.int32(0))
    tiles_g = _render_cell_tile(np.int32(1), np.int32(1), np.int32(1), np.int32(0), np.int32(0))

    images_list = []
    tasks_list = []
    ideals_list = []
    for (ax, ay), (bx, by) in cell_pairs:
        grid = np.zeros((8, 8, CELL_SIZE, CELL_SIZE, 3), dtype=np.float32)
        grid = grid.at[ay, ax].set(tiles_r).at[by, bx].set(tiles_g)
        img = grid.transpose(0, 2, 1, 3, 4).reshape(IMAGE_SIZE, IMAGE_SIZE, 3)

        coord_a = np.array([
            ((ax * 16.0 + 8.5) / 128.0) * 2.0 - 1.0,
            ((ay * 16.0 + 8.5) / 128.0) * 2.0 - 1.0,
        ])
        coord_b = np.array([
            ((bx * 16.0 + 8.5) / 128.0) * 2.0 - 1.0,
            ((by * 16.0 + 8.5) / 128.0) * 2.0 - 1.0,
        ])

        # Task 0 = Red Ring (target A), Task 3 = Green Square (target B)
        images_list.extend([img, img])
        tasks_list.extend([0, 3])
        ideals_list.extend([coord_a, coord_b])

    images = np.stack(images_list, axis=0)
    tasks = np.array(tasks_list, dtype=np.int32)
    ideals = np.stack(ideals_list, axis=0)
    B = images.shape[0]
    pos = np.zeros((B, 2), dtype=np.float32)
    state = make_fresh_state(state_proto, B)
    c_batch, _ = sample_connectome(params, hp, None, B, deterministic=True)
    patches = extract_patches(images, pos, hp.patch_size)

    _, (_, saccade_mu, _, _) = agent_step(
        params, state, images, patches, pos, tasks, c_batch, lags, hp
    )

    if hp.action_mode == "delta":
        disp = saccade_mu
    elif hp.action_mode == "tanh_abs":
        disp = 0.70 * np.tanh(saccade_mu)
    elif hp.action_mode == "grid64":
        cell_w = images.shape[2] // hp.periph_grid
        coords_1d = (
            (np.arange(hp.periph_grid, dtype=np.float32) * cell_w + cell_w * 0.5 + 0.5)
            / float(images.shape[2])
        ) * 2.0 - 1.0
        gy, gx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
        grid_xy_flat = np.stack([gx.ravel(), gy.ravel()], axis=-1)
        disp = jax.nn.softmax(saccade_mu, axis=-1) @ grid_xy_flat
    else:
        raise ValueError(f"Unknown action_mode: {hp.action_mode!r}")

    s_norm = np.linalg.norm(disp, axis=-1, keepdims=True) + 1e-8
    i_norm = np.linalg.norm(ideals, axis=-1, keepdims=True) + 1e-8
    cos_sims = np.sum((disp / s_norm) * (ideals / i_norm), axis=-1)
    mean_cos = float(np.mean(cos_sims))
    mean_norm = float(np.mean(s_norm))

    print("\n=== Probe B: Cue-Conditioned FEF Targeting (Red Ring vs Green Square) ===")
    for idx in range(B):
        cue_name = "RedRing" if int(tasks[idx]) == 0 else "GreenSq"
        print(
            f"  Pair {idx // 2} [{cue_name:<8}] | mu=({disp[idx,0]:+.2f},{disp[idx,1]:+.2f}) "
            f"| ideal=({ideals[idx,0]:+.2f},{ideals[idx,1]:+.2f}) | cos={float(cos_sims[idx]):+.3f}"
        )
    print(f"  Mean Cue-Conditioned Cosine Similarity: {mean_cos:.3f} (mean|mu|={mean_norm:.3f})")
    return {"mean_cos_sim": mean_cos, "mean_saccade_norm": mean_norm}


def main():
    parser = argparse.ArgumentParser(description="Run diagnostic probes on checkpoint")
    parser.add_argument("--checkpoint", type=str, default="runs/vsearch_restart/checkpoint.pkl")
    parser.add_argument("--search-mode", type=str, default="feature")
    args = parser.parse_args()

    probe_0_zero_leakage()
    params, hp, lags, _ = load_checkpoint(args.checkpoint)
    probe_a_belief_update(params, hp, lags, search_mode=args.search_mode)
    probe_b_cue_vector_field(params, hp, lags)


if __name__ == "__main__":
    main()
