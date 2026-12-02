"""Vectorized pure-JAX visual search environment with zero peripheral leakage.

Stimuli are 128x128x3 RGB images containing N non-overlapping objects placed inside
32 outer 16x16 grid cells (excluding the central 2x2 block so the initial 24x24
fovea at pos=(0, 0) always observes empty black space). Each object consists of a
colored hollow frame (Ring or Square, 13x13 outer span) and a 5-pixel central
orientation bar (Horizontal 5x1 vs. Vertical 1x5). Because both bar orientations
deposit exactly 5 disjoint pixels of the same color within the object's 16x16
cell, the 8x8 coarse peripheral average pool contains zero mutual information about
the target's orientation label.
"""

from typing import NamedTuple
import jax
import jax.numpy as np


IMAGE_SIZE = 128
GRID_SIZE = 8
CELL_SIZE = 16

COLORS_RGB = np.array(
    [
        [1.0, 0.0, 0.0],  # 0: Red
        [0.0, 1.0, 0.0],  # 1: Green
        [0.0, 0.0, 1.0],  # 2: Blue
    ],
    dtype=np.float32,
)

# 32 outer cells (kx, ky) in {1..6}^2 \ {(3,3), (3,4), (4,3), (4,4)}.
# Every object fits inside [16*k + 1 .. 16*k + 15], guaranteeing zero overlap
# across objects and zero overlap with the initial 24x24 fovea [52:76, 52:76].
_OUTER_CELLS_LIST = [
    (kx, ky)
    for ky in range(1, 7)
    for kx in range(1, 7)
    if not (3 <= kx <= 4 and 3 <= ky <= 4)
]
OUTER_CELLS = np.array(_OUTER_CELLS_LIST, dtype=np.int32)  # (32, 2) -> (kx, ky)

COLOR_NAMES = ("Red", "Green", "Blue")
SHAPE_NAMES = ("Ring", "Square")
LABEL_NAMES = ("Horizontal", "Vertical")
LABEL_NAMES_3 = ("Horizontal", "Vertical", "Absent")


class TrialBatch(NamedTuple):
    images: jax.Array         # (B, 128, 128, 3) float32 in [0, 1]
    task_ids: jax.Array       # (B,) int32 in 0..5 (color * 2 + shape)
    labels: jax.Array         # (B,) int32 in {0, 1} (0=Horiz, 1=Vert)
    target_coords: jax.Array  # (B, 2) float32 in [-1, 1], diagnostics/eval ONLY
    object_coords: jax.Array  # (B, N_obj, 2) float32 in [-1, 1], diagnostics ONLY


def _render_cell_tile(
    color_idx: jax.Array,
    shape_id: jax.Array,
    bar_label: jax.Array,
    jx: jax.Array,
    jy: jax.Array,
) -> jax.Array:
    """Render a single 16x16x3 object tile."""
    yy, xx = np.mgrid[0:CELL_SIZE, 0:CELL_SIZE]
    cx_loc = 8 + jx
    cy_loc = 8 + jy
    dx = xx - cx_loc
    dy = yy - cy_loc

    # Outer hollow frames: Ring (r^2 in [16, 39]) or Square (cheb in [5, 6]).
    r2 = dx * dx + dy * dy
    mask_ring = (r2 >= 16) & (r2 <= 39)
    cheb = np.maximum(np.abs(dx), np.abs(dy))
    mask_square = (cheb >= 5) & (cheb <= 6)
    frame_mask = np.where(shape_id == 0, mask_ring, mask_square)

    # Inner 5-pixel orientation bars (disjoint from frame: max(|dx|,|dy|) <= 2).
    mask_h = (dy == 0) & (np.abs(dx) <= 2)
    mask_v = (dx == 0) & (np.abs(dy) <= 2)
    bar_mask = np.where(bar_label == 0, mask_h, mask_v)

    obj_mask = (frame_mask | bar_mask)[..., None].astype(np.float32)
    color_rgb = COLORS_RGB[color_idx]
    return obj_mask * color_rgb[None, None, :]


def _generate_single_trial(
    key: jax.Array,
    n_objects: int,
    search_mode: str,
    target_present_prob: float = 1.0,
) -> tuple:
    if target_present_prob >= 1.0:
        k_perm, k_task, k_lbl, k_jit, k_dc, k_ds, k_db = jax.random.split(key, 7)
        is_present = np.bool_(True)
        d0_conj_flip = np.bool_(False)
    else:
        k_perm, k_task, k_lbl, k_jit, k_dc, k_ds, k_db, k_pres, k_d0 = jax.random.split(key, 9)
        is_present = jax.random.bernoulli(k_pres, target_present_prob)
        d0_conj_flip = jax.random.bernoulli(k_d0, 0.5)

    # Select n_objects distinct outer cells; index 0 is the target cell when present.
    cell_indices = jax.random.choice(k_perm, OUTER_CELLS.shape[0], shape=(n_objects,), replace=False)
    cells_xy = OUTER_CELLS[cell_indices]  # (n_objects, 2) -> (kx, ky)

    task_id = jax.random.randint(k_task, (), 0, 6, dtype=np.int32)
    label = jax.random.randint(k_lbl, (), 0, 2, dtype=np.int32)

    target_color = task_id // 2
    target_shape = task_id % 2

    # Per-object integer jitter in {-1, 0, +1}
    jitters = jax.random.randint(k_jit, (n_objects, 2), -1, 2, dtype=np.int32)

    # Distractor attributes
    other_offset = jax.random.randint(k_dc, (n_objects,), 1, 3, dtype=np.int32)
    other_color = (target_color + other_offset) % 3
    rand_shape = jax.random.randint(k_ds, (n_objects,), 0, 2, dtype=np.int32)
    rand_bar = jax.random.randint(k_db, (n_objects,), 0, 2, dtype=np.int32)

    if search_mode == "feature":
        d_colors = other_color
        d_shapes = rand_shape
    elif search_mode == "conjunction":
        # Half share target_color with flipped shape; half share target_shape with other color.
        conj_flip = (np.arange(n_objects) % 2) == 1
        conj_flip = conj_flip.at[0].set(np.where(is_present, False, d0_conj_flip))
        d_colors = np.where(conj_flip, target_color, other_color)
        d_shapes = np.where(conj_flip, 1 - target_shape, target_shape)
    else:
        raise ValueError(f"Unknown search_mode: {search_mode!r}")

    is_target = np.where(is_present, np.arange(n_objects) == 0, np.zeros((n_objects,), dtype=bool))
    obj_colors = np.where(is_target, target_color, d_colors)
    obj_shapes = np.where(is_target, target_shape, d_shapes)
    obj_bars = np.where(is_target, label, rand_bar)

    tiles = jax.vmap(_render_cell_tile)(
        obj_colors, obj_shapes, obj_bars, jitters[:, 0], jitters[:, 1]
    )  # (n_objects, 16, 16, 3)

    grid = np.zeros((GRID_SIZE, GRID_SIZE, CELL_SIZE, CELL_SIZE, 3), dtype=np.float32)
    grid = grid.at[cells_xy[:, 1], cells_xy[:, 0]].set(tiles)
    # Transpose (ky, kx, dy, dx, c) -> (ky, dy, kx, dx, c) -> (128, 128, 3)
    image = grid.transpose(0, 2, 1, 3, 4).reshape(IMAGE_SIZE, IMAGE_SIZE, 3)

    # Normalized object centers in [-1, 1] matching extract_patches pixel mapping.
    centers_px = cells_xy.astype(np.float32) * CELL_SIZE + 8.0 + jitters.astype(np.float32)
    object_coords = ((centers_px + 0.5) / float(IMAGE_SIZE)) * 2.0 - 1.0
    final_label = np.where(is_present, label, np.int32(2))
    target_coords = np.where(
        is_present, object_coords[0], np.array([-2.0, -2.0], dtype=np.float32)
    )

    return image, task_id, final_label, target_coords, object_coords


def make_batch_generator(
    n_objects: int = 4,
    search_mode: str = "feature",
    target_present_prob: float = 1.0,
):
    """Return a JIT-compiled batch generator `(key, batch_size) -> TrialBatch`."""
    if not (1 <= n_objects <= 16):
        raise ValueError(f"n_objects must be in [1, 16], got {n_objects}")
    if search_mode not in ("feature", "conjunction"):
        raise ValueError(f"search_mode must be 'feature' or 'conjunction', got {search_mode!r}")
    if not (0.0 <= target_present_prob <= 1.0):
        raise ValueError(f"target_present_prob must be in [0, 1], got {target_present_prob}")

    def generate_batch(key: jax.Array, batch_size: int) -> TrialBatch:
        keys = jax.random.split(key, batch_size)
        images, task_ids, labels, target_coords, object_coords = jax.vmap(
            lambda k: _generate_single_trial(k, n_objects, search_mode, target_present_prob)
        )(keys)
        return TrialBatch(
            images=images,
            task_ids=task_ids,
            labels=labels,
            target_coords=target_coords,
            object_coords=object_coords,
        )

    return jax.jit(generate_batch, static_argnames=("batch_size",))


def generate_batch(
    key: jax.Array,
    batch_size: int,
    n_objects: int = 4,
    search_mode: str = "feature",
    target_present_prob: float = 1.0,
) -> TrialBatch:
    """Convenience wrapper that generates a TrialBatch."""
    keys = jax.random.split(key, batch_size)
    images, task_ids, labels, target_coords, object_coords = jax.vmap(
        lambda k: _generate_single_trial(k, n_objects, search_mode, target_present_prob)
    )(keys)
    return TrialBatch(
        images=images,
        task_ids=task_ids,
        labels=labels,
        target_coords=target_coords,
        object_coords=object_coords,
    )
