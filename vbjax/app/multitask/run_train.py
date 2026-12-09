"""CLI entrypoint for unified 4-task GPU training (OpenNeuro + anonymized sEEG epochs)."""

from __future__ import annotations

import argparse
import json
import os

import jax
import numpy as onp

from vbjax.app.multitask.trainer import (
    MultiTaskTrainerConfig,
    load_schaefer100_anatomy,
    save_multitask_checkpoint,
    train_multitask,
)

DEFAULT_SCHAEFER_NPZ = os.path.join(
    os.path.dirname(__file__), "..", "visual_search", "schaefer100_hcp.npz"
)


def main():
    ap = argparse.ArgumentParser(description="Run unified 4-task CT-MHSA training.")
    ap.add_argument("--openneuro-npz", required=True)
    ap.add_argument("--seeg-npz", required=True)
    ap.add_argument("--schaefer-npz", default=DEFAULT_SCHAEFER_NPZ)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-name", default="joint_4task_d64_h8")
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=400)
    ap.add_argument("--lr-max", type=float, default=3.5e-3)
    ap.add_argument("--batch-openneuro", type=int, default=12)
    ap.add_argument("--batch-seeg", type=int, default=8)
    ap.add_argument("--seeg-checkpoint-block", type=int, default=20)
    ap.add_argument("--w-116", type=float, default=1.0)
    ap.add_argument("--w-148", type=float, default=1.0)
    ap.add_argument("--w-3500", type=float, default=1.0)
    ap.add_argument("--w-seeg", type=float, default=1.0)
    ap.add_argument("--no-balanced-grad", action="store_true")
    ap.add_argument("--precision", default="tensorfloat32")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(
        f"[{args.run_name}] JAX {jax.__version__} backend={jax.default_backend()} devices={jax.devices()}",
        flush=True,
    )

    anatomy = load_schaefer100_anatomy(args.schaefer_npz)
    open_d = dict(onp.load(args.openneuro_npz, allow_pickle=False))
    seeg_d = dict(onp.load(args.seeg_npz, allow_pickle=False))

    cfg = MultiTaskTrainerConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_steps=args.n_steps,
        lr_max=args.lr_max,
        lr_min=args.lr_max * 0.1,
        batch_openneuro=args.batch_openneuro,
        batch_seeg=args.batch_seeg,
        seeg_checkpoint_block=args.seeg_checkpoint_block,
        w_116=args.w_116,
        w_148=args.w_148,
        w_3500=args.w_3500,
        w_seeg=args.w_seeg,
        balanced_grad=not args.no_balanced_grad,
        matmul_precision=args.precision,
        seed=args.seed,
    )

    params, report = train_multitask(cfg, anatomy, open_d, seeg_d, verbose=True)
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, f"{args.run_name}_ckpt.npz")
    rep_path = os.path.join(args.out_dir, f"{args.run_name}_report.json")
    save_multitask_checkpoint(ckpt_path, params, cfg, report)
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== {args.run_name} FINAL HELD-OUT EVAL ({report['wall_s']}s, {report['step_median_ms']} ms/step, VRAM={report['peak_vram_mb']} MB) ===", flush=True)
    for k, v in report["final_eval"].items():
        print(f"  {k:18s}: {v}", flush=True)
    print(f"Saved checkpoint -> {ckpt_path}", flush=True)
    print(f"Saved report     -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
