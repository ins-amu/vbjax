"""CLI entrypoint for unified multi-task GPU training (OpenNeuro + 3-condition sEEG)."""

from __future__ import annotations

import argparse
import json
import os

import jax
import numpy as onp

from vbjax.app.multitask.trainer import (
    OPENNEURO_TASK_IDS,
    MultiTaskTrainerConfig,
    load_schaefer100_anatomy,
    save_multitask_checkpoint,
    train_multitask,
)

DEFAULT_SCHAEFER_NPZ = os.path.join(
    os.path.dirname(__file__), "..", "visual_search", "schaefer100_hcp.npz"
)


def main():
    ap = argparse.ArgumentParser(description="Run unified multi-task CT-MHSA training.")
    ap.add_argument("--openneuro-npz", required=True)
    ap.add_argument("--seeg-npz", required=True)
    ap.add_argument("--schaefer-npz", default=DEFAULT_SCHAEFER_NPZ)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-name", default="joint_5task_tied")
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=400)
    ap.add_argument("--lr-max", type=float, default=3.5e-3)
    ap.add_argument("--batch-openneuro", type=int, default=12)
    ap.add_argument("--batch-seeg", type=int, default=8)
    ap.add_argument("--batch-4302", type=int, default=4)
    ap.add_argument("--avh-epoch-steps", type=int, default=100)
    ap.add_argument("--seeg-checkpoint-block", type=int, default=20)
    ap.add_argument("--w-116", type=float, default=1.0)
    ap.add_argument("--w-148", type=float, default=1.0)
    ap.add_argument("--w-3500", type=float, default=1.0)
    ap.add_argument("--w-stopsignal", type=float, default=0.0)
    ap.add_argument("--w-4302", type=float, default=0.0)
    ap.add_argument("--w-taskswitch", type=float, default=0.0)
    ap.add_argument("--w-dts", type=float, default=0.0)
    ap.add_argument("--w-bart", type=float, default=0.0)
    ap.add_argument("--w-212", type=float, default=0.0)
    ap.add_argument("--dts-noise-std", type=float, default=0.85)
    ap.add_argument("--w-seeg-speech", type=float, default=1.0)
    ap.add_argument("--w-seeg-music", type=float, default=1.0)
    ap.add_argument("--w-lex-pred", type=float, default=0.0)
    ap.add_argument("--w-music-pred", type=float, default=0.0)
    ap.add_argument("--untied-regions", action="store_true")
    ap.add_argument("--region-rank", type=int, default=0)
    ap.add_argument("--region-basis-mode", default="free", choices=["free", "harmonic", "harmonic_learn"])
    ap.add_argument("--basis-l2", type=float, default=1e-3)
    ap.add_argument("--connectome-mode", default="real", choices=["real", "zero", "shuffled"])
    ap.add_argument("--precision-mode", default="dual", choices=["dual", "none", "static_gain"])
    ap.add_argument("--seeg-a1-lags", type=int, default=0)
    ap.add_argument("--behavior-only-openneuro", action="store_true")
    ap.add_argument("--holdout-neural-tasks", nargs="*", choices=OPENNEURO_TASK_IDS, default=(),
                    help="Disable only neural supervision for these tasks; keep behavior training and evaluation.")
    ap.add_argument("--no-tribe", action="store_true")
    ap.add_argument("--no-balanced-grad", action="store_true")
    ap.add_argument("--bold-mode", default="instant", choices=["instant", "hrf", "bw"])
    ap.add_argument("--freeze-conn-mult", action="store_true")
    ap.add_argument("--tie-node-bias", action="store_true")
    ap.add_argument("--tie-prec-beta", action="store_true")
    ap.add_argument("--supervise-d3500-conj-feat", action="store_true")
    ap.add_argument("--seeg-readout-mode", default="scalar", choices=["scalar", "linear_y"])
    ap.add_argument("--p300-window-mode", default="legacy_early", choices=["legacy_early", "late_300_500ms"])
    ap.add_argument("--nr-eps-lin", type=float, default=0.0)
    ap.add_argument("--b-node-init", type=float, default=-0.35)
    ap.add_argument("--thal-rank", type=int, default=0)
    ap.add_argument("--thal-scale", type=float, default=0.35)
    ap.add_argument("--use-conj-coincidence", action="store_true")
    ap.add_argument("--trainable-kv", action="store_true")
    ap.add_argument("--temporal-basis-k", type=int, default=0)
    ap.add_argument("--use-subspace-routing", action="store_true")
    ap.add_argument("--sustained-kv-mix", type=float, default=0.0)
    ap.add_argument("--intrinsic-noise-std", type=float, default=0.0)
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
        batch_4302=args.batch_4302,
        avh_epoch_steps=args.avh_epoch_steps,
        seeg_checkpoint_block=args.seeg_checkpoint_block,
        w_116=args.w_116,
        w_148=args.w_148,
        w_3500=args.w_3500,
        w_stopsignal=args.w_stopsignal,
        w_4302=args.w_4302,
        w_taskswitch=args.w_taskswitch,
        w_dts=args.w_dts,
        w_bart=args.w_bart,
        w_212=args.w_212,
        dts_noise_std=args.dts_noise_std,
        w_seeg_speech=args.w_seeg_speech,
        w_seeg_music=args.w_seeg_music,
        w_lex_pred=args.w_lex_pred,
        w_music_pred=args.w_music_pred,
        tie_regions=not args.untied_regions,
        region_rank=args.region_rank,
        region_basis_mode=args.region_basis_mode,
        basis_l2=args.basis_l2,
        connectome_mode=args.connectome_mode,
        precision_mode=args.precision_mode,
        supervise_openneuro_brain=not args.behavior_only_openneuro,
        holdout_neural_tasks=tuple(args.holdout_neural_tasks),
        use_tribe_features=not args.no_tribe,
        include_seeg_music=args.w_seeg_music > 0.0,
        balanced_grad=not args.no_balanced_grad,
        bold_mode=args.bold_mode,
        freeze_conn_mult=args.freeze_conn_mult,
        tie_node_bias=args.tie_node_bias,
        tie_prec_beta=args.tie_prec_beta,
        supervise_d3500_conj_feat=args.supervise_d3500_conj_feat,
        seeg_readout_mode=args.seeg_readout_mode,
        p300_window_mode=args.p300_window_mode,
        seeg_a1_lags=args.seeg_a1_lags,
        nr_eps_lin=args.nr_eps_lin,
        b_node_init=args.b_node_init,
        thal_rank=args.thal_rank,
        thal_scale=args.thal_scale,
        use_conj_coincidence=args.use_conj_coincidence,
        trainable_kv=args.trainable_kv,
        temporal_basis_k=args.temporal_basis_k,
        use_subspace_routing=args.use_subspace_routing,
        sustained_kv_mix=args.sustained_kv_mix,
        intrinsic_noise_std=args.intrinsic_noise_std,
        matmul_precision=args.precision,
        seed=args.seed,
    )

    params, static, report = train_multitask(cfg, anatomy, open_d, seeg_d, verbose=True)
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, f"{args.run_name}_ckpt.npz")
    rep_path = os.path.join(args.out_dir, f"{args.run_name}_report.json")
    save_multitask_checkpoint(ckpt_path, params, cfg, report, static=static)
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)

    print(
        f"\n=== {args.run_name} (params={report['param_counts']['total']:,}, "
        f"{report['wall_s']}s, {report['step_median_ms']} ms/step, VRAM={report['peak_vram_mb']} MB) ===",
        flush=True,
    )
    for k, v in report["final_eval"].items():
        print(f"  {k:18s}: {v}", flush=True)


if __name__ == "__main__":
    main()
