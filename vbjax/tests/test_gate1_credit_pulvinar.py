"""Unit tests for Stage 4A Gate 1 credit assignment, pulvinar hub, and stats/CI harness."""

import json
import os
import tarfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as onp
import pytest
from scipy import stats

from vbjax.app.multitask.gate1_credit_pulvinar import (
    PART1A_ARMS,
    PART1B_ARMS,
    aggregate_part1a_runs,
    assert_rule1_invariants,
    compute_circuit_param_counts,
    create_clean_source_tar,
    eval_ds003500_native,
    make_part1a_config,
    make_part1b_config,
    paired_seed_mean_tuple_bootstrap,
    scan_privacy_violations,
    seed_paired_t_ci95,
    summarize_part1b_arm,
    train_joint3_arm_seed,
    write_json_strict,
)
from vbjax.app.multitask.tasks_counterfactual import (
    CounterfactualTaskSpec,
    fit_causal_fir_baseline,
    fit_probe_only_linear,
    sample_counterfactual_2x2_tuples,
    score_counterfactual_predictions,
    train_counterfactual_arm,
)
from vbjax.app.multitask.trainer import (
    MultiTaskTrainerConfig,
    _materialize_core_params,
    init_unified_params,
    load_schaefer100_anatomy,
    sample_ds003500_batch,
)
from vbjax.app.multitask.vsearch_binding_diag import (
    eval_ds003500_detailed,
    verify_pooled_v1_shortcut_invariance,
)
from vbjax.multitask_ct_mhsa import make_zero_state, normalize_connectome, rollout_multitask

SCHAEFER_NPZ = os.path.join(
    os.path.dirname(__file__), "..", "app", "visual_search", "schaefer100_hcp.npz"
)


def _make_toy_anatomy(n_regions: int = 8, seed: int = 17):
    rng = onp.random.default_rng(seed)
    c_raw = rng.uniform(0.0, 1.0, size=(n_regions, n_regions)).astype(onp.float32)
    c_anat = normalize_connectome(c_raw, log_transform=True)
    lengths = rng.uniform(10.0, 120.0, size=(n_regions, n_regions)).astype(onp.float32)
    lengths = 0.5 * (lengths + lengths.T) * (1.0 - onp.eye(n_regions, dtype=onp.float32))
    return {
        "c_anat": c_anat,
        "lengths": jnp.asarray(lengths, dtype=jnp.float32),
        "ras_17": rng.uniform(-50.0, 50.0, size=(n_regions, 3)).astype(onp.float32),
        "labels": [f"ROI_{i}" for i in range(n_regions)],
        "h_lvl": jnp.linspace(0.05, 0.95, n_regions, dtype=jnp.float32),
    }


def test_rule1_invariants_and_param_counts_all_arms():
    anat = load_schaefer100_anatomy(SCHAEFER_NPZ)

    # Rule 1 violation checks
    base_cfg = make_part1a_config("jt3_fixa_base_r10")
    for bad_kw in (
        {"precision_mode": "dual"},
        {"b_node_init": -0.25},
        {"freeze_conn_mult": False},
        {"tie_node_bias": False},
        {"tie_prec_beta": False},
    ):
        with pytest.raises(ValueError):
            assert_rule1_invariants(base_cfg._replace(**bad_kw))

    counts_1a = {}
    for arm in PART1A_ARMS:
        cfg = make_part1a_config(arm, seed=42)
        assert_rule1_invariants(cfg)
        assert cfg.use_conj_coincidence is True
        up, static, _, _ = init_unified_params(
            cfg, jax.random.PRNGKey(cfg.seed), anat["c_anat"], anat["lengths"], anat["h_lvl"]
        )
        counts_1a[arm] = compute_circuit_param_counts(up, static, cfg)
        assert up.core.b_node.shape == (1, 64)
        assert up.core.prec_log_beta.shape == (1,)
        assert float(jnp.mean(up.core.b_node)) == pytest.approx(-0.35, abs=1e-6)

    assert (
        counts_1a["jt3_fixa_base_r10"]["circuit_active_total"]
        == counts_1a["jt3_fixa_nrfloor_r10"]["circuit_active_total"]
    )
    assert (
        counts_1a["jt3_fixa_pulv16_r10"]["circuit_active_total"]
        == counts_1a["jt3_fixa_nrfloor_pulv16_r10"]["circuit_active_total"]
    )
    assert (
        counts_1a["jt3_fixa_pulv16_r10"]["circuit_active_total"]
        > counts_1a["jt3_fixa_base_r10"]["circuit_active_total"]
    )
    assert (
        counts_1a["jt3_fixa_nrfloor_pulv16_r0"]["circuit_active_total"]
        < counts_1a["jt3_fixa_nrfloor_pulv16_r10"]["circuit_active_total"]
    )

    counts_1b = {}
    for arm in PART1B_ARMS:
        cfg = make_part1b_config(arm, seed=42)
        assert_rule1_invariants(cfg)
        up, static, _, _ = init_unified_params(
            cfg, jax.random.PRNGKey(cfg.seed), anat["c_anat"], anat["lengths"], anat["h_lvl"]
        )
        counts_1b[arm] = compute_circuit_param_counts(up, static, cfg)
    assert (
        counts_1b["cf_static_nrfloor_pulv16_subspace"]["circuit_active_total"]
        > counts_1b["cf_static_nrfloor_pulv16"]["circuit_active_total"]
    )


def test_pooled_v1_shortcut_invariance_and_native_eval_equivalence():
    rng = onp.random.default_rng(777)
    ext3, lbl3, arr3, conj3 = sample_ds003500_batch(rng, B=256, dm=64, n_regions=100)
    sc = verify_pooled_v1_shortcut_invariance(ext3, lbl3, arr3, conj3, n_regions=100)
    assert sc["passes_chance_bound"] is True
    assert sc["pooled_v1_linear_ac_auroc"] == 0.5

    anat = _make_toy_anatomy(n_regions=8, seed=31)
    cfg = make_part1a_config(
        "jt3_fixa_nrfloor_pulv16_r10", n_steps=2, d_model=16, n_heads=4, d_k=4, seed=42
    )._replace(region_rank=4, thal_rank=4)
    up, static, hp, max_lag = init_unified_params(
        cfg, jax.random.PRNGKey(42), anat["c_anat"], anat["lengths"], anat["h_lvl"]
    )
    core_mat = _materialize_core_params(
        up, 8, freeze_region_embed=True, freeze_conn_mult=True, tie_node_bias=True, tie_prec_beta=True
    )
    eb, lb, ab, cb = sample_ds003500_batch(onp.random.default_rng(777), B=32, dm=16, n_regions=8)
    ev_native = eval_ds003500_native(core_mat, static, hp, max_lag, eb, lb, ab, cb)
    ev_ref = eval_ds003500_detailed(core_mat, static, hp, max_lag, eb, lb, ab, cb, fix_mode="baseline")
    assert ev_native["overall_auroc"] == ev_ref["overall_auroc"]
    assert ev_native["subconditions"] == ev_ref["subconditions"]


def test_part1a_joint3_cpu_smoke_grads_and_frozen_invariance():
    anat = _make_toy_anatomy(n_regions=8, seed=19)
    for arm_name, rank_override in (
        ("jt3_fixa_nrfloor_pulv16_r10", 4),
        ("jt3_fixa_nrfloor_pulv16_r0", 0),
    ):
        cfg = make_part1a_config(
            arm_name,
            n_steps=3,
            lr_max=2.5e-3,
            batch_size=4,
            d_model=16,
            n_heads=4,
            d_k=4,
            seed=42,
            matmul_precision="float32",
        )._replace(region_rank=rank_override, thal_rank=4)

        up_init, static_init, hp_init, ml_init = init_unified_params(
            cfg, jax.random.PRNGKey(cfg.seed), anat["c_anat"], anat["lengths"], anat["h_lvl"]
        )
        # Finite non-zero gradient check on active parameters
        eb, lb, _, _ = sample_ds003500_batch(onp.random.default_rng(12), B=4, dm=16, n_regions=8)

        def _loss_check(p):
            cm = _materialize_core_params(
                p, 8, freeze_region_embed=True, freeze_conn_mult=True, tie_node_bias=True, tie_prec_beta=True
            )
            _, diag = rollout_multitask(cm, static_init, make_zero_state(4, hp_init, ml_init), eb, hp_init, use_checkpoint=False)
            return jnp.mean(diag.y ** 2)

        lv, grads = jax.value_and_grad(_loss_check)(up_init)
        assert jnp.isfinite(lv)
        for cname in ("W_Q", "W_Y", "W_loc", "b_node", "prec_log_beta", "U_thal_send", "U_thal_recv"):
            g_arr = getattr(grads.core, cname)
            assert g_arr is not None and jnp.all(jnp.isfinite(g_arr))
            assert float(jnp.linalg.norm(g_arr)) > 1e-8, f"Expected non-zero grad for {cname}"
        assert float(jnp.linalg.norm(grads.core.conn_log_mult)) == 0.0
        for s_leaf in jax.tree_util.tree_leaves(grads.seeg):
            assert float(jnp.linalg.norm(s_leaf)) == 0.0
        if grads.lowrank is not None:
            assert float(jnp.linalg.norm(grads.lowrank.region_embed)) == 0.0
            assert float(jnp.linalg.norm(grads.lowrank.dW_Q)) > 1e-8

        up_fin, _, _, _, rep = train_joint3_arm_seed(
            cfg, anat, arm_name=arm_name, eval_batch_size=32, verbose=False
        )
        assert rep["finite_parameters"] is True
        assert rep["shortcut_invariance"]["passes_chance_bound"] is True
        for leaf in jax.tree_util.tree_leaves(up_fin):
            assert jnp.all(jnp.isfinite(leaf))

        # Exact frozen & unused param invariance across AdamW steps
        onp.testing.assert_array_equal(
            onp.asarray(up_fin.core.conn_log_mult), onp.asarray(up_init.core.conn_log_mult)
        )
        for sf in up_fin.seeg._fields:
            va, vb = getattr(up_fin.seeg, sf), getattr(up_init.seeg, sf)
            if va is not None and vb is not None:
                onp.testing.assert_array_equal(onp.asarray(va), onp.asarray(vb))
        if up_fin.lowrank is not None and up_init.lowrank is not None:
            onp.testing.assert_array_equal(
                onp.asarray(up_fin.lowrank.region_embed),
                onp.asarray(up_init.lowrank.region_embed),
            )

        for k in ("ds000116_beh_auroc", "ds000148_beh_auroc", "ds000148_tgt_vs_lure_auroc"):
            assert 0.0 <= rep[k] <= 1.0


def test_part1b_counterfactual_cpu_smoke_both_arms():
    anat = _make_toy_anatomy(n_regions=12, seed=23)
    spec = CounterfactualTaskSpec()
    reps = {}
    for arm in PART1B_ARMS:
        cfg = make_part1b_config(
            arm,
            n_steps=2,
            warmup_steps=1,
            d_model=32,
            n_heads=4,
            d_k=8,
            region_rank=4,
            seed=42,
            matmul_precision="float32",
        )._replace(thal_rank=4)
        up_init, _, _, _ = init_unified_params(
            cfg, jax.random.PRNGKey(cfg.seed), anat["c_anat"], anat["lengths"], anat["h_lvl"]
        )
        up, _, _, _, rep = train_counterfactual_arm(
            cfg, anat, n_tuples_per_step=2, spec=spec, eval_tuples=8, normalize_grad=False, verbose=False
        )
        reps[arm] = rep
        for leaf in jax.tree_util.tree_leaves(up):
            assert jnp.all(jnp.isfinite(leaf))
        assert up.core.b_node.shape == (1, 32)
        assert up.core.prec_log_beta.shape == (1,)
        assert onp.isfinite(rep["quick_eval"]["mean_nll"])
        assert onp.isfinite(rep["quick_eval"]["mean_acc"])
        onp.testing.assert_array_equal(
            onp.asarray(up.core.conn_log_mult), onp.asarray(up_init.core.conn_log_mult)
        )
        onp.testing.assert_array_equal(
            onp.asarray(up.lowrank.region_embed), onp.asarray(up_init.lowrank.region_embed)
        )
    assert (
        reps["cf_static_nrfloor_pulv16_subspace"]["param_counts"]["circuit_active_total"]
        > reps["cf_static_nrfloor_pulv16"]["param_counts"]["circuit_active_total"]
    )


def test_stats_ci_saddle_metrics_and_privacy_scan(tmp_path: Path):
    # Paired Student-t CI95 exact verification (df=2 and df=4)
    for diffs in ([0.12, 0.25, 0.18], [0.05, -0.02, 0.08, 0.04, 0.06]):
        res = seed_paired_t_ci95(diffs)
        arr = onp.asarray(diffs, dtype=onp.float64)
        lo_ref, hi_ref = stats.t.interval(
            0.95, df=len(arr) - 1, loc=float(arr.mean()), scale=float(arr.std(ddof=1) / onp.sqrt(len(arr)))
        )
        assert res["df"] == len(arr) - 1
        assert res["seed_paired_t_ci95"][0] == pytest.approx(lo_ref, abs=1e-12)
        assert res["seed_paired_t_ci95"][1] == pytest.approx(hi_ref, abs=1e-12)

    # Part 1A saddle_escape_rate (> 0.85 strict)
    mock_runs = []
    for sd, ac in ((42, 0.90), (43, 0.85), (44, 0.86)):
        mock_runs.append({
            "config": {"seed": sd},
            "param_counts": {"circuit_active_total": 100},
            "finite_parameters": True,
            "wall_s": 1.0,
            "step_median_ms": 10.0,
            "peak_vram_mb": 100.0,
            "ds003500_eval": {
                "overall_auroc": ac,
                "subconditions": {
                    "Single-Feature": 0.9,
                    "Single-Conjunction": 0.9,
                    "Array-Feature": 0.9,
                    "Array-Conjunction": ac,
                },
            },
            "shortcut_invariance": {"pooled_v1_linear_ac_auroc": 0.5, "passes_chance_bound": True},
            "ds000116_beh_auroc": 0.99,
            "ds000148_beh_auroc": 0.91,
            "ds000148_tgt_vs_lure_auroc": 0.88,
        })
    agg = aggregate_part1a_runs("mock", mock_runs)
    assert agg["saddle_escape_count"] == 2
    assert agg["saddle_escape_rate"] == pytest.approx(2.0 / 3.0)
    assert agg["all_shortcut_chance_exact_050"] is True

    # Part 1B tuple bootstrap & saddle_collapse_count
    spec = CounterfactualTaskSpec()
    ev_batch = sample_counterfactual_2x2_tuples(onp.random.default_rng(77), n_tuples=16, dm=32, n_regions=12, spec=spec)
    pp = onp.full((64,), 0.5, dtype=onp.float32)
    fp = onp.full((64,), 0.5, dtype=onp.float32)
    p_good = onp.where(ev_batch.lbl > 0.5, 0.8, 0.2).astype(onp.float32)
    l_good = onp.where(ev_batch.lbl > 0.5, 1.386, -1.386).astype(onp.float32)
    p_flat = onp.full((64,), 0.5, dtype=onp.float32)
    l_flat = onp.zeros((64,), dtype=onp.float32)

    sc_good = score_counterfactual_predictions(p_good, l_good, ev_batch, probe_probs=pp, fir_probs=fp)
    sc_flat = score_counterfactual_predictions(p_flat, l_flat, ev_batch, probe_probs=pp, fir_probs=fp)
    sum_b = summarize_part1b_arm([sc_good, sc_flat, sc_good, sc_good, sc_good])
    assert sum_b["saddle_collapse_count"] == 1

    self_cmp = paired_seed_mean_tuple_bootstrap(
        [(p_good, l_good)] * 5,
        [(p_good, l_good)] * 5,
        ev_batch, pp, fp, [sc_good] * 5, [sc_good] * 5, n_boot=50, seed=1,
    )
    assert self_cmp["mean_nll"]["mean_diff"] == pytest.approx(0.0, abs=1e-12)
    assert self_cmp["mean_nll"]["tuple_boot_ci95"] == [0.0, 0.0]

    diff_cmp = paired_seed_mean_tuple_bootstrap(
        [(p_good, l_good)] * 5,
        [(p_flat, l_flat)] * 5,
        ev_batch, pp, fp, [sc_good] * 5, [sc_flat] * 5, n_boot=50, seed=1,
    )
    assert diff_cmp["mean_nll"]["mean_diff"] < -0.4
    assert diff_cmp["mean_nll"]["tuple_boot_ci95"][1] < -0.3

    # Privacy scan & strict JSON writer
    for bad in ("sub-1234", "/home/alice/x", "/mnt/tngark/y", "ucla_persub", "patient_id", "user@lnn.univ"):
        assert len(scan_privacy_violations(bad)) >= 1
    assert scan_privacy_violations('{"ok": 0.5}') == []
    with pytest.raises(RuntimeError):
        write_json_strict(tmp_path / "bad.json", {"path": "/home/secret"})
    with pytest.raises(ValueError):
        write_json_strict(tmp_path / "nan.json", {"val": float("nan")})
    clean_p = tmp_path / "clean.json"
    write_json_strict(clean_p, {"val": 0.5})
    assert json.loads(clean_p.read_text()) == {"val": 0.5}

    # Source tarball whitelist check
    repo_root = Path(__file__).resolve().parents[2]
    tar_p = create_clean_source_tar(repo_root, tmp_path / "code.tar.gz")
    with tarfile.open(tar_p, "r:gz") as tf:
        names = tf.getnames()
    assert "vbjax/app/multitask/gate1_credit_pulvinar.py" in names
    assert "vbjax/app/visual_search/schaefer100_hcp.npz" in names
    assert not any(n.endswith(".json") or "handoff.md" in n or "ucla_persub" in n for n in names)
