"""Track 1: Structural Sensitivity, Conduction Velocity, Virtual Lesions, & 76-Region Neglect.

Exp 1A: Connectome Topology Sensitivity (Variational TVB vs Pure Fixed TVB vs
        Maslov-Sneppen Rewired vs Erdos-Renyi vs Pathway-Severed).
Exp 1B: Conduction Velocity Sweep (1.5..1000 mm/ms) + Shuffled Tract Lengths +
        EEG P1/N1 Latency Shift & Demyelination Plastic Recovery.
Exp 1C: Virtual Cortical Lesions (What vs Where/How Neuropsychological Double
        Dissociation) + Post-Lesion Connectome Recovery.
Exp 1D: Full 76-Region Bilateral Connectome & Contralesional Hemispatial Neglect
        after Unilateral Dorsal Parieto-Frontal Lesions or Callosotomy.
"""

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import jax
import jax.numpy as np
import numpy as onp
import optax

from vbjax.app.visual_search.data import make_batch_generator
from vbjax.app.visual_search.forward_monitors import (
    EEG_SENSOR_NAMES,
    load_cortical_forward_geometry,
    project_eeg,
)
from vbjax.app.visual_search.model import (
    IDX_L_FEF,
    IDX_L_PCIP,
    IDX_L_PCS,
    IDX_R_FEF,
    IDX_R_PCIP,
    IDX_R_PCS,
    IDX_R_PFC,
    IDX_R_TCI,
    IDX_R_V1,
    IDX_R_V2,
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
)
from vbjax.app.visual_search.train import (
    TrainConfig,
    make_loss_fn,
    make_passive_loss_fn,
    make_passive_rollout,
    make_rollout,
    sample_uniform_babbling_scanpaths,
)


def _normalize_spectral(w: onp.ndarray) -> onp.ndarray:
    rho = float(onp.max(onp.abs(onp.linalg.eigvals(w))))
    return (w / (rho + 1e-8)).astype(onp.float32)


def make_maslov_sneppen_connectome(w_anat: onp.ndarray, n_swaps: int = 2500, seed: int = 7) -> onp.ndarray:
    """Directed degree-preserving Maslov-Sneppen rewiring matched in spectral radius."""
    rng = onp.random.default_rng(seed)
    w = w_anat.copy()
    onp.fill_diagonal(w, 0.0)
    rows, cols = onp.where(w > 0)
    edges = list(zip(rows.tolist(), cols.tolist()))
    m = len(edges)
    for _ in range(n_swaps):
        i1, i2 = int(rng.integers(0, m)), int(rng.integers(0, m))
        if i1 == i2:
            continue
        r1, c1 = edges[i1]
        r2, c2 = edges[i2]
        if r1 == r2 or c1 == c2 or r1 == c2 or r2 == c1:
            continue
        if w[r1, c2] == 0.0 and w[r2, c1] == 0.0:
            w[r1, c2] = w[r1, c1]
            w[r2, c1] = w[r2, c2]
            w[r1, c1] = 0.0
            w[r2, c2] = 0.0
            edges[i1] = (r1, c2)
            edges[i2] = (r2, c1)
    # Restore original self-diagonal if any and match spectral radius
    onp.fill_diagonal(w, onp.diag(w_anat))
    return _normalize_spectral(w)


def make_erdos_renyi_connectome(w_anat: onp.ndarray, seed: int = 8) -> onp.ndarray:
    """Edge-count & weight-distribution matched Erdos-Renyi connectome."""
    rng = onp.random.default_rng(seed)
    N = w_anat.shape[0]
    off_r, off_c = onp.where((~onp.eye(N, dtype=bool)) & (w_anat > 0))
    m = len(off_r)
    vals = w_anat[off_r, off_c].copy()
    rng.shuffle(vals)
    all_pairs_r, all_pairs_c = onp.where(~onp.eye(N, dtype=bool))
    chosen = rng.choice(len(all_pairs_r), size=m, replace=False)
    w = onp.zeros_like(w_anat)
    w[all_pairs_r[chosen], all_pairs_c[chosen]] = vals
    onp.fill_diagonal(w, onp.diag(w_anat))
    return _normalize_spectral(w)


def make_pathway_severed_connectome(w_anat: onp.ndarray) -> onp.ndarray:
    """Sever long-range V1/V2 -> Parietal/Frontal/Temporal tracts while keeping V1<->V2 & internal tracts."""
    w = w_anat.copy()
    early = {IDX_R_V1, IDX_R_V2}
    # Cut efferent axons out of V1/V2 to any non-(V1/V2) cortical target
    for dst in range(w.shape[0]):
        if dst not in early:
            for src in early:
                w[dst, src] = 0.0
                w[src, dst] = 0.0
    return w.astype(onp.float32)


def _train_topo_arm(
    name: str,
    c_init: jax.Array,
    lengths: jax.Array,
    hp: VisualSearchHyperparameters,
    warmup_steps: int,
    rl_steps: int,
    out_dir: str,
    curriculum: Optional[List[int]] = None,
    batch_size: int = 48,
    seed: int = 42,
) -> Tuple[VisualSearchParams, VisualSearchHyperparameters, Optional[jax.Array]]:
    run_dir = os.path.join(out_dir, name)
    os.makedirs(run_dir, exist_ok=True)
    curriculum = curriculum or [2, 4, 4]
    key = jax.random.PRNGKey(seed)
    key, k_init = jax.random.split(key)
    params, state_proto, lags = init_visual_search(hp, k_init, c_init, lengths)
    init_state = make_fresh_state(state_proto, batch_size)
    gens = {n: make_batch_generator(n_objects=n, search_mode="feature") for n in set(curriculum) | {4}}

    if warmup_steps > 0:
        p_batch = 48 if getattr(hp, "bilateral_mode", False) else 64
        p_init_state = make_fresh_state(state_proto, p_batch)
        p_roll = make_passive_rollout(hp, deterministic_conn=False)
        p_loss = make_passive_loss_fn(p_roll, hp, kl_beta=1e-4)
        p_sched = optax.warmup_cosine_decay_schedule(
            0.0, 8e-4, warmup_steps=min(150, max(1, warmup_steps // 10)), decay_steps=max(warmup_steps, 2), end_value=8e-5
        )
        p_opt = make_optimizer(params, p_sched, hp=hp)
        p_ost = p_opt.init(params)
        p_gen = gens[4]

        @jax.jit
        def p_step(p, ost, imgs, tids, lbls, scans, kc, kl_s):
            (l, aux), g = jax.value_and_grad(p_loss, has_aux=True)(
                p, p_init_state, lags, imgs, tids, lbls, scans, kc, kl_s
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
                print(f"  [{name} Warmup {s:04d}] Cls={float(p_aux['cls_loss']):.4f} AccT={float(p_aux['acc_T']):.3f}")

    cfg = TrainConfig(
        info_reward=2.0, foveate_reward=0.0, term_reward=1.5, step_cost=0.02, ent_coef=0.005, kl_beta=1e-4
    )
    rl_sched = optax.warmup_cosine_decay_schedule(
        0.0, 6e-4, warmup_steps=min(180, max(1, rl_steps // 10)), decay_steps=max(rl_steps, 2), end_value=6e-5
    )
    opt = make_optimizer(params, rl_sched, hp=hp)
    ost = opt.init(params)
    rollout_fn = make_rollout(hp, n_saccades=6, deterministic=False)
    loss_fn = make_loss_fn(rollout_fn, hp, cfg)

    @jax.jit
    def rl_step(p, o_st, imgs, tids, lbls, rk, kl_s, mls):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(
            p, init_state, lags, imgs, tids, lbls, rk, kl_s, mls
        )
        u, o_st = opt.update(g, o_st, p)
        return optax.apply_updates(p, u), o_st, l, aux

    stage_len = max(1, rl_steps // len(curriculum))
    for s in range(rl_steps):
        n_obj = curriculum[min(s // stage_len, len(curriculum) - 1)]
        key, kd, kr = jax.random.split(key, 3)
        b = gens[n_obj](kd, batch_size)
        kl_s = np.array(min(1.0, float(s + 1) / 300.0), dtype=np.float32)
        prog = float(s) / max(1, rl_steps - 1)
        min_std = max(0.14, 0.36 * (1.0 - 0.61 * prog))
        params, ost, _, aux = rl_step(
            params, ost, b.images, b.task_ids, b.labels, kr, kl_s, np.array(onp.log(min_std), dtype=np.float32)
        )
        if s % 500 == 0 or s == rl_steps - 1:
            print(f"  [{name} RL {s:04d} N={n_obj}] Acc0={float(aux['acc_0']):.3f} AccT={float(aux['acc_T']):.3f}")

    save_checkpoint(os.path.join(run_dir, "checkpoint.pkl"), params, hp, lags)
    return params, hp, lags


def _eval_with_lesion(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    lags: Optional[jax.Array],
    c_anat: jax.Array,
    lengths: jax.Array,
    n_objects: int = 4,
    n_saccades: int = 6,
    num_episodes: int = 256,
    lesion_mask: Optional[jax.Array] = None,
    seed: int = 910,
) -> Dict[str, Any]:
    _, state_proto, _ = init_visual_search(hp, jax.random.PRNGKey(0), c_anat, lengths)
    gen = make_batch_generator(n_objects=n_objects, search_mode="feature")
    batch = gen(jax.random.PRNGKey(seed + 19 * n_objects), num_episodes)
    init_state = make_fresh_state(state_proto, num_episodes)
    rollout = jax.jit(
        make_rollout(hp, n_saccades=n_saccades, deterministic=True, lesion_mask=lesion_mask)
    )
    logits_all, _mu, _act, pos_all, _lp, _val, _surp, _kl = rollout(
        params, init_state, lags, batch.images, batch.task_ids, None
    )
    preds_T = onp.asarray(np.argmax(logits_all[:, -1, :], axis=-1))
    lbls = onp.asarray(batch.labels)
    corr = preds_T == lbls
    pos_np = onp.asarray(pos_all)
    targ_np = onp.asarray(batch.target_coords)
    hit_seq = onp.max(onp.abs(pos_np - targ_np[:, None, :]), axis=-1) <= (12.0 / 64.0)
    ever_hit = onp.any(hit_seq, axis=1)
    first_steps = [
        float(onp.where(hit_seq[b])[0][0]) if onp.any(hit_seq[b]) else float(n_saccades)
        for b in range(num_episodes)
    ]

    # Split left vs right visual hemifield (for neglect analysis)
    left_mask = targ_np[:, 0] < 0.0
    right_mask = targ_np[:, 0] > 0.0

    # Forced-foveation Probe A under lesion_mask (measures What perception isolated from oculomotor Where)
    B_pa = 128
    b_pa = gen(jax.random.PRNGKey(202 + seed), B_pa)
    st_pa = make_fresh_state(state_proto, B_pa)
    c_pa, _ = sample_connectome(params, hp, None, B_pa, deterministic=True)
    empty_p = np.zeros((B_pa, 2), dtype=np.float32)
    forced_pos = [empty_p, b_pa.object_coords[:, 1, :], b_pa.target_coords, empty_p]
    pa_accs = []
    for pt in forced_pos:
        patches_pt = extract_patches(b_pa.images, pt, hp.patch_size)
        st_pa, (lg_pa, _, _, _) = agent_step(
            params, st_pa, b_pa.images, patches_pt, pt, b_pa.task_ids, c_pa, lags, hp, lesion_mask=lesion_mask
        )
        pa_accs.append(float(np.mean(np.argmax(lg_pa, axis=-1) == b_pa.labels)))

    return {
        "n_objects": int(n_objects),
        "acc_T": float(onp.mean(corr)),
        "hit12": float(onp.mean(ever_hit)),
        "step1": float(onp.mean(first_steps)),
        "probe_a_target_acc": pa_accs[2],
        "probe_a_mem_acc": pa_accs[3],
        "acc_left": float(onp.mean(corr[left_mask])) if onp.any(left_mask) else 0.0,
        "acc_right": float(onp.mean(corr[right_mask])) if onp.any(right_mask) else 0.0,
        "hit12_left": float(onp.mean(ever_hit[left_mask])) if onp.any(left_mask) else 0.0,
        "hit12_right": float(onp.mean(ever_hit[right_mask])) if onp.any(right_mask) else 0.0,
        "mean_gaze_x": float(onp.mean(pos_np[:, 1:, 0])),
    }


def run_exp1a_topologies(out_dir: str) -> Tuple[Dict[str, Any], VisualSearchParams, VisualSearchHyperparameters, Optional[jax.Array]]:
    print("\n=== Exp 1A: Connectome Topology Sensitivity ===")
    c_anat_j, lengths, _ = load_right_connectome(38)
    c_anat = onp.asarray(c_anat_j)
    c_rewired = jax.device_put(make_maslov_sneppen_connectome(c_anat, n_swaps=2500, seed=7))
    c_er = jax.device_put(make_erdos_renyi_connectome(c_anat, seed=8))
    c_sev = jax.device_put(make_pathway_severed_connectome(c_anat))

    arms = [
        ("topo_var_tvb", c_anat_j, False, True, 42),
        ("topo_fixed_tvb", c_anat_j, True, False, 43),
        ("topo_maslov_sneppen", c_rewired, True, False, 44),
        ("topo_erdos_renyi", c_er, True, False, 45),
        ("topo_pathway_severed", c_sev, True, False, 46),
    ]
    res = {}
    fixed_bundle = None
    for tag, c_mat, f_conn, allow_new, sd in arms:
        hp = default_visual_search_hp(
            steps_per_token=10, freeze_conn=f_conn, allow_new_pos_edges=allow_new
        )
        prm, hp_e, lgs = _train_topo_arm(
            tag, c_mat, lengths, hp, warmup_steps=1400, rl_steps=2200, out_dir=out_dir, seed=sd
        )
        sets = [
            _eval_with_lesion(prm, hp_e, lgs, c_mat, lengths, n_objects=n, num_episodes=256)
            for n in (1, 2, 4, 8)
        ]
        res[tag] = sets
        print(
            f"  => [{tag}] N=4: AccT={sets[2]['acc_T']:.3f} Hit12={sets[2]['hit12']:.3f} Step1={sets[2]['step1']:.2f} | "
            f"N=8: AccT={sets[3]['acc_T']:.3f} Hit12={sets[3]['hit12']:.3f}"
        )
        if tag == "topo_fixed_tvb":
            fixed_bundle = (prm, hp_e, lgs)

    assert fixed_bundle is not None
    return res, fixed_bundle[0], fixed_bundle[1], fixed_bundle[2]


def run_exp1b_velocity_and_eeg(
    params: VisualSearchParams, hp: VisualSearchHyperparameters, out_dir: str
) -> Dict[str, Any]:
    print("\n=== Exp 1B: Conduction Velocity Sweep, Tract Shuffling, & EEG Latency Shift ===")
    c_anat, lengths, _ = load_right_connectome(38)
    geom = load_cortical_forward_geometry(38)
    gain = geom["gain_jax"]
    o2_idx = EEG_SENSOR_NAMES.index("O2")
    f4_idx = EEG_SENSOR_NAMES.index("F4")

    gen = make_batch_generator(n_objects=4, search_mode="feature")
    batch = gen(jax.random.PRNGKey(777), 128)
    rng = onp.random.default_rng(11)
    lengths_np = onp.asarray(lengths).copy()
    nz = onp.where(lengths_np > 0)
    nz_vals = lengths_np[nz].copy()
    rng.shuffle(nz_vals)
    lengths_shuf = lengths_np.copy()
    lengths_shuf[nz] = nz_vals
    lengths_shuf_j = jax.device_put(lengths_shuf)

    conditions = [
        ("vc_1.5", 1.5, lengths),
        ("vc_2.5", 2.5, lengths),
        ("vc_5.0", 5.0, lengths),
        ("vc_10.0_base", 10.0, lengths),
        ("vc_20.0", 20.0, lengths),
        ("vc_inf_instant", 1000.0, lengths),
        ("shuffled_lengths", 10.0, lengths_shuf_j),
    ]
    sweep_res = []
    for tag, vc_val, len_mat in conditions:
        # Use K=16 micro-steps (80 ms) to capture slow conduction latency shifts cleanly
        hp_v = hp._replace(mhsa=hp.mhsa._replace(v_c=vc_val, steps_per_token=16))
        _, state_proto_v, lags_v = init_visual_search(hp_v, jax.random.PRNGKey(0), c_anat, len_mat)
        init_v = make_fresh_state(state_proto_v, 128)
        rollout_v = jax.jit(make_rollout(hp_v, n_saccades=6, deterministic=True, return_traces=True))
        logits_all, _, _, pos_all, _, _, surp_all, _, x_all, y_all = rollout_v(
            params, init_v, lags_v, batch.images, batch.task_ids, None
        )
        preds = onp.argmax(logits_all[:, -1, :], axis=-1)
        acc = float(onp.mean(preds == onp.asarray(batch.labels)))
        pos_np = onp.asarray(pos_all)
        hit_seq = onp.max(onp.abs(pos_np - onp.asarray(batch.target_coords)[:, None, :]), axis=-1) <= (12.0 / 64.0)
        hit12 = float(onp.mean(onp.any(hit_seq, axis=1)))
        first_s = [float(onp.where(hit_seq[b])[0][0]) if onp.any(hit_seq[b]) else 6.0 for b in range(128)]
        step1 = float(onp.mean(first_s))

        # Mean evoked EEG post-saccade waveform on Step 1 across episodes
        eeg_s1 = onp.asarray(project_eeg(gain, x_all[:, 1], y_all[:, 1], surp_all[:, 1]))  # (B, 16, 12)
        mean_eeg_s1 = onp.mean(eeg_s1, axis=0)
        o2_lat = float((onp.argmax(onp.abs(mean_eeg_s1[:, o2_idx])) + 1) * hp_v.mhsa.dt)
        f4_lat = float((onp.argmax(onp.abs(mean_eeg_s1[:, f4_idx])) + 1) * hp_v.mhsa.dt)
        rec = {
            "tag": tag,
            "v_c": vc_val,
            "acc_T": acc,
            "hit12": hit12,
            "step1": step1,
            "o2_peak_ms": o2_lat,
            "f4_peak_ms": f4_lat,
        }
        sweep_res.append(rec)
        print(
            f"  [{tag:<16}] AccT={acc:.3f} Hit12={hit12:.3f} Step1={step1:.2f} | "
            f"EEG O2_peak={o2_lat:.0f}ms F4_peak={f4_lat:.0f}ms"
        )

    # Demyelination recovery (600 RL steps at slow v_c = 2.5 mm/ms)
    hp_slow = hp._replace(mhsa=hp.mhsa._replace(v_c=2.5, steps_per_token=10))
    _, st_slow_proto, lags_slow = init_visual_search(hp_slow, jax.random.PRNGKey(0), c_anat, lengths)
    init_slow = make_fresh_state(st_slow_proto, 48)
    cfg = TrainConfig(info_reward=2.0, foveate_reward=0.0, term_reward=1.5, step_cost=0.02, ent_coef=0.005, kl_beta=1e-4)
    opt = make_optimizer(params, 4e-4, hp=hp_slow)
    ost = opt.init(params)
    roll_slow = make_rollout(hp_slow, n_saccades=6, deterministic=False)
    loss_slow = make_loss_fn(roll_slow, hp_slow, cfg)
    gen_n4 = make_batch_generator(n_objects=4, search_mode="feature")

    @jax.jit
    def adapt_step(p, o_st, imgs, tids, lbls, rk):
        (l, aux), g = jax.value_and_grad(loss_slow, has_aux=True)(
            p, init_slow, lags_slow, imgs, tids, lbls, rk, np.array(1.0, dtype=np.float32), np.array(onp.log(0.18), dtype=np.float32)
        )
        u, o_st = opt.update(g, o_st, p)
        return optax.apply_updates(p, u), o_st, l, aux

    key = jax.random.PRNGKey(888)
    p_adapt = params
    for _ in range(600):
        key, kd, kr = jax.random.split(key, 3)
        b = gen_n4(kd, 48)
        p_adapt, ost, _, _ = adapt_step(p_adapt, ost, b.images, b.task_ids, b.labels, kr)
    post_slow = _eval_with_lesion(p_adapt, hp_slow, lags_slow, c_anat, lengths, n_objects=4, num_episodes=256)
    print(f"  => [Demyelination Recovery @ v_c=2.5, 600 steps] AccT={post_slow['acc_T']:.3f} Hit12={post_slow['hit12']:.3f}")

    return {"velocity_sweep": sweep_res, "demyelination_recovery": post_slow}


def run_exp1c_virtual_lesions(
    params: VisualSearchParams, hp: VisualSearchHyperparameters, lags: Optional[jax.Array], out_dir: str
) -> Dict[str, Any]:
    print("\n=== Exp 1C: Virtual Cortical Lesions (What vs Where/How Double Dissociation) ===")
    c_anat, lengths, _ = load_right_connectome(38)
    lesion_specs = [
        ("Intact", []),
        ("Ventral_rTCI", [IDX_R_TCI]),
        ("Dorsal_rPCIP_rPCS", [IDX_R_PCIP, IDX_R_PCS]),
        ("Oculomotor_rFEF", [IDX_R_FEF]),
        ("Executive_rPFCDL", [IDX_R_PFC]),
        ("PrimaryVisual_rV1", [IDX_R_V1]),
    ]
    lesion_res = []
    for name, idxs in lesion_specs:
        mask = onp.ones((38,), dtype=onp.float32)
        for i in idxs:
            mask[i] = 0.0
        r = _eval_with_lesion(
            params, hp, lags, c_anat, lengths, n_objects=4, num_episodes=512, lesion_mask=np.array(mask)
        )
        r["lesion"] = name
        lesion_res.append(r)
        print(
            f"  [{name:<20}] Active AccT={r['acc_T']:.3f} Hit12={r['hit12']:.3f} | "
            f"Forced Foveation ProbeA={r['probe_a_target_acc']:.3f} (Mem={r['probe_a_mem_acc']:.3f})"
        )

    # Plastic recovery after silencing rV2 + rPCIP (fixed connectome vs variational plastic rerouting)
    mask_v2_pcip = onp.ones((38,), dtype=onp.float32)
    mask_v2_pcip[IDX_R_V2] = 0.0
    mask_v2_pcip[IDX_R_PCIP] = 0.0
    mask_v2_pcip_j = np.array(mask_v2_pcip)
    pre_cut = _eval_with_lesion(params, hp, lags, c_anat, lengths, n_objects=4, num_episodes=256, lesion_mask=mask_v2_pcip_j)

    recovery_res = {"pre_lesion_cut": pre_cut}
    cfg = TrainConfig(info_reward=2.0, foveate_reward=0.0, term_reward=1.5, step_cost=0.02, ent_coef=0.005, kl_beta=1e-4)
    gen4 = make_batch_generator(n_objects=4, search_mode="feature")
    _, state_proto, _ = init_visual_search(hp, jax.random.PRNGKey(0), c_anat, lengths)
    init_48 = make_fresh_state(state_proto, 48)
    for rec_tag, f_conn in (("fixed_conn_recovery", True), ("plastic_var_conn_recovery", False)):
        hp_r = hp._replace(freeze_conn=f_conn, allow_new_pos_edges=not f_conn)
        opt = make_optimizer(params, 5e-4, hp=hp_r)
        ost = opt.init(params)
        roll_r = make_rollout(hp_r, n_saccades=6, deterministic=False, lesion_mask=mask_v2_pcip_j)
        loss_r = make_loss_fn(roll_r, hp_r, cfg)

        @jax.jit
        def rec_step(p, o_st, imgs, tids, lbls, rk):
            (l, aux), g = jax.value_and_grad(loss_r, has_aux=True)(
                p, init_48, lags, imgs, tids, lbls, rk, np.array(1.0, dtype=np.float32), np.array(onp.log(0.18), dtype=np.float32)
            )
            u, o_st = opt.update(g, o_st, p)
            return optax.apply_updates(p, u), o_st, l, aux

        key = jax.random.PRNGKey(950)
        p_rec = params
        for _ in range(500):
            key, kd, kr = jax.random.split(key, 3)
            b = gen4(kd, 48)
            p_rec, ost, _, _ = rec_step(p_rec, ost, b.images, b.task_ids, b.labels, kr)
        post_cut = _eval_with_lesion(p_rec, hp_r, lags, c_anat, lengths, n_objects=4, num_episodes=256, lesion_mask=mask_v2_pcip_j)
        recovery_res[rec_tag] = post_cut
        print(f"  => [{rec_tag}] AccT={post_cut['acc_T']:.3f} Hit12={post_cut['hit12']:.3f}")

    return {"lesions": lesion_res, "recovery": recovery_res}


def run_exp1d_bilateral_76_neglect(out_dir: str) -> Dict[str, Any]:
    print("\n=== Exp 1D: 76-Region Bilateral Connectome & Unilateral Hemispatial Neglect ===")
    c76_j, l76_j, _ = load_right_connectome(76)
    hp_bi = default_visual_search_hp(
        n_regions=76, steps_per_token=10, bilateral_mode=True, allow_new_pos_edges=True
    )
    prm_bi, hp_bi, lgs_bi = _train_topo_arm(
        "bilateral_76",
        c76_j,
        l76_j,
        hp_bi,
        warmup_steps=1500,
        rl_steps=2400,
        out_dir=out_dir,
        curriculum=[2, 4, 4],
        batch_size=32,
        seed=501,
    )

    # Exact posterior connectome for Callosotomy with 100% interhemispheric weights cut
    c_post_full = onp.asarray(sample_connectome(prm_bi, hp_bi, None, 1, deterministic=True)[0][0]) / hp_bi.coupling_g
    c_post_callo = c_post_full.copy()
    c_post_callo[:38, 38:] = 0.0
    c_post_callo[38:, :38] = 0.0
    hp_bi_frozen = hp_bi._replace(freeze_conn=True)

    conditions = [
        ("Intact_Bilateral", [], hp_bi, c76_j),
        ("Right_Dorsal_Lesion_Left_Neglect", [IDX_R_PCIP, IDX_R_PCS, IDX_R_FEF], hp_bi, c76_j),
        ("Left_Dorsal_Lesion_Right_Neglect", [IDX_L_PCIP, IDX_L_PCS, IDX_L_FEF], hp_bi, c76_j),
        ("Callosotomy", [], hp_bi_frozen, jax.device_put(c_post_callo.astype(onp.float32))),
    ]

    bi_res = []
    for cname, idxs, hp_c, c_cond in conditions:
        mask = onp.ones((76,), dtype=onp.float32)
        for i in idxs:
            mask[i] = 0.0
        prm_cond = prm_bi._replace(core=prm_bi.core._replace(C=c_cond))
        r = _eval_with_lesion(
            prm_cond,
            hp_c,
            lgs_bi,
            c_cond,
            l76_j,
            n_objects=4,
            num_episodes=512,
            lesion_mask=np.array(mask),
            seed=1200,
        )
        r["condition"] = cname
        bi_res.append(r)
        print(
            f"  [{cname:<34}] AccT={r['acc_T']:.3f} | Left Hit12={r['hit12_left']:.3f} Right Hit12={r['hit12_right']:.3f} | "
            f"Mean Gaze X={r['mean_gaze_x']:+.3f}"
        )

    # Bilateral EEG N2pc lateralization (PO8 RH vs PO7 LH) on Intact vs Right-Lesion
    geom76 = load_cortical_forward_geometry(76)
    gain76 = geom76["gain_jax"]
    po8_idx = EEG_SENSOR_NAMES.index("PO8")
    po7_idx = EEG_SENSOR_NAMES.index("PO7")
    gen4 = make_batch_generator(n_objects=4, search_mode="feature")
    b_eeg = gen4(jax.random.PRNGKey(1337), 128)
    _, st76_proto, _ = init_visual_search(hp_bi, jax.random.PRNGKey(0), c76_j, l76_j)
    st_e = make_fresh_state(st76_proto, 128)
    targ_x = onp.asarray(b_eeg.target_coords)[:, 0]
    left_targ = targ_x < 0.0
    right_targ = targ_x > 0.0

    eeg_lat = {}
    for e_name, idxs in (("Intact_Bilateral", []), ("Right_Dorsal_Lesion", [IDX_R_PCIP, IDX_R_PCS, IDX_R_FEF])):
        mask = onp.ones((76,), dtype=onp.float32)
        for i in idxs:
            mask[i] = 0.0
        roll_e = jax.jit(
            make_rollout(hp_bi, n_saccades=4, deterministic=True, lesion_mask=np.array(mask), return_traces=True)
        )
        _, _, _, _, _, _, s_e, _, x_e, y_e = roll_e(prm_bi, st_e, lgs_bi, b_eeg.images, b_eeg.task_ids, None)
        # Step 0->1 motor-planning window (periphery active across left vs right hemifield)
        v_step0 = onp.asarray(project_eeg(gain76, x_e[:, 0], y_e[:, 0], s_e[:, 0]))  # (B, 10, 12)
        # Contralateral minus ipsilateral: PO8 - PO7 for Left targets vs Right targets
        lat_left = float(onp.mean(v_step0[left_targ, 4:, po8_idx] - v_step0[left_targ, 4:, po7_idx]))
        lat_right = float(onp.mean(v_step0[right_targ, 4:, po7_idx] - v_step0[right_targ, 4:, po8_idx]))
        eeg_lat[e_name] = {
            "contra_minus_ipsi_left_target": lat_left,
            "contra_minus_ipsi_right_target": lat_right,
        }
        print(
            f"  [EEG Lateralization {e_name:<19}] LeftTarg(PO8-PO7)={lat_left:+.4f}, "
            f"RightTarg(PO7-PO8)={lat_right:+.4f}"
        )

    return {"bilateral_conditions": bi_res, "eeg_lateralization": eeg_lat}


def main():
    out_dir = "runs/track1_structure"
    os.makedirs(out_dir, exist_ok=True)
    print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")

    res1a, prm_fixed, hp_fixed, lags_fixed = run_exp1a_topologies(out_dir)
    res1b = run_exp1b_velocity_and_eeg(prm_fixed, hp_fixed, out_dir)
    res1c = run_exp1c_virtual_lesions(prm_fixed, hp_fixed, lags_fixed, out_dir)
    res1d = run_exp1d_bilateral_76_neglect(out_dir)

    try:
        import matplotlib.pyplot as plt

        # Plot 1A + 1B: Topology & Velocity
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
        ns = [1, 2, 4, 8]
        for tag, lbl, col in (
            ("topo_var_tvb", "Variational TVB", "#1f77b4"),
            ("topo_fixed_tvb", "Pure Fixed TVB Anatomy", "#2ca02c"),
            ("topo_maslov_sneppen", "Maslov-Sneppen Rewired", "#ff7f0e"),
            ("topo_erdos_renyi", "Erdos-Renyi Random", "#d62728"),
            ("topo_pathway_severed", "V1/V2 Efferents Severed", "#9467bd"),
        ):
            axes[0].plot(ns, [r["acc_T"] for r in res1a[tag]], "o-", color=col, linewidth=1.8, label=lbl)
        axes[0].axhline(0.5, color="gray", linestyle=":")
        axes[0].set_ylim(0.45, 1.05)
        axes[0].set_xlabel("Set Size N")
        axes[0].set_ylabel("Final Accuracy")
        axes[0].set_title("Connectome Topology Sensitivity")
        axes[0].legend(fontsize=7)

        vel_rows = [r for r in res1b["velocity_sweep"] if r["tag"].startswith("vc_") and r["v_c"] < 100.0]
        vcs = [r["v_c"] for r in vel_rows]
        axes[1].plot(vcs, [r["acc_T"] for r in vel_rows], "o-", color="#2ca02c", label="AccT")
        axes[1].plot(vcs, [r["hit12"] for r in vel_rows], "s--", color="#1f77b4", label="Hit12")
        axes[1].set_xscale("log")
        axes[1].set_ylim(0.4, 1.05)
        axes[1].set_xlabel("Conduction Velocity v_c (mm/ms)")
        axes[1].set_ylabel("Performance")
        axes[1].set_title("Zero-Shot Demyelination Sweep")
        axes[1].legend(fontsize=8)

        axes[2].plot(vcs, [r["o2_peak_ms"] for r in vel_rows], "o-", color="navy", label="O2 Occipital Peak")
        axes[2].plot(vcs, [r["f4_peak_ms"] for r in vel_rows], "s-", color="crimson", label="F4 Frontal Peak")
        axes[2].set_xscale("log")
        axes[2].set_xlabel("Conduction Velocity v_c (mm/ms)")
        axes[2].set_ylabel("Peak Latency (ms)")
        axes[2].set_title("EEG FRP Peak Latency vs Velocity")
        axes[2].legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "track1_topology_and_velocity.png"), dpi=150)
        plt.close(fig)

        # Plot 1C: Neuropsychological Double Dissociation
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
        les = res1c["lesions"]
        x_l = onp.arange(len(les))
        w = 0.26
        axes[0].bar(x_l - w, [r["hit12"] for r in les], w, label="Active Hit12 (Where)")
        axes[0].bar(x_l, [r["acc_T"] for r in les], w, label="Active AccT (Whole)")
        axes[0].bar(x_l + w, [r["probe_a_target_acc"] for r in les], w, label="Forced ProbeA (What)")
        axes[0].axhline(0.5, color="gray", linestyle=":")
        axes[0].set_ylim(0, 1.08)
        axes[0].set_xticks(x_l)
        axes[0].set_xticklabels([r["lesion"].replace("_", "\n") for r in les], fontsize=8)
        axes[0].set_title("Virtual Cortical Lesions: What vs Where Dissociation")
        axes[0].legend(fontsize=8)

        rec = res1c["recovery"]
        rec_keys = ["pre_lesion_cut", "fixed_conn_recovery", "plastic_var_conn_recovery"]
        rec_lbls = ["Pre-Recovery\n(rV2+rPCIP Cut)", "Fixed Weights\nRecovery (500)", "Plastic Connectome\nRerouting (500)"]
        xr = onp.arange(3)
        axes[1].bar(xr - 0.16, [rec[k]["acc_T"] for k in rec_keys], 0.32, label="AccT")
        axes[1].bar(xr + 0.16, [rec[k]["hit12"] for k in rec_keys], 0.32, label="Hit12")
        axes[1].axhline(0.5, color="gray", linestyle=":")
        axes[1].set_ylim(0, 1.08)
        axes[1].set_xticks(xr)
        axes[1].set_xticklabels(rec_lbls)
        axes[1].set_title("Post-Lesion Recovery (rV2 + rPCIP Silenced)")
        axes[1].legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "track1_double_dissociation_lesions.png"), dpi=150)
        plt.close(fig)

        # Plot 1D: Bilateral 76-Region Neglect
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        bc = res1d["bilateral_conditions"]
        xb = onp.arange(len(bc))
        axes[0].bar(xb - 0.18, [r["hit12_left"] for r in bc], 0.34, color="#1f77b4", label="Left Visual Hemifield")
        axes[0].bar(xb + 0.18, [r["hit12_right"] for r in bc], 0.34, color="#d62728", label="Right Visual Hemifield")
        axes[0].set_ylim(0, 1.08)
        axes[0].set_xticks(xb)
        axes[0].set_xticklabels(["Intact\nBilateral", "Right Dorsal\nLesion", "Left Dorsal\nLesion", "Callosotomy"], fontsize=8)
        axes[0].set_ylabel("Target Foveation Hit12 Rate")
        axes[0].set_title("Contralesional Hemispatial Neglect (76-Region Bilateral)")
        axes[0].legend(fontsize=8)

        axes[1].barh(xb, [r["mean_gaze_x"] for r in bc], color=["gray", "#d62728", "#1f77b4", "purple"])
        axes[1].axvline(0.0, color="black", linewidth=0.8)
        axes[1].set_yticks(xb)
        axes[1].set_yticklabels(["Intact Bilateral", "Right Dorsal Lesion", "Left Dorsal Lesion", "Callosotomy"], fontsize=8)
        axes[1].set_xlabel("Mean Horizontal Gaze Shift (+ = Rightward Bias)")
        axes[1].set_title("Ipsilesional Gaze Bias")
        axes[1].invert_yaxis()

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "track1_bilateral_76_neglect.png"), dpi=150)
        plt.close(fig)
    except Exception as exc:
        print(f"Plot warning in Track 1: {exc}")

    results = {
        "exp1a_topologies": res1a,
        "exp1b_velocity": res1b,
        "exp1c_lesions": res1c,
        "exp1d_bilateral_neglect": res1d,
    }
    with open(os.path.join(out_dir, "track1_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Track 1 results and plots to {out_dir}")


if __name__ == "__main__":
    main()
