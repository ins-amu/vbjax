"""Extended 6 Open-fMIND task generators & evaluators for unified 11-task CT-MHSA training.

All 6 tasks enter strictly through canonical cortical sensory/rule interfaces (`V1_NODES`, `A1_NODES`,
`PFC_NODES`, `M1_NODES`) with ZERO extra core parameters and strictly disjoint PFC rule channels
inside `d_model = 64`:

  - ch 52..63 (`dm-12..dm-1`): Baseline `rules[0..5]` (Oddball, 2-Back, Search, Speech/P2, Music, Rest)
  - ch 50..51 (`dm-14..dm-13`): P1 `ds000030` Stop-Signal rule
  - ch 48..49 (`dm-16..dm-15`): P5 `ds000030` BART Risk rule
  - ch 46..47 (`dm-18..dm-17`): P6 `ds000212` ASD Theory-of-Mind / Moral-Intention rule
  - ch 44..45 (`dm-20..dm-19`): P4 `ds001715` DTS rule (+ ch 42..43 blockwise [MotionReward, ColorReward])
  - ch 40..41 (`dm-24..dm-23`): P3 `ds000030` Task-Switch block rule (+ ch 38..39 COLOR, ch 36..37 SHAPE cues)
  - P2 `ds004302` Speech Hierarchy shares passive-speech `rules[3]` (ch 58..59) and `W_audio_in` (`A1_NODES`).
"""

from typing import Any, Dict, Optional, Tuple
import jax
import jax.numpy as jnp
import numpy as onp

V1_NODES = (2, 53, 0, 50)
A1_NODES = (9, 60)
ASSOC_PRED_NODES = (40, 41, 49, 82, 97, 98, 31, 32, 80, 81)
PFC_NODES = (31, 32, 80, 81)
M1_NODES = (7, 8, 56, 57)
M1_LH_NODES = (7, 8)
M1_RH_NODES = (56, 57)

T_CUE, T_TRIAL, T_ON, N_TRIALS = 12, 8, 3, 9
T_SEQ_OPEN = T_CUE + N_TRIALS * T_TRIAL  # 84 steps

# P1: ds000030 Stop-Signal (102 steps, 250 ms/trial for SSD race)
T_TRIAL_STOP = 10
T_SEQ_STOP = T_CUE + N_TRIALS * T_TRIAL_STOP  # 102 steps

# P3: ds000030 Task-Switch (104 steps, trial-by-trial transient rule cue + short/long CSI)
T_CUE_SW, T_TRIAL_SW, T_ON_SW, N_TRIALS_SW = 8, 12, 3, 8
T_SEQ_SW = T_CUE_SW + N_TRIALS_SW * T_TRIAL_SW  # 104 steps

# P4: ds001715 DTS (108 steps, bimodal noisy evidence accumulation)
T_CUE_DTS, T_TRIAL_DTS, T_ON_DTS, N_TRIALS_DTS = 12, 16, 12, 6
T_SEQ_DTS = T_CUE_DTS + N_TRIALS_DTS * T_TRIAL_DTS  # 108 steps
DTS_M1_LEFT_CH = 9

# P6: ds000212 ASD ToM / Moral Intention (96 steps, 6 episodes x 14 steps)
T_EP_212, N_EP_212 = 14, 6
T_SEQ_212 = T_CUE + N_EP_212 * T_EP_212  # 96 steps


def _rule_vec(dm: int, offset_from_end: int, amp: float = 1.8) -> onp.ndarray:
    """Place a 2-channel rule cue at `[dm - offset_from_end, dm - offset_from_end + 1]`, safely clamped."""
    v = onp.zeros((dm,), dtype=onp.float32)
    c0 = max(2, min(dm - 2, dm - offset_from_end))
    v[c0] = amp
    v[min(c0 + 1, dm - 1)] = amp
    return v


def _base_color_shape_banks(dm: int) -> Tuple[onp.ndarray, onp.ndarray]:
    """Match trainer._make_task_banks V1 color (ch 1..4) and shape (ch 5..8) vectors."""
    colors = onp.zeros((4, dm), dtype=onp.float32)
    shapes = onp.zeros((4, dm), dtype=onp.float32)
    for k in range(4):
        colors[k, 1 + (k % max(1, min(4, dm - 1)))] = 1.35
        shapes[k, 1 + ((4 + k) % max(1, min(8, dm - 1)))] = 1.35
    return colors, shapes


# =============================================================================
# P1: ds000030 Stop-Signal (UCLA LA5c)
# =============================================================================

def sample_ds000030_stopsignal_batch(
    rng: onp.random.Generator,
    B: int,
    dm: int,
    n_regions: int = 100,
    fixed_ssd: Optional[int] = None,
    stop_prob: float = 0.35,
):
    go_left = onp.zeros((dm,), dtype=onp.float32)
    go_right = onp.zeros((dm,), dtype=onp.float32)
    stop_tone = onp.zeros((dm,), dtype=onp.float32)
    if dm >= 17:
        go_left[[9, 10]] = 1.35
        go_right[[11, 12]] = 1.35
        stop_tone[[13, 14, 15, 16]] = 1.15
    else:
        go_left[1] = 1.35
        go_right[2] = 1.35
        stop_tone[min(3, dm - 1)] = 1.60
    rule_stop = _rule_vec(dm, 14, amp=1.8)  # ch 50..51 for dm=64

    ext = onp.zeros((T_SEQ_STOP, B, n_regions, dm), dtype=onp.float32)
    go_dir = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    is_stop = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    ssd_steps = onp.zeros((B, N_TRIALS), dtype=onp.int32)

    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    a1 = [i for i in A1_NODES if i < n_regions] or [min(1, n_regions - 1)]
    pfc = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]

    for b in range(B):
        for p in pfc:
            ext[:, b, p, :] += rule_stop[None, :]
        for j in range(N_TRIALS):
            t0 = T_CUE + j * T_TRIAL_STOP
            d_val = int(rng.integers(0, 2))
            go_dir[b, j] = float(d_val)
            arrow_vec = go_left if d_val == 0 else go_right
            for vn in v1:
                ext[t0 : t0 + 4, b, vn, :] += arrow_vec[None, :]
            if (j >= 2) and (rng.random() < stop_prob):
                is_stop[b, j] = 1.0
                ssd = int(fixed_ssd) if fixed_ssd is not None else int(rng.integers(0, 5))
                ssd_steps[b, j] = ssd
                t_st = t0 + ssd
                for an in a1:
                    ext[t_st : min(t_st + 2, T_SEQ_STOP), b, an, :] += stop_tone[None, :]

    return jnp.asarray(ext), jnp.asarray(go_dir), jnp.asarray(is_stop), jnp.asarray(ssd_steps)


# =============================================================================
# P2: ds004302 Speech Hierarchy (HC / AVH- / AVH+)
# =============================================================================

def make_ds004302_speech_hierarchy_batch(
    sp_epochs: onp.ndarray,
    rng: onp.random.Generator,
    B: Optional[int] = None,
    t_steps: Optional[int] = None,
    word_chunk_steps: int = 20,
) -> jax.Array:
    """Stack `[sentences, words, reversed, white-noise]` as `(4 * B, T, F)` on exact 32-dim A1 interface."""
    n_avail, T_full, F = sp_epochs.shape
    if B is None:
        sel = sp_epochs.astype(onp.float32)
    else:
        idx = rng.integers(0, n_avail, size=(B,))
        sel = sp_epochs[idx].astype(onp.float32)
    B_use = sel.shape[0]
    if t_steps is not None and t_steps < T_full:
        starts = rng.integers(0, T_full - t_steps + 1, size=(B_use,))
        sel = onp.stack([sel[i, st : st + t_steps] for i, st in enumerate(starts)], axis=0)
    T = sel.shape[1]

    stim_sent = sel.copy()
    stim_word = sel.copy()
    n_c = max(1, T // word_chunk_steps)
    t_use = n_c * word_chunk_steps
    # Permute ALL channels (acoustic + semantic) together per 500 ms chunk so audio & semantics stay coherent.
    chunks = stim_word[:, :t_use, :].reshape(B_use * n_c, word_chunk_steps, F)
    perm = rng.permutation(chunks.shape[0])
    stim_word[:, :t_use, :] = chunks[perm].reshape(B_use, t_use, F)

    # Time-reverse ALL channels (no hard-zeroing of ch 16..31 energy/presence shortcut!).
    stim_rev = sel[:, ::-1, :].copy()

    # Variance-matched white noise across ALL F channels (same per-channel mean & std as sel).
    ch_mean = onp.mean(sel, axis=(0, 1), keepdims=True)
    ch_std = onp.std(sel, axis=(0, 1), keepdims=True) + 1e-6
    stim_wn = (ch_mean + rng.normal(0.0, 1.0, size=(B_use, T, F)) * ch_std).astype(onp.float32)

    return jnp.asarray(onp.concatenate([stim_sent, stim_word, stim_rev, stim_wn], axis=0), dtype=jnp.float32)


# =============================================================================
# P3: ds000030 Task-Switch (UCLA LA5c)
# =============================================================================

def sample_ds000030_taskswitch_batch(
    rng: onp.random.Generator,
    B: int,
    dm: int,
    n_regions: int = 100,
    p_switch: float = 0.40,
):
    """Dynamic trial-by-trial COLOR vs SHAPE rule switching on bivalent `{red,green} x {circle,triangle}`."""
    colors, shapes = _base_color_shape_banks(dm)
    rule_ts_block = _rule_vec(dm, 24, amp=0.8)  # ch 40..41
    cue_color = _rule_vec(dm, 26, amp=2.0)      # ch 38..39
    cue_shape = _rule_vec(dm, 28, amp=2.0)      # ch 36..37

    ext = onp.zeros((T_SEQ_SW, B, n_regions, dm), dtype=onp.float32)
    lbl = onp.zeros((B, N_TRIALS_SW), dtype=onp.float32)
    alt_lbl = onp.zeros((B, N_TRIALS_SW), dtype=onp.float32)
    is_sw = onp.zeros((B, N_TRIALS_SW), dtype=onp.float32)
    is_incong = onp.zeros((B, N_TRIALS_SW), dtype=onp.float32)
    is_long_csi = onp.zeros((B, N_TRIALS_SW), dtype=onp.float32)

    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    pfc = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]

    for b in range(B):
        for p in pfc:
            ext[:, b, p, :] += rule_ts_block[None, :]
        cur_rule = int(rng.integers(0, 2))
        for j in range(N_TRIALS_SW):
            t0 = T_CUE_SW + j * T_TRIAL_SW
            if j > 0 and rng.random() < p_switch:
                cur_rule = 1 - cur_rule
                is_sw[b, j] = 1.0
            long_csi = rng.random() < 0.50
            is_long_csi[b, j] = 1.0 if long_csi else 0.0

            c_idx = int(rng.integers(0, 2))
            s_idx = int(rng.integers(0, 2))
            r_color = 1.0 if c_idx == 0 else 0.0
            r_shape = 1.0 if s_idx == 0 else 0.0
            lbl[b, j] = r_color if cur_rule == 0 else r_shape
            alt_lbl[b, j] = r_shape if cur_rule == 0 else r_color
            is_incong[b, j] = 1.0 if (c_idx != s_idx) else 0.0

            cue_vec = cue_color if cur_rule == 0 else cue_shape
            # Equal-duration 2-step cue strictly BEFORE stimulus onset (t0 + 6):
            # long_csi: cue [t0..t0+2] + 4-step blank CSI delay; short_csi: cue [t0+3..t0+5] + 1-step blank gap.
            t_cue_start = t0 if long_csi else (t0 + 3)
            for p in pfc:
                ext[t_cue_start : t_cue_start + 2, b, p, :] += cue_vec[None, :]

            v1_drive = colors[c_idx] + shapes[s_idx]
            for vn in v1:
                ext[t0 + 6 : t0 + 6 + T_ON_SW, b, vn, :] += v1_drive[None, :]

    return (
        jnp.asarray(ext), jnp.asarray(lbl), jnp.asarray(is_sw),
        jnp.asarray(is_incong), jnp.asarray(is_long_csi), jnp.asarray(alt_lbl),
    )


# =============================================================================
# P4: ds001715 DTS Bimodal Perceptual Evidence Accumulation
# =============================================================================

def sample_ds001715_dts_batch(
    rng: onp.random.Generator,
    B: int,
    dm: int,
    n_regions: int = 100,
    noise_std: float = 0.85,
):
    """Bimodal noisy Motion/Color coherence evidence accumulation + blockwise [MotionReward, ColorReward]."""
    ext = onp.zeros((T_SEQ_DTS, B, n_regions, dm), dtype=onp.float32)
    lbl_right = onp.zeros((B, N_TRIALS_DTS), dtype=onp.float32)
    valid_mask = onp.zeros((B, N_TRIALS_DTS), dtype=onp.float32)
    abs_coh_rel = onp.zeros((B, N_TRIALS_DTS), dtype=onp.float32)
    is_incong = onp.zeros((B, N_TRIALS_DTS), dtype=onp.float32)
    is_diff_rew = onp.zeros((B, N_TRIALS_DTS), dtype=onp.float32)
    cond_id = onp.zeros((B,), dtype=onp.int32)
    mc_arr = onp.zeros((B, N_TRIALS_DTS), dtype=onp.float32)
    cc_arr = onp.zeros((B, N_TRIALS_DTS), dtype=onp.float32)

    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    pfc = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]
    coh_vals = onp.array([-4, -3, -2, -1, 1, 2, 3, 4], dtype=onp.float32)
    rew_table = ((0.15, 0.15), (0.20, 0.10), (0.10, 0.20))

    c_mr = min(10, dm - 1)
    c_ml = min(11, dm - 1)
    c_cr = min(12, dm - 1)
    c_cl = min(13, dm - 1)
    rule_dts = _rule_vec(dm, 20, amp=1.8)  # ch 44..45
    c_rew_m = max(2, min(dm - 2, dm - 22)) # ch 42
    c_rew_c = min(c_rew_m + 1, dm - 1)     # ch 43

    for b in range(B):
        cid = b % 3
        cond_id[b] = cid
        mr, cr = rew_table[cid]
        is_diff_rew[b, :] = 0.0 if cid == 0 else 1.0

        for p in pfc:
            ext[:, b, p, :] += rule_dts[None, :]
            ext[:, b, p, c_rew_m] += float((mr / 0.20) * 1.8)
            ext[:, b, p, c_rew_c] += float((cr / 0.20) * 1.8)

        for j in range(N_TRIALS_DTS):
            t0 = T_CUE_DTS + j * T_TRIAL_DTS
            mc = float(rng.choice(coh_vals))
            cc = float(rng.choice(coh_vals))
            mc_arr[b, j] = mc
            cc_arr[b, j] = cc
            is_incong[b, j] = 1.0 if (onp.sign(mc) != onp.sign(cc)) else 0.0
            ev_r = mr * mc + cr * cc
            # Equal-reward (cid==0) uncertainty tracks |ev_r|/0.15 so max-conflict (mc=+4,cc=-4 -> ev_r=0) has MAX uncertainty!
            abs_coh_rel[b, j] = abs(mc) if cid == 1 else (abs(cc) if cid == 2 else abs(ev_r) / 0.15)
            if abs(ev_r) > 1e-6:
                lbl_right[b, j] = 1.0 if ev_r > 0.0 else 0.0
                valid_mask[b, j] = 1.0
            else:
                lbl_right[b, j] = 0.5
                valid_mask[b, j] = 0.0

            e_m = (mc / 4.0) + rng.normal(0.0, noise_std, size=(T_ON_DTS,)).astype(onp.float32)
            e_c = (cc / 4.0) + rng.normal(0.0, noise_std, size=(T_ON_DTS,)).astype(onp.float32)
            m_r = onp.maximum(0.85 + 0.85 * e_m, 0.0)
            m_l = onp.maximum(0.85 - 0.85 * e_m, 0.0)
            c_r = onp.maximum(0.85 + 0.85 * e_c, 0.0)
            c_l = onp.maximum(0.85 - 0.85 * e_c, 0.0)
            for vn in v1:
                ext[t0 : t0 + T_ON_DTS, b, vn, c_mr] += m_r
                ext[t0 : t0 + T_ON_DTS, b, vn, c_ml] += m_l
                ext[t0 : t0 + T_ON_DTS, b, vn, c_cr] += c_r
                ext[t0 : t0 + T_ON_DTS, b, vn, c_cl] += c_l

    unc_z = -(abs_coh_rel - onp.mean(abs_coh_rel)) / (onp.std(abs_coh_rel) + 1e-6)
    return (
        jnp.asarray(ext), jnp.asarray(lbl_right), jnp.asarray(valid_mask),
        jnp.asarray(unc_z.astype(onp.float32)), jnp.asarray(is_incong),
        jnp.asarray(is_diff_rew), jnp.asarray(cond_id), jnp.asarray(mc_arr), jnp.asarray(cc_arr),
    )


# =============================================================================
# P5: ds000030 BART Risk Escalation (UCLA LA5c)
# =============================================================================

def make_bart_visual_codes(dm: int) -> Tuple[onp.ndarray, onp.ndarray, onp.ndarray, onp.ndarray]:
    colors, _ = _base_color_shape_banks(dm)
    c_active = colors[0].copy()
    c_ctrl = colors[1].copy()

    size_bank = onp.zeros((13, dm), dtype=onp.float32)
    centers = onp.linspace(1.0, 9.0, 6)
    for p in range(1, 13):
        if dm >= 22:
            for k, mu in enumerate(centers):
                size_bank[p, 10 + k] = 1.15 * float(onp.exp(-0.5 * ((p - mu) / 1.45) ** 2))
            rad = min(float(p) / 6.0, 1.5)
            size_bank[p, 16] = 0.65 * rad
            size_bank[p, 17] = 0.65 * (rad ** 1.25)
        else:
            size_bank[p, min(5, dm - 1)] = 0.3 * p

    burst_vec = onp.zeros((dm,), dtype=onp.float32)
    if dm >= 22:
        burst_vec[18:22] = 1.65
    else:
        burst_vec[min(6, dm - 1) : min(9, dm)] = 1.5
    return c_active, c_ctrl, size_bank, burst_vec


def sample_ds000030_bart_batch(
    rng: onp.random.Generator,
    B: int,
    dm: int,
    n_regions: int = 100,
    stop_pump: int = 5,
):
    c_active, c_ctrl, size_bank, burst_vec = make_bart_visual_codes(dm)
    rule_bart = _rule_vec(dm, 16, amp=1.8)  # ch 48..49

    ext = onp.zeros((T_SEQ_OPEN, B, n_regions, dm), dtype=onp.float32)
    lbl_cash = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    dec_mask = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    is_accept = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    is_explode = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    is_cashout = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    pump_val = onp.zeros((B, N_TRIALS), dtype=onp.float32)

    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    pfc = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]

    for b in range(B):
        for p_node in pfc:
            ext[:, b, p_node, :] += rule_bart[None, :]
        if b % 4 == 3:
            for j in range(N_TRIALS):
                t0 = T_CUE + j * T_TRIAL
                v1_drive = c_ctrl + size_bank[min(j + 1, 9)]
                for vn in v1:
                    ext[t0 : t0 + T_ON, b, vn, :] += v1_drive[None, :]
                dec_mask[b, j] = 1.0
                lbl_cash[b, j] = 0.0
        else:
            p_cur = 1
            will_explode = (b % 4 == 0) or ((b % 4 == 2) and (rng.random() < 0.5))
            k_burst = int(rng.integers(2, stop_pump + 1)) if will_explode else 99
            for j in range(N_TRIALS):
                t0 = T_CUE + j * T_TRIAL
                if p_cur == k_burst:
                    for vn in v1:
                        ext[t0 : t0 + T_ON, b, vn, :] += burst_vec[None, :]
                    is_explode[b, j] = 1.0
                    pump_val[b, j] = float(p_cur)
                    p_cur = 1
                    will_explode = rng.random() < 0.40
                    k_burst = int(rng.integers(2, stop_pump + 1)) if will_explode else 99
                elif p_cur >= stop_pump:
                    v1_drive = c_active + size_bank[min(p_cur, 12)]
                    for vn in v1:
                        ext[t0 : t0 + T_ON, b, vn, :] += v1_drive[None, :]
                    dec_mask[b, j] = 1.0
                    lbl_cash[b, j] = 1.0
                    is_cashout[b, j] = 1.0
                    pump_val[b, j] = float(p_cur)
                    p_cur = 1
                    will_explode = rng.random() < 0.40
                    k_burst = int(rng.integers(2, stop_pump + 1)) if will_explode else 99
                else:
                    v1_drive = c_active + size_bank[min(p_cur, 12)]
                    for vn in v1:
                        ext[t0 : t0 + T_ON, b, vn, :] += v1_drive[None, :]
                    dec_mask[b, j] = 1.0
                    lbl_cash[b, j] = 0.0
                    is_accept[b, j] = 1.0
                    pump_val[b, j] = float(p_cur)
                    p_cur += 1

    return (
        jnp.asarray(ext), jnp.asarray(lbl_cash), jnp.asarray(dec_mask),
        jnp.asarray(is_accept), jnp.asarray(is_explode), jnp.asarray(is_cashout), jnp.asarray(pump_val),
    )


# =============================================================================
# P6: ds000212 ASD Theory-of-Mind / Moral Intention
# =============================================================================

def sample_ds000212_tom_batch(rng: onp.random.Generator, B: int, dm: int, n_regions: int = 100):
    rule_212 = _rule_vec(dm, 18, amp=1.8)  # ch 46..47

    ext = onp.zeros((T_SEQ_212, B, n_regions, dm), dtype=onp.float32)
    lbl = onp.zeros((B, N_EP_212), dtype=onp.float32)
    is_belief = onp.zeros((B, N_EP_212), dtype=onp.float32)
    is_acc_harm = onp.zeros((B, N_EP_212), dtype=onp.float32)
    is_int_harm = onp.zeros((B, N_EP_212), dtype=onp.float32)
    is_harm = onp.zeros((B, N_EP_212), dtype=onp.float32)
    is_neutral = onp.zeros((B, N_EP_212), dtype=onp.float32)
    is_conflict = onp.zeros((B, N_EP_212), dtype=onp.float32)
    is_upd_true = onp.zeros((B, N_EP_212), dtype=onp.float32)

    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    pfc = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]

    s_vecs = onp.zeros((2, dm), dtype=onp.float32)
    s_vecs[0, [1, min(2, dm - 1)]] = 1.35
    s_vecs[1, [min(3, dm - 1), min(4, dm - 1)]] = 1.35

    def _tag(ch):
        v = onp.zeros((dm,), dtype=onp.float32)
        v[min(ch, dm - 1)] = 1.35
        return v

    tag_setup, tag_outcome = _tag(5), _tag(6)
    tag_belief, tag_photo = _tag(7), _tag(8)
    tag_unobs, tag_obs = _tag(9), _tag(10)

    core_templates = [
        (0, 1, 0, 1, "acc_harm"),
        (1, 1, 1, 1, "int_harm"),
        (1, 0, 0, 1, "att_harm"),
        (0, 0, 1, 1, "neutral"),
    ]
    # Include ALL unobserved non-change templates (0,0,0,1), (1,1,0,1), (0,0,0,0), (1,1,0,0)
    # so initial belief `s0` is mathematically irreducible (no s0-free boolean shortcut exists!).
    extra_templates = [
        (0, 1, 0, 0, "photo_conf1"),
        (1, 0, 0, 0, "photo_conf0"),
        (0, 0, 0, 1, "unobs_stay0"),
        (1, 1, 0, 1, "unobs_stay1"),
        (0, 0, 0, 0, "photo_unobs0"),
        (1, 1, 0, 0, "photo_unobs1"),
        (0, 1, 1, 1, "upd_true1"),
        (1, 0, 1, 1, "upd_true0"),
        (0, 0, 1, 0, "photo_cong0"),
        (1, 1, 1, 0, "photo_cong1"),
    ]

    for b in range(B):
        for p in pfc:
            ext[:, b, p, :] += rule_212[None, :]
        # 4 core templates + 2 extras (guaranteeing unobserved stay/change balance across batches)
        e_idx = rng.choice(len(extra_templates), size=2, replace=False)
        ep_list = list(core_templates) + [extra_templates[int(e_idx[0])], extra_templates[int(e_idx[1])]]
        order = rng.permutation(N_EP_212)
        for ei, idx_t in enumerate(order):
            s0, out_v, obs, bel_p, kind = ep_list[int(idx_t)]
            t0 = T_CUE + ei * T_EP_212
            v_setup = s_vecs[s0] + tag_setup
            v_out = s_vecs[out_v] + tag_outcome + (tag_obs if obs else tag_unobs)
            v_probe = tag_belief if bel_p else tag_photo

            for vn in v1:
                ext[t0 : t0 + 3, b, vn, :] += v_setup[None, :]
                ext[t0 + 5 : t0 + 8, b, vn, :] += v_out[None, :]
                ext[t0 + 8 : t0 + 11, b, vn, :] += v_probe[None, :]

            belief_state = out_v if obs else s0
            lbl[b, ei] = float(belief_state if bel_p else out_v)
            is_belief[b, ei] = float(bel_p)
            if kind == "acc_harm":
                is_acc_harm[b, ei] = 1.0
                is_harm[b, ei] = 1.0
            elif kind == "int_harm":
                is_int_harm[b, ei] = 1.0
                is_harm[b, ei] = 1.0
            elif kind == "neutral":
                is_neutral[b, ei] = 1.0
            if (not obs) and (s0 != out_v):
                is_conflict[b, ei] = 1.0
            if obs and (s0 != out_v) and bel_p:
                is_upd_true[b, ei] = 1.0

    return (
        jnp.asarray(ext), jnp.asarray(lbl), jnp.asarray(is_belief),
        jnp.asarray(is_acc_harm), jnp.asarray(is_int_harm), jnp.asarray(is_harm),
        jnp.asarray(is_neutral), jnp.asarray(is_conflict), jnp.asarray(is_upd_true),
    )
