"""CPU and GPU pytest-benchmark suite for vbjax.multitask_ct_mhsa."""

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

from vbjax.multitask_ct_mhsa import (
    MultiTaskCTMHSAHyperparameters,
    accumulated_chunk_bptt,
    collect_chunk_carries,
    init_multitask_ct_mhsa,
    make_zero_state,
    multitask_step,
    normalize_connectome,
    rollout_multitask,
    rollout_parallel_chunks,
)

try:
    import pytest_benchmark
except ImportError:
    pytest_benchmark = None


def _make_synthetic_anatomy(n_regions: int, seed: int = 0):
    rng = onp.random.default_rng(seed)
    c_raw = rng.uniform(0.0, 1.0, size=(n_regions, n_regions)).astype(onp.float32)
    c_anat = normalize_connectome(c_raw, log_transform=True)
    # Max tract length 420 mm at dt=25 ms, v_c=7.5 m/s -> max floor lag = 2 -> L_max = 3
    lengths = rng.uniform(0.0, 400.0, size=(n_regions, n_regions)).astype(onp.float32)
    lengths = 0.5 * (lengths + lengths.T) * (1.0 - onp.eye(n_regions, dtype=onp.float32))
    lengths[0, 1] = lengths[1, 0] = 420.0
    return c_anat, jnp.asarray(lengths, dtype=jnp.float32)


def _bench_rounds() -> int:
    return 20 if jax.default_backend() == "gpu" else 3


@pytest.mark.skipif(pytest_benchmark is None, reason="pytest_benchmark not available")
@pytest.mark.benchmark(group="multitask_micro_step")
@pytest.mark.parametrize("n_regions", [76, 150])
def test_bench_micro_step(benchmark, n_regions: int):
    b, h, dk, dm = 16, 4, 16, 32
    c_anat, lengths = _make_synthetic_anatomy(n_regions, seed=n_regions)
    hp = MultiTaskCTMHSAHyperparameters(n_regions=n_regions, n_heads=h, d_k=dk, d_model=dm)
    params, static, max_lag = init_multitask_ct_mhsa(hp, jax.random.PRNGKey(0), c_anat, lengths)
    assert max_lag == 3
    st = make_zero_state(b, hp, max_lag)
    ext = jax.random.normal(jax.random.PRNGKey(1), (b, n_regions, dm)) * 0.4

    step_jit = jax.jit(lambda p, s, u: multitask_step(p, static, s, u, hp))
    out_w = step_jit(params, st, ext)
    jax.block_until_ready(out_w)

    def run():
        res = step_jit(params, st, ext)
        return jax.block_until_ready(res)

    benchmark.extra_info.update(
        backend=jax.default_backend(),
        device=str(jax.devices()[0]),
        n_regions=n_regions,
        batch_size=b,
        max_lag=max_lag,
        simulated_steps=1,
    )
    benchmark.pedantic(run, rounds=_bench_rounds(), iterations=1, warmup_rounds=1)


@pytest.mark.skipif(pytest_benchmark is None, reason="pytest_benchmark not available")
@pytest.mark.benchmark(group="multitask_forward_4000steps")
@pytest.mark.parametrize("mode", ["serial_1x4000", "parallel_16x250"])
def test_bench_serial_vs_parallel_forward(benchmark, mode: str):
    n_regions, h, dk, dm = 150, 4, 16, 32
    k_chunks, t_chunk = 16, 250
    t_total = k_chunks * t_chunk  # 4000 steps = 100.0 s at dt = 25 ms
    c_anat, lengths = _make_synthetic_anatomy(n_regions, seed=150)
    hp = MultiTaskCTMHSAHyperparameters(n_regions=n_regions, n_heads=h, d_k=dk, d_model=dm)
    params, static, max_lag = init_multitask_ct_mhsa(hp, jax.random.PRNGKey(2), c_anat, lengths)
    ext_flat = jax.random.normal(jax.random.PRNGKey(3), (t_total, 1, n_regions, dm)) * 0.3

    if mode == "serial_1x4000":
        st0 = make_zero_state(1, hp, max_lag)
        run_jit = jax.jit(
            lambda p, s, u: rollout_multitask(p, static, s, u, hp, use_checkpoint=False)
        )
        jax.block_until_ready(run_jit(params, st0, ext_flat))

        def run():
            return jax.block_until_ready(run_jit(params, st0, ext_flat))
    else:
        ext_chunks = ext_flat[:, 0].reshape(k_chunks, t_chunk, n_regions, dm)
        st0_1 = make_zero_state(1, hp, max_lag)
        collect_jit = jax.jit(lambda p, s, ec: collect_chunk_carries(p, static, s, ec, hp))
        carry_bank, _ = collect_jit(params, st0_1, ext_chunks)
        jax.block_until_ready(carry_bank)
        run_jit = jax.jit(
            lambda p, cb, ec: rollout_parallel_chunks(p, static, cb, ec, hp, use_checkpoint=False)
        )
        jax.block_until_ready(run_jit(params, carry_bank, ext_chunks))

        def run():
            return jax.block_until_ready(run_jit(params, carry_bank, ext_chunks))

    benchmark.extra_info.update(
        backend=jax.default_backend(),
        device=str(jax.devices()[0]),
        mode=mode,
        n_regions=n_regions,
        simulated_steps=t_total,
        story_seconds=t_total * hp.dt_ms / 1000.0,
    )
    benchmark.pedantic(run, rounds=_bench_rounds(), iterations=1, warmup_rounds=1)


@pytest.mark.skipif(pytest_benchmark is None, reason="pytest_benchmark not available")
@pytest.mark.benchmark(group="multitask_bptt_grad")
def test_bench_multitask_bptt_grad(benchmark):
    n_regions, b, t_steps, h, dk, dm = 76, 16, 128, 4, 16, 32
    c_anat, lengths = _make_synthetic_anatomy(n_regions, seed=76)
    hp = MultiTaskCTMHSAHyperparameters(n_regions=n_regions, n_heads=h, d_k=dk, d_model=dm)
    params, static, max_lag = init_multitask_ct_mhsa(hp, jax.random.PRNGKey(4), c_anat, lengths)
    st0 = make_zero_state(b, hp, max_lag)
    ext = jax.random.normal(jax.random.PRNGKey(5), (t_steps, b, n_regions, dm)) * 0.4
    targets = jnp.ones((b,), dtype=jnp.float32) * 0.5

    @jax.jit
    def grad_step(p, s0, u_seq, tgt):
        def _loss(prm):
            _, diag = rollout_multitask(prm, static, s0, u_seq, hp, use_checkpoint=True)
            m1_resp = jnp.mean(diag.y[-16:, :, 0, 0], axis=0)
            logits = prm.readout_scale * m1_resp + prm.readout_bias
            return jnp.mean((jax.nn.sigmoid(logits) - tgt) ** 2)

        return jax.value_and_grad(_loss)(p)

    jax.block_until_ready(grad_step(params, st0, ext, targets))

    def run():
        return jax.block_until_ready(grad_step(params, st0, ext, targets))

    benchmark.extra_info.update(
        backend=jax.default_backend(),
        device=str(jax.devices()[0]),
        n_regions=n_regions,
        batch_size=b,
        simulated_steps=t_steps,
    )
    benchmark.pedantic(run, rounds=_bench_rounds(), iterations=1, warmup_rounds=1)


@pytest.mark.skipif(pytest_benchmark is None, reason="pytest_benchmark not available")
@pytest.mark.benchmark(group="seeg_story_chunked_bptt")
@pytest.mark.parametrize("checkpoint_block", [0, 25])
def test_bench_destrieux150_seeg_chunked_bptt(benchmark, checkpoint_block: int):
    n_regions, n_ch, h, dk, dm = 150, 104, 4, 16, 32
    k_chunks, t_chunk = 16, 250
    t_total = k_chunks * t_chunk  # 4000 steps = 100.0 s (scales linearly to 575 s @ K=46)
    c_anat, lengths = _make_synthetic_anatomy(n_regions, seed=151)
    hp = MultiTaskCTMHSAHyperparameters(n_regions=n_regions, n_heads=h, d_k=dk, d_model=dm)
    params, static, max_lag = init_multitask_ct_mhsa(hp, jax.random.PRNGKey(6), c_anat, lengths)

    rng = onp.random.default_rng(152)
    g_seeg = jnp.asarray(rng.normal(0.0, 0.15, size=(n_ch, n_regions)), dtype=jnp.float32)
    ext_chunks = jax.random.normal(jax.random.PRNGKey(7), (k_chunks, t_chunk, n_regions, dm)) * 0.3
    st0 = make_zero_state(1, hp, max_lag)
    collect_jit = jax.jit(lambda p, s, ec: collect_chunk_carries(p, static, s, ec, hp))
    carry_bank, y_exact = collect_jit(params, st0, ext_chunks)
    target_seeg = jax.block_until_ready((y_exact[..., 0] @ g_seeg.T) * 1.05)

    @jax.jit
    def seeg_grad_step(p, cb, ec, tgt):
        def _loss(prm):
            _, y_pred, hga_pred = rollout_parallel_chunks(
                prm,
                static,
                cb,
                ec,
                hp,
                use_checkpoint=True,
                checkpoint_block=checkpoint_block,
            )
            seeg_pred = (y_pred[..., 0] + 0.2 * hga_pred) @ g_seeg.T
            return jnp.mean((seeg_pred - tgt) ** 2)

        return jax.value_and_grad(_loss)(p)

    jax.block_until_ready(seeg_grad_step(params, carry_bank, ext_chunks, target_seeg))

    def run():
        return jax.block_until_ready(seeg_grad_step(params, carry_bank, ext_chunks, target_seeg))

    benchmark.extra_info.update(
        backend=jax.default_backend(),
        device=str(jax.devices()[0]),
        n_regions=n_regions,
        n_seeg_channels=n_ch,
        k_chunks=k_chunks,
        t_chunk=t_chunk,
        checkpoint_block=checkpoint_block,
        simulated_steps=t_total,
        story_seconds=t_total * hp.dt_ms / 1000.0,
    )
    benchmark.pedantic(run, rounds=_bench_rounds(), iterations=1, warmup_rounds=1)


@pytest.mark.skipif(pytest_benchmark is None, reason="pytest_benchmark not available")
@pytest.mark.skipif(
    jax.default_backend() != "gpu", reason="575 s full story BPTT benchmark is GPU-only"
)
@pytest.mark.benchmark(group="seeg_story_575s_full_bptt")
@pytest.mark.parametrize("mode", ["nested_46x500_blk25", "microbatch_2x23x500_blk25"])
def test_bench_destrieux150_seeg_575s_full_bptt(benchmark, mode: str):
    n_regions, n_ch, h, dk, dm = 150, 104, 4, 16, 32
    k_chunks, t_chunk, blk = 46, 500, 25
    t_total = k_chunks * t_chunk  # 23,000 steps = 575.0 s at dt = 25 ms
    c_anat, lengths = _make_synthetic_anatomy(n_regions, seed=153)
    hp = MultiTaskCTMHSAHyperparameters(n_regions=n_regions, n_heads=h, d_k=dk, d_model=dm)
    params, static, max_lag = init_multitask_ct_mhsa(hp, jax.random.PRNGKey(8), c_anat, lengths)

    rng = onp.random.default_rng(154)
    g_seeg = jnp.asarray(rng.normal(0.0, 0.15, size=(n_ch, n_regions)), dtype=jnp.float32)
    ext_chunks = jax.random.normal(jax.random.PRNGKey(9), (k_chunks, t_chunk, n_regions, dm)) * 0.3
    st0 = make_zero_state(1, hp, max_lag)
    collect_jit = jax.jit(lambda p, s, ec: collect_chunk_carries(p, static, s, ec, hp))
    carry_bank, y_exact = collect_jit(params, st0, ext_chunks)
    target_chunks = jax.block_until_ready(
        ((y_exact[..., 0] @ g_seeg.T) * 1.05).reshape(k_chunks, t_chunk, n_ch)
    )

    def _chunk_loss(prm, cb, ec, tc):
        _, y_pred, hga_pred = rollout_parallel_chunks(
            prm, static, cb, ec, hp, use_checkpoint=True, checkpoint_block=blk
        )
        seeg_pred = (y_pred[..., 0] + 0.2 * hga_pred) @ g_seeg.T
        return jnp.mean((seeg_pred - tc.reshape(-1, n_ch)) ** 2)

    if mode == "nested_46x500_blk25":
        step_jit = jax.jit(
            lambda p, cb, ec, tc: jax.value_and_grad(_chunk_loss)(p, cb, ec, tc)
        )
    else:
        step_jit = jax.jit(
            lambda p, cb, ec, tc: accumulated_chunk_bptt(
                _chunk_loss, p, cb, ec, tc, microbatch_size=23
            )
        )

    jax.block_until_ready(step_jit(params, carry_bank, ext_chunks, target_chunks))

    def run():
        return jax.block_until_ready(step_jit(params, carry_bank, ext_chunks, target_chunks))

    benchmark.extra_info.update(
        backend=jax.default_backend(),
        device=str(jax.devices()[0]),
        mode=mode,
        n_regions=n_regions,
        n_seeg_channels=n_ch,
        k_chunks=k_chunks,
        t_chunk=t_chunk,
        checkpoint_block=blk,
        simulated_steps=t_total,
        story_seconds=t_total * hp.dt_ms / 1000.0,
    )
    benchmark.pedantic(run, rounds=10, iterations=1, warmup_rounds=1)
