"""Unit tests for `models/reg_mem_split_ca_halt.py` (`--architecture=reg_mem_split_ca`)."""

import jax
import jax.numpy as jnp
import numpy as np

from models.fprm import FPRMConfig
from models.reg_mem_halt import encode_cell_kv
from models.reg_mem_split_ca_halt import (
    RegMemSplitCAHaltActorValue,
    _split_ca_logits,
    reg_mem_split_ca_step,
    rope_1d,
)


def _make_obs(batch=2, m=5, n=5, active_k=3):
    planes = np.zeros((batch, m, n, 4), dtype=np.float32)
    planes[:, :, :, 0] = 1.0
    planes[:, :active_k, :active_k, 0] = 0.0
    planes[:, :active_k, :active_k, 3] = 1.0  # valid_mask
    planes[:, 0, 0, 1] = 1.0  # agent
    planes[:, active_k - 1, active_k - 1, 2] = 1.0  # goal
    return jnp.asarray(planes.reshape(batch, -1))


def test_rope_1d_relative_equivariance():
    key = jax.random.PRNGKey(0)
    k1, k2 = jax.random.split(key)
    q = jax.random.normal(k1, (2, 4, 4, 16), dtype=jnp.float32)
    k = jax.random.normal(k2, (2, 4, 4, 16), dtype=jnp.float32)

    # Identical step -> exact dot product preserved
    dot_0 = jnp.einsum('bqhd,bkhd->bhqk', q, k)
    dot_same = jnp.einsum('bqhd,bkhd->bhqk', rope_1d(q, 5), rope_1d(k, 5))
    np.testing.assert_allclose(dot_same, dot_0, atol=1e-5)

    # Relative shift invariance: (t, s) == (t + d, s + d)
    dot_a = jnp.einsum('bqhd,bkhd->bhqk', rope_1d(q, 3), rope_1d(k, 1))
    dot_b = jnp.einsum('bqhd,bkhd->bhqk', rope_1d(q, 10), rope_1d(k, 8))
    np.testing.assert_allclose(dot_a, dot_b, atol=1e-5)

    # Different lag changes the dot product
    dot_diff = jnp.einsum('bqhd,bkhd->bhqk', rope_1d(q, 4), rope_1d(k, 1))
    assert not np.allclose(dot_a, dot_diff, atol=1e-3)


def test_split_ca_logits_null_and_cell_pass_invariance():
    key = jax.random.PRNGKey(1)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    B, N, nh, hd, P, S = 2, 4, 4, 16, 9, 17  # S = 1 null + 16 mem slots
    cq_cell = jax.random.normal(k1, (B, N, nh, hd))
    cq_mem = jax.random.normal(k2, (B, N, nh, hd))
    cell_k = jax.random.normal(k3, (B, P, nh, hd))
    mem_k = jax.random.normal(k4, (B, S, nh, hd))
    scale = 1.0 / (hd ** 0.5)

    l_t0 = _split_ca_logits(cq_cell, cq_mem, 0, cell_k, mem_k, scale, null_mem_token=True)
    l_t5 = _split_ca_logits(cq_cell, cq_mem, 5, cell_k, mem_k, scale, null_mem_token=True)

    # Cell logits and <NULL> logit must be bit-for-bit invariant across compute passes
    np.testing.assert_allclose(l_t0[..., :P], l_t5[..., :P], atol=1e-6)
    np.testing.assert_allclose(l_t0[..., P:P + 1], l_t5[..., P:P + 1], atol=1e-6)
    # Compute-KV logits must change with step_idx (1-D temporal RoPE)
    assert not np.allclose(l_t0[..., P + 1:], l_t5[..., P + 1:], atol=1e-3)


def test_forward_backward_standard_and_strat_and_muon_routing():
    obs = _make_obs(batch=2, m=5, n=5, active_k=3)
    for strat_d_t, state_gate, moe_e, halting, null_tok in [
        (0, False, 0, False, True),
        (32, False, 0, True, True),
        (32, True, 0, True, True),
        (32, False, 4, False, False),
    ]:
        cfg = FPRMConfig(
            d_model=64, num_heads=4, num_layers=1, expansion=2.0, mlp_round_to=64,
            residual_scaling=False, xsa=True, ssmax=True, compute_dtype='float32',
        )
        net = RegMemSplitCAHaltActorValue(
            m=5, n=5, config=cfg, num_registers=4, max_think_iters=4, min_think_iters=1,
            halting=halting, halt_criterion='sigmoid',
            halt_q_head=halting, halt_q_policy=halting, halt_soft_tau=5e-3,
            value_iters=2, output_dim_1=4, obs_channels=4,
            cell_rope=True, has_cell_mask=True, null_mem_token=null_tok,
            reg_state_gate=state_gate, moe_num_experts=moe_e,
            strat_type_dim=strat_d_t, strat_v2t=False,
        )
        key = jax.random.PRNGKey(42)
        params = net.init(key, obs)

        # Verify expected parameter names & Muon/Adam routing
        b0 = params['params']['core']['block_0']
        assert 'q_cell_proj' in b0['cross_attn']
        assert 'q_mem_proj' in b0['cross_attn']
        assert 'q_proj' not in b0['cross_attn']
        assert b0['reg_id_k'].shape == (4, 4, (strat_d_t if strat_d_t > 0 else 64) // 4)
        assert b0['reg_id_k'].ndim == 3  # 3-D -> routed to Adam under muon_labels
        assert b0['cross_attn']['q_cell_proj']['kernel'].ndim == 2
        assert b0['cross_attn']['q_mem_proj']['kernel'].ndim == 2

        # Forward + intermediates + gradient flow
        def loss_fn(p):
            (dist, val), inter = net.apply(
                p, obs, halt_key=jax.random.PRNGKey(7) if halting else None,
                mutable=['intermediates'],
            )
            logits = inter['intermediates']['logits'][0]
            return jnp.mean(logits ** 2) + jnp.mean(val ** 2), (logits, val, inter)

        (loss, (logits, val, inter)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        assert jnp.isfinite(loss)
        assert logits.shape == (2, 4)
        assert val.shape == (2,)
        assert jnp.all(jnp.isfinite(logits))
        assert jnp.all(jnp.isfinite(val))

        g_b0 = grads['params']['core']['block_0']
        assert float(jnp.linalg.norm(g_b0['cross_attn']['q_cell_proj']['kernel'])) > 0.0
        assert float(jnp.linalg.norm(g_b0['cross_attn']['q_mem_proj']['kernel'])) > 0.0
        assert float(jnp.linalg.norm(g_b0['reg_id_k'])) > 0.0
        if null_tok:
            assert float(jnp.linalg.norm(grads['params']['null_k'])) > 0.0


def test_step_attention_masks_and_reg_id_effect():
    obs = _make_obs(batch=2, m=5, n=5, active_k=3)
    cfg = FPRMConfig(
        d_model=64, num_heads=4, num_layers=1, expansion=2.0, mlp_round_to=64,
        residual_scaling=False, xsa=True, ssmax=True, compute_dtype='float32',
    )
    net = RegMemSplitCAHaltActorValue(
        m=5, n=5, config=cfg, num_registers=4, max_think_iters=4, min_think_iters=1,
        halting=False, value_iters=2, output_dim_1=4, obs_channels=4,
        cell_rope=True, has_cell_mask=True, null_mem_token=True,
        strat_type_dim=32, strat_v2t=False,
    )
    params = net.init(jax.random.PRNGKey(3), obs)
    p = params['params']
    core_p = p['core']

    # Build static cell KV and check masking on pass i=1 (4 written mem slots + 1 null)
    from models.fprm_thinker import tokenize
    cell_feats = tokenize(obs, 5, 5, 4)
    cells = cell_feats @ p['cell_projection']['kernel'] + p['cell_projection']['bias']
    cell_mask = cell_feats[..., -1] > 0.5  # [2, 25]
    cell_k, cell_v = encode_cell_kv(core_p, cells, (5, 5), cfg, rope=True, strat_type_dim=32)

    B, N, H, T = 2, 4, 64, 4
    S = T * N + 1
    mem_k = jnp.zeros((1, B, S, 4, 8), jnp.float32).at[:, :, 0].set(p['null_k'][:, None])
    mem_v = jnp.zeros((1, B, S, 4, 16), jnp.float32)
    reg0 = jnp.broadcast_to(p['reg_init'][None], (B, N, H))

    # Pass 0: write slots 1..4
    x1, (yk0, yv0), (sa0, ca0) = reg_mem_split_ca_step(
        core_p, reg0, reg0, cell_k, cell_v, cell_mask, mem_k, mem_v, jnp.arange(S) < 1, 0, cfg,
        null_mem_token=True, return_attn=True, strat_type_dim=32, strat_v2t=False,
    )
    # Padded cells and unwritten mem slots must have exactly 0 attention mass
    np.testing.assert_allclose(ca0.sum(axis=-1), 1.0, atol=1e-5)
    assert float(ca0[:, :, :, :, :25][:, :, :, :, ~np.asarray(cell_mask[0])].max()) == 0.0
    assert float(ca0[:, :, :, :, 26:].max()) == 0.0

    # Pass 1: attend to cells + null + pass 0 mem slots (1..4)
    mem_k = jax.lax.dynamic_update_slice(mem_k, yk0, (0, 0, 1, 0, 0))
    mem_v = jax.lax.dynamic_update_slice(mem_v, yv0, (0, 0, 1, 0, 0))
    _, _, (_, ca1) = reg_mem_split_ca_step(
        core_p, x1, reg0, cell_k, cell_v, cell_mask, mem_k, mem_v, jnp.arange(S) < 5, 1, cfg,
        null_mem_token=True, return_attn=True, strat_type_dim=32, strat_v2t=False,
    )
    np.testing.assert_allclose(ca1.sum(axis=-1), 1.0, atol=1e-5)
    assert float(ca1[:, :, :, :, 25 + 5:].max()) == 0.0
    assert float(ca1[:, :, :, :, 26:30].sum()) > 0.0
