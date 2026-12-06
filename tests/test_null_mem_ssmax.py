"""Tests for the <NULL> memory KV slot (`null_mem_token`) and SSMax adaptive temperature (`ssmax`) (CPU)."""
import dataclasses
import math
import os
import sys

import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.fprm import FPRMAttention, FPRMConfig, SSMAX_INIT, ssmax_scale  # noqa: E402
from models.fprm_mem_halt import FPRMMemHaltActorValue, mem_core  # noqa: E402

CFG = FPRMConfig(d_model=16, num_heads=2, num_layers=1)


def test_ssmax_scale_init_and_monotonic_in_k():
    ssmax_s = jnp.full((2,), SSMAX_INIT)
    # At K = 10, softplus(SSMAX_INIT) * ln(10) == 1.0
    m10 = jnp.ones((1, 1, 1, 10), bool)
    assert jnp.allclose(ssmax_scale(ssmax_s, m10), 1.0, atol=1e-5)

    # Larger valid key count K yields strictly larger inverse temperature
    m4 = jnp.concatenate([jnp.ones((1, 1, 1, 4), bool), jnp.zeros((1, 1, 1, 16), bool)], axis=-1)
    m20 = jnp.ones((1, 1, 1, 20), bool)
    s4 = ssmax_scale(ssmax_s, m4)
    s20 = ssmax_scale(ssmax_s, m20)
    assert bool(jnp.all(s20 > s4))
    assert jnp.allclose(s20 / s4, math.log(20.0) / math.log(4.0), atol=1e-5)

    # K < 2 is clamped to 2 (so log(K) >= ln(2) > 0, never 0 or -inf)
    m0 = jnp.zeros((1, 1, 1, 5), bool)
    assert bool(jnp.all(ssmax_scale(ssmax_s, m0) > 0.0))


def test_fprm_attention_ssmax_matches_manual_scaling():
    cfg = dataclasses.replace(CFG, ssmax=True)
    x = jax.random.normal(jax.random.PRNGKey(1), (2, 10, cfg.d_model))
    mask = jnp.ones((2, 10), bool)
    attn_base = FPRMAttention(CFG)
    attn_ss = FPRMAttention(cfg)
    p_base = attn_base.init(jax.random.PRNGKey(0), x, mask)['params']
    p_ss = attn_ss.init(jax.random.PRNGKey(0), x, mask)['params']
    assert 'ssmax_s' in p_ss and p_ss['ssmax_s'].shape == (cfg.num_heads,)
    # At K = 10 and SSMAX_INIT, SSMax scale is exactly 1.0, so output matches baseline
    out_base = attn_base.apply({'params': p_base}, x, mask)
    out_ss = attn_ss.apply({'params': p_ss}, x, mask)
    assert jnp.allclose(out_base, out_ss, atol=1e-5)

    # At K = 20 (different from K_ref = 10), SSMax output diverges from baseline
    x20 = jax.random.normal(jax.random.PRNGKey(2), (2, 20, cfg.d_model))
    mask20 = jnp.ones((2, 20), bool)
    assert not jnp.allclose(
        attn_base.apply({'params': p_base}, x20, mask20),
        attn_ss.apply({'params': p_ss}, x20, mask20),
        atol=1e-4,
    )


def test_null_mem_zero_value_drives_attention_to_zero():
    """When k_null dominates all other keys, fixed v_null = 0 drives the attention output to 0."""
    B, P, N, H = 2, 4, 6, CFG.d_model
    nh, hd = CFG.num_heads, H // CFG.num_heads
    net = FPRMMemHaltActorValue(m=2, n=2, config=CFG, max_think_iters=3, null_mem_token=True)
    x_obs = jax.random.normal(jax.random.PRNGKey(0), (B, 2 * P))
    params = net.init(jax.random.PRNGKey(1), x_obs)['params']
    assert 'null_k' in params and params['null_k'].shape == (CFG.num_layers, nh, hd)

    core_p = params['core']
    z = jax.random.normal(jax.random.PRNGKey(2), (B, N, H))
    x = jax.random.normal(jax.random.PRNGKey(3), (B, N, H))

    # Build a memory slot 0 whose key is strongly aligned with all queries and whose value is exact 0.
    # Compare mem_core output against a core with zero attention output (h_no_attn = a1*h0 + b1*mlp(rms(a1*h0))).
    from models.fprm import rms_norm
    from models.fprm_mem_halt import _mlp, _qkv, _residual_scales

    a1, b1, a2, b2 = _residual_scales(core_p, CFG)
    h0 = a2 * z + b2 * x
    q, _, _ = _qkv(core_p['block_0']['self_attn'], rms_norm(h0, CFG.rms_norm_eps), CFG)  # [B, N, nh, hd]
    # Make all queries identical so one k_null aligns with every token cleanly
    z_const = jnp.broadcast_to(z[:, :1], (B, N, H))
    x_const = jnp.broadcast_to(x[:, :1], (B, N, H))
    h0_c = a2 * z_const + b2 * x_const
    q_c, _, _ = _qkv(core_p['block_0']['self_attn'], rms_norm(h0_c, CFG.rms_norm_eps), CFG)
    k_dom = (1000.0 * q_c[:, 0])  # [B, nh, hd], huge positive dot product with every query
    mem_k = jnp.zeros((1, B, 2, nh, hd)).at[0, :, 0].set(k_dom)
    mem_v = jnp.zeros((1, B, 2, nh, hd))  # v_null = 0
    mem_valid = jnp.array([True, False])

    h_out, _ = mem_core(core_p, z_const, x_const, mem_k, mem_v, mem_valid, (2, 2), P, CFG)
    # Expected when attention output == 0: h1 = a1 * h0_c, h2 = a1 * h1 + b1 * mlp(rms(h1))
    h1 = a1 * h0_c
    h_expected = a1 * h1 + b1 * _mlp(core_p['block_0']['mlp'], rms_norm(h1, CFG.rms_norm_eps), CFG)
    assert jnp.allclose(h_out, h_expected, atol=1e-4)


def test_null_mem_runs_for_t1_and_t4_and_changes_output():
    x = jax.random.normal(jax.random.PRNGKey(1), (2, 18))
    for T in (1, 4):
        outs = []
        for null_tok in (False, True):
            net = FPRMMemHaltActorValue(m=3, n=3, config=CFG, max_think_iters=T, null_mem_token=null_tok)
            params = net.init(jax.random.PRNGKey(0), x)['params']
            assert ('null_k' in params) == null_tok
            dist, val = net.apply({'params': params}, x)
            assert bool(jnp.all(jnp.isfinite(dist.logits))) and bool(jnp.all(jnp.isfinite(val)))
            outs.append(dist.logits)
        assert not jnp.allclose(outs[0], outs[1], atol=1e-6)


def test_combined_null_mem_ssmax_xsa_rope_cell_mask_grads_finite():
    cfg = dataclasses.replace(CFG, ssmax=True, xsa=True)
    m, n, C = 3, 3, 3  # last channel = valid_mask
    net = FPRMMemHaltActorValue(
        m=m, n=n, config=cfg, max_think_iters=4, min_think_iters=1,
        obs_channels=C, cell_rope=True, has_cell_mask=True, null_mem_token=True,
    )
    key = jax.random.PRNGKey(42)
    x = jax.random.normal(key, (2, m * n, C))
    # Mask out the last 2 cells on example 0 and last 4 cells on example 1 so K differs per example
    mask_ch = jnp.ones((2, m * n))
    mask_ch = mask_ch.at[0, -2:].set(0.0).at[1, -4:].set(0.0)
    x = x.at[:, :, -1].set(mask_ch).reshape(2, -1)

    params = net.init(jax.random.PRNGKey(0), x)['params']
    assert 'null_k' in params
    assert 'ssmax_s' in params['core']['block_0']['self_attn']

    def loss_fn(p):
        dist, val = net.apply({'params': p}, x)
        return jnp.mean(dist.logits ** 2) + jnp.mean(val ** 2)

    loss, grads = jax.value_and_grad(loss_fn)(params)
    assert bool(jnp.isfinite(loss))
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads))
    # Both new parameters receive non-zero gradient signal
    assert float(jnp.linalg.norm(grads['null_k'])) > 0.0
    assert float(jnp.linalg.norm(grads['core']['block_0']['self_attn']['ssmax_s'])) > 0.0
