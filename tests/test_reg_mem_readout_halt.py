"""Unit tests for models/reg_mem_readout_halt.py (RegMemReadoutHaltActorValue)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from models.fprm import FPRMConfig
from models.reg_mem_readout_halt import RegMemReadoutHaltActorValue, _readout_pool
from ppo import Args, elliptical_cov_inv, init_elliptical_cov, make_optimizer, muon_labels, update_elliptical_cov


def _make_cfg(d_model=32, num_heads=4, num_layers=1, ssmax=True, xsa=True, residual_scaling=False):
    return FPRMConfig(
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        expansion=2.0,
        mlp_round_to=32,
        ssmax=ssmax,
        xsa=xsa,
        residual_scaling=residual_scaling,
        compute_dtype='float32',
    )


def _dummy_obs(B=4, m=5, n=5, obs_channels=4):
    key = jax.random.PRNGKey(0)
    x = jax.random.normal(key, (B, m * n * obs_channels))
    # Set valid cell mask channel (last channel per cell) to 1.0
    x = x.reshape(B, m * n, obs_channels).at[:, :, -1].set(1.0).reshape(B, -1)
    return x


@pytest.mark.parametrize("strat_type_dim,strat_v2t", [(0, True), (16, False), (16, True)])
@pytest.mark.parametrize("halting,halt_q_policy", [(False, False), (True, False), (True, True)])
def test_forward_backward_finite(strat_type_dim, strat_v2t, halting, halt_q_policy):
    cfg = _make_cfg(d_model=32, num_heads=4, num_layers=1)
    net = RegMemReadoutHaltActorValue(
        m=5, n=5, config=cfg, num_registers=4, max_think_iters=4, value_iters=1,
        obs_channels=4, has_cell_mask=True, cell_rope=True, null_mem_token=True,
        reg_state_gate=True, strat_type_dim=strat_type_dim, strat_v2t=strat_v2t,
        halting=halting, halt_criterion='sigmoid',
        halt_q_head=halt_q_policy, halt_q_policy=halt_q_policy, halt_soft_tau=5e-3,
    )
    x = _dummy_obs(B=3)
    params = net.init(jax.random.PRNGKey(1), x=x)

    def loss_fn(p):
        (dist, val), inter = net.apply(
            p, x, halt_key=jax.random.PRNGKey(2) if halting else None, mutable=['intermediates'],
        )
        loss = jnp.mean(dist.logits ** 2) + jnp.mean(val ** 2)
        if halt_q_policy:
            loss = loss + jnp.mean(inter['intermediates']['halt_q_t'][0] ** 2)
        return loss, inter

    (loss, inter), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
    assert jnp.isfinite(loss)
    for leaf in jax.tree_util.tree_leaves(grads):
        assert jnp.all(jnp.isfinite(leaf))

    assert inter['intermediates']['readout_attn_ent_t'][0].shape == (4,)
    assert inter['intermediates']['readout_curr_mass_t'][0].shape == (4,)
    assert inter['intermediates']['readout_null_mass_t'][0].shape == (4,)
    assert inter['intermediates']['policy_log_probs_t'][0].shape == (4, 3, 4)


def test_strict_side_channel_decoupling():
    """Perturbing readout_q / readout_o_proj changes policy logits while leaving recurrent
    register trajectories (register_norm_t, latent_residual_t, state_gate_t) bit-for-bit identical."""
    cfg = _make_cfg(d_model=32, num_heads=4, num_layers=1)
    net = RegMemReadoutHaltActorValue(
        m=5, n=5, config=cfg, num_registers=4, max_think_iters=4, value_iters=1,
        obs_channels=4, has_cell_mask=True, cell_rope=True, null_mem_token=True,
        reg_state_gate=True, strat_type_dim=16, strat_v2t=False, halting=False,
    )
    x = _dummy_obs(B=3)
    params = net.init(jax.random.PRNGKey(7), x=x)
    (dist1, _), inter1 = net.apply(params, x, mutable=['intermediates'])

    params2 = {
        'params': {
            **params['params'],
            'readout_q_proj': {
                'kernel': params['params']['readout_q_proj']['kernel'] * 2.0 + 0.5,
                'bias': params['params']['readout_q_proj']['bias'] + 1.5,
            },
            'readout_o_t_proj': {'kernel': params['params']['readout_o_t_proj']['kernel'] * 2.5},
            'readout_o_v_proj': {'kernel': params['params']['readout_o_v_proj']['kernel'] * 0.4},
        }
    }
    (dist2, _), inter2 = net.apply(params2, x, mutable=['intermediates'])

    # Policy logits must change
    assert float(jnp.max(jnp.abs(dist1.logits - dist2.logits))) > 1e-4
    # Recurrent register state diagnostics must be bit-for-bit identical
    for k in ('register_norm_t', 'latent_residual_t', 'state_gate_t', 'state_gate_sub_t'):
        np.testing.assert_array_equal(
            np.asarray(inter1['intermediates'][k][0]),
            np.asarray(inter2['intermediates'][k][0]),
        )


def test_strat_value_to_type_isolation_in_readout():
    """With strat_type_dim > 0, changing Value slices of x_next and mem_v must not alter
    readout attention weights r_probs or the Type subspace output h_ro[..., :d_T], while
    changing Type slices of x_next DOES change r_probs (state-conditioned query)."""
    cfg = _make_cfg(d_model=32, num_heads=4, num_layers=1, ssmax=True)
    d_T = 16
    nh = 4
    hd_t, hd_v = d_T // nh, (32 - d_T) // nh
    B, N, S = 2, 4, 9
    key = jax.random.PRNGKey(11)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    params = {
        'readout_q_proj': {
            'kernel': jax.random.normal(k1, (d_T, d_T)) * 0.25,
            'bias': jnp.zeros((d_T,)),
        },
        'readout_ssmax_s': jnp.zeros((nh,)),
        'readout_o_t_proj': {'kernel': jax.random.normal(k2, (d_T, d_T)) * 0.2},
        'readout_o_v_proj': {'kernel': jax.random.normal(k3, (32 - d_T, 32 - d_T)) * 0.2},
    }
    x_next = jax.random.normal(k6, (B, N, 32))
    mem_k = jax.random.normal(k4, (B, S, nh, hd_t))
    mem_v = jax.random.normal(k5, (B, S, nh, hd_t + hd_v))
    valid = jnp.arange(S) < 5

    h1, p1 = _readout_pool(params, x_next, mem_k, mem_v, valid, cfg, d_T, jnp.float32)
    x_next_v = x_next.at[..., d_T:].set(x_next[..., d_T:] * 5.0 + 3.0)
    mem_v2 = mem_v.at[..., hd_t:].set(mem_v[..., hd_t:] * 5.0 + 3.0)
    h2, p2 = _readout_pool(params, x_next_v, mem_k, mem_v2, valid, cfg, d_T, jnp.float32)

    np.testing.assert_allclose(np.asarray(p1), np.asarray(p2), atol=0.0, rtol=0.0)
    np.testing.assert_allclose(np.asarray(h1[..., :d_T]), np.asarray(h2[..., :d_T]), atol=0.0, rtol=0.0)
    assert float(jnp.max(jnp.abs(h1[..., d_T:] - h2[..., d_T:]))) > 1e-2

    # Changing Type slice of x_next[:, 0] must change r_probs (state conditioning)
    x_next_t = x_next.at[:, 0, :d_T].set(-x_next[:, 0, :d_T])
    _, p3 = _readout_pool(params, x_next_t, mem_k, mem_v, valid, cfg, d_T, jnp.float32)
    assert float(jnp.max(jnp.abs(p1 - p3))) > 1e-3


def test_sql_elliptical_bonus_2H_cov():
    """E3B elliptical bonus with halt_cov of shape [2, 2*H, 2*H] works cleanly on reg_mem_readout."""
    H = 32
    cfg = _make_cfg(d_model=H, num_heads=4, num_layers=1)
    net = RegMemReadoutHaltActorValue(
        m=5, n=5, config=cfg, num_registers=4, max_think_iters=4, value_iters=1,
        obs_channels=4, has_cell_mask=True, null_mem_token=True, reg_state_gate=True,
        halting=True, halt_criterion='sigmoid', halt_q_head=True, halt_q_policy=True,
        halt_soft_tau=1e-4, halt_elliptical_beta=0.03,
    )
    x = _dummy_obs(B=4)
    params = net.init(jax.random.PRNGKey(3), x=x)
    cov = init_elliptical_cov(2 * H, init_halt=0.09, init_cont=0.0)
    cov_inv = elliptical_cov_inv(cov, ridge=1e-2)

    (dist, _), inter = net.apply(
        params, x, halt_key=jax.random.PRNGKey(4), halt_cov_inv=cov_inv, mutable=['intermediates'],
    )
    phi_t = inter['intermediates']['halt_phi_t'][0]
    c = inter['intermediates']['fp_iterations'][0]
    assert phi_t.shape == (4, 4, 2 * H)
    new_cov = update_elliptical_cov(cov, phi_t, c, min_iters=1, ema=0.99)
    assert new_cov.shape == (2, 2 * H, 2 * H)
    assert jnp.all(jnp.isfinite(new_cov))
    assert jnp.all(jnp.isfinite(dist.logits))


def test_muon_and_freeze_optimizer_routing():
    """Muon routes core/**/kernel to muon and readout_* to adam; freeze_except_halt freezes readout_*."""
    cfg = _make_cfg(d_model=32, num_heads=4, num_layers=1)
    net = RegMemReadoutHaltActorValue(
        m=5, n=5, config=cfg, num_registers=4, max_think_iters=4, value_iters=1,
        obs_channels=4, has_cell_mask=True, null_mem_token=True, reg_state_gate=True,
        halting=True, halt_criterion='sigmoid', halt_q_head=True, halt_q_policy=True,
    )
    params = net.init(jax.random.PRNGKey(5), x=_dummy_obs(B=2))
    labels = muon_labels(params)['params']
    assert labels['readout_q_proj']['kernel'] == 'adam'
    assert labels['readout_q_proj']['bias'] == 'adam'
    assert labels['readout_o_proj']['kernel'] == 'adam'
    assert labels['core']['block_0']['self_attn']['qkv_proj']['kernel'] == 'muon'

    args = Args(optimizer='muon', freeze_except_halt=True, architecture='reg_mem_readout')
    tx = make_optimizer(args, params)
    opt_state = tx.init(params)
    fake_grads = jax.tree_util.tree_map(jnp.ones_like, params)
    updates, _ = tx.update(fake_grads, opt_state, params)
    assert float(jnp.max(jnp.abs(updates['params']['readout_q_proj']['kernel']))) == 0.0
    assert float(jnp.max(jnp.abs(updates['params']['readout_q_proj']['bias']))) == 0.0
    assert float(jnp.max(jnp.abs(updates['params']['readout_o_proj']['kernel']))) == 0.0
    assert float(jnp.max(jnp.abs(updates['params']['halt_q_linear']['kernel']))) > 0.0


@pytest.mark.parametrize("strat_type_dim", [0, 16])
def test_analyze_reg_mem_attention_readout(strat_type_dim):
    """analyze_reg_mem_attention infers readout_attn=True, matches RegMemReadoutHaltActorValue
    logits exactly, and computes rollout + gradient saliency cleanly."""
    from exp.analyze_reg_mem_attention import (
        compute_attention_rollout,
        compute_cell_grad_saliency,
        infer_model_spec,
        run_reg_mem_with_attn,
    )

    cfg = _make_cfg(d_model=32, num_heads=4, num_layers=1)
    net = RegMemReadoutHaltActorValue(
        m=5, n=5, config=cfg, num_registers=4, max_think_iters=4, value_iters=1,
        obs_channels=4, has_cell_mask=True, cell_rope=True, null_mem_token=True,
        reg_state_gate=True, strat_type_dim=strat_type_dim, strat_v2t=False, halting=False,
    )
    x = _dummy_obs(B=2)
    params = net.init(jax.random.PRNGKey(21), x=x)
    spec = infer_model_spec(params)
    assert spec['readout_attn'] is True
    assert spec['strat_type_dim'] == strat_type_dim

    (dist, _), inter = net.apply(params, x, mutable=['intermediates'])
    logits_t, sa_t, ca_t, _, ro_t = run_reg_mem_with_attn(
        params, None, x, spec, m=5, n=5, max_think_iters=4,
        cell_rope=True, xsa=True, compute_dtype='float32', return_readout_attn=True,
    )
    np.testing.assert_allclose(np.asarray(logits_t[-1]), np.asarray(inter['intermediates']['logits'][0]), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(jax.nn.log_softmax(logits_t[-1], axis=-1)), np.asarray(dist.logits), atol=1e-5, rtol=1e-5)
    assert ro_t.shape == (4, 2, 4, 1 + 4 * 4)

    rollout = compute_attention_rollout(
        np.asarray(sa_t[:, :, 0]), np.asarray(ca_t[:, :, 0]), params, spec, P=25,
        ro_probs_sample=np.asarray(ro_t[:, 0]),
    )
    assert rollout.shape == (4, 25)
    assert np.all(np.isfinite(rollout))

    sal = compute_cell_grad_saliency(
        params, None, x[:1], spec, m=5, n=5, T=4,
        cell_rope=True, xsa=True, compute_dtype='float32',
    )
    assert sal.shape == (4, 25)
    assert np.all(np.isfinite(sal)) and float(sal.max()) > 0.0


def test_bfloat16_jit_forward_and_grad():
    """Regression test for XLA GPU Triton bf16 M=1 GEMM failure with large batch + STRAT."""
    cfg = FPRMConfig(
        d_model=128, num_heads=4, num_layers=1, expansion=4.0, mlp_round_to=256,
        residual_scaling=False, xsa=True, ssmax=True, compute_dtype='bfloat16',
    )
    net = RegMemReadoutHaltActorValue(
        m=13, n=13, config=cfg, num_registers=8, max_think_iters=2, value_iters=2,
        obs_channels=4, has_cell_mask=True, cell_rope=True, null_mem_token=True,
        reg_state_gate=True, strat_type_dim=64, strat_v2t=False, halting=False,
    )
    x = jnp.ones((64, 13 * 13 * 4), jnp.float32)
    params = net.init(jax.random.PRNGKey(0), x=x[:1])

    @jax.jit
    def step(p, obs):
        def loss_fn(p_):
            (dist, val), _ = net.apply(p_, obs, mutable=['intermediates'])
            return jnp.mean(dist.logits ** 2) + jnp.mean(val ** 2)
        return jax.value_and_grad(loss_fn)(p)

    loss, grads = step(params, x)
    assert jnp.isfinite(loss)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))
