"""Unit tests for models/reg_mem_halt.py (RegMemHaltActorValue)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from models.fprm import FPRMConfig
from models.reg_mem_halt import RegMemHaltActorValue
from ppo import muon_labels, sac_halt_losses


def _make_maze_obs(key, B=4, m=5, n=5, active_k=3):
    """Random 4-channel maze observation [B, m*n*4] with valid_mask=1 inside [0:k, 0:k]."""
    k1, k2 = jax.random.split(key)
    walls = jax.random.bernoulli(k1, 0.3, (B, m, n)).astype(jnp.float32)
    agent = jnp.zeros((B, m, n), jnp.float32).at[:, 0, 0].set(1.0)
    goal = jnp.zeros((B, m, n), jnp.float32).at[:, active_k - 1, active_k - 1].set(1.0)
    r = jnp.arange(m)[:, None]
    c = jnp.arange(n)[None, :]
    valid = jnp.broadcast_to(((r < active_k) & (c < active_k)).astype(jnp.float32), (B, m, n))
    planes = jnp.stack([walls, agent, goal, valid], axis=-1)
    return planes.reshape(B, m * n * 4)


def _make_model(m=5, n=5, num_layers=1, num_registers=4, max_think_iters=4, halting=True, **kw):
    cfg = FPRMConfig(
        d_model=32, num_heads=4, num_layers=num_layers, expansion=4.0, mlp_round_to=32,
        residual_scaling=True, xsa=True, ssmax=True, compute_dtype='float32',
    )
    defaults = dict(
        m=m, n=n, config=cfg, num_registers=num_registers,
        max_think_iters=max_think_iters, min_think_iters=1, halting=halting,
        halt_criterion='sigmoid', halt_q_head=halting, halt_q_policy=halting,
        halt_q_mlp=halting, halt_soft_tau=5e-3, halt_q_tau_discount=0.9975,
        halt_head_grad=False, value_iters=2, output_dim_1=4, obs_channels=4,
        action_head='readout', cell_pos_embed=False, cell_rope=True,
        has_cell_mask=True, null_mem_token=True, stable_softmax=True,
    )
    defaults.update(kw)
    return RegMemHaltActorValue(**defaults)


@pytest.mark.parametrize('num_layers', [1, 2])
@pytest.mark.parametrize('halting', [False, True])
def test_forward_backward_shapes_and_finiteness(num_layers, halting):
    key = jax.random.PRNGKey(0)
    obs = _make_maze_obs(key, B=4, m=5, n=5, active_k=3)
    model = _make_model(num_layers=num_layers, halting=halting)
    params = model.init(key, obs)

    def loss_fn(p):
        (dist, value), inter = model.apply(
            p, obs, halt_key=jax.random.PRNGKey(1) if halting else None, mutable=['intermediates']
        )
        loss = -jnp.mean(dist.log_prob(jnp.zeros((4,), jnp.int32))) + jnp.mean(value ** 2)
        if halting:
            q_t = inter['intermediates']['halt_q_t'][0]
            lp_t = inter['intermediates']['halt_step_log_probs'][0]
            c = inter['intermediates']['fp_iterations'][0]
            pi_l, q_l, _ = sac_halt_losses(
                q_t, lp_t, jnp.ones((4,)), c, 0.9975, 5e-3, 1,
                baseline=value, sql=True, residual_grad=True, disc_center=True,
            )
            loss = loss + pi_l + q_l
        return loss, (dist.logits, value, inter)

    (loss, (logits, value, inter)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
    assert logits.shape == (4, 4)
    assert value.shape == (4,)
    assert jnp.isfinite(loss)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))


def test_cell_mask_invariance():
    """Mutating wall/agent/goal channels on masked padding cells must not affect actor or critic outputs."""
    key = jax.random.PRNGKey(42)
    obs = _make_maze_obs(key, B=3, m=5, n=5, active_k=3)
    planes = obs.reshape(3, 5, 5, 4)
    # Perturb channels 0..2 strictly in the padded region (r >= 3 or c >= 3)
    pad = (jnp.arange(5)[:, None] >= 3) | (jnp.arange(5)[None, :] >= 3)
    planes_mut = planes.at[:, :, :, 0].set(jnp.where(pad[None], 1.0 - planes[:, :, :, 0], planes[:, :, :, 0]))
    planes_mut = planes_mut.at[:, :, :, 1].set(jnp.where(pad[None], 1.0, planes[:, :, :, 1]))
    obs_mut = planes_mut.reshape(3, 5 * 5 * 4)

    model = _make_model(num_layers=2, halting=True)
    params = model.init(key, obs)
    (d1, v1), i1 = model.apply(params, obs, halt_steps=jnp.array([2, 3, 4]), mutable=['intermediates'])
    (d2, v2), i2 = model.apply(params, obs_mut, halt_steps=jnp.array([2, 3, 4]), mutable=['intermediates'])

    np.testing.assert_allclose(d1.logits, d2.logits, atol=1e-5)
    np.testing.assert_allclose(v1, v2, atol=1e-5)
    np.testing.assert_allclose(i1['intermediates']['halt_q_t'][0], i2['intermediates']['halt_q_t'][0], atol=1e-5)


def test_causal_kv_cache_prefix_invariance():
    """Passes 1..2 must be identical whether max_think_iters is 2 or 5 (no future leakage)."""
    key = jax.random.PRNGKey(7)
    obs = _make_maze_obs(key, B=2, m=5, n=5, active_k=3)
    m2 = _make_model(num_layers=2, max_think_iters=2, halting=True)
    m5 = _make_model(num_layers=2, max_think_iters=5, halting=True)
    params = m5.init(key, obs)

    with jax.default_matmul_precision('highest'):
        _, i2 = m2.apply(params, obs, halt_steps=jnp.array([2, 2]), mutable=['intermediates'])
        _, i5 = m5.apply(params, obs, halt_steps=jnp.array([2, 2]), mutable=['intermediates'])

    np.testing.assert_allclose(
        i2['intermediates']['readout_latent_t'][0],
        i5['intermediates']['readout_latent_t'][0][:2],
        atol=1e-5,
    )
    np.testing.assert_allclose(
        i2['intermediates']['halt_q_t'][0],
        i5['intermediates']['halt_q_t'][0][:2],
        atol=1e-5,
    )


def test_no_halt_head_grad_isolates_trunk():
    """With halt_head_grad=False, SQL Q-loss must have zero gradient on actor trunk & reg_init."""
    key = jax.random.PRNGKey(13)
    obs = _make_maze_obs(key, B=4, m=5, n=5, active_k=3)
    model = _make_model(num_layers=1, halting=True, halt_head_grad=False)
    params = model.init(key, obs)

    def halt_only_loss(p):
        (_, value), inter = model.apply(p, obs, halt_steps=jnp.array([1, 2, 3, 4]), mutable=['intermediates'])
        q_t = inter['intermediates']['halt_q_t'][0]
        lp_t = inter['intermediates']['halt_step_log_probs'][0]
        _, q_l, _ = sac_halt_losses(
            q_t, lp_t, jnp.ones((4,)), jnp.array([1, 2, 3, 4]), 0.9975, 5e-3, 1,
            baseline=value, sql=True, residual_grad=True, disc_center=True,
        )
        return q_l

    grads = jax.grad(halt_only_loss)(params)['params']
    assert float(jnp.linalg.norm(grads['reg_init'])) == 0.0
    for leaf in jax.tree_util.tree_leaves(grads['core']):
        assert float(jnp.linalg.norm(leaf)) == 0.0
    assert float(jnp.linalg.norm(grads['halt_q_linear']['kernel'])) > 0.0


def test_muon_labels_routing():
    """All 2-D kernels under actor/critic core must route to 'muon'; all other params to 'adam'."""
    key = jax.random.PRNGKey(0)
    obs = _make_maze_obs(key, B=2, m=5, n=5, active_k=3)
    model = _make_model(num_layers=2, halting=True)
    params = model.init(key, obs)
    labels = muon_labels(params)

    muon_paths = []
    for path, lbl in jax.tree_util.tree_leaves_with_path(labels):
        p = '/'.join(str(k.key) for k in path)
        if lbl == 'muon':
            assert 'core' in p and p.endswith('/kernel'), f"Unexpected muon param: {p}"
            muon_paths.append(p)
        else:
            assert lbl == 'adam'
            assert not ('core' in p and p.endswith('/kernel')), f"Missed muon param: {p}"

    # Per actor layer: qkv_proj, o_proj, q_proj, cell_kv_proj, cross o_proj, up_proj, down_proj, write_kv = 8 kernels
    # Per critic layer: qkv_proj, o_proj, up_proj, down_proj = 4 kernels
    # For num_layers=2: (8 + 4) * 2 = 24 Muon matrices
    assert len(muon_paths) == 24, f"Expected 24 Muon kernels for L=2, got {len(muon_paths)}: {muon_paths}"


def test_cell_v_rope_encodes_spatial_position():
    """With cell_rope=True and cell_pos_embed=False, cell_v at the agent cell must vary with (r, c)."""
    from models.reg_mem_halt import encode_cell_kv

    key = jax.random.PRNGKey(99)
    obs1 = _make_maze_obs(key, B=1, m=5, n=5, active_k=5)
    # Move agent from (0, 0) to (2, 3) with identical walls/goal/valid_mask
    p2 = obs1.reshape(1, 5, 5, 4).at[:, 0, 0, 1].set(0.0).at[:, 2, 3, 1].set(1.0)
    obs2 = p2.reshape(1, 5 * 5 * 4)

    model = _make_model(num_layers=1, cell_rope=True, cell_pos_embed=False)
    params = model.init(key, obs1)['params']
    cfg = model.config

    c1 = obs1.reshape(1, 25, 4) @ params['cell_projection']['kernel'] + params['cell_projection']['bias']
    c2 = obs2.reshape(1, 25, 4) @ params['cell_projection']['kernel'] + params['cell_projection']['bias']
    _, cv1 = encode_cell_kv(params['core'], c1, (5, 5), cfg, rope=True)
    _, cv2 = encode_cell_kv(params['core'], c2, (5, 5), cfg, rope=True)

    v_agent_00 = cv1[0, 0, 0]       # cell (0, 0)
    v_agent_23 = cv2[0, 0, 2 * 5 + 3]  # cell (2, 3)
    assert float(jnp.linalg.norm(v_agent_00 - v_agent_23)) > 1e-2


def test_reg_norm_and_reg_cell_conv():
    """Verify reg_norm keeps unit RMS across passes, reg_cell_conv preserves cell_mask invariance & Adam routing,
    and analyze_reg_mem_attention matches the model forward pass."""
    from exp.analyze_reg_mem_attention import infer_model_spec, run_reg_mem_with_attn

    key = jax.random.PRNGKey(2026)
    obs = _make_maze_obs(key, B=3, m=5, n=5, active_k=3)
    cfg = FPRMConfig(
        d_model=32, num_heads=4, num_layers=1, expansion=4.0, mlp_round_to=32,
        residual_scaling=False, xsa=True, ssmax=True, compute_dtype='float32',
    )
    model = _make_model(
        m=5, n=5, config=cfg, max_think_iters=4, halting=True,
        reg_norm=True, reg_cell_conv=True,
    )
    params = model.init(key, obs)

    # 1. cell_conv must route to 'adam' (not 'muon')
    labels = muon_labels(params)
    assert labels['params']['cell_conv']['kernel'] == 'adam'
    assert labels['params']['cell_conv']['bias'] == 'adam'

    # 2. Forward + unit-RMS check on readout_latent_t across all 4 passes
    (dist, val), inter = model.apply(params, obs, halt_steps=jnp.array([4, 4, 4]), mutable=['intermediates'])
    ro = inter['intermediates']['readout_latent_t'][0]  # [T, B, H]
    rms = jnp.sqrt(jnp.mean(ro ** 2, axis=-1))
    np.testing.assert_allclose(rms, jnp.ones_like(rms), atol=1e-4)

    # 3. Strict cell_mask invariance even with 3x3 cell_conv enabled
    planes = obs.reshape(3, 5, 5, 4)
    pad = (jnp.arange(5)[:, None] >= 3) | (jnp.arange(5)[None, :] >= 3)
    planes_mut = planes.at[:, :, :, 0].set(jnp.where(pad[None], 1.0 - planes[:, :, :, 0], planes[:, :, :, 0]))
    planes_mut = planes_mut.at[:, :, :, 1].set(jnp.where(pad[None], 1.0, planes[:, :, :, 1]))
    obs_mut = planes_mut.reshape(3, 5 * 5 * 4)
    (dist_mut, _), _ = model.apply(params, obs_mut, halt_steps=jnp.array([4, 4, 4]), mutable=['intermediates'])
    np.testing.assert_allclose(dist.logits, dist_mut.logits, atol=1e-5)

    # 4. analyze_reg_mem_attention matches model logits when both flags are active
    spec = infer_model_spec(params)
    assert spec['reg_cell_conv'] is True
    logits_t, _, _, _ = run_reg_mem_with_attn(
        params, None, obs, spec, 5, 5, 4,
        cell_rope=True, xsa=True, compute_dtype='float32', reg_norm=True,
    )
    np.testing.assert_allclose(logits_t[-1], inter['intermediates']['logits'][0], atol=1e-5)


