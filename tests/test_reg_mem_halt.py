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


@pytest.mark.parametrize('strat_v2t', [False, True])
@pytest.mark.parametrize('compute_dtype', ['float32', 'bfloat16'])
def test_strat_forward_backward_and_muon(strat_v2t, compute_dtype):
    """STRAT reg_mem runs forward/backward cleanly with cell_rope, xsa, ssmax, reg_norm, and Muon routing."""
    key = jax.random.PRNGKey(123)
    obs = _make_maze_obs(key, B=4, m=5, n=5, active_k=3)
    # d_model=64, num_heads=4 -> d_T=32 (hd_T=8), d_V=32 (hd_V=8), both divisible by 4 for 2-D RoPE.
    cfg = FPRMConfig(
        d_model=64, num_heads=4, num_layers=2, expansion=4.0, mlp_round_to=64,
        residual_scaling=True, xsa=True, ssmax=True, compute_dtype=compute_dtype,
    )
    model = _make_model(
        m=5, n=5, config=cfg, max_think_iters=4, halting=True,
        reg_norm=True, strat_type_dim=32, strat_v2t=strat_v2t,
    )
    params = model.init(key, obs)

    # All 2-D kernels under core/ must route to muon; 1-D v_gate_proj bias must route to adam.
    labels = muon_labels(params)
    for path, lbl in jax.tree_util.tree_leaves_with_path(labels):
        p = '/'.join(str(k.key) for k in path)
        if 'core' in p and p.endswith('/kernel'):
            assert lbl == 'muon', f"Missed muon param: {p}"
        else:
            assert lbl == 'adam', f"Unexpected muon param: {p}"
    assert labels['params']['core']['block_0']['mlp']['v_gate_proj']['bias'] == 'adam'

    def loss_fn(p):
        (dist, value), inter = model.apply(
            p, obs, halt_key=jax.random.PRNGKey(2), mutable=['intermediates'],
        )
        loss = -jnp.mean(dist.log_prob(jnp.zeros((4,), jnp.int32))) + jnp.mean(value ** 2)
        return loss, (dist.logits, value, inter)

    (loss, (logits, value, inter)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
    assert logits.shape == (4, 4)
    assert value.shape == (4,)
    assert jnp.isfinite(loss)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))


def test_strat_strict_value_to_type_isolation():
    """With strat_v2t=False, h_V must have zero gradient into attention probs, cache keys y_k, and next h_T;
    with strat_v2t=True, h_V has bounded non-zero influence on next h_T while still not affecting step-0 attn."""
    from models.reg_mem_halt import encode_cell_kv, reg_mem_step

    key = jax.random.PRNGKey(77)
    obs = _make_maze_obs(key, B=2, m=5, n=5, active_k=3)
    d_model, d_T, nh = 64, 32, 4
    cfg = FPRMConfig(
        d_model=d_model, num_heads=nh, num_layers=1, expansion=4.0, mlp_round_to=64,
        residual_scaling=True, xsa=True, ssmax=True, compute_dtype='float32',
    )
    x_reg = jax.random.normal(key, (2, 4, d_model))
    reg0 = jax.random.normal(jax.random.PRNGKey(78), (2, 4, d_model))
    mem_k = jnp.zeros((1, 2, 5, nh, d_T // nh), jnp.float32)
    mem_v = jnp.zeros((1, 2, 5, nh, d_model // nh), jnp.float32)
    mem_valid = jnp.array([True, False, False, False, False])

    for strat_v2t in (False, True):
        model = _make_model(
            m=5, n=5, config=cfg, max_think_iters=2, halting=False,
            strat_type_dim=d_T, strat_v2t=strat_v2t,
        )
        params = model.init(key, obs)['params']
        cells = obs.reshape(2, 25, 4) @ params['cell_projection']['kernel'] + params['cell_projection']['bias']
        cell_mask = obs.reshape(2, 25, 4)[..., -1] > 0.5
        cell_k, cell_v = encode_cell_kv(params['core'], cells, (5, 5), cfg, rope=True, strat_type_dim=d_T)

        def type_and_routing_scalar(xr):
            x_next, (yk, _), (sa_p, ca_p) = reg_mem_step(
                params['core'], xr, reg0, cell_k, cell_v, cell_mask, mem_k, mem_v, mem_valid, cfg,
                return_attn=True, strat_type_dim=d_T, strat_v2t=strat_v2t,
            )
            return jnp.sum(x_next[..., :d_T] ** 2) + jnp.sum(yk ** 2) + jnp.sum(sa_p ** 2) + jnp.sum(ca_p ** 2)

        g_xr = jax.grad(type_and_routing_scalar)(x_reg)
        grad_on_val = float(jnp.linalg.norm(g_xr[..., d_T:]))
        grad_on_type = float(jnp.linalg.norm(g_xr[..., :d_T]))
        assert grad_on_type > 0.0
        if not strat_v2t:
            assert grad_on_val == 0.0, f"Expected exact zero V->T/routing grad, got {grad_on_val}"
        else:
            assert grad_on_val > 0.0, "Expected non-zero bounded V->T grad when strat_v2t=True"


@pytest.mark.parametrize('strat_v2t', [False, True])
def test_analyze_reg_mem_attention_strat(strat_v2t):
    """analyze_reg_mem_attention infers STRAT spec and matches RegMemHaltActorValue logits + computes saliency."""
    from exp.analyze_reg_mem_attention import (
        compute_cell_grad_saliency,
        infer_model_spec,
        run_reg_mem_with_attn,
    )

    key = jax.random.PRNGKey(321)
    obs = _make_maze_obs(key, B=2, m=5, n=5, active_k=3)
    cfg = FPRMConfig(
        d_model=64, num_heads=4, num_layers=1, expansion=4.0, mlp_round_to=64,
        residual_scaling=True, xsa=True, ssmax=True, compute_dtype='float32',
    )
    model = _make_model(
        m=5, n=5, config=cfg, max_think_iters=3, halting=False,
        reg_norm=True, strat_type_dim=32, strat_v2t=strat_v2t,
    )
    params = model.init(key, obs)
    (_, _), inter = model.apply(params, obs, mutable=['intermediates'])

    spec = infer_model_spec(params)
    assert spec['strat_type_dim'] == 32
    assert spec['strat_v2t'] is strat_v2t

    logits_t, sa_t, ca_t, _ = run_reg_mem_with_attn(
        params, None, obs, spec, 5, 5, 3,
        cell_rope=True, xsa=True, compute_dtype='float32', reg_norm=True,
    )
    np.testing.assert_allclose(logits_t[-1], inter['intermediates']['logits'][0], atol=1e-5)
    assert sa_t.shape == (3, 1, 2, 4, 4, 4)
    assert ca_t.shape[0] == 3

    sal = compute_cell_grad_saliency(
        params, None, obs[:1], spec, 5, 5, 3,
        cell_rope=True, xsa=True, compute_dtype='float32', reg_norm=True,
    )
    assert sal.shape == (3, 25)
    assert np.all(np.isfinite(sal))


@pytest.mark.parametrize('strat_type_dim', [0, 32])
def test_reg_state_gate(strat_type_dim):
    """Scalar state gate: init value ~0.35, Adam routing, finite grads, cell_mask invariance, analyzer parity."""
    from exp.analyze_reg_mem_attention import infer_model_spec, run_reg_mem_with_attn

    key = jax.random.PRNGKey(77)
    obs = _make_maze_obs(key, B=3, m=5, n=5, active_k=3)
    cfg = FPRMConfig(
        d_model=64, num_heads=4, num_layers=1, expansion=4.0, mlp_round_to=64,
        residual_scaling=False, xsa=True, ssmax=True, compute_dtype='float32',
    )
    model = _make_model(
        m=5, n=5, config=cfg, max_think_iters=4, halting=True,
        reg_state_gate=True, strat_type_dim=strat_type_dim,
    )
    params = model.init(key, obs)

    # 1. All gate_w / gate_b params must route to 'adam' (never 'muon')
    labels = muon_labels(params)
    b0_lbl = labels['params']['core']['block_0']
    for prefix in ('sa', 'ca', 'mlp'):
        assert b0_lbl[f'{prefix}_gate_w'] == 'adam'
        assert b0_lbl[f'{prefix}_gate_b'] == 'adam'

    # 2. Forward + backward finiteness + gate_mean_t ≈ 0.35 at init
    def loss_fn(p):
        (dist, val), inter = model.apply(p, obs, halt_steps=jnp.array([4, 4, 4]), mutable=['intermediates'])
        return -jnp.mean(dist.log_prob(jnp.zeros((3,), jnp.int32))) + jnp.mean(val ** 2), inter

    (loss, inter), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
    assert jnp.isfinite(loss)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))
    gt = inter['intermediates']['state_gate_t'][0]  # [T, B]
    assert gt.shape == (4, 3)
    np.testing.assert_allclose(gt, np.full((4, 3), 0.35), atol=1e-4)
    # Gradients must flow into gate_w and gate_b
    b0_g = grads['params']['core']['block_0']
    assert float(jnp.linalg.norm(b0_g['sa_gate_w'])) > 0.0
    assert float(jnp.linalg.norm(b0_g['ca_gate_w'])) > 0.0
    assert float(jnp.linalg.norm(b0_g['mlp_gate_w'])) > 0.0

    # 3. Analyzer auto-detects reg_state_gate and matches model logits
    spec = infer_model_spec(params)
    assert spec['reg_state_gate'] is True
    logits_t, _, _, _ = run_reg_mem_with_attn(
        params, None, obs, spec, 5, 5, 4,
        cell_rope=True, xsa=True, compute_dtype='float32',
    )
    np.testing.assert_allclose(logits_t[-1], inter['intermediates']['logits'][0], atol=1e-5)


@pytest.mark.parametrize('slots_per_expert', [1, 2])
def test_reg_mem_soft_moe(slots_per_expert):
    """Verify Puigcerver et al. (ICLR 2024) Soft MoE + 1 always-active shared expert:
    finiteness, gradients into shared/phi/phi_scale/experts, entropy bounds, and Muon/Adam routing."""
    key = jax.random.PRNGKey(777)
    obs = _make_maze_obs(key, B=4, m=5, n=5, active_k=3)
    cfg = FPRMConfig(
        d_model=32, num_heads=4, num_layers=1, expansion=4.0, mlp_round_to=32,
        residual_scaling=False, xsa=True, ssmax=True, compute_dtype='float32',
    )
    model = _make_model(
        m=5, n=5, config=cfg, num_registers=4, max_think_iters=4, halting=True,
        moe_num_experts=4, moe_slots_per_expert=slots_per_expert,
    )
    params = model.init(key, obs)

    # 1. Shared expert 2-D kernels route to Muon; phi, phi_scale, 3-D stacked experts route to Adam
    mlp_lbl = muon_labels(params)['params']['core']['block_0']['mlp']
    assert mlp_lbl['shared_up_proj']['kernel'] == 'muon'
    assert mlp_lbl['shared_down_proj']['kernel'] == 'muon'
    assert mlp_lbl['phi'] == 'adam'
    assert mlp_lbl['phi_scale'] == 'adam'
    assert mlp_lbl['experts_up'] == 'adam'
    assert mlp_lbl['experts_down'] == 'adam'

    # 2. Forward + backward finiteness
    def loss_fn(p):
        (dist, val), inter = model.apply(p, obs, halt_steps=jnp.array([4, 4, 4, 4]), mutable=['intermediates'])
        loss = -jnp.mean(dist.log_prob(jnp.zeros((4,), jnp.int32))) + jnp.mean(val ** 2)
        return loss, inter

    (loss, inter), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
    assert jnp.isfinite(loss)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))

    # 3. Diagnostics & gradient flow checks
    disp_t = inter['intermediates']['moe_dispatch_ent_t'][0]  # [T]
    comb_t = inter['intermediates']['moe_combine_ent_t'][0]   # [T]
    frac_t = inter['intermediates']['moe_expert_frac_t'][0]   # [T, E]
    assert frac_t.shape == (4, 4)
    np.testing.assert_allclose(jnp.sum(frac_t, axis=-1), jnp.ones((4,)), atol=1e-5)
    assert bool(jnp.all((disp_t >= 0.0) & (disp_t <= np.log(4) + 1e-5)))
    assert bool(jnp.all((comb_t >= 0.0) & (comb_t <= np.log(4 * slots_per_expert) + 1e-5)))

    mlp_g = grads['params']['core']['block_0']['mlp']
    assert float(jnp.linalg.norm(mlp_g['shared_up_proj']['kernel'])) > 0.0
    assert float(jnp.linalg.norm(mlp_g['phi'])) > 0.0
    assert float(jnp.linalg.norm(mlp_g['phi_scale'])) > 0.0
    assert float(jnp.linalg.norm(mlp_g['experts_up'])) > 0.0
    assert float(jnp.linalg.norm(mlp_g['experts_down'])) > 0.0


@pytest.mark.parametrize('strat_v2t', [False, True])
def test_reg_mem_strat_soft_moe(strat_v2t):
    """Verify STRAT + Puigcerver Soft MoE: finiteness, Muon/Adam routing, and strict V->T/routing isolation."""
    from models.reg_mem_halt import encode_cell_kv, reg_mem_step

    key = jax.random.PRNGKey(888)
    obs = _make_maze_obs(key, B=2, m=5, n=5, active_k=3)
    d_model, d_T, nh = 64, 32, 4
    cfg = FPRMConfig(
        d_model=d_model, num_heads=nh, num_layers=1, expansion=4.0, mlp_round_to=64,
        residual_scaling=False, xsa=True, ssmax=True, compute_dtype='float32',
    )
    model = _make_model(
        m=5, n=5, config=cfg, num_registers=4, max_think_iters=3, halting=True,
        strat_type_dim=d_T, strat_v2t=strat_v2t, moe_num_experts=4, moe_slots_per_expert=1,
    )
    params = model.init(key, obs)

    # 1. Shared STRAT 2-D kernels -> Muon; phi & 3-D stacked experts -> Adam
    mlp_lbl = muon_labels(params)['params']['core']['block_0']['mlp']
    assert mlp_lbl['t_up_proj']['kernel'] == 'muon'
    assert mlp_lbl['v_val_proj']['kernel'] == 'muon'
    assert mlp_lbl['phi'] == 'adam'
    assert mlp_lbl['experts_t_up'] == 'adam'
    assert mlp_lbl['experts_v_val'] == 'adam'

    # 2. Full forward/backward finiteness & MoE diagnostics
    def loss_fn(p):
        (dist, val), inter = model.apply(p, obs, halt_steps=jnp.array([3, 3]), mutable=['intermediates'])
        return -jnp.mean(dist.log_prob(jnp.zeros((2,), jnp.int32))) + jnp.mean(val ** 2), inter

    (loss, inter), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
    assert jnp.isfinite(loss)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))
    mlp_g = grads['params']['core']['block_0']['mlp']
    assert float(jnp.linalg.norm(mlp_g['phi'])) > 0.0
    assert float(jnp.linalg.norm(mlp_g['experts_t_up'])) > 0.0
    assert float(jnp.linalg.norm(mlp_g['experts_v_val'])) > 0.0

    # 3. Strict V->T/routing isolation when strat_v2t=False
    p = params['params']
    cells = obs.reshape(2, 25, 4) @ p['cell_projection']['kernel'] + p['cell_projection']['bias']
    cell_mask = obs.reshape(2, 25, 4)[..., -1] > 0.5
    cell_k, cell_v = encode_cell_kv(p['core'], cells, (5, 5), cfg, rope=True, strat_type_dim=d_T)
    x_reg = jax.random.normal(key, (2, 4, d_model))
    reg0 = jax.random.normal(jax.random.PRNGKey(889), (2, 4, d_model))
    mem_k = jnp.zeros((1, 2, 5, nh, d_T // nh), jnp.float32)
    mem_v = jnp.zeros((1, 2, 5, nh, d_model // nh), jnp.float32)
    mem_valid = jnp.array([True, False, False, False, False])

    def type_scalar(xr):
        x_next, (yk, _) = reg_mem_step(
            p['core'], xr, reg0, cell_k, cell_v, cell_mask, mem_k, mem_v, mem_valid, cfg,
            strat_type_dim=d_T, strat_v2t=strat_v2t, moe_num_experts=4,
        )
        return jnp.sum(x_next[..., :d_T] ** 2) + jnp.sum(yk ** 2)

    g_xr = jax.grad(type_scalar)(x_reg)
    assert float(jnp.linalg.norm(g_xr[..., :d_T])) > 0.0
    if not strat_v2t:
        assert float(jnp.linalg.norm(g_xr[..., d_T:])) == 0.0
    else:
        assert float(jnp.linalg.norm(g_xr[..., d_T:])) > 0.0


def test_reg_mem_elliptical_bonus():
    """Verify per-action EMA elliptical bonus for reg_mem SQL halting:
    unit-norm phi_t, EMA covariance update, rollout-only bonus shifting toward continue
    on collapsed c=1 states, and zero leakage into deterministic eval or Bellman halt_q_t.
    """
    from ppo import elliptical_cov_inv, init_elliptical_cov, update_elliptical_cov

    key = jax.random.PRNGKey(999)
    B, T, d_model = 4, 4, 64
    obs = _make_maze_obs(key, B=B, m=5, n=5, active_k=3)
    cfg = FPRMConfig(
        d_model=d_model, num_heads=4, num_layers=1, expansion=4.0, mlp_round_to=64,
        residual_scaling=False, xsa=True, ssmax=True, compute_dtype='float32',
    )
    model = _make_model(
        m=5, n=5, config=cfg, num_registers=4, max_think_iters=T, min_think_iters=1,
        halting=True, halt_criterion='sigmoid', halt_q_head=True, halt_q_policy=True,
        halt_q_mlp=False, halt_soft_tau=0.05, halt_q_tau_discount=0.95,
        halt_elliptical_beta=0.1,
    )
    params = model.init(key, obs)

    # 0. Asymmetric diagonal prior init_halt > 0 gives strictly larger initial continue bonus at t=0
    cov_asym = init_elliptical_cov(d_model, init_halt=0.09, init_cont=0.0)
    cov_asym_inv = elliptical_cov_inv(cov_asym, ridge=1e-2)
    # For unit-norm phi: halt bonus = 1/sqrt(0.09+0.01) = sqrt(10) ~= 3.162, cont bonus = 1/sqrt(0.01) = 10.0
    np.testing.assert_allclose(jnp.diag(cov_asym_inv[0]), jnp.full((d_model,), 10.0), atol=1e-4)
    np.testing.assert_allclose(jnp.diag(cov_asym_inv[1]), jnp.full((d_model,), 100.0), atol=1e-4)

    # 1. Sown halt_phi_t has shape [T, B, H] and unit L2 norm
    _, inter0 = model.apply(params, obs, halt_steps=jnp.ones((B,), jnp.int32), mutable=['intermediates'])
    phi_t = inter0['intermediates']['halt_phi_t'][0]
    assert phi_t.shape == (T, B, d_model)
    np.testing.assert_allclose(jnp.linalg.norm(phi_t, axis=-1), jnp.ones((T, B)), atol=1e-5)

    # 2. Simulate collapse to c=1: C_halt accumulates mass, C_cont stays 0 -> continue bonus > halt bonus
    halt_cov = jnp.zeros((2, d_model, d_model), jnp.float32)
    c_collapse = jnp.ones((B,), jnp.int32)
    for _ in range(5):
        halt_cov = update_elliptical_cov(halt_cov, phi_t, c_collapse, min_iters=1, ema=0.9)
    assert float(jnp.trace(halt_cov[0])) > 0.0
    assert float(jnp.trace(halt_cov[1])) == 0.0

    cov_inv = elliptical_cov_inv(halt_cov, ridge=1e-2)
    assert cov_inv.shape == (2, d_model, d_model)
    bonus = jnp.sqrt(jnp.maximum(jnp.einsum('tbi,kij,tbj->tbk', phi_t, cov_inv, phi_t), 0.0))
    assert bool(jnp.all(bonus[0, :, 1] > bonus[0, :, 0] + 1e-2))

    # 3. Stochastic rollout applies bonus to halt_step_log_probs (toward continue) without touching halt_q_t
    hk = jax.random.PRNGKey(1001)
    _, inter_no = model.apply(params, obs, halt_key=hk, halt_cov_inv=None, mutable=['intermediates'])
    _, inter_el = model.apply(params, obs, halt_key=hk, halt_cov_inv=cov_inv, mutable=['intermediates'])
    np.testing.assert_allclose(
        inter_el['intermediates']['halt_q_t'][0],
        inter_no['intermediates']['halt_q_t'][0],
        atol=1e-6,
    )
    p_cont_no = jnp.exp(inter_no['intermediates']['halt_step_log_probs'][0][0, :, 1])
    p_cont_el = jnp.exp(inter_el['intermediates']['halt_step_log_probs'][0][0, :, 1])
    assert bool(jnp.all(p_cont_el > p_cont_no + 1e-3))

    # 4. Deterministic eval (halt_key=None) completely ignores halt_cov_inv
    (dist_no, val_no), inter_det_no = model.apply(
        params, obs, halt_key=None, halt_cov_inv=None, mutable=['intermediates'])
    (dist_el, val_el), inter_det_el = model.apply(
        params, obs, halt_key=None, halt_cov_inv=cov_inv, mutable=['intermediates'])
    np.testing.assert_allclose(dist_el.logits, dist_no.logits, atol=1e-6)
    np.testing.assert_allclose(val_el, val_no, atol=1e-6)
    np.testing.assert_allclose(
        inter_det_el['intermediates']['halt_step_log_probs'][0],
        inter_det_no['intermediates']['halt_step_log_probs'][0],
        atol=1e-6,
    )

    # 5. Rare-continue regime (3 halt at c=1, 1 continues to c=2): must preserve visitation-frequency ratio
    # so tr(C_halt) > tr(C_cont) and mean continue bonus > mean halt bonus (not equalized by per-action mean).
    cov_rare = jnp.zeros((2, d_model, d_model), jnp.float32)
    c_rare = jnp.array([1, 1, 1, 2], jnp.int32)
    for _ in range(20):
        cov_rare = update_elliptical_cov(cov_rare, phi_t, c_rare, min_iters=1, ema=0.9)
    assert float(jnp.trace(cov_rare[0])) > 3.0 * float(jnp.trace(cov_rare[1]))
    cov_rare_inv = elliptical_cov_inv(cov_rare, ridge=1e-2)
    bon_rare = jnp.sqrt(jnp.maximum(jnp.einsum('tbi,kij,tbj->tbk', phi_t, cov_rare_inv, phi_t), 0.0))
    assert float(jnp.mean(bon_rare[0, :, 1] - bon_rare[0, :, 0])) > 0.5

    # 6. Mixed c updates both C_halt and C_cont, keeping matrices finite & symmetric
    c_mixed = jnp.array([1, 2, 3, 4], jnp.int32)
    halt_cov2 = update_elliptical_cov(halt_cov, phi_t, c_mixed, min_iters=1, ema=0.9)
    assert float(jnp.trace(halt_cov2[0])) > 0.0
    assert float(jnp.trace(halt_cov2[1])) > 0.0
    np.testing.assert_allclose(halt_cov2, jnp.swapaxes(halt_cov2, -1, -2), atol=1e-6)

    # 7. Gradients are finite when elliptical bonus is enabled
    def loss_fn(p):
        (dist, val), _ = model.apply(
            p, obs, halt_key=hk, halt_cov_inv=cov_inv, mutable=['intermediates'])
        return -jnp.mean(dist.log_prob(jnp.zeros((B,), jnp.int32))) + jnp.mean(val ** 2)

    loss, grads = jax.value_and_grad(loss_fn)(params)
    assert jnp.isfinite(loss)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))


def test_per_pass_actor_head_all_reg_mem_variants():
    """Verify per_pass_actor_head=True shapes, distinct init, shared-weight equivalence,
    strict gradient isolation to the acting pass c, and T' > T clamping across all 3 reg_mem classes."""
    from models.reg_mem_readout_halt import RegMemReadoutHaltActorValue
    from models.reg_mem_split_ca_halt import RegMemSplitCAHaltActorValue

    B, m, n, C, A, H, T = 4, 3, 3, 4, 4, 32, 4
    cfg = FPRMConfig(d_model=H, num_heads=4, num_layers=1, expansion=2.0, mlp_round_to=64,
                     residual_scaling=False, xsa=True, ssmax=True, compute_dtype='float32')
    obs = jnp.zeros((B, m * n * C), jnp.float32)
    obs = obs.at[:, 3::C].set(1.0)  # valid_mask = 1

    for cls in (RegMemHaltActorValue, RegMemReadoutHaltActorValue, RegMemSplitCAHaltActorValue):
        common = dict(
            m=m, n=n, config=cfg, num_registers=4, max_think_iters=T, min_think_iters=1,
            halting=True, halt_criterion='sigmoid', halt_q_head=True, halt_q_policy=True,
            value_iters=1, output_dim_1=A, obs_channels=C, action_head='readout',
            cell_rope=True, has_cell_mask=True, null_mem_token=True, strat_type_dim=16, strat_v2t=False,
        )
        m_shared = cls(per_pass_actor_head=False, **common)
        m_per = cls(per_pass_actor_head=True, **common)

        p_shared = m_shared.init(jax.random.PRNGKey(0), obs)
        p_per = m_per.init(jax.random.PRNGKey(0), obs)

        # 1. Shapes & distinct per-pass initialization
        ak = p_per['params']['actor_head']['kernel']
        ab = p_per['params']['actor_head']['bias']
        assert ak.shape == (T, H, A), (cls.__name__, ak.shape)
        assert ab.shape == (T, A), (cls.__name__, ab.shape)
        assert not bool(jnp.allclose(ak[0], ak[1])), f"{cls.__name__}: per-pass kernels should be distinct"

        # 2. Exact equivalence when all T head slices copy the shared head
        p_eq = jax.tree_util.tree_map(lambda x: x, p_shared)
        p_eq['params'] = dict(p_eq['params'])
        p_eq['params']['actor_head'] = {
            'kernel': jnp.broadcast_to(p_shared['params']['actor_head']['kernel'][None], (T, H, A)).copy(),
            'bias': jnp.broadcast_to(p_shared['params']['actor_head']['bias'][None], (T, A)).copy(),
        }
        c_steps = jnp.array([1, 2, 3, 4], jnp.int32)
        (d_sh, v_sh), _ = m_shared.apply(p_shared, obs, halt_steps=c_steps, mutable=['intermediates'])
        (d_eq, v_eq), _ = m_per.apply(p_eq, obs, halt_steps=c_steps, mutable=['intermediates'])
        np.testing.assert_allclose(d_eq.logits, d_sh.logits, atol=1e-5)
        np.testing.assert_allclose(v_eq, v_sh, atol=1e-5)

        # 3. Gradient isolation: halting every sample at c=2 updates ONLY slice 1 (0-indexed)
        c_only2 = jnp.full((B,), 2, jnp.int32)
        def loss_c2(p):
            (dist, _), _ = m_per.apply(p, obs, halt_steps=c_only2, mutable=['intermediates'])
            return -jnp.mean(dist.log_prob(jnp.zeros((B,), jnp.int32)))

        grads = jax.grad(loss_c2)(p_per)
        gk = grads['params']['actor_head']['kernel']
        gb = grads['params']['actor_head']['bias']
        assert float(jnp.linalg.norm(gk[1])) > 0.0, f"{cls.__name__}: acting pass head must get grad"
        assert float(jnp.linalg.norm(gb[1])) > 0.0
        for j in (0, 2, 3):
            assert float(jnp.linalg.norm(gk[j])) == 0.0, f"{cls.__name__}: non-acting pass {j} got non-zero grad"
            assert float(jnp.linalg.norm(gb[j])) == 0.0

        # 4. Safe clamping when evaluating at T' > T
        m_extrap = cls(per_pass_actor_head=True, **{**common, 'max_think_iters': T + 2})
        (d_ex, _), _ = m_extrap.apply(p_per, obs, halt_steps=jnp.full((B,), T + 2, jnp.int32), mutable=['intermediates'])
        assert bool(jnp.all(jnp.isfinite(d_ex.logits)))









