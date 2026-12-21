"""Tests for loading a u8 reg_mem+state_gate checkpoint into a v8 halting model,
reinitializing the critic, and freezing actor params while training halting head + critic."""
import os
import sys

import jax
import jax.numpy as jnp
import optax
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.fprm import FPRMConfig  # noqa: E402
from models.reg_mem_halt import RegMemHaltActorValue  # noqa: E402
from ppo import Args, HALT_PARAMS, make_optimizer, merge_init_checkpoint, sac_halt_losses, value_loss  # noqa: E402

CFG = FPRMConfig(d_model=16, num_heads=2, num_layers=1, residual_scaling=False, xsa=True, ssmax=True)
M, N, C, A = 3, 3, 4, 4


def _make_reg_mem(halting: bool, state_gate: bool = True, moe_num_experts: int = 0):
    return RegMemHaltActorValue(
        m=M,
        n=N,
        config=CFG,
        num_registers=4,
        max_think_iters=4,
        min_think_iters=1,
        halting=halting,
        halt_criterion='sigmoid',
        halt_q_head=halting,
        halt_q_policy=halting,
        halt_double_q=halting,
        halt_q_mlp=halting,
        halt_soft_tau=2e-3,
        halt_q_tau_discount=0.9975 if halting else 1.0,
        halt_head_grad=False,
        value_iters=2,
        output_dim_1=A,
        obs_channels=C,
        cell_rope=True,
        null_mem_token=True,
        reg_norm=False,
        reg_state_gate=state_gate,
        moe_num_experts=moe_num_experts,
        strat_type_dim=8,
        strat_v2t=False,
    )


def _tree_allclose(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(bool(jnp.allclose(x, y, atol=0.0, rtol=0.0)) for x, y in zip(la, lb))


def test_merge_init_checkpoint_and_reinit_critic():
    x = jnp.zeros((1, M * N * C))
    u8_net = _make_reg_mem(halting=False)
    v8_net = _make_reg_mem(halting=True)

    ckpt_params = u8_net.init(jax.random.PRNGKey(0), x=x)
    fresh_params = v8_net.init(jax.random.PRNGKey(1), x=x)

    # Default: loads actor + critic from checkpoint; halting heads keep fresh init.
    merged = merge_init_checkpoint(fresh_params, ckpt_params, reinit_critic=False)
    for k in ckpt_params['params']:
        assert _tree_allclose(merged['params'][k], ckpt_params['params'][k]), f"group {k} should match ckpt"
    for k in ('halt_q_hidden', 'halt_q_linear', 'halt_q_hidden_2', 'halt_q_linear_2'):
        assert _tree_allclose(merged['params'][k], fresh_params['params'][k]), f"group {k} should stay fresh"

    # reinit_critic=True: loads actor from checkpoint; critic and halting heads stay fresh.
    merged_reinit = merge_init_checkpoint(fresh_params, ckpt_params, reinit_critic=True)
    for k in ckpt_params['params']:
        if k == 'critic':
            assert _tree_allclose(merged_reinit['params']['critic'], fresh_params['params']['critic'])
            assert not _tree_allclose(merged_reinit['params']['critic'], ckpt_params['params']['critic'])
        else:
            assert _tree_allclose(merged_reinit['params'][k], ckpt_params['params'][k])


def test_merge_init_checkpoint_rejects_flag_mismatch():
    x = jnp.zeros((1, M * N * C))
    ckpt_state_gate = _make_reg_mem(halting=False, state_gate=True).init(jax.random.PRNGKey(0), x=x)
    v8_no_gate = _make_reg_mem(halting=True, state_gate=False).init(jax.random.PRNGKey(1), x=x)
    with pytest.raises(ValueError, match="mismatched pytree structure"):
        merge_init_checkpoint(v8_no_gate, ckpt_state_gate)

    ckpt_moe = _make_reg_mem(halting=False, moe_num_experts=4).init(jax.random.PRNGKey(0), x=x)
    v8_dense = _make_reg_mem(halting=True, moe_num_experts=0).init(jax.random.PRNGKey(1), x=x)
    with pytest.raises(ValueError, match="mismatched pytree structure"):
        merge_init_checkpoint(v8_dense, ckpt_moe)


@pytest.mark.parametrize('optimizer', ['adam', 'muon'])
@pytest.mark.parametrize('unfreeze_critic', [False, True])
def test_freeze_except_halt_optimizer_and_zero_actor_grads(optimizer, unfreeze_critic):
    B = 4
    x = jax.random.normal(jax.random.PRNGKey(2), (B, M * N * C))
    v8_net = _make_reg_mem(halting=True)
    params = v8_net.init(jax.random.PRNGKey(0), x=x)

    args = Args(
        optimizer=optimizer,
        learning_rate=1e-2,
        max_grad_norm=1.0,
        freeze_except_halt=True,
        unfreeze_critic=unfreeze_critic,
    )
    tx = make_optimizer(args, params)
    opt_state = tx.init(params)

    c = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
    targets = jnp.array([0.5, 0.2, 0.8, 0.1], dtype=jnp.float32)

    def loss_fn(p):
        (_, values), inter = v8_net.apply(p, x, None, mutable=['intermediates'], halt_steps=c)
        q_t = inter['intermediates']['halt_q_t'][0]
        q_t2 = inter['intermediates']['halt_q_t2'][0]
        lp_t = inter['intermediates']['halt_step_log_probs'][0]
        pi_loss, q_loss, _ = sac_halt_losses(
            q_t, lp_t, targets, c, 0.9975, 2e-3, 1,
            baseline=jax.lax.stop_gradient(values), sql=True, q_t2=q_t2, disc_center=True, bellman_tau=0.0,
        )
        v_loss = value_loss(values, targets)
        if not unfreeze_critic:
            v_loss = jax.lax.stop_gradient(v_loss)
        return pi_loss + q_loss + v_loss

    grads = jax.grad(loss_fn)(params)

    # Actor groups must have identically zero gradients (proving BPTT through RegMemCore is cut).
    actor_keys = [k for k in params['params'] if k not in HALT_PARAMS and k != 'critic']
    for k in actor_keys:
        g_norm = float(optax.global_norm(grads['params'][k]))
        assert g_norm == 0.0, f"frozen actor group {k!r} had non-zero grad norm {g_norm}"

    critic_grad_norm = float(optax.global_norm(grads['params']['critic']))
    if unfreeze_critic:
        assert critic_grad_norm > 0.0
    else:
        assert critic_grad_norm == 0.0

    # Apply one optimizer step and verify parameter deltas.
    updates, _ = tx.update(grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)

    for k in actor_keys:
        assert _tree_allclose(new_params['params'][k], params['params'][k]), f"actor group {k!r} changed!"

    halt_changed = any(
        not _tree_allclose(new_params['params'][k], params['params'][k])
        for k in params['params'] if k in HALT_PARAMS
    )
    assert halt_changed, "halting head params did not update"

    if unfreeze_critic:
        assert not _tree_allclose(new_params['params']['critic'], params['params']['critic'])
    else:
        assert _tree_allclose(new_params['params']['critic'], params['params']['critic'])
