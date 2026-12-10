"""Unit tests for discrete-SAC thinking critic (ppo.sac_halt_losses + FPRMMemHaltActorValue.halt_q_head)."""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.fprm import FPRMConfig  # noqa: E402
from models.fprm_mem_halt import FPRMMemHaltActorValue  # noqa: E402
from ppo import sac_halt_losses  # noqa: E402


def test_sac_halt_losses_by_hand_and_zero_lookahead():
    # T = 5, B = 2: example 0 halts at c = 3, example 1 halts at c = 5 (cap).
    T, B = 5, 2
    d, tau, min_iters = 0.99, 0.002, 1
    q_t = jnp.array([
        [[0.20, 0.50], [0.10, 0.40]],  # n=1
        [[0.35, 0.60], [0.25, 0.55]],  # n=2
        [[0.70, 0.45], [0.40, 0.65]],  # n=3
        [[9.99, 9.99], [0.60, 0.80]],  # n=4 (unused for b=0!)
        [[8.88, 8.88], [0.90, 0.10]],  # n=5 (unused for b=0; cap for b=1)
    ], dtype=jnp.float32)
    logits = jnp.array([
        [[0.1, 0.0], [-0.2, 0.0]],
        [[-0.3, 0.0], [0.4, 0.0]],
        [[0.5, 0.0], [-0.1, 0.0]],
        [[3.0, 0.0], [0.2, 0.0]],
        [[-4.0, 0.0], [0.0, 0.0]],
    ], dtype=jnp.float32)
    lp_t = jax.nn.log_softmax(logits, axis=-1)
    G = jnp.array([0.8, 0.95], dtype=jnp.float32)
    c = jnp.array([3, 5], dtype=jnp.int32)

    pi_loss, q_loss, m = sac_halt_losses(q_t, lp_t, G, c, d, tau, min_iters)

    # 1. Exact zero-lookahead check: corrupt passes > c (rows 3, 4 for b=0) -> bit-identical losses & grads!
    q_corrupt = q_t.at[3:, 0, :].set(-123.45)
    lp_corrupt = lp_t.at[3:, 0, :].set(jax.nn.log_softmax(jnp.array([-50.0, 50.0])))
    pi_loss2, q_loss2, _ = sac_halt_losses(q_corrupt, lp_corrupt, G, c, d, tau, min_iters)
    np.testing.assert_allclose(float(pi_loss), float(pi_loss2), atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(float(q_loss), float(q_loss2), atol=1e-6, rtol=0.0)

    g_q = jax.grad(lambda q: sac_halt_losses(q, lp_t, G, c, d, tau, min_iters)[1])(q_t)
    g_lp = jax.grad(lambda lp: sac_halt_losses(q_t, lp, G, c, d, tau, min_iters)[0])(lp_t)
    # Gradients for passes > c (b=0, rows 3 and 4) must be identically zero.
    assert np.all(np.asarray(g_q[3:, 0, :]) == 0.0)
    assert np.all(np.asarray(g_lp[3:, 0, :]) == 0.0)
    # Cap row (n=T, row 4) has no continue decision and no policy update for b=1.
    assert np.all(np.asarray(g_lp[4, 1, :]) == 0.0)
    assert float(g_q[4, 1, 1]) == 0.0  # Q_continue at cap is never trained
    assert float(g_q[4, 1, 0]) != 0.0  # Q_halt at cap IS trained against G_undisc

    # 2. Hand-check Q_halt loss: 0.5 * mean((q_halt_c - G * d^(1-c))^2)
    g_undisc_0 = 0.8 * d ** (1 - 3)
    g_undisc_1 = 0.95 * d ** (1 - 5)
    expected_q_halt = 0.5 * ((0.70 - g_undisc_0) ** 2 + (0.90 - g_undisc_1) ** 2) / 2.0
    np.testing.assert_allclose(float(m['halt_q_halt_loss']), expected_q_halt, atol=1e-6)


def test_fprm_mem_halt_q_head_trunk_isolated():
    net = FPRMMemHaltActorValue(
        m=3, n=3,
        config=FPRMConfig(d_model=16, num_heads=2, num_layers=1, mlp_round_to=16),
        max_think_iters=4, min_think_iters=1, halting=True, halt_criterion='sigmoid',
        halt_q_head=True, value_iters=1, output_dim_1=4, obs_channels=4,
        action_head='readout', cell_pos_embed=True, has_cell_mask=True,
    )
    x = jnp.ones((2, 3 * 3 * 4), dtype=jnp.float32)
    params = net.init(jax.random.PRNGKey(0), x=x)
    assert 'halt_q_linear' in params['params']

    def loss_fn(p):
        (_, _), inter = net.apply(
            p, x, None, mutable=['intermediates'], halt_steps=jnp.array([2, 4], jnp.int32),
        )
        pi_l, q_l, _ = sac_halt_losses(
            inter['intermediates']['halt_q_t'][0],
            inter['intermediates']['halt_step_log_probs'][0],
            jnp.array([1.0, 0.5], jnp.float32),
            jnp.array([2, 4], jnp.int32),
            0.995, 1e-3, 1,
        )
        return pi_l + q_l

    grads = jax.grad(loss_fn)(params)
    # halt_q_linear and halt_linear receive finite non-zero gradients; trunk core receives zero gradient (halt_head_grad=False).
    assert np.all(np.isfinite(np.asarray(grads['params']['halt_q_linear']['kernel'])))
    assert np.linalg.norm(np.asarray(grads['params']['halt_q_linear']['bias'])) > 0.0
    core_grad_norm = sum(float(jnp.linalg.norm(v)) for v in jax.tree_util.tree_leaves(grads['params']['core']))
    assert core_grad_norm == 0.0


def test_sac_halt_losses_q_centering_invariance():
    # Shifting Q_tilde(h_n, k) = Q(h_n, k) - V(s) with exact Bellman shift -(1 - d) * V(s) on continue
    # must produce identical q_loss, continue gain, and policy gradients wrt lp_t.
    T, B = 5, 2
    d, tau, min_iters = 0.995, 1e-3, 1
    q_t = jnp.array([
        [[0.20, 0.50], [0.10, 0.40]],
        [[0.35, 0.60], [0.25, 0.55]],
        [[0.70, 0.45], [0.40, 0.65]],
        [[0.80, 0.75], [0.60, 0.80]],
        [[0.85, 0.10], [0.90, 0.10]],
    ], dtype=jnp.float32)
    logits = jnp.array([
        [[0.1, 0.0], [-0.2, 0.0]],
        [[-0.3, 0.0], [0.4, 0.0]],
        [[0.5, 0.0], [-0.1, 0.0]],
        [[0.2, 0.0], [0.2, 0.0]],
        [[0.0, 0.0], [0.0, 0.0]],
    ], dtype=jnp.float32)
    lp_t = jax.nn.log_softmax(logits, axis=-1)
    G = jnp.array([0.8, 0.95], dtype=jnp.float32)
    V = jnp.array([0.65, 0.72], dtype=jnp.float32)
    c = jnp.array([3, 5], dtype=jnp.int32)

    _, q_loss_raw, m_raw = sac_halt_losses(q_t, lp_t, G, c, d, tau, min_iters)
    q_tilde = q_t - V[None, :, None]
    _, q_loss_ctr, m_ctr = sac_halt_losses(q_tilde, lp_t, G, c, d, tau, min_iters, baseline=V)

    np.testing.assert_allclose(float(q_loss_ctr), float(q_loss_raw), atol=1e-6)
    np.testing.assert_allclose(float(m_ctr['halt_q_halt_loss']), float(m_raw['halt_q_halt_loss']), atol=1e-6)
    np.testing.assert_allclose(float(m_ctr['halt_q_cont_loss']), float(m_raw['halt_q_cont_loss']), atol=1e-6)
    np.testing.assert_allclose(float(m_ctr['halt_soft_continue_gain']), float(m_raw['halt_soft_continue_gain']), atol=1e-6)

    g_logits_raw = jax.grad(lambda z: sac_halt_losses(q_t, jax.nn.log_softmax(z, axis=-1), G, c, d, tau, min_iters)[0])(logits)
    g_logits_ctr = jax.grad(lambda z: sac_halt_losses(q_tilde, jax.nn.log_softmax(z, axis=-1), G, c, d, tau, min_iters, baseline=V)[0])(logits)
    np.testing.assert_allclose(np.asarray(g_logits_ctr), np.asarray(g_logits_raw), atol=1e-6)

    # Cold-start check: at Q_tilde = 0, G = V, c = 1, halt target is 0 (no +V cold-start bias).
    _, q_loss_zero, m_zero = sac_halt_losses(
        jnp.zeros_like(q_t), lp_t, V, jnp.ones((B,), jnp.int32), d, tau, min_iters, baseline=V,
    )
    np.testing.assert_allclose(float(m_zero['halt_q_halt_loss']), 0.0, atol=1e-7)
    np.testing.assert_allclose(float(q_loss_zero), 0.0, atol=1e-7)


def test_sql_halt_q_policy_and_losses():
    tau = 0.05
    net = FPRMMemHaltActorValue(
        m=3, n=3,
        config=FPRMConfig(d_model=16, num_heads=2, num_layers=1, mlp_round_to=16),
        max_think_iters=4, min_think_iters=1, halting=True, halt_criterion='sigmoid',
        halt_q_head=True, halt_q_policy=True, halt_soft_tau=tau,
        value_iters=1, output_dim_1=4, obs_channels=4,
        action_head='readout', cell_pos_embed=True, has_cell_mask=True,
    )
    x = jnp.ones((2, 3 * 3 * 4), dtype=jnp.float32)
    params = net.init(jax.random.PRNGKey(0), x=x)
    assert 'halt_q_linear' in params['params']
    assert 'halt_linear' not in params['params']

    # Perturb halt_q_linear so Q_halt != Q_continue and verify lp_t == log_softmax(q_t / tau).
    params = {
        'params': {
            **params['params'],
            'halt_q_linear': {
                'kernel': jax.random.normal(jax.random.PRNGKey(1), params['params']['halt_q_linear']['kernel'].shape) * 0.1,
                'bias': jnp.array([0.02, -0.03], dtype=jnp.float32),
            },
        }
    }
    (_, _), inter = net.apply(params, x, None, mutable=['intermediates'], halt_steps=jnp.array([2, 4], jnp.int32))
    q_t = inter['intermediates']['halt_q_t'][0]
    lp_t = inter['intermediates']['halt_step_log_probs'][0]
    np.testing.assert_allclose(np.asarray(lp_t), np.asarray(jax.nn.log_softmax(q_t / tau, axis=-1)), atol=1e-6)

    # SQL q_loss must match SAC q_loss at lp_t = log_softmax(q_t / tau), with pi_loss == 0 and baseline invariance.
    G = jnp.array([1.0, 0.5], dtype=jnp.float32)
    V = jnp.array([0.7, 0.4], dtype=jnp.float32)
    c = jnp.array([2, 4], dtype=jnp.int32)
    _, q_sac, _ = sac_halt_losses(q_t, lp_t, G, c, 0.995, tau, 1, baseline=V, sql=False)
    pi_sql, q_sql, _ = sac_halt_losses(q_t, lp_t, G, c, 0.995, tau, 1, baseline=V, sql=True)
    assert float(pi_sql) == 0.0
    np.testing.assert_allclose(float(q_sql), float(q_sac), atol=1e-6)

    # Trunk isolation: halt_q_linear gets finite non-zero grads, core gets zero.
    def loss_fn(p):
        (_, _), it = net.apply(p, x, None, mutable=['intermediates'], halt_steps=c)
        pi_l, q_l, _ = sac_halt_losses(
            it['intermediates']['halt_q_t'][0],
            it['intermediates']['halt_step_log_probs'][0],
            G, c, 0.995, tau, 1, baseline=V, sql=True,
        )
        return pi_l + q_l

    grads = jax.grad(loss_fn)(params)
    assert np.all(np.isfinite(np.asarray(grads['params']['halt_q_linear']['kernel'])))
    assert np.linalg.norm(np.asarray(grads['params']['halt_q_linear']['bias'])) > 0.0
    core_grad_norm = sum(float(jnp.linalg.norm(v)) for v in jax.tree_util.tree_leaves(grads['params']['core']))
    assert core_grad_norm == 0.0


def test_sql_bellman_tau_decoupled_and_hard_max():
    T, B = 5, 2
    d, tau_policy, min_iters = 0.995, 0.05, 1
    q_t = jnp.array([
        [[0.20, 0.50], [0.10, 0.40]],
        [[0.35, 0.60], [0.25, 0.55]],
        [[0.70, 0.45], [0.40, 0.65]],
        [[0.80, 0.75], [0.60, 0.80]],
        [[0.85, 0.10], [0.90, 0.10]],
    ], dtype=jnp.float32)
    lp_t = jax.nn.log_softmax(q_t / tau_policy, axis=-1)
    G = jnp.array([0.8, 0.95], dtype=jnp.float32)
    V = jnp.array([0.65, 0.72], dtype=jnp.float32)
    c = jnp.array([3, 5], dtype=jnp.int32)

    # bellman_tau=None matches bellman_tau=tau_policy
    _, q_default, _ = sac_halt_losses(q_t, lp_t, G, c, d, tau_policy, min_iters, baseline=V, sql=True)
    _, q_same, _ = sac_halt_losses(q_t, lp_t, G, c, d, tau_policy, min_iters, baseline=V, sql=True, bellman_tau=tau_policy)
    np.testing.assert_allclose(float(q_default), float(q_same), atol=1e-6)

    # bellman_tau=0.0 matches hard-max hand calculation (and approaches small bellman_tau)
    pi_hard, q_hard, m_hard = sac_halt_losses(q_t, lp_t, G, c, d, tau_policy, min_iters, baseline=V, sql=True, bellman_tau=0.0)
    _, q_tiny, _ = sac_halt_losses(q_t, lp_t, G, c, d, tau_policy, min_iters, baseline=V, sql=True, bellman_tau=1e-5)
    assert float(pi_hard) == 0.0
    np.testing.assert_allclose(float(q_hard), float(q_tiny), atol=1e-5)

    # Hand-check continue target with hard max (cap row T uses Q_halt, not max)
    W_hard = jnp.where(jnp.arange(1, T + 1)[:, None] == T, q_t[..., 0], jnp.max(q_t, axis=-1))
    W_next = jnp.concatenate([W_hard[1:], W_hard[-1:]], axis=0)
    cont_target = d * W_next - (1.0 - d) * V[None]
    cont_mask = (jnp.arange(1, T + 1)[:, None] >= min_iters) & (jnp.arange(1, T + 1)[:, None] < c[None])
    expected_cont = 0.5 * jnp.sum(jnp.where(cont_mask, (q_t[..., 1] - cont_target) ** 2, 0.0)) / jnp.sum(cont_mask)
    np.testing.assert_allclose(float(m_hard['halt_q_cont_loss']), float(expected_cont), atol=1e-6)


def test_deterministic_eval_is_causal_per_pass_greedy():
    # Construct head_t where p(c) mode differs from first pass with h_n >= 0.5:
    # pass 1: h_1 = 0.45 (< 0.5 -> continue), pass 2: h_2 = 0.60 (>= 0.5 -> halt),
    # pass 3..4: h_3 = 0.10.
    # Notice p(c=1) = 0.45 > p(c=2) = 0.55 * 0.60 = 0.33, so argmax p(c) would pick c=1,
    # whereas causal per-pass argmax_a p(a | h_n) picks c=2!
    net = FPRMMemHaltActorValue(
        m=3, n=3,
        config=FPRMConfig(d_model=16, num_heads=2, num_layers=1, mlp_round_to=16),
        max_think_iters=4, min_think_iters=1, halting=True, halt_criterion='sigmoid',
        value_iters=1, output_dim_1=4, obs_channels=4,
        action_head='readout', cell_pos_embed=True, has_cell_mask=True,
    )
    # Test _halt directly with crafted head_t [T=4, B=2, 2]:
    # b=0: pass 1 logit < 0 (h=0.45), pass 2 logit > 0 (h=0.60) -> causal greedy = 2
    # b=1: all passes logit < 0 -> causal greedy = 4 (cap)
    head_t = jnp.array([
        [[-0.2, 0.0], [-0.5, 0.0]],
        [[+0.4, 0.0], [-0.5, 0.0]],
        [[-2.0, 0.0], [-0.5, 0.0]],
        [[-2.0, 0.0], [-0.5, 0.0]],
    ], dtype=jnp.float32)
    sig_next = jnp.ones((4, 2), dtype=jnp.float32)
    params = net.init(jax.random.PRNGKey(0), x=jnp.ones((2, 3 * 3 * 4), dtype=jnp.float32))
    (c, _), _ = net.apply(
        params, head_t, sig_next, None, None, 2, 4, (2,),
        method=FPRMMemHaltActorValue._halt, mutable=['intermediates'],
    )
    np.testing.assert_array_equal(np.asarray(c), np.array([2, 4], dtype=np.int32))
