"""Unit tests for discrete-SAC thinking critic (ppo.sac_halt_losses + FPRMMemHaltActorValue.halt_q_head)."""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.fprm import FPRMConfig  # noqa: E402
from models.fprm_mem_halt import FPRMMemHaltActorValue  # noqa: E402
from ppo import compute_gae, sac_halt_losses  # noqa: E402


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


def test_sql_halt_q_mlp_single_and_double():
    tau = 0.05
    d_model = 16
    x = jnp.ones((2, 3 * 3 * 4), dtype=jnp.float32)
    G = jnp.array([1.0, 0.5], dtype=jnp.float32)
    V = jnp.array([0.7, 0.4], dtype=jnp.float32)
    c = jnp.array([2, 4], dtype=jnp.int32)

    for double_q in (False, True):
        net = FPRMMemHaltActorValue(
            m=3, n=3,
            config=FPRMConfig(d_model=d_model, num_heads=2, num_layers=1, mlp_round_to=16),
            max_think_iters=4, min_think_iters=1, halting=True, halt_criterion='sigmoid',
            halt_q_head=True, halt_q_policy=True, halt_double_q=double_q, halt_q_mlp=True,
            halt_soft_tau=tau, value_iters=1, output_dim_1=4, obs_channels=4,
            action_head='readout', cell_pos_embed=True, has_cell_mask=True,
        )
        params = net.init(jax.random.PRNGKey(0), x=x)
        p = params['params']
        assert 'halt_q_hidden' in p and 'halt_q_linear' in p
        assert p['halt_q_hidden']['kernel'].shape == (d_model, d_model)
        assert p['halt_q_linear']['kernel'].shape == (d_model, 2)
        if double_q:
            assert 'halt_q_hidden_2' in p and 'halt_q_linear_2' in p
            assert p['halt_q_hidden_2']['kernel'].shape == (d_model, d_model)
        else:
            assert 'halt_q_hidden_2' not in p
            # Zero-initialized output layer => q_t == 0 and halt_prob == 0.5 at init.
            (_, _), inter0 = net.apply(params, x, None, mutable=['intermediates'], halt_steps=c)
            np.testing.assert_allclose(np.asarray(inter0['intermediates']['halt_q_t'][0]), 0.0, atol=1e-7)
            np.testing.assert_allclose(np.asarray(inter0['intermediates']['halt_prob'][0]), 0.5, atol=1e-6)

        # Perturb output layer(s) so hidden layer also gets non-zero gradients on backward pass.
        p_upd = {
            **p,
            'halt_q_linear': {
                'kernel': jax.random.normal(jax.random.PRNGKey(1), (d_model, 2)) * 0.1,
                'bias': jnp.array([0.02, -0.03], dtype=jnp.float32),
            },
        }
        if double_q:
            p_upd['halt_q_linear_2'] = {
                'kernel': jax.random.normal(jax.random.PRNGKey(2), (d_model, 2)) * 0.1,
                'bias': jnp.array([-0.01, 0.02], dtype=jnp.float32),
            }
        params_upd = {'params': p_upd}

        (_, _), inter = net.apply(params_upd, x, None, mutable=['intermediates'], halt_steps=c)
        q_t = inter['intermediates']['halt_q_t'][0]
        q_pol = jnp.minimum(q_t, inter['intermediates']['halt_q_t2'][0]) if double_q else q_t
        lp_t = inter['intermediates']['halt_step_log_probs'][0]
        np.testing.assert_allclose(np.asarray(lp_t), np.asarray(jax.nn.log_softmax(q_pol / tau, axis=-1)), atol=1e-6)

        def loss_fn(pr):
            (_, _), it = net.apply(pr, x, None, mutable=['intermediates'], halt_steps=c)
            q1 = it['intermediates']['halt_q_t'][0]
            q2 = it['intermediates']['halt_q_t2'][0] if double_q else None
            pi_l, q_l, _ = sac_halt_losses(
                q1, it['intermediates']['halt_step_log_probs'][0],
                G, c, 0.995, tau, 1, baseline=V, sql=True, q_t2=q2,
            )
            return pi_l + q_l

        grads = jax.grad(loss_fn)(params_upd)['params']
        for name in (('halt_q_hidden', 'halt_q_linear', 'halt_q_hidden_2', 'halt_q_linear_2') if double_q else ('halt_q_hidden', 'halt_q_linear')):
            assert np.all(np.isfinite(np.asarray(grads[name]['kernel'])))
            assert np.linalg.norm(np.asarray(grads[name]['kernel'])) > 0.0
            assert np.linalg.norm(np.asarray(grads[name]['bias'])) > 0.0
        core_grad_norm = sum(float(jnp.linalg.norm(v)) for v in jax.tree_util.tree_leaves(grads['core']))
        assert core_grad_norm == 0.0


def test_sql_halt_head_grad_and_scale():
    tau = 0.05
    d_model = 16
    x = jnp.ones((2, 3 * 3 * 4), dtype=jnp.float32)
    G = jnp.array([1.0, 0.5], dtype=jnp.float32)
    V = jnp.array([0.7, 0.4], dtype=jnp.float32)
    c = jnp.array([2, 4], dtype=jnp.int32)

    for use_mlp in (False, True):
        def make_net(head_grad, grad_scale=1.0):
            return FPRMMemHaltActorValue(
                m=3, n=3,
                config=FPRMConfig(d_model=d_model, num_heads=2, num_layers=1, mlp_round_to=16),
                max_think_iters=4, min_think_iters=1, halting=True, halt_criterion='sigmoid',
                halt_q_head=True, halt_q_policy=True, halt_q_mlp=use_mlp,
                halt_head_grad=head_grad, halt_head_grad_scale=grad_scale,
                halt_soft_tau=tau, value_iters=1, output_dim_1=4, obs_channels=4,
                action_head='readout', cell_pos_embed=True, has_cell_mask=True,
            )

        net_off = make_net(False)
        net_full = make_net(True, 1.0)
        net_scaled = make_net(True, 0.1)

        params = net_full.init(jax.random.PRNGKey(0), x=x)
        # Non-zero output weights so gradients flow back through q_linear (and q_hidden) into readout_latent_t.
        params = {
            'params': {
                **params['params'],
                'halt_q_linear': {
                    'kernel': jax.random.normal(jax.random.PRNGKey(1), (d_model, 2)) * 0.1,
                    'bias': jnp.array([0.02, -0.03], dtype=jnp.float32),
                },
            }
        }

        def grad_for(net):
            def loss_fn(pr):
                (_, _), it = net.apply(pr, x, None, mutable=['intermediates'], halt_steps=c)
                pi_l, q_l, _ = sac_halt_losses(
                    it['intermediates']['halt_q_t'][0],
                    it['intermediates']['halt_step_log_probs'][0],
                    G, c, 0.995, tau, 1, baseline=V, sql=True,
                )
                return pi_l + q_l
            return jax.grad(loss_fn)(params)['params']

        g_off = grad_for(net_off)
        g_full = grad_for(net_full)
        g_scaled = grad_for(net_scaled)

        # Forward outputs are identical across grad-gating settings.
        (_, _), it_full = net_full.apply(params, x, None, mutable=['intermediates'], halt_steps=c)
        (_, _), it_scaled = net_scaled.apply(params, x, None, mutable=['intermediates'], halt_steps=c)
        np.testing.assert_allclose(
            np.asarray(it_full['intermediates']['halt_q_t'][0]),
            np.asarray(it_scaled['intermediates']['halt_q_t'][0]),
            atol=1e-7,
        )

        # Core grad: 0 when off, >0 when full, exactly 0.1x when scaled.
        off_norm = sum(float(jnp.linalg.norm(v)) for v in jax.tree_util.tree_leaves(g_off['core']))
        full_norm = sum(float(jnp.linalg.norm(v)) for v in jax.tree_util.tree_leaves(g_full['core']))
        assert off_norm == 0.0
        assert full_norm > 0.0
        for lf, ls in zip(jax.tree_util.tree_leaves(g_full['core']), jax.tree_util.tree_leaves(g_scaled['core'])):
            np.testing.assert_allclose(np.asarray(ls), 0.1 * np.asarray(lf), rtol=1e-5, atol=1e-6)

        # Q-head parameter grads are completely unaffected by halt_head_grad_scale.
        head_keys = ('halt_q_hidden', 'halt_q_linear') if use_mlp else ('halt_q_linear',)
        for k in head_keys:
            for lf, ls in zip(jax.tree_util.tree_leaves(g_full[k]), jax.tree_util.tree_leaves(g_scaled[k])):
                np.testing.assert_allclose(np.asarray(ls), np.asarray(lf), rtol=1e-6, atol=1e-7)


def test_halt_gae_lambda_zero_is_one_step_td():
    # Rollout of length 3, 2 envs: env 0 terminates at t=1, env 1 truncates at t=1.
    d = 0.995
    gamma_act = 0.99
    c = jnp.array([[2, 4], [3, 1], [1, 5]], dtype=jnp.int32)
    compute_disc = d ** (c.astype(jnp.float32) - 1.0)
    raw_rewards = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)
    rewards = raw_rewards * compute_disc
    discount = gamma_act * compute_disc
    values = jnp.array([[0.4, 0.5], [0.6, 0.3], [0.2, 0.7]], dtype=jnp.float32)
    bootstrap_value = jnp.array([0.8, 0.9], dtype=jnp.float32)
    termination = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
    truncation = jnp.array([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=jnp.float32)
    truncation_values = jnp.array([[0.6, 0.3], [0.2, 0.75], [0.8, 0.9]], dtype=jnp.float32)

    vs_td, adv_td = compute_gae(
        truncation=truncation, termination=termination, rewards=rewards,
        values=values, bootstrap_value=bootstrap_value,
        lambda_=0.0, discount=discount, truncation_values=truncation_values,
    )
    # Exact 1-step TD target: r_t * d^(c-1) + gamma_act * d^(c-1) * (1 - term_t) * V_next_t
    v_next = jnp.array([[0.6, 0.3], [0.2, 0.75], [0.8, 0.9]], dtype=jnp.float32)
    expected_vs = rewards + discount * (1.0 - termination) * v_next
    np.testing.assert_allclose(np.asarray(vs_td), np.asarray(expected_vs), atol=1e-6)
    np.testing.assert_allclose(np.asarray(adv_td), np.asarray(expected_vs - values), atol=1e-6)


def test_sac_halt_losses_is_mse_unbiased_gating_and_double_q():
    # 1. Exact unbiasedness under action enumeration a ~ pi_c(. | s):
    #    T = 4, c = 3, A = 3 actions. Pass 1 is gated out (max_a pi_1/pi_3 > rho_max),
    #    pass 2 passes the state-only gate (max_a pi_2/pi_3 <= rho_max).
    T, A = 4, 3
    d, tau, min_iters, rho_max = 0.95, 0.05, 1, 3.0
    pi_1 = jnp.array([0.80, 0.15, 0.05], dtype=jnp.float32)  # max ratio vs pi_3 is 0.80/0.10 = 8.0 > 3.0 (rejected)
    pi_2 = jnp.array([0.20, 0.50, 0.30], dtype=jnp.float32)  # max ratio vs pi_3 is 0.20/0.10 = 2.0 <= 3.0 (accepted)
    pi_3 = jnp.array([0.10, 0.60, 0.30], dtype=jnp.float32)  # acting policy at c = 3
    pi_4 = jnp.array([0.05, 0.90, 0.05], dtype=jnp.float32)  # pass > c (must be ignored)
    policy_lp = jnp.log(jnp.stack([pi_1, pi_2, pi_3, pi_4], axis=0))[:, None, :]  # [T, 1, A]
    r_a = jnp.array([0.2, 1.0, 0.5], dtype=jnp.float32)  # post-halt return for each action a
    c = jnp.array([3], dtype=jnp.int32)
    V = jnp.array([0.6], dtype=jnp.float32)

    q_true_2 = float(jnp.sum(pi_2 * r_a))
    q_true_3 = float(jnp.sum(pi_3 * r_a))

    for disc_center, baseline in ((False, None), (False, V), (True, V)):
        b_val = 0.0 if baseline is None else float(V[0])
        q_star_2 = (d ** 1) * q_true_2 - b_val if disc_center else q_true_2 - b_val
        q_star_3 = (d ** 2) * q_true_3 - b_val if disc_center else q_true_3 - b_val
        q_t = jnp.array([
            [[0.123, 0.0]],
            [[q_star_2, 0.0]],
            [[q_star_3, 0.0]],
            [[9.999, 0.0]],
        ], dtype=jnp.float32)
        lp_t = jax.nn.log_softmax(q_t / tau, axis=-1)

        # Expected gradient over a ~ pi_3 of q_halt_loss wrt q_t[..., 0] must be 0 at q_star!
        exp_grad = jnp.zeros_like(q_t)
        exp_rho = 0.0
        for a in range(A):
            G_a = jnp.array([r_a[a] * (d ** 2)], dtype=jnp.float32)  # carries d^(c - 1)
            act = jnp.array([a], dtype=jnp.int32)

            def halt_loss_fn(q):
                _, _, m = sac_halt_losses(
                    q, lp_t, G_a, c, d, tau, min_iters, baseline=baseline, sql=True,
                    disc_center=disc_center, policy_lp_t=policy_lp, action=act, is_rho_max=rho_max,
                )
                return m['halt_q_halt_loss']

            g = jax.grad(halt_loss_fn)(q_t)
            _, _, m = sac_halt_losses(
                q_t, lp_t, G_a, c, d, tau, min_iters, baseline=baseline, sql=True,
                disc_center=disc_center, policy_lp_t=policy_lp, action=act, is_rho_max=rho_max,
            )
            # Pass 1 was rejected by state-only gate (even for a=1 where rho=0.15/0.60=0.25 <= 3.0!).
            assert float(g[0, 0, 0]) == 0.0
            # Pass 4 (> c) has strictly zero gradient (zero lookahead).
            assert float(g[3, 0, 0]) == 0.0
            assert float(m['halt_is_accept_rate']) == 0.5  # 1 of 2 pre-c passes accepted
            exp_grad = exp_grad + pi_3[a] * g
            exp_rho = exp_rho + float(pi_3[a]) * float(m['halt_is_rho_mean'])

        np.testing.assert_allclose(float(exp_grad[1, 0, 0]), 0.0, atol=1e-6)
        np.testing.assert_allclose(float(exp_grad[2, 0, 0]), 0.0, atol=1e-6)
        np.testing.assert_allclose(exp_rho, 1.0, atol=1e-6)

    # 2. Zero gradient leakage into policy_lp_t and Clipped Double-Q batch split check.
    q1 = jnp.ones((T, 2, 2), dtype=jnp.float32) * 0.3
    q2 = jnp.ones((T, 2, 2), dtype=jnp.float32) * 0.5
    lp2 = jax.nn.log_softmax(jnp.minimum(q1, q2) / tau, axis=-1)
    policy_lp_2 = jnp.broadcast_to(policy_lp, (T, 2, A))
    G2 = jnp.array([0.8, 0.9], dtype=jnp.float32)
    c2 = jnp.array([3, 3], dtype=jnp.int32)
    act2 = jnp.array([1, 2], dtype=jnp.int32)

    g_plp = jax.grad(
        lambda plp: sac_halt_losses(
            q1, lp2, G2, c2, d, tau, min_iters, sql=True, q_t2=q2,
            policy_lp_t=plp, action=act2, is_rho_max=rho_max,
        )[1]
    )(policy_lp_2)
    assert np.all(np.asarray(g_plp) == 0.0)

    g_q1, g_q2 = jax.grad(
        lambda a, b: sac_halt_losses(
            a, lp2, G2, c2, d, tau, min_iters, sql=True, q_t2=b,
            policy_lp_t=policy_lp_2, action=act2, is_rho_max=rho_max,
        )[1],
        argnums=(0, 1),
    )(q1, q2)
    # q1 trains only on even batch idx (0), q2 only on odd batch idx (1).
    assert np.all(np.asarray(g_q1[:, 1, 0]) == 0.0)
    assert np.all(np.asarray(g_q2[:, 0, 0]) == 0.0)
    assert float(g_q1[1, 0, 0]) != 0.0 and float(g_q1[2, 0, 0]) != 0.0  # pass 2 (IS) + pass 3 (on-policy)
    assert float(g_q2[1, 1, 0]) != 0.0 and float(g_q2[2, 1, 0]) != 0.0




