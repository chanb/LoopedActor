"""Unit tests for bounded latent-conditioned soft threshold halting (kl_sigmoid / l2_sigmoid)."""

import math
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.fprm import FPRMConfig  # noqa: E402
from models.fprm_mem_halt import FPRMMemHaltActorValue, _KL_EPS  # noqa: E402


@pytest.mark.parametrize('criterion', ['kl_sigmoid', 'l2_sigmoid'])
def test_latent_thresh_init_matches_lookahead_signal_and_is_bounded(criterion):
    thresh = 1e-2 if criterion == 'kl_sigmoid' else 2e-1
    alpha, mod_max = 2.5, 3.0
    net = FPRMMemHaltActorValue(
        m=3, n=3,
        config=FPRMConfig(d_model=16, num_heads=2, num_layers=1, mlp_round_to=16),
        max_think_iters=4, min_think_iters=1, halting=True, halt_criterion=criterion,
        halt_threshold=thresh, halt_thresh_alpha=alpha, halt_thresh_mod_max=mod_max,
        halt_q_head=True, value_iters=1, output_dim_1=4, obs_channels=4,
        action_head='readout', cell_pos_embed=True, has_cell_mask=True,
    )
    x = jax.random.uniform(jax.random.PRNGKey(0), (3, 3 * 3 * 4))
    params = net.init(jax.random.PRNGKey(1), x=x)

    # At init (w=0, b=0), halt_prob must equal sigmoid(alpha * (log(thresh) - log(S_(n+1) + eps))).
    (_, _), inter = net.apply(params, x, None, mutable=['intermediates'], halt_key=jax.random.PRNGKey(2))
    log_sig = np.asarray(inter['intermediates']['halt_log_sig_t'][0])
    h_prob = np.asarray(inter['intermediates']['halt_prob'][0])
    expected = 1.0 / (1.0 + np.exp(-alpha * (math.log(thresh) - log_sig)))
    np.testing.assert_allclose(h_prob, expected, atol=1e-5)

    # Even with huge weights w, latent modulation is strictly bounded by +/- mod_max.
    big_w = jax.tree_util.tree_map(lambda v: v, params)
    big_w['params']['halt_linear']['kernel'] = jnp.ones_like(params['params']['halt_linear']['kernel']) * 1e4
    (_, _), inter_big = net.apply(big_w, x, None, mutable=['intermediates'], halt_key=jax.random.PRNGKey(2))
    h_big = np.asarray(inter_big['intermediates']['halt_prob'][0])
    max_expected = 1.0 / (1.0 + np.exp(-alpha * (math.log(thresh) + mod_max - log_sig)))
    min_expected = 1.0 / (1.0 + np.exp(-alpha * (math.log(thresh) - mod_max - log_sig)))
    assert np.all(h_big <= max_expected + 1e-5)
    assert np.all(h_big >= min_expected - 1e-5)

    # Gradients flow cleanly into halt_linear without touching core when halt_head_grad=False.
    def loss_fn(p):
        (_, _), it = net.apply(p, x, None, mutable=['intermediates'], halt_steps=jnp.array([2, 3, 4], jnp.int32))
        return -jnp.mean(it['intermediates']['halt_log_prob'][0])

    grads = jax.grad(loss_fn)(params)
    assert np.linalg.norm(np.asarray(grads['params']['halt_linear']['kernel'])) > 0.0
    assert float(jnp.abs(grads['params']['halt_linear']['bias'][0])) > 0.0
    core_grad = sum(float(jnp.linalg.norm(v)) for v in jax.tree_util.tree_leaves(grads['params']['core']))
    assert core_grad == 0.0
