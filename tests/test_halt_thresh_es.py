"""Unit tests for per-env 1-D ES halt_threshold adaptation (ppo.es_threshold_update + FPRMMemHaltActorValue)."""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.fprm import FPRMConfig  # noqa: E402
from models.fprm_mem_halt import FPRMMemHaltActorValue  # noqa: E402
from ppo import es_threshold_update  # noqa: E402


def test_es_threshold_update_direction_and_clamping():
    log_theta = jnp.log(jnp.array(1e-3, jnp.float32))
    eps = jnp.array([1.0, 0.5, -1.0, -0.5], jnp.float32)  # antithetic
    log_min, log_max = float(np.log(1e-6)), float(np.log(10.0))

    # Higher eps -> higher fitness: log_theta should increase.
    new_up, corr_up, _ = es_threshold_update(log_theta, eps, fitness=2.0 * eps + 1.0, lr=0.15, log_min=log_min, log_max=log_max)
    assert float(corr_up) > 0.5
    assert float(new_up) > float(log_theta)

    # Higher eps -> lower fitness: log_theta should decrease.
    new_dn, corr_dn, _ = es_threshold_update(log_theta, eps, fitness=-2.0 * eps + 1.0, lr=0.15, log_min=log_min, log_max=log_max)
    assert float(corr_dn) < -0.5
    assert float(new_dn) < float(log_theta)

    # Constant fitness -> zero update.
    new_eq, corr_eq, f_std = es_threshold_update(log_theta, eps, fitness=jnp.ones_like(eps), lr=0.15, log_min=log_min, log_max=log_max)
    assert float(f_std) == 0.0 and float(corr_eq) == 0.0
    np.testing.assert_allclose(float(new_eq), float(log_theta), atol=1e-7)

    # Clamping bounds respected.
    clamped_hi, _, _ = es_threshold_update(jnp.array(log_max - 0.01, jnp.float32), eps, fitness=eps, lr=1.0, log_min=log_min, log_max=log_max)
    clamped_lo, _, _ = es_threshold_update(jnp.array(log_min + 0.01, jnp.float32), eps, fitness=-eps, lr=1.0, log_min=log_min, log_max=log_max)
    np.testing.assert_allclose(float(clamped_hi), log_max, atol=1e-6)
    np.testing.assert_allclose(float(clamped_lo), log_min, atol=1e-6)


@pytest.mark.parametrize('criterion', ['kl', 'l2'])
def test_per_env_halt_threshold_override(criterion):
    net = FPRMMemHaltActorValue(
        m=3, n=3,
        config=FPRMConfig(d_model=16, num_heads=2, num_layers=1, mlp_round_to=16),
        max_think_iters=5, min_think_iters=1, halting=True, halt_criterion=criterion,
        halt_threshold=1e-3, value_iters=1, output_dim_1=4, obs_channels=4,
        action_head='readout', cell_pos_embed=True, has_cell_mask=True,
    )
    x_single = jax.random.uniform(jax.random.PRNGKey(0), (1, 3 * 3 * 4))
    x = jnp.concatenate([x_single, x_single], axis=0)  # identical inputs for env 0 and env 1
    params = net.init(jax.random.PRNGKey(1), x=x)

    # Per-env thresholds: tiny (never halts -> cap=5) vs huge (always halts at min_think_iters=1).
    (_, _), inter = net.apply(
        params, x, None, mutable=['intermediates'],
        halt_threshold=jnp.array([1e-12, 1e6], dtype=jnp.float32),
    )
    c = np.asarray(inter['intermediates']['fp_iterations'][0])
    assert c.tolist() == [5, 1]

    # Scalar override (eval mode) also works cleanly.
    (_, _), inter_s = net.apply(
        params, x, None, mutable=['intermediates'],
        halt_threshold=jnp.array(1e6, dtype=jnp.float32),
    )
    assert np.asarray(inter_s['intermediates']['fp_iterations'][0]).tolist() == [1, 1]
