"""LightsOutEnv tests: initial != goal even on non-invertible grids (CPU, fast)."""
import jax
import jax.numpy as jnp
import pytest

from envs.lightsout_env import LightsOutEnv, default_config


@pytest.mark.parametrize('m,n', [(4, 4), (5, 5), (5, 4)])
def test_reset_never_produces_initial_equal_goal(m, n):
    cfg = default_config()
    cfg.m, cfg.n = m, n
    env = LightsOutEnv(cfg)
    keys = jax.random.split(jax.random.PRNGKey(0), 4096)
    for fn in (env.reset, env.eval_reset):
        st = jax.jit(jax.vmap(fn))(keys)
        same = jnp.all(st.obs == st.info['target_goal'], axis=-1)
        assert not bool(jnp.any(same)), f'{m}x{n} produced {int(jnp.sum(same))} already-solved resets'


def test_max_mistakes_per_episode_horizon():
    import types
    from envs.lightsout_env import LightsOutData
    from envs.utils import make_env
    # 5x4 invertible grid with max_mistakes=1: horizon is dist + 2, and make_env ensures outer caps cover it.
    args = types.SimpleNamespace(env_id='lightsout-5x4', lightsout_episode_length=10,
                                 lightsout_eval_episode_length=20, lightsout_max_mistakes=1)
    cls, cfg = make_env(args)
    assert cfg.episode_length >= 9 + 2 and cfg.eval_episode_length >= 19 + 2
    env = cls(cfg)
    grid = jnp.zeros(20, jnp.float32)
    goal = ((env.press[0] + env.press[1]) % 2).astype(jnp.float32)
    st0 = env._make_state(jax.random.PRNGKey(0), LightsOutData(grid=grid, goal=goal, dist=jnp.int32(2), t=jnp.int32(0)))

    # 1 mistake (press 2, undo 2) + optimal (0, 1) -> solved on step 4 (= dist + 2): success=1, done=1
    st = st0
    for a in (2, 2, 0, 1):
        st = env.step(st, jnp.int32(a))
    assert float(st.done) == 1.0 and float(st.metrics['success']) == 1.0 and float(st.reward) == 1.0

    # 2 mistakes (never solved by step 4 = dist + 2) -> terminates on step 4 with success=0, reward=0
    st = st0
    for step, a in enumerate((2, 3, 4, 5), start=1):
        st = env.step(st, jnp.int32(a))
        assert float(st.done) == (1.0 if step == 4 else 0.0)
    assert float(st.metrics['success']) == 0.0 and float(st.reward) == 0.0
