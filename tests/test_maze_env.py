"""Unit tests for envs/maze_env.py, data_scripts/build_maze_banks.py, envs/utils.py, and FPRMMemHaltActorValue."""

import argparse
import os
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from data_scripts.build_maze_banks import (
    bfs_distances,
    build_size_pool,
    compose_upto_n_bank,
    embed_maze,
    generate_braided_maze,
)
from envs.maze_env import MazeEnv, default_config, pack_bank, render_ascii
from envs.utils import make_env
from models.fprm import FPRMConfig
from models.fprm_mem_halt import FPRMMemHaltActorValue
from utils.wrapper import EvalWrapper, wrap_env


def _make_synthetic_upto_bank(n: int = 7, train_mazes: int = 8, test_mazes: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    tr_pools, te_pools = {}, {}
    for k in range(3, n + 1, 2):
        tr, te, _, _ = build_size_pool(
            k, train_mazes=train_mazes, test_mazes=test_mazes, pairs_per_maze=2, braid_prob=0.2, rng=rng,
        )
        tr_pools[k], te_pools[k] = tr, te
    tr_data = compose_upto_n_bank(tr_pools, n)
    te_data = compose_upto_n_bank(te_pools, n)
    return (
        tr_data,
        te_data,
        pack_bank(tr_data['walls'], tr_data['start'], tr_data['goal'], tr_data['opt'], maze_size=tr_data['maze_size']),
        pack_bank(te_data['walls'], te_data['start'], te_data['goal'], te_data['opt'], maze_size=te_data['maze_size']),
    )


def test_braided_maze_connected_and_upto_n_nested_disjoint():
    rng = np.random.default_rng(42)
    for k in (3, 5, 7, 9):
        w = generate_braided_maze(k, rng, braid_prob=0.2)
        assert w.shape == (k, k)
        open_cells = np.argwhere(w == 0)
        dist = bfs_distances(w, (int(open_cells[0, 0]), int(open_cells[0, 1])))
        for r, c in open_cells:
            assert dist[r, c] >= 0, f"disconnected open cell {(r, c)} in {k}x{k} maze"

    # Embedding a 3x3 maze into 7x7 must pad [3:, :] and [:, 3:] with walls (1).
    w3 = generate_braided_maze(3, rng, braid_prob=0.2)
    padded = embed_maze(w3, 7)
    assert padded.shape == (7, 7)
    assert np.array_equal(padded[:3, :3], w3)
    assert np.all(padded[3:, :] == 1) and np.all(padded[:, 3:] == 1)

    # Disjoint train/test wall layouts for every k (including tiny k=3) and strictly growing |S|.
    tr_pools, te_pools = {}, {}
    for k in (3, 5, 7):
        tr, te, tr_keys, te_keys = build_size_pool(
            k, train_mazes=12, test_mazes=4, pairs_per_maze=2, braid_prob=0.2, rng=rng,
        )
        assert tr_keys.isdisjoint(te_keys), f"train/test leak at k={k}"
        tr_pools[k], te_pools[k] = tr, te

    b5 = compose_upto_n_bank(tr_pools, 5, canvas_size=7)
    b7 = compose_upto_n_bank(tr_pools, 7, canvas_size=7)
    assert b5['walls'].shape[1:] == (7, 7) and b7['walls'].shape[1:] == (7, 7)
    assert set(np.unique(b5['maze_size']).tolist()) == {3, 5}
    assert set(np.unique(b7['maze_size']).tolist()) == {3, 5, 7}
    assert int(b7['num_reachable_states']) > int(b5['num_reachable_states']) > 0
    # Every embedded instance's start/goal must lie inside its active k x k region and be open.
    for i in range(len(b7['opt'])):
        k = int(b7['maze_size'][i])
        sr, sc = b7['start'][i]
        gr, gc = b7['goal'][i]
        assert 0 <= sr < k and 0 <= sc < k and 0 <= gr < k and 0 <= gc < k
        assert b7['walls'][i, sr, sc] == 0 and b7['walls'][i, gr, gc] == 0
        if k < 7:
            assert np.all(b7['walls'][i, k:, :] == 1) and np.all(b7['walls'][i, :, k:] == 1)


def test_deterministic_navigation_and_wall_padding_noop():
    # Active 3x3 open corridor embedded in 5x5 (rows/cols >= 3 are wall padding).
    w3 = np.ones((3, 3), dtype=np.int32)
    w3[0, :] = 0
    walls = embed_maze(w3, 5)
    bank = pack_bank(walls[None], np.array([[0, 0]]), np.array([[0, 2]]), np.array([2]), maze_size=np.array([3]))

    cfg = default_config()
    cfg.grid_size = 5
    cfg.slip_prob = 0.0
    env = MazeEnv(cfg, train_bank=bank, eval_bank=bank)

    state = env.reset(jax.random.PRNGKey(0))
    assert state.obs.shape == (5 * 5 * 4,)
    assert env.observation_size == 100 and env.goal_size == 0 and env.action_size == 4 and env.has_cell_mask
    obs_grid = np.asarray(state.obs).reshape(5, 5, 4)
    assert np.all(obs_grid[:3, :3, 3] == 1.0)
    assert np.all(obs_grid[3:, :, 3] == 0.0) and np.all(obs_grid[:, 3:, 3] == 0.0)

    # Move up (out of bounds) and down (into wall) -> no-op.
    s1 = env.step(state, jnp.int32(0))
    assert np.array_equal(np.asarray(s1.data.pos), [0, 0]) and float(s1.done) == 0.0
    s2 = env.step(s1, jnp.int32(2))
    assert np.array_equal(np.asarray(s2.data.pos), [0, 0]) and float(s2.done) == 0.0

    # Two moves right reach (0, 2) -> reward=1, done=1, success=1; moving right again into padding (0, 3) is blocked.
    s = env.step(state, jnp.int32(1))
    assert float(s.reward) == 0.0 and float(s.done) == 0.0
    s = env.step(s, jnp.int32(1))
    assert float(s.reward) == 1.0 and float(s.done) == 1.0 and float(s.metrics['success']) == 1.0
    blocked = env.move(s.data.walls, s.data.pos, jnp.int32(1))
    assert np.array_equal(np.asarray(blocked), [0, 2])

    assert '@' in render_ascii(s.data.walls, s.data.pos, s.data.goal)


def test_stochastic_slip_empirical_rate():
    # Fully open 5x5 grid, agent in center (2, 2), action=0 (up): slips should go right (2, 3) or left (2, 1).
    walls = np.zeros((5, 5), dtype=np.int32)
    bank = pack_bank(walls[None], np.array([[2, 2]]), np.array([[4, 4]]), np.array([4]))

    cfg = default_config()
    cfg.grid_size = 5
    cfg.slip_prob = 0.2
    env = MazeEnv(cfg, train_bank=bank, eval_bank=bank)

    n_trials = 4000
    keys = jax.random.split(jax.random.PRNGKey(123), n_trials)
    states = jax.vmap(env.reset)(keys)
    next_states = jax.vmap(env.step)(states, jnp.zeros((n_trials,), dtype=jnp.int32))
    pos = np.asarray(next_states.data.pos)

    up_frac = np.mean((pos[:, 0] == 1) & (pos[:, 1] == 2))
    right_frac = np.mean((pos[:, 0] == 2) & (pos[:, 1] == 3))
    left_frac = np.mean((pos[:, 0] == 2) & (pos[:, 1] == 1))
    down_frac = np.mean((pos[:, 0] == 3) & (pos[:, 1] == 2))

    assert down_frac == 0.0
    assert abs(up_frac - 0.8) < 0.025
    assert abs(right_frac - 0.1) < 0.02
    assert abs(left_frac - 0.1) < 0.02


def test_max_mistakes_horizon_and_wrappers():
    _, _, tr_bank, te_bank = _make_synthetic_upto_bank(n=7, train_mazes=6, test_mazes=3, seed=1)
    cfg = default_config()
    cfg.grid_size = 7
    cfg.slip_prob = 0.15
    cfg.max_mistakes = 2
    env = MazeEnv(cfg, train_bank=tr_bank, eval_bank=te_bank)

    wrapped_train = wrap_env(env, episode_length=50, train=True)
    wrapped_eval = EvalWrapper(wrap_env(env, episode_length=50, train=False))

    keys = jax.random.split(jax.random.PRNGKey(7), 8)
    s_tr = wrapped_train.reset(keys)
    s_tr = wrapped_train.step(s_tr, jnp.zeros((8,), dtype=jnp.int32))
    assert s_tr.obs.shape == (8, 7 * 7 * 4)
    assert s_tr.info['final_obs'].shape == (8, 7 * 7 * 4)

    s_ev = wrapped_eval.eval_reset(keys)
    s_ev = wrapped_eval.step(s_ev, jnp.zeros((8,), dtype=jnp.int32))
    assert s_ev.obs.shape == (8, 7 * 7 * 4)


def test_make_env_from_saved_bank(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setattr('envs.maze_env.DATA_DIR', tmpdir)
        rng = np.random.default_rng(0)
        tr_pools, te_pools = {}, {}
        for k in (3, 5):
            tr, te, _, _ = build_size_pool(k, train_mazes=10, test_mazes=4, pairs_per_maze=2, braid_prob=0.2, rng=rng)
            tr_pools[k], te_pools[k] = tr, te
        train_data = compose_upto_n_bank(tr_pools, 5, canvas_size=9)
        test_data = compose_upto_n_bank(te_pools, 5, canvas_size=9)
        subdir = os.path.join(tmpdir, '9x9')
        os.makedirs(subdir, exist_ok=True)
        np.savez_compressed(os.path.join(subdir, 'train_upto5.npz'), **train_data)
        np.savez_compressed(os.path.join(subdir, 'test_upto5.npz'), **test_data)

        args = argparse.Namespace(
            env_id='maze-9x9-train_upto5-test_upto5',
            maze_slip_prob=0.15,
            maze_step_penalty=0.0,
            maze_episode_length=20,
            maze_eval_episode_length=0,
            maze_optimal_horizon=False,
            maze_max_mistakes=4,
        )
        env_cls, env_cfg = make_env(args)
        env = env_cls(config=env_cfg)
        assert env.m == 9 and env.n == 9 and env.obs_channels == 4 and env.has_cell_mask
        assert env_cfg.episode_length >= int(train_data['opt'].max()) + 8


@pytest.mark.parametrize('halting,cell_rope', [(False, False), (True, False), (True, True)])
def test_fprm_mem_halt_forward_on_maze(halting, cell_rope):
    _, _, tr_bank, te_bank = _make_synthetic_upto_bank(n=7, train_mazes=4, test_mazes=2, seed=2)
    cfg = default_config()
    cfg.grid_size = 7
    env = MazeEnv(cfg, train_bank=tr_bank, eval_bank=te_bank)

    net = FPRMMemHaltActorValue(
        m=env.m,
        n=env.n,
        config=FPRMConfig(d_model=32, num_heads=4, num_layers=1, mlp_round_to=32),
        max_think_iters=4,
        min_think_iters=1,
        halting=halting,
        halt_criterion='sigmoid',
        value_iters=2,
        output_dim_1=env.action_size,
        obs_channels=env.obs_channels,
        action_head=env.action_head,
        cell_pos_embed=not cell_rope,
        cell_rope=cell_rope,
        has_cell_mask=env.has_cell_mask,
    )
    # Match ppo.py: init with all-zeros observation (valid_mask all 0) must still succeed and stay finite.
    params = net.init(jax.random.PRNGKey(0), x=jnp.zeros((1, env.observation_size)))
    x = jnp.stack([env.reset(jax.random.PRNGKey(i)).obs for i in range(4)], axis=0)
    (dist, value), inter = net.apply(
        params, x, None, mutable=['intermediates'],
        **({'halt_key': jax.random.PRNGKey(1)} if halting else {}),
    )
    assert dist.logits.shape == (4, 4)
    assert value.shape == (4,)
    assert jnp.all(jnp.isfinite(dist.logits))
    assert jnp.all(jnp.isfinite(value))
    c = inter['intermediates']['fp_iterations'][0]
    assert c.shape == (4,)
    if not halting:
        assert np.all(np.asarray(c) == 4)
    else:
        assert np.all((np.asarray(c) >= 1) & (np.asarray(c) <= 4))


@pytest.mark.parametrize('cell_rope', [False, True])
def test_cell_mask_zero_attention_influence(cell_rope):
    """Corrupting padded cells (valid_mask=0) must produce bit-identical actor logits, critic value, and latent_res."""
    w3 = np.ones((3, 3), dtype=np.int32)
    w3[0, :] = 0
    walls = embed_maze(w3, 7)
    bank = pack_bank(walls[None], np.array([[0, 0]]), np.array([[0, 2]]), np.array([2]), maze_size=np.array([3]))
    cfg = default_config()
    cfg.grid_size = 7
    env = MazeEnv(cfg, train_bank=bank, eval_bank=bank)

    net = FPRMMemHaltActorValue(
        m=7, n=7,
        config=FPRMConfig(d_model=32, num_heads=4, num_layers=1, mlp_round_to=32),
        max_think_iters=4, min_think_iters=1, halting=True, halt_criterion='sigmoid',
        value_iters=2, output_dim_1=4, obs_channels=4, action_head='readout',
        cell_pos_embed=not cell_rope, cell_rope=cell_rope, has_cell_mask=True,
    )
    obs = env.reset(jax.random.PRNGKey(0)).obs[None]  # [1, 7*7*4]
    params = net.init(jax.random.PRNGKey(0), x=obs)

    # Arbitrarily corrupt channels 0..2 on every padded cell (outside [0:3, 0:3]), keeping valid_mask (channel 3) = 0.
    grid = np.asarray(obs).reshape(1, 7, 7, 4).copy()
    rng = np.random.default_rng(99)
    pad = grid[..., 3] == 0.0
    grid[pad, :3] = rng.normal(size=(int(pad.sum()), 3)).astype(np.float32) * 10.0
    obs_corrupt = jnp.asarray(grid.reshape(1, -1))

    (d1, v1), i1 = net.apply(params, obs, None, mutable=['intermediates'], halt_key=jax.random.PRNGKey(5))
    (d2, v2), i2 = net.apply(params, obs_corrupt, None, mutable=['intermediates'], halt_key=jax.random.PRNGKey(5))

    np.testing.assert_allclose(np.asarray(d1.logits), np.asarray(d2.logits), atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(np.asarray(v1), np.asarray(v2), atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(
        np.asarray(i1['intermediates']['latent_residual_t'][0]),
        np.asarray(i2['intermediates']['latent_residual_t'][0]),
        atol=1e-6, rtol=0.0,
    )


def test_zipfian_maze_size_sampling():
    _, _, tr_bank, te_bank = _make_synthetic_upto_bank(n=7, train_mazes=8, test_mazes=4, seed=3)
    n_trials = 6000
    keys = jax.random.split(jax.random.PRNGKey(42), n_trials)

    # Zipf(s=1.0) over k in {3, 5, 7}: P(r) ~ [1, 1/2, 1/3] -> [6/11, 3/11, 2/11]
    cfg = default_config()
    cfg.grid_size = 7
    cfg.size_zipf_s = 1.0
    env = MazeEnv(cfg, train_bank=tr_bank, eval_bank=te_bank)
    expected_s1 = np.array([1.0, 0.5, 1.0 / 3.0])
    expected_s1 /= expected_s1.sum()
    for reset_fn in (env.reset, env.eval_reset):
        sizes = np.asarray(jax.vmap(reset_fn)(keys).data.maze_size)
        emp = np.array([np.mean(sizes == k) for k in (3, 5, 7)])
        np.testing.assert_allclose(emp, expected_s1, atol=0.025)

    # Steeper Zipf(s=2.0) puts even more mass on smaller mazes: [1, 1/4, 1/9]
    cfg2 = default_config()
    cfg2.grid_size = 7
    cfg2.size_zipf_s = 2.0
    env2 = MazeEnv(cfg2, train_bank=tr_bank, eval_bank=te_bank)
    expected_s2 = np.array([1.0, 0.25, 1.0 / 9.0])
    expected_s2 /= expected_s2.sum()
    sizes2 = np.asarray(jax.vmap(env2.reset)(keys).data.maze_size)
    emp2 = np.array([np.mean(sizes2 == k) for k in (3, 5, 7)])
    np.testing.assert_allclose(emp2, expected_s2, atol=0.025)

    # Legacy mode (size_zipf_s < 0): eval_reset draws uniformly across the bank (equal counts per size -> 1/3 each)
    cfg_leg = default_config()
    cfg_leg.grid_size = 7
    cfg_leg.size_zipf_s = -1.0
    env_leg = MazeEnv(cfg_leg, train_bank=tr_bank, eval_bank=te_bank)
    sizes_leg = np.asarray(jax.vmap(env_leg.eval_reset)(keys).data.maze_size)
    emp_leg = np.array([np.mean(sizes_leg == k) for k in (3, 5, 7)])
    np.testing.assert_allclose(emp_leg, np.full(3, 1.0 / 3.0), atol=0.025)
