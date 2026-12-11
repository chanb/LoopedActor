"""Unit tests for sl_maze.py (dataset construction, observation parity, and 1-step training)."""

import jax
import jax.numpy as jnp
import numpy as np
import optax

from data_scripts.build_maze_banks import bfs_distances, embed_maze
from envs.maze_env import MazeData, MazeEnv, default_config
from sl_maze import (
    Args,
    MOVES_NP,
    build_k_step_dataset,
    load_or_generate_layouts,
    make_model,
    make_sl_optimizer,
    obs_from_batch,
)


def test_obs_matches_maze_env():
    """obs_from_batch must match MazeEnv._obs bit-for-bit on a 7x7 canvas for k in {3, 5, 7}."""
    args = Args(max_size=7, min_size=3, train_mazes_per_size=4, test_mazes_per_size=2, generate_if_missing=True)
    (tr_walls, tr_sizes), _, _ = load_or_generate_layouts(args, canvas_size=7)
    ds = build_k_step_dataset(tr_walls, tr_sizes, max_dist=1)

    # Pick one sample per sub-maze size k in {3, 5, 7}.
    idxs = [int(np.where(ds['maze_size'] == k)[0][0]) for k in (3, 5, 7)]
    idx_arr = jnp.asarray(idxs, dtype=jnp.int32)
    batch_obs = obs_from_batch(
        jnp.asarray(ds['unique_walls']),
        jnp.asarray(ds['layout_idx'])[idx_arr],
        jnp.asarray(ds['pos'])[idx_arr],
        jnp.asarray(ds['goal'])[idx_arr],
        jnp.asarray(ds['maze_size'])[idx_arr],
    )

    cfg = default_config()
    cfg.grid_size = 7
    dummy_bank = {
        'walls': jnp.asarray(tr_walls),
        'start': jnp.zeros((len(tr_walls), 2), jnp.int32),
        'goal': jnp.zeros((len(tr_walls), 2), jnp.int32),
        'opt': jnp.ones((len(tr_walls),), jnp.int32),
        'maze_size': jnp.asarray(tr_sizes, jnp.int32),
        'slice_start': jnp.array([0], jnp.int32),
        'slice_count': jnp.array([len(tr_walls)], jnp.int32),
        'size_order': jnp.arange(len(tr_walls), dtype=jnp.int32),
        'size_slice_start': jnp.array([0], jnp.int32),
        'size_slice_count': jnp.array([len(tr_walls)], jnp.int32),
    }
    env = MazeEnv(cfg, train_bank=dummy_bank, eval_bank=dummy_bank)

    for b_i, s_i in enumerate(idxs):
        li = int(ds['layout_idx'][s_i])
        data = MazeData(
            walls=jnp.asarray(ds['unique_walls'][li], jnp.int32),
            pos=jnp.asarray(ds['pos'][s_i], jnp.int32),
            goal=jnp.asarray(ds['goal'][s_i], jnp.int32),
            opt=jnp.array(1, jnp.int32),
            maze_size=jnp.array(int(ds['maze_size'][s_i]), jnp.int32),
            t=jnp.array(0, jnp.int32),
        )
        ref_obs = env._obs(data)
        np.testing.assert_array_equal(np.asarray(batch_obs[b_i]), np.asarray(ref_obs))


def test_k1_targets_unique_and_exact():
    """For K=1, every optimal target must be one-hot and stepping along it must reach the goal."""
    args = Args(max_size=7, min_size=3, train_mazes_per_size=6, test_mazes_per_size=2, generate_if_missing=True)
    (tr_walls, tr_sizes), _, _ = load_or_generate_layouts(args, canvas_size=7)
    ds = build_k_step_dataset(tr_walls, tr_sizes, max_dist=1)

    assert np.all(ds['dist'] == 1)
    assert np.all(ds['opt_mask'].sum(axis=-1) == 1)
    np.testing.assert_allclose(ds['target_probs'].sum(axis=-1), 1.0, atol=1e-6)
    act = np.argmax(ds['target_probs'], axis=-1)
    next_pos = ds['pos'] + MOVES_NP[act]
    np.testing.assert_array_equal(next_pos, ds['goal'])


def test_k2_ties_and_shortest_path_correctness():
    """For K=2 on a 2x2 open loop, diagonal corners must have 2 tied optimal actions with prob 0.5 each."""
    # 3x3 maze with all 4 corner rooms + all 4 corridors open (a 3x3 ring around center wall (1,1)).
    ring = np.array(
        [
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0],
        ],
        dtype=np.uint8,
    )
    walls = embed_maze(ring, 7)[None]
    sizes = np.array([3], dtype=np.int16)
    ds = build_k_step_dataset(walls, sizes, max_dist=2)

    # Check every state's optimal actions decrease BFS distance by 1.
    for i in range(len(ds['dist'])):
        d = int(ds['dist'][i])
        pr, pc = int(ds['pos'][i, 0]), int(ds['pos'][i, 1])
        gr, gc = int(ds['goal'][i, 0]), int(ds['goal'][i, 1])
        dist_grid = bfs_distances(ring, (gr, gc))
        assert dist_grid[pr, pc] == d
        opt_actions = np.where(ds['opt_mask'][i])[0]
        assert len(opt_actions) >= 1
        np.testing.assert_allclose(ds['target_probs'][i, opt_actions], 1.0 / len(opt_actions), atol=1e-6)
        for a in opt_actions:
            nr, nc = pr + int(MOVES_NP[a, 0]), pc + int(MOVES_NP[a, 1])
            assert dist_grid[nr, nc] == d - 1

    # Specifically: pos=(0,0), goal=(2,2) has dist=4 (not included), while pos=(0,0), goal=(1,2) has dist=3;
    # pos=(0,1), goal=(1,0) has dist=2 via (0,0) only; let's also test a 2x2 fully open block for a dist=2 tie!
    block = np.array(
        [
            [0, 0, 1],
            [0, 0, 1],
            [1, 1, 1],
        ],
        dtype=np.uint8,
    )
    ds_tie = build_k_step_dataset(embed_maze(block, 7)[None], np.array([3], dtype=np.int16), max_dist=2)
    match = np.where(
        (ds_tie['pos'][:, 0] == 0) & (ds_tie['pos'][:, 1] == 0) &
        (ds_tie['goal'][:, 0] == 1) & (ds_tie['goal'][:, 1] == 1)
    )[0]
    assert len(match) == 1
    idx = int(match[0])
    assert ds_tie['dist'][idx] == 2
    # Both right (1) and down (2) are optimal.
    np.testing.assert_array_equal(ds_tie['opt_mask'][idx], np.array([False, True, True, False]))
    np.testing.assert_allclose(ds_tie['target_probs'][idx], np.array([0.0, 0.5, 0.5, 0.0]), atol=1e-6)


def test_single_step_train_updates_actor_only():
    """A Muon update step should reduce loss on a fixed batch and leave critic parameters untouched."""
    args = Args(
        max_size=7,
        min_size=3,
        max_dist=1,
        think_iters=1,
        fprm_d_model=32,
        fprm_num_heads=4,
        fprm_num_layers=1,
        compute_dtype='float32',
        train_mazes_per_size=4,
        test_mazes_per_size=2,
        generate_if_missing=True,
    )
    (tr_walls, tr_sizes), _, _ = load_or_generate_layouts(args, canvas_size=7)
    ds = build_k_step_dataset(tr_walls, tr_sizes, max_dist=1)

    model = make_model(args, canvas_size=7)
    params = model.init(jax.random.PRNGKey(0), x=jnp.zeros((1, 7 * 7 * 4), jnp.float32))
    tx = make_sl_optimizer(args, params)
    opt_state = tx.init(params)

    obs = obs_from_batch(
        jnp.asarray(ds['unique_walls']),
        jnp.asarray(ds['layout_idx'][:16]),
        jnp.asarray(ds['pos'][:16]),
        jnp.asarray(ds['goal'][:16]),
        jnp.asarray(ds['maze_size'][:16]),
    )
    targets = jnp.asarray(ds['target_probs'][:16])

    def loss_fn(p):
        dist, _ = model.apply(p, obs)
        return -jnp.mean(jnp.sum(targets * dist.logits, axis=-1))

    loss0, grads = jax.value_and_grad(loss_fn)(params)
    updates, opt_state = tx.update(grads, opt_state, params)
    params1 = optax.apply_updates(params, updates)
    loss1 = loss_fn(params1)

    assert float(loss1) < float(loss0)
    # Critic parameters must remain bit-for-bit identical.
    for old_leaf, new_leaf in zip(
        jax.tree_util.tree_leaves(params['params']['critic']),
        jax.tree_util.tree_leaves(params1['params']['critic']),
    ):
        np.testing.assert_array_equal(np.asarray(old_leaf), np.asarray(new_leaf))
