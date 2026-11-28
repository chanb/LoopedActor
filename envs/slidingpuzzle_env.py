"""Sliding tile puzzle (8- / 15-puzzle) environment in JAX, with a sparse reward.

An N x N board holds tiles 1..N^2-1 and one blank (0); the solved board is 1..N^2-1 in row-major order with the blank
in the bottom-right corner.

Instances are drawn from level banks <DATA_DIR>/<N>x<N>/<split>.npz (puzzle [L,N,N] int8, moves [L] int16 optimal
length), built by data_scripts/build_slidingpuzzle_banks.py (3x3: train <= 28, test > 28; 4x4: train <= 60, test > 60).
Training resets (`reset`) draw the optimal length uniformly from the lengths in the bank, then a board of that length
uniformly (short lengths have few boards); evaluation resets (`eval_reset`) draw a board uniformly from the bank. The
solved board (length 0, in the train banks) is dropped when a bank is loaded, so no episode starts solved.

Observation: per-cell one-hot of the tile id (channel k = tile k, channel 0 = blank), cell-major flat vector of size
N*N*N^2 (obs_channels N^2; the actor reshapes it to [N*N, N^2] tokens). No goal vector (goal_size 0): the solved board
is fixed.
Actions (readout head, as in jumanji): move the blank 0 up, 1 right, 2 down, 3 left (the neighbouring tile slides into
the blank). A move off the board is a no-op.
Reward (sparse): 1 when the board is solved (episode ends), 0 otherwise.
Horizon options:
- `max_mistakes >= 0`: an unsolved episode terminates (done, reward 0) after `opt + 2 * max_mistakes` steps, giving
  every train and eval board the same mistake budget (each reversible wrong move costs 2 steps; a wall no-op costs 1).
- `optimal_horizon=True` (when `max_mistakes < 0`): equivalent to `max_mistakes=0` (terminates after `opt` steps).
"""

import os

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from ml_collections import config_dict

from envs.utils import State

DATA_DIR = os.environ.get('SLIDINGPUZZLE_DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'slidingpuzzle'))
MOVES = jnp.array([[-1, 0], [0, 1], [1, 0], [0, -1]], jnp.int32)  # blank moves: up, right, down, left
BLANK = 0


@struct.dataclass
class SlidingPuzzleData:
    puzzle: jax.Array  # [N, N] int32 tile ids, 0 = blank
    blank: jax.Array   # [2] int32 (row, col) of the blank
    opt: jax.Array     # () int32 optimal solution length of the reset board
    t: jax.Array       # () int32 steps taken


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        grid_size=3,               # N: 3 = 8-puzzle, 4 = 15-puzzle
        episode_length=40,
        eval_episode_length=40,    # eval_reset (eval/test_*) episodes; set by make_env (envs/utils.py)
        train_split='train',       # level bank split for training resets
        eval_split='test',         # level bank split for evaluation resets
        step_penalty=0.0,          # 0 = sparse reward
        solve_reward=1.0,
        optimal_horizon=False,     # terminate unsolved episodes after opt steps (same as max_mistakes=0)
        max_mistakes=-1,           # >= 0: terminate unsolved episodes after opt + 2 * max_mistakes steps
    )


def solved_puzzle(grid_size):
    return jnp.arange(1, grid_size ** 2 + 1, dtype=jnp.int32).at[-1].set(BLANK).reshape(grid_size, grid_size)


class SlidingPuzzleEnv:
    def __init__(self, config: config_dict.ConfigDict = default_config()):
        self._config = config
        self.m = self.n = config.grid_size
        self.grid_size = self.m * self.n
        self.obs_channels = self.grid_size  # one-hot over the N^2 tile ids
        self.action_head = 'readout'
        self.solved = solved_puzzle(self.m)
        assert config.train_split and config.eval_split, 'SlidingPuzzleEnv requires train_split and eval_split level banks'
        self.train_bank = load_bank(self.m, config.train_split)
        self.eval_bank = load_bank(self.m, config.eval_split)

    @property
    def action_size(self): return 4

    @property
    def observation_size(self): return self.grid_size * self.obs_channels

    @property
    def goal_size(self): return 0

    def _obs(self, data: SlidingPuzzleData):
        return jax.nn.one_hot(data.puzzle.reshape(-1), self.obs_channels, dtype=jnp.float32).reshape(-1)

    def move(self, puzzle, blank, action):
        """Move the blank by MOVES[action] (no-op off the board). Returns (puzzle, blank, moved)."""
        target = blank + MOVES[action]
        ok = jnp.all((target >= 0) & (target < self.m))
        target = jnp.where(ok, target, blank)
        tile = puzzle[target[0], target[1]]
        new_puzzle = puzzle.at[blank[0], blank[1]].set(tile).at[target[0], target[1]].set(BLANK)
        return jnp.where(ok, new_puzzle, puzzle), target, ok

    def _make_state(self, rng, data: SlidingPuzzleData):
        return State(
            data=data, obs=self._obs(data),
            reward=jnp.array(0.0, jnp.float32), done=jnp.array(0.0, jnp.float32),
            metrics={'success': 0.0, 'reward': 0.0},
            info={'rng': rng, 'target_goal': jnp.zeros((0,), jnp.float32)},
        )

    def _reset_from_bank(self, rng, bank, by_length=False):
        rng, key, key_len = jax.random.split(rng, 3)
        if by_length:  # uniform length, then a board of that length (the bank is sorted by length)
            j = jax.random.randint(key_len, (), 0, bank['start'].shape[0])
            idx = bank['start'][j] + jax.random.randint(key, (), 0, bank['count'][j])
        else:
            idx = jax.random.randint(key, (), 0, bank['puzzle'].shape[0])
        puzzle = bank['puzzle'][idx]
        b = jnp.argmin(puzzle.reshape(-1))  # the blank (0) is the only zero
        return self._make_state(rng, SlidingPuzzleData(puzzle=puzzle, blank=jnp.stack([b // self.m, b % self.m]),
                                                        opt=bank['moves'][idx], t=jnp.array(0, jnp.int32)))

    def reset(self, rng: jax.Array) -> State:
        return self._reset_from_bank(rng, self.train_bank, by_length=True)

    def eval_reset(self, rng: jax.Array) -> State:
        return self._reset_from_bank(rng, self.eval_bank)

    def step(self, state: State, action: jax.Array) -> State:
        d = state.data
        puzzle, blank, _ = self.move(d.puzzle, d.blank, action)
        success = jnp.all(puzzle == self.solved).astype(jnp.float32)
        cfg = self._config
        reward = cfg.solve_reward * success - cfg.step_penalty
        new_data = SlidingPuzzleData(puzzle=puzzle, blank=blank, opt=d.opt, t=d.t + 1)
        max_mistakes = cfg.get('max_mistakes', -1)
        if max_mistakes >= 0:
            done = jnp.maximum(success, (new_data.t >= d.opt + 2 * max_mistakes).astype(jnp.float32))
        elif cfg.get('optimal_horizon', False):
            done = jnp.maximum(success, (new_data.t >= d.opt).astype(jnp.float32))
        else:
            done = success
        return State(
            data=new_data, obs=self._obs(new_data), reward=reward, done=done,
            metrics={**state.metrics, 'success': success, 'reward': reward},
            info={**state.info, 'target_goal': state.info['target_goal']},
        )


def bank_max_moves(grid_size, split):
    with np.load(os.path.join(DATA_DIR, f'{grid_size}x{grid_size}', f'{split}.npz')) as z:
        return int(z['moves'].max())


def load_bank(grid_size, split):
    z = np.load(os.path.join(DATA_DIR, f'{grid_size}x{grid_size}', f'{split}.npz'))
    order = np.argsort(z['moves'], kind='stable')
    order = order[z['moves'][order] > 0]  # drop the solved board (length 0): an episode must not start solved
    moves = z['moves'][order].astype(np.int32)
    _, start, count = np.unique(moves, return_index=True, return_counts=True)  # per-length slices of the sorted bank
    return dict(puzzle=jnp.asarray(z['puzzle'][order].astype(np.int32)), moves=jnp.asarray(moves),
                start=jnp.asarray(start.astype(np.int32)), count=jnp.asarray(count.astype(np.int32)))


def render_ascii(puzzle):
    p = np.asarray(puzzle)
    width = len(str(p.size - 1))
    return '\n'.join(' '.join('.'.rjust(width) if v == BLANK else str(v).rjust(width) for v in row) for row in p)
