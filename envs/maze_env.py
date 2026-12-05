"""Stochastic procedural maze environment in JAX, with a sparse reward.

An N x N grid (odd N >= 3) of walls (1) and open cells (0). Each episode may be a sub-maze of odd size k <= N
embedded at the top-left [0:k, 0:k] and padded with walls (1). The agent starts at `start` and must reach `goal` using
4 directional moves (0 up, 1 right, 2 down, 3 left). With probability `slip_prob`, the move slips to one of the two
perpendicular directions (half probability each); moving into a wall or off the board is a no-op.

Instances are drawn from level banks <DATA_DIR>/<N>x<N>/<split>.npz (walls [L, N, N] uint8, start [L, 2] int16,
goal [L, 2] int16, opt [L] int16 shortest-path length, num_open [L] int16), built by data_scripts/build_maze_banks.py
with disjoint wall layouts between train and test splits. When `size_zipf_s >= 0` (default 1.0), both training
(`reset`) and evaluation (`eval_reset`) draw an active sub-maze size rank r in {1..M} (smallest to largest) from a
Zipfian distribution P(r) proportional to r^(-size_zipf_s), then an instance of that size uniformly. When
`size_zipf_s < 0`, `reset` draws the optimal length uniformly (then an instance of that length uniformly) and
`eval_reset` draws uniformly from the bank.

Observation: 4 binary planes per cell (channel 0 = wall, channel 1 = agent, channel 2 = goal, channel 3 = valid_mask
which is 1 inside the active k x k sub-maze and 0 in canvas padding), cell-major flat vector of size N*N*4
(obs_channels = 4, has_cell_mask = True; the actor/critic mask out padded cells in attention). No goal vector.
Actions (readout head): 0 up, 1 right, 2 down, 3 left.
Reward (sparse): `solve_reward` (1.0) on reaching the goal (episode ends), minus `step_penalty` (0.0) per step.
Horizon options:
- `max_mistakes >= 0`: an unsolved episode terminates (done, reward 0) after `opt + 2 * max_mistakes` steps.
- `optimal_horizon=True` (when `max_mistakes < 0`): terminates after `opt` steps.
"""

import os

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from ml_collections import config_dict

from envs.utils import State

DATA_DIR = os.environ.get(
    'MAZE_DATA_DIR',
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'maze'),
)
MOVES = jnp.array([[-1, 0], [0, 1], [1, 0], [0, -1]], jnp.int32)  # up, right, down, left


@struct.dataclass
class MazeData:
    walls: jax.Array      # [N, N] int32 (1 = wall, 0 = open)
    pos: jax.Array        # [2] int32 (row, col) of the agent
    goal: jax.Array       # [2] int32 (row, col) of the goal
    opt: jax.Array        # () int32 shortest-path BFS length from start to goal
    maze_size: jax.Array  # () int32 active sub-maze size k <= N (cells outside [0:k, 0:k] are masked padding)
    t: jax.Array          # () int32 steps taken


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        grid_size=7,               # odd N >= 5
        episode_length=40,
        eval_episode_length=40,    # eval_reset (eval/test_*) episodes; set by make_env (envs/utils.py)
        train_split='train',       # level bank split for training resets
        eval_split='test',         # level bank split for evaluation resets
        slip_prob=0.15,            # probability of slipping to a perpendicular direction (split 50/50)
        step_penalty=0.0,          # 0 = sparse reward
        solve_reward=1.0,
        optimal_horizon=False,     # terminate unsolved episodes after opt steps (same as max_mistakes=0)
        max_mistakes=-1,           # >= 0: terminate unsolved episodes after opt + 2 * max_mistakes steps
        size_zipf_s=1.0,           # >= 0: Zipfian exponent over sorted maze sizes (P(rank r) ~ r^-s); < 0: legacy sampling
    )


class MazeEnv:
    def __init__(self, config: config_dict.ConfigDict = default_config(), train_bank=None, eval_bank=None):
        self._config = config
        self.m = self.n = int(config.grid_size)
        self.grid_size = self.m * self.n
        self.obs_channels = 4  # (wall, agent, goal, valid_mask)
        self.has_cell_mask = True  # channel -1 is valid_mask (1 = active cell, 0 = masked canvas padding)
        self.action_head = 'readout'
        self.slip_prob = float(config.get('slip_prob', 0.15))
        assert 0.0 <= self.slip_prob <= 1.0, f"slip_prob must be in [0, 1], got {self.slip_prob}"
        self.size_zipf_s = float(config.get('size_zipf_s', 1.0))
        self.train_bank = train_bank if train_bank is not None else load_bank(self.m, config.train_split)
        self.eval_bank = eval_bank if eval_bank is not None else load_bank(self.m, config.eval_split)
        if self.size_zipf_s >= 0.0:
            self._train_size_logits = _zipf_logits(self.train_bank['size_slice_start'].shape[0], self.size_zipf_s)
            self._eval_size_logits = _zipf_logits(self.eval_bank['size_slice_start'].shape[0], self.size_zipf_s)
        else:
            self._train_size_logits = None
            self._eval_size_logits = None

    @property
    def action_size(self): return 4

    @property
    def observation_size(self): return self.grid_size * self.obs_channels

    @property
    def goal_size(self): return 0

    def _obs(self, data: MazeData) -> jax.Array:
        agent = jnp.zeros((self.m, self.n), dtype=jnp.float32).at[data.pos[0], data.pos[1]].set(1.0)
        goal = jnp.zeros((self.m, self.n), dtype=jnp.float32).at[data.goal[0], data.goal[1]].set(1.0)
        r = jnp.arange(self.m)[:, None]
        c = jnp.arange(self.n)[None, :]
        valid = ((r < data.maze_size) & (c < data.maze_size)).astype(jnp.float32)
        planes = jnp.stack([data.walls.astype(jnp.float32), agent, goal, valid], axis=-1)  # [N, N, 4]
        return planes.reshape(-1)

    def _apply_slip(self, key: jax.Array, action: jax.Array) -> jax.Array:
        if self.slip_prob <= 0.0:
            return action
        u = jax.random.uniform(key, (), dtype=jnp.float32)
        half = 0.5 * self.slip_prob
        return jnp.where(
            u < half,
            (action + 1) % 4,
            jnp.where(u < self.slip_prob, (action + 3) % 4, action),
        )

    def move(self, walls: jax.Array, pos: jax.Array, action: jax.Array):
        """Move agent by MOVES[action]; wall or out-of-bounds is a no-op."""
        target = pos + MOVES[action]
        in_bounds = jnp.all((target >= 0) & (target < self.m))
        clamped = jnp.clip(target, 0, self.m - 1)
        is_open = walls[clamped[0], clamped[1]] == 0
        ok = in_bounds & is_open
        return jnp.where(ok, clamped, pos)

    def _make_state(self, rng: jax.Array, data: MazeData) -> State:
        return State(
            data=data,
            obs=self._obs(data),
            reward=jnp.array(0.0, jnp.float32),
            done=jnp.array(0.0, jnp.float32),
            metrics={'success': 0.0, 'reward': 0.0},
            info={'rng': rng, 'target_goal': jnp.zeros((0,), jnp.float32)},
        )

    def _reset_from_bank(self, rng: jax.Array, bank, by_length: bool = False, size_logits=None) -> State:
        rng, key, key_grp = jax.random.split(rng, 3)
        if size_logits is not None:
            r = jax.random.categorical(key_grp, size_logits)
            pos_in_order = bank['size_slice_start'][r] + jax.random.randint(key, (), 0, bank['size_slice_count'][r])
            idx = bank['size_order'][pos_in_order]
        elif by_length:
            j = jax.random.randint(key_grp, (), 0, bank['slice_start'].shape[0])
            idx = bank['slice_start'][j] + jax.random.randint(key, (), 0, bank['slice_count'][j])
        else:
            idx = jax.random.randint(key, (), 0, bank['walls'].shape[0])
        data = MazeData(
            walls=bank['walls'][idx],
            pos=bank['start'][idx],
            goal=bank['goal'][idx],
            opt=bank['opt'][idx],
            maze_size=bank['maze_size'][idx],
            t=jnp.array(0, jnp.int32),
        )
        return self._make_state(rng, data)

    def reset(self, rng: jax.Array) -> State:
        return self._reset_from_bank(rng, self.train_bank, by_length=True, size_logits=self._train_size_logits)

    def eval_reset(self, rng: jax.Array) -> State:
        return self._reset_from_bank(rng, self.eval_bank, by_length=False, size_logits=self._eval_size_logits)

    def step(self, state: State, action: jax.Array) -> State:
        d = state.data
        rng, slip_key = jax.random.split(state.info['rng'])
        exec_action = self._apply_slip(slip_key, jnp.asarray(action, jnp.int32))
        new_pos = self.move(d.walls, d.pos, exec_action)
        success = jnp.all(new_pos == d.goal).astype(jnp.float32)
        cfg = self._config
        reward = cfg.solve_reward * success - cfg.step_penalty
        new_data = MazeData(walls=d.walls, pos=new_pos, goal=d.goal, opt=d.opt, maze_size=d.maze_size, t=d.t + 1)
        max_mistakes = int(cfg.get('max_mistakes', -1))
        if max_mistakes >= 0:
            done = jnp.maximum(success, (new_data.t >= d.opt + 2 * max_mistakes).astype(jnp.float32))
        elif cfg.get('optimal_horizon', False):
            done = jnp.maximum(success, (new_data.t >= d.opt).astype(jnp.float32))
        else:
            done = success
        return State(
            data=new_data,
            obs=self._obs(new_data),
            reward=reward,
            done=done,
            metrics={**state.metrics, 'success': success, 'reward': reward},
            info={**state.info, 'rng': rng, 'target_goal': state.info['target_goal']},
        )


def _zipf_logits(n_sizes: int, s: float) -> jax.Array:
    """Unnormalized log-probabilities -s * log(r) for ranks r = 1..n_sizes (smaller mazes have smaller rank)."""
    ranks = np.arange(1, n_sizes + 1, dtype=np.float32)
    return jnp.asarray(-s * np.log(ranks), dtype=jnp.float32)


def pack_bank(walls, start, goal, opt, maze_size=None):
    """Build the sorted-by-opt (with maze_size index) bank dict expected by MazeEnv."""
    walls = np.asarray(walls, dtype=np.int32)
    start = np.asarray(start, dtype=np.int32)
    goal = np.asarray(goal, dtype=np.int32)
    opt = np.asarray(opt, dtype=np.int32)
    if maze_size is None:
        maze_size = np.full(opt.shape, walls.shape[1], dtype=np.int32)
    else:
        maze_size = np.asarray(maze_size, dtype=np.int32)
    order = np.argsort(opt, kind='stable')
    order = order[opt[order] > 0]  # drop degenerate start == goal instances
    opt_s = opt[order]
    ms_s = maze_size[order]
    _, slice_start, slice_count = np.unique(opt_s, return_index=True, return_counts=True)
    size_order = np.argsort(ms_s, kind='stable')
    unique_sizes, size_slice_start, size_slice_count = np.unique(
        ms_s[size_order], return_index=True, return_counts=True,
    )
    return dict(
        walls=jnp.asarray(walls[order]),
        start=jnp.asarray(start[order]),
        goal=jnp.asarray(goal[order]),
        opt=jnp.asarray(opt_s),
        maze_size=jnp.asarray(ms_s),
        slice_start=jnp.asarray(slice_start.astype(np.int32)),
        slice_count=jnp.asarray(slice_count.astype(np.int32)),
        size_order=jnp.asarray(size_order.astype(np.int32)),
        unique_sizes=jnp.asarray(unique_sizes.astype(np.int32)),
        size_slice_start=jnp.asarray(size_slice_start.astype(np.int32)),
        size_slice_count=jnp.asarray(size_slice_count.astype(np.int32)),
    )


def bank_max_opt(grid_size: int, split: str) -> int:
    with np.load(os.path.join(DATA_DIR, f'{grid_size}x{grid_size}', f'{split}.npz')) as z:
        return int(z['opt'].max())


def load_bank(grid_size: int, split: str):
    path = os.path.join(DATA_DIR, f'{grid_size}x{grid_size}', f'{split}.npz')
    with np.load(path) as z:
        maze_size = z['maze_size'] if 'maze_size' in z else None
        return pack_bank(z['walls'], z['start'], z['goal'], z['opt'], maze_size=maze_size)


def render_ascii(walls, pos, goal) -> str:
    """Render an N x N maze as ASCII ('#' wall, '.' open, 'A' agent, 'G' goal, '@' agent on goal)."""
    w = np.asarray(walls)
    pr, pc = int(pos[0]), int(pos[1])
    gr, gc = int(goal[0]), int(goal[1])
    rows = []
    for r in range(w.shape[0]):
        line = []
        for c in range(w.shape[1]):
            if r == pr and c == pc and r == gr and c == gc:
                line.append('@')
            elif r == pr and c == pc:
                line.append('A')
            elif r == gr and c == gc:
                line.append('G')
            elif w[r, c]:
                line.append('#')
            else:
                line.append('.')
        rows.append(''.join(line))
    return '\n'.join(rows)
