"""Shared JAX tape-head popping environment base for StackEnv (LIFO) and QueueEnv (FIFO).

Tape layout (fixed array of length `eval_len + 2`):
    [<BOS>, b_1, ..., b_L, <EOS>, <PAD>, ...]
where `b_i in {0, 1}` are encoded as token IDs:
    0: <BOS>, 1: '0', 2: '1', 3: <EOS>, 4: <PAD>.

Actions (`action_size = 3`, readout head):
    0: <LEFT>  — move head left by 1; no-op on left boundary (`head == 1`, left token is <BOS>).
    1: <RIGHT> — move head right by 1; no-op on right boundary (`head == cur_len`, right token is <EOS>).
    2: <POP>   — pop the token under the head:
                 * valid iff head is at the target end (`cur_len` for stack/LIFO, `1` for queue/FIFO):
                   the tape shrinks (tokens at `idx >= head` shift left by 1, trailing slot becomes <PAD>),
                   `cur_len` decrements by 1, and `head` clamps to `[1, max(cur_len, 1)]`.
                   Emptying the tape (`cur_len == 0`) terminates the episode with `solve_reward` (1.0).
                 * invalid (head not at the target end): terminates immediately with reward 0.0 (fail).

Observation modes (`config.obs_mode`):
    'window' (Mode 1): 3-token local window `[tape[head - 1], tape[head], tape[head + 1]]`,
        shape `m=1, n=3, obs_channels=4` (one-hot over {<BOS>, 0, 1, <EOS>}), `has_cell_mask=False`.
    'full'   (Mode 2): full tape canvas of length `eval_len + 2`,
        shape `m=1, n=eval_len+2, obs_channels=6` (4 token one-hot + head one-hot + valid_mask),
        `has_cell_mask=True` (channel -1 masks out padding beyond `cur_len + 1`).

Splits:
    `reset(rng)`      — length `L ~ Uniform{1, ..., train_len}`, head `~ Uniform{1, ..., L}`.
    `eval_reset(rng)` — length `L ~ Uniform{train_len + 1, ..., eval_len}`, head `= 1`.
"""

import jax
import jax.numpy as jnp
from flax import struct
from ml_collections import config_dict

from envs.utils import State

TOK_BOS = 0
TOK_ZERO = 1
TOK_ONE = 2
TOK_EOS = 3
TOK_PAD = 4

ACT_LEFT = 0
ACT_RIGHT = 1
ACT_POP = 2

OBS_MODES = ('window', 'full')


@struct.dataclass
class TapeData:
    tape: jax.Array      # [max_tape_len] int32 token IDs
    cur_len: jax.Array   # () int32 number of remaining binary tokens
    head: jax.Array      # () int32 head index in [1, max(cur_len, 1)]
    init_len: jax.Array  # () int32 initial string length L
    t: jax.Array         # () int32 steps taken


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        train_len=8,             # max binary string length during training (1..train_len)
        eval_len=16,             # max binary string length during eval (train_len+1..eval_len)
        obs_mode='window',       # 'window' (Mode 1: 3-token local view) | 'full' (Mode 2: full tape + head one-hot)
        episode_length=16,       # steps per training episode (>= 2 * train_len recommended)
        eval_episode_length=32,  # steps per eval episode (>= 2 * eval_len recommended)
        solve_reward=1.0,
        step_penalty=0.0,
    )


class TapePopEnv:
    """Base class for StackEnv (`pop_end='right'`) and QueueEnv (`pop_end='left'`)."""

    pop_end: str = ''  # overridden by subclasses: 'right' (stack/LIFO) or 'left' (queue/FIFO)

    def __init__(self, config: config_dict.ConfigDict = None):
        if config is None:
            config = default_config()
        self._config = config
        assert self.pop_end in ('left', 'right'), f"Subclass must set pop_end to 'left' or 'right', got {self.pop_end!r}"
        self.train_len = int(config.train_len)
        self.eval_len = int(config.eval_len)
        assert self.train_len >= 1, f"train_len must be >= 1, got {self.train_len}"
        assert self.eval_len > self.train_len, (
            f"eval_len ({self.eval_len}) must be > train_len ({self.train_len}) for out-of-distribution length eval"
        )
        self.obs_mode = str(config.obs_mode)
        assert self.obs_mode in OBS_MODES, f"obs_mode must be one of {OBS_MODES}, got {self.obs_mode!r}"

        self.max_tape_len = self.eval_len + 2  # <BOS> + up to eval_len bits + <EOS>
        self.m = 1
        if self.obs_mode == 'window':
            self.n = 3
            self.obs_channels = 4        # one-hot over {<BOS>, 0, 1, <EOS>}
            self.has_cell_mask = False
        else:
            self.n = self.max_tape_len
            self.obs_channels = 6        # 4 token one-hot + head_one_hot + valid_mask
            self.has_cell_mask = True
        self.grid_size = self.m * self.n
        self.action_head = 'readout'

    @property
    def action_size(self) -> int:
        return 3

    @property
    def observation_size(self) -> int:
        return self.grid_size * self.obs_channels

    @property
    def goal_size(self) -> int:
        return 0

    def _obs(self, data: TapeData) -> jax.Array:
        if self.obs_mode == 'window':
            # Window [head - 1, head, head + 1]; head is always in [1, max(cur_len, 1)] <= eval_len.
            idx = data.head + jnp.array([-1, 0, 1], dtype=jnp.int32)
            window_toks = data.tape[idx]  # [3]
            # TOK_PAD (4) maps to all-zeros under one_hot(..., 4).
            planes = jax.nn.one_hot(window_toks, 4, dtype=jnp.float32)  # [3, 4]
            return planes.reshape(-1)

        # Mode 2: full sequence + head one-hot + valid_mask
        tok_oh = jax.nn.one_hot(data.tape, 4, dtype=jnp.float32)  # [max_tape_len, 4]
        positions = jnp.arange(self.max_tape_len, dtype=jnp.int32)
        head_oh = ((positions == data.head) & (data.cur_len > 0)).astype(jnp.float32)[:, None]
        valid_mask = (positions <= data.cur_len + 1).astype(jnp.float32)[:, None]
        planes = jnp.concatenate([tok_oh, head_oh, valid_mask], axis=-1)  # [max_tape_len, 6]
        return planes.reshape(-1)

    def _make_state(self, rng: jax.Array, data: TapeData) -> State:
        return State(
            data=data,
            obs=self._obs(data),
            reward=jnp.array(0.0, jnp.float32),
            done=jnp.array(0.0, jnp.float32),
            metrics={'success': jnp.array(0.0, jnp.float32), 'reward': jnp.array(0.0, jnp.float32)},
            info={'rng': rng, 'target_goal': jnp.zeros((0,), jnp.float32)},
        )

    def _sample_tape(self, rng: jax.Array, min_len: int, max_len: int, random_head: bool) -> State:
        rng, k_len, k_bits, k_head = jax.random.split(rng, 4)
        length = jax.random.randint(k_len, (), min_len, max_len + 1, dtype=jnp.int32)
        bits = jax.random.randint(k_bits, (self.max_tape_len,), 0, 2, dtype=jnp.int32)
        pos = jnp.arange(self.max_tape_len, dtype=jnp.int32)
        tape = jnp.where(
            pos == 0,
            TOK_BOS,
            jnp.where(
                pos <= length,
                bits + TOK_ZERO,  # 1 for '0', 2 for '1'
                jnp.where(pos == length + 1, TOK_EOS, TOK_PAD),
            ),
        ).astype(jnp.int32)
        if random_head:
            head = jax.random.randint(k_head, (), 1, length + 1, dtype=jnp.int32)
        else:
            head = jnp.array(1, dtype=jnp.int32)
        data = TapeData(
            tape=tape,
            cur_len=length,
            head=head,
            init_len=length,
            t=jnp.array(0, dtype=jnp.int32),
        )
        return self._make_state(rng, data)

    def reset(self, rng: jax.Array) -> State:
        """Training reset: L ~ Uniform{1..train_len}, head ~ Uniform{1..L}."""
        return self._sample_tape(rng, 1, self.train_len, random_head=True)

    def eval_reset(self, rng: jax.Array) -> State:
        """Evaluation reset: L ~ Uniform{train_len+1..eval_len}, head = 1."""
        return self._sample_tape(rng, self.train_len + 1, self.eval_len, random_head=False)

    def step(self, state: State, action: jax.Array) -> State:
        d = state.data
        act = jnp.asarray(action, dtype=jnp.int32)

        # Boundary-clamped head moves (no-op on boundary where left==<BOS> or right==<EOS>).
        max_head = jnp.maximum(d.cur_len, 1)
        left_head = jnp.maximum(d.head - 1, 1)
        right_head = jnp.minimum(d.head + 1, max_head)

        # Pop validity: stack pops rightmost (head == cur_len), queue pops leftmost (head == 1).
        target_head = d.cur_len if self.pop_end == 'right' else jnp.array(1, dtype=jnp.int32)
        is_pop = act == ACT_POP
        valid_pop = is_pop & (d.cur_len > 0) & (d.head == target_head)
        invalid_pop = is_pop & (~valid_pop)

        # Tape shrinking on valid pop: shift elements at idx >= head left by 1, pad trailing slot.
        pos = jnp.arange(self.max_tape_len, dtype=jnp.int32)
        shifted = jnp.concatenate([d.tape[1:], jnp.array([TOK_PAD], dtype=jnp.int32)])
        shrunk_tape = jnp.where(pos >= d.head, shifted, d.tape)

        new_tape = jnp.where(valid_pop, shrunk_tape, d.tape)
        new_cur_len = jnp.where(valid_pop, d.cur_len - 1, d.cur_len)
        pop_head = jnp.clip(d.head, 1, jnp.maximum(new_cur_len, 1))

        new_head = jnp.where(
            act == ACT_LEFT,
            left_head,
            jnp.where(act == ACT_RIGHT, right_head, pop_head),
        )

        solved = valid_pop & (new_cur_len == 0)
        done = (solved | invalid_pop).astype(jnp.float32)
        cfg = self._config
        reward = cfg.solve_reward * solved.astype(jnp.float32) - cfg.step_penalty

        new_data = TapeData(
            tape=new_tape,
            cur_len=new_cur_len,
            head=new_head,
            init_len=d.init_len,
            t=d.t + 1,
        )
        return State(
            data=new_data,
            obs=self._obs(new_data),
            reward=reward,
            done=done,
            metrics={'success': solved.astype(jnp.float32), 'reward': reward},
            info=state.info,
        )
