"""Unit tests for StackEnv and QueueEnv (Mode 1 window & Mode 2 full)."""

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from envs.queue_env import QueueEnv
from envs.stack_env import StackEnv
from envs.tape_env import (
    ACT_LEFT,
    ACT_POP,
    ACT_RIGHT,
    TOK_BOS,
    TOK_EOS,
    TOK_ONE,
    TOK_PAD,
    TOK_ZERO,
    default_config,
)
from envs.utils import make_env
from models.fprm import FPRMConfig
from models.fprm_mem_halt import FPRMMemHaltActorValue
from models.transformer_baseline import TransformerActorValue
from utils.wrapper import wrap_env


def _cfg(obs_mode='window', train_len=4, eval_len=8):
    cfg = default_config()
    cfg.obs_mode = obs_mode
    cfg.train_len = train_len
    cfg.eval_len = eval_len
    cfg.episode_length = 2 * train_len
    cfg.eval_episode_length = 2 * eval_len
    return cfg


@pytest.mark.parametrize('env_cls', [StackEnv, QueueEnv])
@pytest.mark.parametrize('obs_mode', ['window', 'full'])
def test_reset_splits_and_head_init(env_cls, obs_mode):
    env = env_cls(_cfg(obs_mode=obs_mode, train_len=5, eval_len=10))
    keys = jax.random.split(jax.random.PRNGKey(0), 256)

    train_states = jax.vmap(env.reset)(keys)
    train_lens = np.asarray(train_states.data.cur_len)
    train_heads = np.asarray(train_states.data.head)
    assert train_lens.min() == 1 and train_lens.max() == 5
    assert np.all((train_heads >= 1) & (train_heads <= train_lens))
    # Random head should not always be 1 when length > 1.
    assert np.any(train_heads[train_lens > 1] > 1)

    eval_states = jax.vmap(env.eval_reset)(keys)
    eval_lens = np.asarray(eval_states.data.cur_len)
    eval_heads = np.asarray(eval_states.data.head)
    assert eval_lens.min() == 6 and eval_lens.max() == 10
    # Eval head always starts at index 1.
    assert np.all(eval_heads == 1)


@pytest.mark.parametrize('env_cls', [StackEnv, QueueEnv])
def test_boundary_no_ops(env_cls):
    env = env_cls(_cfg(obs_mode='window', train_len=4, eval_len=8))
    state = env.eval_reset(jax.random.PRNGKey(1))  # head == 1, cur_len in 5..8
    L = int(state.data.cur_len)
    assert int(state.data.head) == 1

    # Left on left boundary (<BOS> at index 0) is a no-op.
    s_left = env.step(state, ACT_LEFT)
    assert int(s_left.data.head) == 1
    assert float(s_left.done) == 0.0

    # Walk all the way to right boundary (head == L).
    s = state
    for _ in range(L - 1):
        s = env.step(s, ACT_RIGHT)
    assert int(s.data.head) == L

    # Right on right boundary (<EOS> at index L+1) is a no-op.
    s_right = env.step(s, ACT_RIGHT)
    assert int(s_right.data.head) == L
    assert float(s_right.done) == 0.0


def test_stack_lifo_pop_and_invalid_pop():
    env = StackEnv(_cfg(obs_mode='full', train_len=3, eval_len=6))
    state = env.eval_reset(jax.random.PRNGKey(2))  # head == 1, L in 4..6
    L = int(state.data.cur_len)
    orig_bits = list(np.asarray(state.data.tape[1 : L + 1]))

    # Invalid pop at head == 1 (when L > 1) terminates immediately with 0 reward.
    bad = env.step(state, ACT_POP)
    assert float(bad.done) == 1.0
    assert float(bad.reward) == 0.0
    assert float(bad.metrics['success']) == 0.0

    # Optimal stack policy: walk right until right token is <EOS>, then pop until empty.
    s = state
    for _ in range(L - 1):
        s = env.step(s, ACT_RIGHT)
    assert int(s.data.head) == L

    for remaining in range(L, 0, -1):
        assert int(s.data.cur_len) == remaining
        assert int(s.data.head) == remaining
        assert list(np.asarray(s.data.tape[1 : remaining + 1])) == orig_bits[:remaining]
        assert int(s.data.tape[remaining + 1]) == TOK_EOS
        s = env.step(s, ACT_POP)
        if remaining > 1:
            assert float(s.done) == 0.0
            assert float(s.reward) == 0.0
        else:
            assert float(s.done) == 1.0
            assert float(s.reward) == 1.0
            assert float(s.metrics['success']) == 1.0
            assert int(s.data.cur_len) == 0


def test_queue_fifo_pop_and_invalid_pop():
    env = QueueEnv(_cfg(obs_mode='window', train_len=3, eval_len=6))
    state = env.eval_reset(jax.random.PRNGKey(3))  # head == 1, L in 4..6
    L = int(state.data.cur_len)
    orig_bits = list(np.asarray(state.data.tape[1 : L + 1]))

    # Move right once -> head == 2; popping should fail immediately.
    moved = env.step(state, ACT_RIGHT)
    assert int(moved.data.head) == 2
    bad = env.step(moved, ACT_POP)
    assert float(bad.done) == 1.0
    assert float(bad.reward) == 0.0
    assert float(bad.metrics['success']) == 0.0

    # Optimal queue policy from head == 1: pop L times, shrinking from the left.
    s = state
    for k in range(L):
        remaining = L - k
        assert int(s.data.cur_len) == remaining
        assert int(s.data.head) == 1
        assert list(np.asarray(s.data.tape[1 : remaining + 1])) == orig_bits[k:]
        # Check Mode 1 window: [BOS, orig_bits[k], next_tok]
        win = np.asarray(s.obs).reshape(3, 4)
        assert np.argmax(win[0]) == TOK_BOS
        assert np.argmax(win[1]) == orig_bits[k]
        expected_right = orig_bits[k + 1] if remaining > 1 else TOK_EOS
        assert np.argmax(win[2]) == expected_right

        s = env.step(s, ACT_POP)
        if remaining > 1:
            assert float(s.done) == 0.0
            assert float(s.reward) == 0.0
        else:
            assert float(s.done) == 1.0
            assert float(s.reward) == 1.0
            assert float(s.metrics['success']) == 1.0


def test_full_obs_channels_and_mask():
    env = StackEnv(_cfg(obs_mode='full', train_len=3, eval_len=6))
    assert env.m == 1 and env.n == 8 and env.obs_channels == 6 and env.has_cell_mask is True
    state = env.reset(jax.random.PRNGKey(4))
    L = int(state.data.cur_len)
    head = int(state.data.head)
    planes = np.asarray(state.obs).reshape(8, 6)

    # Active positions 0..L+1 have valid_mask=1; padding > L+1 has valid_mask=0 and all-zero token one-hot.
    assert np.all(planes[: L + 2, 5] == 1.0)
    assert np.all(planes[L + 2 :, 5] == 0.0)
    assert np.all(planes[L + 2 :, :5] == 0.0)
    assert np.argmax(planes[0, :4]) == TOK_BOS
    assert np.argmax(planes[L + 1, :4]) == TOK_EOS
    # Head one-hot is 1 at index `head` and 0 elsewhere.
    assert np.all(planes[:, 4] == (np.arange(8) == head).astype(np.float32))


@pytest.mark.parametrize(
    'env_id,expected_cls,expected_mode,train_len,eval_len',
    [
        ('stack-window-4-8', StackEnv, 'window', 4, 8),
        ('stack-full-4-8', StackEnv, 'full', 4, 8),
        ('queue-window-6-12', QueueEnv, 'window', 6, 12),
        ('queue-full-6-12', QueueEnv, 'full', 6, 12),
    ],
)
def test_make_env_and_models(env_id, expected_cls, expected_mode, train_len, eval_len):
    args = types.SimpleNamespace(env_id=env_id)
    env_cls, cfg = make_env(args)
    assert env_cls is expected_cls
    assert cfg.obs_mode == expected_mode
    assert cfg.train_len == train_len and cfg.eval_len == eval_len
    assert cfg.episode_length == 2 * train_len
    assert cfg.eval_episode_length == 2 * eval_len

    env = wrap_env(env_cls(cfg), cfg.episode_length)
    keys = jax.random.split(jax.random.PRNGKey(5), 4)
    state = jax.jit(env.reset)(keys)
    next_state = jax.jit(env.step)(state, jnp.zeros((4,), dtype=jnp.int32))
    assert next_state.obs.shape == (4, env.observation_size)

    fprm_cfg = FPRMConfig(d_model=32, num_heads=4, num_layers=1, mlp_round_to=32)
    mem_model = FPRMMemHaltActorValue(
        halting=False,
        m=env.m,
        n=env.n,
        config=fprm_cfg,
        max_think_iters=2,
        value_iters=2,
        output_dim_1=env.action_size,
        obs_channels=env.obs_channels,
        action_head=env.action_head,
        cell_rope=True,
        has_cell_mask=env.has_cell_mask,
    )
    params = mem_model.init(jax.random.PRNGKey(6), state.obs)
    out = mem_model.apply(params, state.obs)
    assert out[0].logits.shape == (4, 3)
    assert out[1].shape == (4,)

    tf_model = TransformerActorValue(
        m=env.m,
        n=env.n,
        config=fprm_cfg,
        num_blocks=1,
        output_dim_1=env.action_size,
        obs_channels=env.obs_channels,
        action_head=env.action_head,
    )
    tf_params = tf_model.init(jax.random.PRNGKey(7), state.obs)
    pi, val = tf_model.apply(tf_params, state.obs)
    assert pi.logits.shape == (4, 3)
    assert val.shape == (4,)
