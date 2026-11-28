"""Sliding puzzle level-bank and max_mistakes tests (CPU, a few seconds)."""
import os
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from envs.slidingpuzzle_env import SlidingPuzzleEnv, default_config, load_bank  # noqa: E402
from envs.utils import make_env  # noqa: E402
from utils.wrapper import EpisodeWrapper  # noqa: E402


def test_bank_resets_3x3():
    # slidingpuzzle-3x3-train-test: resets draw from the banks (train optimal length <= 28, test > 28), blank is tracked.
    cls, cfg = make_env(SimpleNamespace(env_id='slidingpuzzle-3x3-train-test'))
    env = cls(cfg)
    assert env.train_bank['puzzle'].shape[0] == 180456 and env.eval_bank['puzzle'].shape[0] == 983  # 180457 boards less the solved one
    for reset, bank in (('reset', env.train_bank), ('eval_reset', env.eval_bank)):
        st = jax.vmap(getattr(env, reset))(jax.random.split(jax.random.PRNGKey(0), 256))
        boards = {tuple(b) for b in np.asarray(bank['puzzle']).reshape(len(bank['puzzle']), -1)}
        p = np.asarray(st.data.puzzle).reshape(256, -1)
        assert all(tuple(b) in boards for b in p)
        assert np.array_equal(p[np.arange(256), np.asarray(st.data.blank[:, 0] * 3 + st.data.blank[:, 1])], np.zeros(256))
    assert int(load_bank(3, 'test')['moves'].min()) == 29 and int(load_bank(3, 'train')['moves'].max()) == 28


def test_bank_train_resets_uniform_in_length():
    # Training resets draw the optimal length d uniformly from 1..28 (the solved board is dropped), then a board of that length.
    cls, cfg = make_env(SimpleNamespace(env_id='slidingpuzzle-3x3-train-test'))
    env = cls(cfg)
    moves = {p.tobytes(): int(m) for p, m in zip(np.asarray(env.train_bank['puzzle'], np.int8), np.asarray(env.train_bank['moves']))}
    p = np.asarray(jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), 28 * 400)).data.puzzle, np.int8)
    freq = np.bincount([moves[b.tobytes()] for b in p], minlength=29)[1:] / len(p)
    assert np.all(np.abs(freq - 1 / 28) < 0.01), freq  # d = 1..28 each ~3.6% (binomial sd ~0.18%)


def test_max_mistakes_horizon_and_auto_length():
    # max_mistakes=k terminates unsolved episodes at opt + 2*k (not truncated) and auto-raises episode lengths.
    cls, cfg = make_env(SimpleNamespace(
        env_id='slidingpuzzle-4x4-train-test',
        slidingpuzzle_episode_length=40,
        slidingpuzzle_eval_episode_length=40,
        slidingpuzzle_max_mistakes=2,
    ))
    assert cfg.episode_length == 60 + 4
    assert cfg.eval_episode_length == 74 + 4

    env = EpisodeWrapper(cls(cfg), cfg.episode_length)
    # Pick a train board with opt=10 and blank not in top row (action 0=up, 2=down oscillates without solving).
    s = None
    for i in range(5000):
        cand = env.reset(jax.random.PRNGKey(i))
        if int(cand.data.opt) == 10 and int(cand.data.blank[0]) > 0:
            s = cand
            break
    assert s is not None

    out = []
    for a in [0, 2] * 8:  # 16 steps; limit is 10 + 2*2 = 14
        s = env.step(s, jnp.asarray(a))
        out.append((float(s.done), float(s.reward), float(s.info.get('truncation', 0.0))))
    assert all(d == 0.0 for d, _, _ in out[:13])
    assert out[13] == (1.0, 0.0, 0.0)  # terminated at t = opt + 2*2 = 14, not truncated

    # Solving after 1 mistake (2 extra steps) is rewarded when max_mistakes=2.
    bank = env.env.train_bank
    idx = int(jnp.argmax(bank['moves'] == 1))
    puzzle = bank['puzzle'][idx]
    b = int(jnp.argmin(puzzle.reshape(-1)))
    s = env.reset(jax.random.PRNGKey(0))
    s = s.replace(data=s.data.replace(puzzle=puzzle, blank=jnp.array([b // 4, b % 4]), opt=bank['moves'][idx], t=jnp.array(0, jnp.int32)))
    # Find the single solving move, and a valid non-solving move + its inverse.
    solve_a = next(a for a in range(4) if float(env.step(s, jnp.asarray(a)).reward) == 1.0)
    wrong_a = next(a for a in range(4) if a != solve_a and bool(env.env.move(puzzle, s.data.blank, a)[2]))
    undo_a = (wrong_a + 2) % 4
    s = env.step(s, jnp.asarray(wrong_a))
    assert float(s.done) == 0.0
    s = env.step(s, jnp.asarray(undo_a))
    assert float(s.done) == 0.0
    s = env.step(s, jnp.asarray(solve_a))
    assert (float(s.done), float(s.reward)) == (1.0, 1.0)
