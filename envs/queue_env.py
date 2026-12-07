"""Queue (FIFO) tape-popping environment in JAX."""

from envs.tape_env import (
    ACT_LEFT,
    ACT_POP,
    ACT_RIGHT,
    OBS_MODES,
    TOK_BOS,
    TOK_EOS,
    TOK_ONE,
    TOK_PAD,
    TOK_ZERO,
    TapeData,
    TapePopEnv,
    default_config,
)


class QueueEnv(TapePopEnv):
    """Pop binary tokens in FIFO order (leftmost remaining token, adjacent to <BOS>)."""

    pop_end = 'left'
