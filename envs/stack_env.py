"""Stack (LIFO) tape-popping environment in JAX."""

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


class StackEnv(TapePopEnv):
    """Pop binary tokens in LIFO order (rightmost remaining token, adjacent to <EOS>)."""

    pop_end = 'right'
