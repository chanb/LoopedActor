import re
from typing import Any, Dict

import jax
from flax import struct


@struct.dataclass
class State:
    """Environment state for training and inference."""
    data: Any
    obs: jax.Array
    reward: jax.Array
    done: jax.Array
    metrics: Dict[str, jax.Array]
    info: Dict[str, Any]


def make_env(args):
    """Build the environment class and config from an env id
    (sokoban-<train>-<eval> | rushhour-<train>-<eval> | lightsout-<m>x<n> | minatar-<game> | slidingpuzzle-<N>x<N>[-<train>-<eval>] | maze-<N>x<N>[-<train>-<eval>] | (stack|queue)-(window|full)-<train_len>-<eval_len>)."""
    sok = re.fullmatch(r"sokoban-([a-z_]+)-([a-z_]+)", args.env_id)  # sokoban-<train_split>-<eval_split>
    if sok is not None:
        from envs.sokoban_env import SokobanEnv, default_config as sokoban_config
        config = sokoban_config()
        config.train_split, config.eval_split = sok.group(1), sok.group(2)
        config.max_train_levels = getattr(args, 'sokoban_max_train_levels', 0)
        config.episode_length = getattr(args, 'sokoban_episode_length', 120)
        config.step_penalty = getattr(args, 'sokoban_step_penalty', 0.1)
        return SokobanEnv, config
    rh = re.fullmatch(r"rushhour-([a-z_]+)-([a-z_]+)", args.env_id)  # rushhour-<train_split>-<eval_split>
    if rh is not None:
        from envs.rushhour_env import RushHourEnv, default_config as rushhour_config
        config = rushhour_config()
        config.train_split, config.eval_split = rh.group(1), rh.group(2)
        config.max_train_levels = getattr(args, 'rushhour_max_train_levels', 0)
        config.episode_length = getattr(args, 'rushhour_episode_length', 150)
        config.shaping_weight = getattr(args, 'rushhour_shaping_weight', 1.0)
        return RushHourEnv, config
    lo = re.fullmatch(r"lightsout-(\d+)x(\d+)", args.env_id)  # lightsout-<m>x<n>, procedurally generated
    if lo is not None:
        from envs.lightsout_env import LightsOutEnv, default_config as lightsout_config
        config = lightsout_config()
        config.m, config.n = int(lo.group(1)), int(lo.group(2))
        config.episode_length = getattr(args, 'lightsout_episode_length', 6)
        config.difficulty_threshold = getattr(args, 'lightsout_difficulty_threshold', 0.5)
        config.optimal_horizon = getattr(args, 'lightsout_optimal_horizon', False)
        config.max_mistakes = getattr(args, 'lightsout_max_mistakes', -1)
        # Held-out (eval_reset) episodes: 0 = the training episode length.
        config.eval_episode_length = getattr(args, 'lightsout_eval_episode_length', 0) or config.episode_length
        if config.max_mistakes >= 0:
            threshold = int(config.m * config.n * config.difficulty_threshold)
            config.episode_length = max(config.episode_length, threshold - 1 + 2 * config.max_mistakes)
            config.eval_episode_length = max(config.eval_episode_length, config.m * config.n - 1 + 2 * config.max_mistakes)
        return LightsOutEnv, config
    ma = re.fullmatch(r"minatar-([a-z_]+)", args.env_id)  # minatar-<asterix|breakout|freeway|seaquest|space_invaders>
    if ma is not None:
        from envs.minatar_env import MinAtarEnv, default_config as minatar_config
        config = minatar_config()
        config.game = ma.group(1)
        config.episode_length = getattr(args, 'minatar_episode_length', 1000)
        return MinAtarEnv, config
    # slidingpuzzle-<N>x<N>[-<train_split>-<eval_split>] (level banks; defaults to train-test)
    sp = re.fullmatch(r"slidingpuzzle-(\d+)x(\d+)(?:-([a-z0-9_]+)-([a-z0-9_]+))?", args.env_id)
    if sp is not None:
        if sp.group(1) != sp.group(2):
            raise ValueError(f"slidingpuzzle needs a square board, got {args.env_id}")
        from envs.slidingpuzzle_env import SlidingPuzzleEnv, bank_max_moves, default_config as slidingpuzzle_config
        config = slidingpuzzle_config()
        config.grid_size = int(sp.group(1))
        config.train_split, config.eval_split = sp.group(3) or 'train', sp.group(4) or 'test'
        config.episode_length = getattr(args, 'slidingpuzzle_episode_length', 40)
        config.optimal_horizon = getattr(args, 'slidingpuzzle_optimal_horizon', False)
        config.max_mistakes = getattr(args, 'slidingpuzzle_max_mistakes', -1)
        # Evaluation (eval_reset) episodes: 0 = the training episode length.
        config.eval_episode_length = getattr(args, 'slidingpuzzle_eval_episode_length', 0) or config.episode_length
        if config.max_mistakes >= 0:
            config.episode_length = max(config.episode_length, bank_max_moves(config.grid_size, config.train_split) + 2 * config.max_mistakes)
            config.eval_episode_length = max(config.eval_episode_length, bank_max_moves(config.grid_size, config.eval_split) + 2 * config.max_mistakes)
        return SlidingPuzzleEnv, config
    # maze-<N>x<N>[-<train_split>-<eval_split>] (stochastic procedural maze level banks; defaults to train-test)
    mz = re.fullmatch(r"maze-(\d+)x(\d+)(?:-([a-z0-9_]+)-([a-z0-9_]+))?", args.env_id)
    if mz is not None:
        if mz.group(1) != mz.group(2):
            raise ValueError(f"maze needs a square board, got {args.env_id}")
        from envs.maze_env import MazeEnv, bank_max_opt, default_config as maze_config
        config = maze_config()
        config.grid_size = int(mz.group(1))
        config.train_split, config.eval_split = mz.group(3) or 'train', mz.group(4) or 'test'
        config.slip_prob = getattr(args, 'maze_slip_prob', 0.15)
        config.step_penalty = getattr(args, 'maze_step_penalty', 0.0)
        config.episode_length = getattr(args, 'maze_episode_length', 40)
        config.optimal_horizon = getattr(args, 'maze_optimal_horizon', False)
        config.max_mistakes = getattr(args, 'maze_max_mistakes', -1)
        config.size_zipf_s = getattr(args, 'maze_size_zipf_s', 1.0)
        config.eval_episode_length = getattr(args, 'maze_eval_episode_length', 0) or config.episode_length
        if config.max_mistakes >= 0:
            config.episode_length = max(config.episode_length, bank_max_opt(config.grid_size, config.train_split) + 2 * config.max_mistakes)
            config.eval_episode_length = max(config.eval_episode_length, bank_max_opt(config.grid_size, config.eval_split) + 2 * config.max_mistakes)
        return MazeEnv, config
    # (stack|queue)-(window|full)-<train_len>-<eval_len>
    tp = re.fullmatch(r"(stack|queue)-(window|full)-(\d+)-(\d+)", args.env_id)
    if tp is not None:
        env_kind, obs_mode, train_len, eval_len = tp.group(1), tp.group(2), int(tp.group(3)), int(tp.group(4))
        if env_kind == 'stack':
            from envs.stack_env import StackEnv as TapeEnvCls, default_config as tape_config
        else:
            from envs.queue_env import QueueEnv as TapeEnvCls, default_config as tape_config
        config = tape_config()
        config.obs_mode = obs_mode
        config.train_len = train_len
        config.eval_len = eval_len
        config.episode_length = getattr(args, 'tape_episode_length', 0) or (2 * train_len)
        config.eval_episode_length = getattr(args, 'tape_eval_episode_length', 0) or (2 * eval_len)
        config.step_penalty = getattr(args, 'tape_step_penalty', 0.0)
        return TapeEnvCls, config
    raise ValueError(f"Environment {args.env_id} not supported (expected sokoban-<train>-<eval>, "
                     f"rushhour-<train>-<eval>, lightsout-<m>x<n>, minatar-<game>, slidingpuzzle-<N>x<N>[-<train>-<eval>], "
                     f"maze-<N>x<N>[-<train>-<eval>], or (stack|queue)-(window|full)-<train_len>-<eval_len>)")
