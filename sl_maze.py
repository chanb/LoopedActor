"""Supervised learning on upto-N braided mazes filtered to states within K steps of the goal.

Trains the exact `fprm_mem` actor from `models/fprm_mem_halt.py` (matching `exp/launch_maze_scaling_sweep.sh` defaults)
to predict the optimal action(s) from a single maze state observation, with fixed compute budget `think_iters`.

Dataset:
  - Extracts unique `(walls, maze_size)` layouts from existing disjoint train/test maze banks (or generates them via
    `data_scripts.build_maze_banks.build_size_pool` if `--generate_if_missing` is set and the bank files are absent).
  - Crops each layout to `canvas_size x canvas_size` (default `canvas_size = N`, e.g. 7x7 for N=7).
  - Enumerates all `(layout, pos, goal)` states with `1 <= dist(pos, goal) <= K` using depth-limited BFS from each goal.
  - Optimal action target is the uniform distribution over all actions that strictly reduce shortest-path BFS distance
    by 1 (always one-hot for K=1; soft multi-label distribution when braided loops create ties for K>=2).

Example:
  .venv/bin/python sl_maze.py --max_size=7 --max_dist=1 --think_iters=1 --num_steps=10000
"""

from collections import deque
from dataclasses import dataclass
import json
import os
import time
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tyro

from data_scripts.build_maze_banks import DATA_DIR, build_size_pool, embed_maze
from envs.maze_env import MOVES as JAX_MOVES
from models import stable_softmax
from models.fprm import FPRMConfig
from models.fprm_mem_halt import FPRMMemHaltActorValue

MOVES_NP = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=np.int32)  # up, right, down, left
ACTION_NAMES = ('up', 'right', 'down', 'left')


@dataclass
class Args:
    # Dataset
    max_size: int = 7                  # odd N >= 3: include sub-mazes k in {min_size, ..., N}
    min_size: int = 3                  # smallest odd sub-maze size k
    canvas_size: int = 0               # 0 -> N (no extra padding); >0 -> fixed canvas_size >= N
    max_dist: int = 1                  # K >= 1: include states with 1 <= dist(pos, goal) <= K
    train_bank: str = ''               # optional explicit path to train .npz bank
    test_bank: str = ''                # optional explicit path to test .npz bank
    generate_if_missing: bool = True   # generate layouts via build_size_pool if bank files are missing
    train_mazes_per_size: int = 4000   # used only when generating layouts
    test_mazes_per_size: int = 400     # used only when generating layouts
    braid_prob: float = 0.2            # used only when generating layouts
    bank_seed: int = 0                 # used only when generating layouts
    max_states_per_layout: int = 0     # 0 -> enumerate all states within K steps; >0 -> cap per layout
    size_zipf_s: float = 0.0           # >=0: P(size rank r) ~ r^-s (0.0 = uniform over k); <0: uniform over all states

    # Model (defaults match exp/launch_maze_scaling_sweep.sh)
    think_iters: int = 1               # fixed compute steps (C:u)
    fprm_d_model: int = 128
    fprm_num_heads: int = 4
    fprm_num_layers: int = 1
    fprm_mlp_round_to: int = 256
    compute_dtype: str = 'bfloat16'    # 'float32' | 'bfloat16' | 'float16'
    cell_pos_embed: bool = False
    cell_rope: bool = True
    xsa: bool = True
    ssmax: bool = True
    null_mem_token: bool = True
    readout_token: str = 'thought'     # 'thought' | 'sep'
    action_head: str = 'readout'       # 'readout' | 'action_tokens'
    stable_softmax: bool = True
    cot_thought_norm: bool = False

    # Optimization (defaults match exp/launch_maze_scaling_sweep.sh)
    optimizer: str = 'muon'            # 'muon' | 'adam'
    learning_rate: float = 3e-4
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    anneal_lr: bool = False
    batch_size: int = 512
    num_steps: int = 10000
    eval_every: int = 500
    eval_batch_size: int = 2048
    train_eval_max_samples: int = 50000
    seed: int = 0

    # Logging / output
    out_dir: str = ''
    track: bool = False
    wandb_project_name: str = 'maze-sl-kstep'
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None


def _default_bank_paths(max_size: int, canvas_size: int) -> tuple[str, str]:
    """Locate existing train/test .npz banks matching upto-N mazes."""
    candidates = [
        (
            os.path.join(DATA_DIR, f'{canvas_size}x{canvas_size}', f'train_upto{max_size}.npz'),
            os.path.join(DATA_DIR, f'{canvas_size}x{canvas_size}', f'test_upto{max_size}.npz'),
        ),
        (
            os.path.join(DATA_DIR, f'{canvas_size}x{canvas_size}', 'train.npz'),
            os.path.join(DATA_DIR, f'{canvas_size}x{canvas_size}', 'test.npz'),
        ),
        (
            os.path.join(DATA_DIR, '13x13', f'train_upto{max_size}.npz'),
            os.path.join(DATA_DIR, '13x13', f'test_upto{max_size}.npz'),
        ),
    ]
    for tr, te in candidates:
        if os.path.exists(tr) and os.path.exists(te):
            return tr, te
    return candidates[0]


def _extract_unique_layouts_from_npz(
    path: str,
    min_size: int,
    max_size: int,
    canvas_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load unique (walls, maze_size) layouts with min_size <= k <= max_size, cropped/embedded to canvas_size."""
    with np.load(path) as data:
        walls = data['walls']
        maze_sizes = data['maze_size'] if 'maze_size' in data else np.full((walls.shape[0],), walls.shape[1], dtype=np.int16)

    seen: set[tuple[int, bytes]] = set()
    uniq_walls: list[np.ndarray] = []
    uniq_sizes: list[int] = []
    for w, k_raw in zip(walls, maze_sizes):
        k = int(k_raw)
        if k < min_size or k > max_size:
            continue
        sub = np.asarray(w[:k, :k], dtype=np.uint8)
        key = (k, sub.tobytes())
        if key in seen:
            continue
        seen.add(key)
        uniq_walls.append(embed_maze(sub, canvas_size))
        uniq_sizes.append(k)

    assert uniq_walls, f"No layouts found in {path} for sizes in [{min_size}, {max_size}]"
    return np.stack(uniq_walls, axis=0), np.asarray(uniq_sizes, dtype=np.int16)


def load_or_generate_layouts(args: Args, canvas_size: int):
    """Return disjoint (train_walls, train_sizes), (test_walls, test_sizes) on a canvas_size x canvas_size grid."""
    tr_path, te_path = (args.train_bank, args.test_bank) if (args.train_bank and args.test_bank) else _default_bank_paths(args.max_size, canvas_size)
    if os.path.exists(tr_path) and os.path.exists(te_path):
        source = f"banks: {tr_path}, {te_path}"
        tr_walls, tr_sizes = _extract_unique_layouts_from_npz(tr_path, args.min_size, args.max_size, canvas_size)
        te_walls, te_sizes = _extract_unique_layouts_from_npz(te_path, args.min_size, args.max_size, canvas_size)
    elif args.generate_if_missing:
        source = f"generated via build_size_pool (seed={args.bank_seed}, braid_prob={args.braid_prob})"
        rng = np.random.default_rng(args.bank_seed)
        tr_w_list, tr_s_list, te_w_list, te_s_list = [], [], [], []
        for k in range(args.min_size, args.max_size + 1, 2):
            tr_pool, te_pool, _, _ = build_size_pool(
                k,
                train_mazes=args.train_mazes_per_size,
                test_mazes=args.test_mazes_per_size,
                pairs_per_maze=1,
                braid_prob=args.braid_prob,
                rng=rng,
            )
            for src_pool, w_dst, s_dst in ((tr_pool, tr_w_list, tr_s_list), (te_pool, te_w_list, te_s_list)):
                seen: set[bytes] = set()
                for w in src_pool['walls']:
                    key = w.tobytes()
                    if key not in seen:
                        seen.add(key)
                        w_dst.append(embed_maze(w, canvas_size))
                        s_dst.append(k)
        tr_walls, tr_sizes = np.stack(tr_w_list, axis=0), np.asarray(tr_s_list, dtype=np.int16)
        te_walls, te_sizes = np.stack(te_w_list, axis=0), np.asarray(te_s_list, dtype=np.int16)
    else:
        raise FileNotFoundError(f"Maze banks not found at {tr_path} / {te_path} and --no-generate_if_missing was set.")

    # Verify strict train/test layout disjointness.
    tr_keys = {(int(k), w[:int(k), :int(k)].tobytes()) for w, k in zip(tr_walls, tr_sizes)}
    te_keys = {(int(k), w[:int(k), :int(k)].tobytes()) for w, k in zip(te_walls, te_sizes)}
    overlap = tr_keys & te_keys
    assert not overlap, f"Train/test layout leakage detected: {len(overlap)} shared layouts"
    return (tr_walls, tr_sizes), (te_walls, te_sizes), source


def build_k_step_dataset(
    unique_walls: np.ndarray,
    unique_sizes: np.ndarray,
    max_dist: int,
    max_states_per_layout: int = 0,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Enumerate (or cap per layout) all (layout, pos, goal) states with 1 <= BFS_dist(pos, goal) <= max_dist.

    Returns a compact dict of numpy arrays:
      unique_walls: [M, C, C] uint8
      layout_idx:   [S] int32
      pos:          [S, 2] int16
      goal:         [S, 2] int16
      target_probs: [S, 4] float32   (uniform over all shortest-path optimal actions)
      opt_mask:     [S, 4] bool      (True for every optimal action)
      dist:         [S] int16        (exact BFS distance in [1, max_dist])
      maze_size:    [S] int16        (active sub-maze size k)
    """
    assert max_dist >= 1, f"max_dist must be >= 1, got {max_dist}"
    rng = np.random.default_rng(seed)

    layout_idx_list = []
    pos_list = []
    goal_list = []
    target_list = []
    mask_list = []
    dist_list = []
    size_list = []

    for li in range(unique_walls.shape[0]):
        k = int(unique_sizes[li])
        w = unique_walls[li, :k, :k]
        open_cells = np.argwhere(w == 0)

        l_pos = []
        l_goal = []
        l_target = []
        l_mask = []
        l_dist = []

        # Depth-limited BFS from each open goal cell up to distance `max_dist`.
        for gr, gc in open_cells:
            gr_i, gc_i = int(gr), int(gc)
            dist_grid = np.full((k, k), -1, dtype=np.int16)
            dist_grid[gr_i, gc_i] = 0
            q = deque([(gr_i, gc_i)])
            reached = []

            while q:
                r, c = q.popleft()
                d = int(dist_grid[r, c])
                if d >= max_dist:
                    continue
                nd = d + 1
                for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < k and 0 <= nc < k and w[nr, nc] == 0 and dist_grid[nr, nc] < 0:
                        dist_grid[nr, nc] = nd
                        reached.append((nr, nc, nd))
                        if nd < max_dist:
                            q.append((nr, nc))

            for pr, pc, d in reached:
                opt = np.zeros(4, dtype=bool)
                for a, (dr, dc) in enumerate(((-1, 0), (0, 1), (1, 0), (0, -1))):
                    nr, nc = pr + dr, pc + dc
                    if 0 <= nr < k and 0 <= nc < k and dist_grid[nr, nc] == d - 1:
                        opt[a] = True
                cnt = int(opt.sum())
                assert cnt >= 1, (li, (pr, pc), (gr_i, gc_i), d)
                l_pos.append((pr, pc))
                l_goal.append((gr_i, gc_i))
                l_mask.append(opt)
                l_target.append(opt.astype(np.float32) / float(cnt))
                l_dist.append(d)

        n_states = len(l_pos)
        if max_states_per_layout > 0 and n_states > max_states_per_layout:
            keep = rng.choice(n_states, size=max_states_per_layout, replace=False)
            l_pos = [l_pos[i] for i in keep]
            l_goal = [l_goal[i] for i in keep]
            l_mask = [l_mask[i] for i in keep]
            l_target = [l_target[i] for i in keep]
            l_dist = [l_dist[i] for i in keep]
            n_states = max_states_per_layout

        layout_idx_list.append(np.full((n_states,), li, dtype=np.int32))
        pos_list.append(np.asarray(l_pos, dtype=np.int16))
        goal_list.append(np.asarray(l_goal, dtype=np.int16))
        target_list.append(np.asarray(l_target, dtype=np.float32))
        mask_list.append(np.asarray(l_mask, dtype=bool))
        dist_list.append(np.asarray(l_dist, dtype=np.int16))
        size_list.append(np.full((n_states,), k, dtype=np.int16))

    ds = dict(
        unique_walls=unique_walls,
        layout_idx=np.concatenate(layout_idx_list, axis=0),
        pos=np.concatenate(pos_list, axis=0),
        goal=np.concatenate(goal_list, axis=0),
        target_probs=np.concatenate(target_list, axis=0),
        opt_mask=np.concatenate(mask_list, axis=0),
        dist=np.concatenate(dist_list, axis=0),
        maze_size=np.concatenate(size_list, axis=0),
    )

    # Pre-index by sub-maze size for fast Zipfian / size-balanced batch sampling.
    uniq_ks = np.unique(ds['maze_size'])
    size_order = np.argsort(ds['maze_size'], kind='stable').astype(np.int32)
    sorted_sizes = ds['maze_size'][size_order]
    starts = np.searchsorted(sorted_sizes, uniq_ks, side='left').astype(np.int32)
    ends = np.searchsorted(sorted_sizes, uniq_ks, side='right').astype(np.int32)
    ds['unique_sizes'] = uniq_ks
    ds['size_order'] = size_order
    ds['size_slice_start'] = starts
    ds['size_slice_count'] = (ends - starts).astype(np.int32)
    return ds


def obs_from_batch(
    unique_walls: jax.Array,
    layout_idx: jax.Array,
    pos: jax.Array,
    goal: jax.Array,
    maze_size: jax.Array,
) -> jax.Array:
    """Build [B, C*C*4] float32 observations matching `MazeEnv._obs` bit-for-bit."""
    walls = unique_walls[layout_idx].astype(jnp.float32)  # [B, C, C]
    B, C, _ = walls.shape
    r = jnp.arange(C, dtype=jnp.int32)[None, :, None]
    c = jnp.arange(C, dtype=jnp.int32)[None, None, :]
    agent = ((r == pos[:, 0:1, None]) & (c == pos[:, 1:2, None])).astype(jnp.float32)
    goal_plane = ((r == goal[:, 0:1, None]) & (c == goal[:, 1:2, None])).astype(jnp.float32)
    valid = ((r < maze_size[:, None, None]) & (c < maze_size[:, None, None])).astype(jnp.float32)
    planes = jnp.stack([walls, agent, goal_plane, valid], axis=-1)  # [B, C, C, 4]
    return planes.reshape(B, C * C * 4)


def make_model(args: Args, canvas_size: int) -> FPRMMemHaltActorValue:
    fprm_cfg = FPRMConfig(
        d_model=args.fprm_d_model,
        num_heads=args.fprm_num_heads,
        num_layers=args.fprm_num_layers,
        xsa=args.xsa,
        ssmax=args.ssmax,
        mlp_round_to=args.fprm_mlp_round_to,
        compute_dtype=args.compute_dtype,
    )
    return FPRMMemHaltActorValue(
        halting=False,
        m=canvas_size,
        n=canvas_size,
        config=fprm_cfg,
        max_think_iters=args.think_iters,
        min_think_iters=1,
        value_iters=1,
        readout_token=args.readout_token,
        output_dim_1=4,
        obs_channels=4,
        action_head=args.action_head,
        cell_pos_embed=args.cell_pos_embed,
        cell_rope=args.cell_rope,
        has_cell_mask=True,
        stable_softmax=args.stable_softmax,
        thought_norm=args.cot_thought_norm,
        null_mem_token=args.null_mem_token,
    )


def make_sl_optimizer(args: Args, init_params):
    """Exact Muon/Adam actor optimizer matching `ppo.py` (with critic params frozen to zero updates)."""
    lr = optax.linear_schedule(args.learning_rate, 0.0, args.num_steps) if args.anneal_lr else args.learning_rate
    adam_tx = optax.adamw(lr, weight_decay=args.weight_decay) if args.weight_decay > 0.0 else optax.adam(lr)
    muon_tx = optax.contrib.muon(lr, weight_decay=args.weight_decay, consistent_rms=0.2)

    def label(path, x):
        keys = [getattr(k, 'key', None) for k in path]
        if 'critic' in keys:
            return 'frozen'
        if args.optimizer == 'muon':
            in_core = any(k == 'core' or (isinstance(k, str) and k.startswith('core_')) for k in keys)
            if in_core and keys[-1] == 'kernel' and x.ndim == 2:
                return 'muon'
        return 'adam'

    labels = jax.tree_util.tree_map_with_path(label, init_params)
    tx = optax.multi_transform({'muon': muon_tx, 'adam': adam_tx, 'frozen': optax.set_to_zero()}, labels)
    if args.max_grad_norm > 0.0:
        tx = optax.chain(optax.clip_by_global_norm(args.max_grad_norm), tx)
    return tx


def _dataset_to_jax(ds: dict[str, np.ndarray]) -> dict[str, jax.Array]:
    return {k: jnp.asarray(v) for k, v in ds.items()}


def _sample_batch_indices(rng: jax.Array, ds_j: dict[str, jax.Array], batch_size: int, size_zipf_s: float) -> jax.Array:
    n_total = ds_j['layout_idx'].shape[0]
    if size_zipf_s < 0.0:
        return jax.random.randint(rng, (batch_size,), 0, n_total)
    key_r, key_i = jax.random.split(rng)
    num_sizes = ds_j['size_slice_start'].shape[0]
    ranks = jnp.arange(1, num_sizes + 1, dtype=jnp.float32)
    logits = -float(size_zipf_s) * jnp.log(ranks)
    r = jax.random.categorical(key_r, logits, shape=(batch_size,))
    starts = ds_j['size_slice_start'][r]
    counts = ds_j['size_slice_count'][r]
    u = jax.random.uniform(key_i, (batch_size,), dtype=jnp.float32)
    offsets = jnp.floor(u * counts.astype(jnp.float32)).astype(jnp.int32)
    offsets = jnp.minimum(offsets, counts - 1)
    return ds_j['size_order'][starts + offsets]


def evaluate_split(
    params,
    eval_fn,
    ds: dict[str, np.ndarray],
    ds_j: dict[str, jax.Array],
    batch_size: int,
    max_samples: int = 0,
    seed: int = 0,
) -> dict:
    """Evaluate exact cross-entropy, excess KL, and optimal-action accuracy (overall + by size, dist, action)."""
    n_total = ds['layout_idx'].shape[0]
    if max_samples > 0 and n_total > max_samples:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(n_total, size=max_samples, replace=False)).astype(np.int32)
    else:
        indices = np.arange(n_total, dtype=np.int32)

    n_eval = len(indices)
    losses = np.empty(n_eval, dtype=np.float32)
    excess_kls = np.empty(n_eval, dtype=np.float32)
    correct = np.empty(n_eval, dtype=bool)
    preds = np.empty(n_eval, dtype=np.int32)

    for start in range(0, n_eval, batch_size):
        end = min(start + batch_size, n_eval)
        idx_chunk = indices[start:end]
        pad = batch_size - len(idx_chunk)
        if pad > 0:
            idx_padded = np.pad(idx_chunk, (0, pad), mode='edge')
        else:
            idx_padded = idx_chunk
        b_loss, b_kl, b_correct, b_pred = eval_fn(params, jnp.asarray(idx_padded))
        m = end - start
        losses[start:end] = np.asarray(b_loss[:m])
        excess_kls[start:end] = np.asarray(b_kl[:m])
        correct[start:end] = np.asarray(b_correct[:m])
        preds[start:end] = np.asarray(b_pred[:m])

    sizes = ds['maze_size'][indices]
    dists = ds['dist'][indices]
    opt_masks = ds['opt_mask'][indices]

    by_size = {}
    for k in np.unique(sizes):
        m = sizes == k
        by_size[int(k)] = dict(
            n=int(m.sum()),
            acc=float(correct[m].mean()),
            errors=int((~correct[m]).sum()),
            loss=float(losses[m].mean()),
        )

    by_dist = {}
    for d in np.unique(dists):
        m = dists == d
        by_dist[int(d)] = dict(
            n=int(m.sum()),
            acc=float(correct[m].mean()),
            errors=int((~correct[m]).sum()),
            loss=float(losses[m].mean()),
        )

    # Breakdown by optimal action direction (for states with a unique optimal action, or containing action a).
    by_action = {}
    for a, name in enumerate(ACTION_NAMES):
        m = opt_masks[:, a]
        if m.any():
            by_action[name] = dict(
                n=int(m.sum()),
                acc=float(correct[m].mean()),
                errors=int((~correct[m]).sum()),
            )

    return dict(
        n=int(n_eval),
        loss=float(losses.mean()),
        excess_kl=float(excess_kls.mean()),
        acc=float(correct.mean()),
        errors=int((~correct).sum()),
        by_size=by_size,
        by_dist=by_dist,
        by_action=by_action,
    )


def _format_eval(prefix: str, m: dict) -> str:
    size_str = ' '.join(f"k={k}:{v['acc']*100:.2f}%({v['errors']})" for k, v in sorted(m['by_size'].items()))
    act_str = ' '.join(f"{a[0]}:{v['acc']*100:.2f}%" for a, v in m['by_action'].items())
    return (
        f"{prefix} acc={m['acc']*100:.3f}% ({m['errors']}/{m['n']} err) "
        f"loss={m['loss']:.5f} kl={m['excess_kl']:.5f} | {size_str} | {act_str}"
    )


def main(args: Args):
    assert args.max_size >= args.min_size >= 3 and args.max_size % 2 == 1 and args.min_size % 2 == 1
    canvas_size = args.max_size if args.canvas_size <= 0 else args.canvas_size
    assert canvas_size >= args.max_size, f"canvas_size ({canvas_size}) < max_size ({args.max_size})"

    t0 = time.time()
    (tr_walls, tr_sizes), (te_walls, te_sizes), source = load_or_generate_layouts(args, canvas_size)
    tr_ds = build_k_step_dataset(tr_walls, tr_sizes, args.max_dist, args.max_states_per_layout, seed=args.seed)
    te_ds = build_k_step_dataset(te_walls, te_sizes, args.max_dist, args.max_states_per_layout, seed=args.seed + 1)

    print(f"Dataset source: {source}")
    print(
        f"upto{args.max_size} (canvas {canvas_size}x{canvas_size}, K={args.max_dist}): "
        f"train={len(tr_ds['layout_idx']):,} states ({len(tr_walls)} layouts) | "
        f"test={len(te_ds['layout_idx']):,} states ({len(te_walls)} layouts) "
        f"[{time.time() - t0:.2f}s]"
    )
    for split_name, ds in (('train', tr_ds), ('test ', te_ds)):
        parts = [
            f"k={int(k)}:{int(c):,}"
            for k, c in zip(ds['unique_sizes'], ds['size_slice_count'])
        ]
        print(f"  {split_name} by size: " + ', '.join(parts))

    tr_j = _dataset_to_jax(tr_ds)
    te_j = _dataset_to_jax(te_ds)

    model = make_model(args, canvas_size)
    rng = jax.random.PRNGKey(args.seed)
    rng, init_key = jax.random.split(rng)
    obs_dim = canvas_size * canvas_size * 4
    params = model.init(init_key, x=jnp.zeros((1, obs_dim), dtype=jnp.float32))
    actor_param_count = sum(
        x.size for path, x in jax.tree_util.tree_leaves_with_path(params)
        if 'critic' not in [getattr(k, 'key', None) for k in path]
    )
    print(f"Model: fprm_mem think_iters={args.think_iters}:u d={args.fprm_d_model} h={args.fprm_num_heads} L={args.fprm_num_layers} "
          f"dtype={args.compute_dtype} actor_params={actor_param_count:,}")

    tx = make_sl_optimizer(args, params)
    opt_state = tx.init(params)

    def _log_probs(p, obs):
        dist, _ = model.apply(p, obs)
        return dist.logits if args.stable_softmax else jax.nn.log_softmax(dist.logits, axis=-1)

    @jax.jit
    def train_step(params, opt_state, step_rng):
        idx = _sample_batch_indices(step_rng, tr_j, args.batch_size, args.size_zipf_s)
        obs = obs_from_batch(
            tr_j['unique_walls'], tr_j['layout_idx'][idx], tr_j['pos'][idx], tr_j['goal'][idx], tr_j['maze_size'][idx]
        )
        targets = tr_j['target_probs'][idx]
        opt_mask = tr_j['opt_mask'][idx]

        def loss_fn(p):
            lp = _log_probs(p, obs).astype(jnp.float32)
            ce = -jnp.sum(targets * lp, axis=-1)
            return jnp.mean(ce), lp

        (loss, lp), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, new_opt_state = tx.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        pred = jnp.argmax(lp, axis=-1)
        acc = jnp.mean(opt_mask[jnp.arange(args.batch_size), pred].astype(jnp.float32))
        grad_norm = optax.global_norm(grads)
        return new_params, new_opt_state, loss, acc, grad_norm

    def _make_eval_fn(ds_j):
        @jax.jit
        def eval_batch(p, idx):
            obs = obs_from_batch(
                ds_j['unique_walls'], ds_j['layout_idx'][idx], ds_j['pos'][idx], ds_j['goal'][idx], ds_j['maze_size'][idx]
            )
            targets = ds_j['target_probs'][idx]
            opt_mask = ds_j['opt_mask'][idx]
            lp = _log_probs(p, obs).astype(jnp.float32)
            ce = -jnp.sum(targets * lp, axis=-1)
            target_ent = -jnp.sum(jnp.where(targets > 0.0, targets * jnp.log(jnp.maximum(targets, 1e-12)), 0.0), axis=-1)
            excess_kl = ce - target_ent
            pred = jnp.argmax(lp, axis=-1)
            is_correct = opt_mask[jnp.arange(idx.shape[0]), pred]
            return ce, excess_kl, is_correct, pred
        return eval_batch

    eval_train_fn = _make_eval_fn(tr_j)
    eval_test_fn = _make_eval_fn(te_j)

    wandb_run = None
    if args.track:
        import wandb
        wandb_run = wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            name=args.wandb_run_name or f"upto{args.max_size}_c{canvas_size}_K{args.max_dist}_u{args.think_iters}_s{args.seed}",
            config=vars(args),
        )

    history = []
    t_train = time.time()
    for step in range(1, args.num_steps + 1):
        rng, step_rng = jax.random.split(rng)
        params, opt_state, loss, acc, gnorm = train_step(params, opt_state, step_rng)

        if step == 1 or step % args.eval_every == 0 or step == args.num_steps:
            tr_m = evaluate_split(params, eval_train_fn, tr_ds, tr_j, args.eval_batch_size, args.train_eval_max_samples, seed=args.seed)
            te_m = evaluate_split(params, eval_test_fn, te_ds, te_j, args.eval_batch_size, max_samples=0, seed=args.seed)
            elapsed = time.time() - t_train
            print(f"[step {step:5d}/{args.num_steps} | {elapsed:6.1f}s | gnorm={float(gnorm):.3f}]")
            print("  " + _format_eval("train", tr_m))
            print("  " + _format_eval("test ", te_m))

            rec = dict(step=step, elapsed=elapsed, batch_loss=float(loss), batch_acc=float(acc), grad_norm=float(gnorm), train=tr_m, test=te_m)
            history.append(rec)
            if wandb_run is not None:
                log_dict = {
                    'step': step,
                    'train/loss': tr_m['loss'],
                    'train/excess_kl': tr_m['excess_kl'],
                    'train/acc': tr_m['acc'],
                    'test/loss': te_m['loss'],
                    'test/excess_kl': te_m['excess_kl'],
                    'test/acc': te_m['acc'],
                    'grad_norm': float(gnorm),
                }
                for k, v in te_m['by_size'].items():
                    log_dict[f'test/acc_k{k}'] = v['acc']
                for d, v in te_m['by_dist'].items():
                    log_dict[f'test/acc_d{d}'] = v['acc']
                wandb_run.log(log_dict, step=step)

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        out_json = os.path.join(args.out_dir, 'metrics.json')
        with open(out_json, 'w') as f:
            json.dump(dict(args=vars(args), canvas_size=canvas_size, source=source, history=history), f, indent=2)
        print(f"Saved metrics to {out_json}")

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == '__main__':
    main(tyro.cli(Args))
