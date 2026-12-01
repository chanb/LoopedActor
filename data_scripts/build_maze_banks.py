"""Build braided procedural maze level banks of size up to N for envs/maze_env.py.

For each requested max odd sub-maze size N (default: 5, 7, 9, 11, 13), builds a bank containing active sub-mazes of
every odd size k in {min_size, min_size + 2, ..., N} (default min_size=3), each embedded at the top-left [0:k, 0:k]
of a fixed `canvas_size x canvas_size` all-walls grid (default: max(sizes), so every N shares identical input sequence
length, parameter count, and per-pass FLOPs). Per-size pools are generated once with strictly disjoint train/test wall
layouts and then nested into each bank (so S_5 subset S_7 subset ... subset S_13), saved to:

    <out_dir>/<C>x<C>/train_upto<N>.npz
    <out_dir>/<C>x<C>/test_upto<N>.npz

(Pass `--canvas_size 0` to embed each bank into its own N x N canvas at `<out_dir>/<N>x<N>/{train,test}.npz`.)

Each .npz stores:
  walls      [L, C, C] uint8  (1 = wall / padding, 0 = open)
  start      [L, 2]    int16  (row, col) inside [0, k)
  goal       [L, 2]    int16  (row, col) inside [0, k)
  opt        [L]       int16  shortest-path BFS distance from start to goal
  num_open   [L]       int16  number of open cells in each maze
  maze_size  [L]       int16  active sub-maze size k <= N
  num_unique_mazes     int64  number of distinct wall layouts in this split
  num_reachable_states int64  sum over unique layouts of num_open * (num_open - 1) (exact (walls, pos, goal) states)

Run:
    python data_scripts/build_maze_banks.py --sizes 5 7 9 11 13
"""

import argparse
import os
from collections import deque

import numpy as np

DATA_DIR = os.environ.get(
    'MAZE_DATA_DIR',
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'maze'),
)


def generate_braided_maze(k: int, rng: np.random.Generator, braid_prob: float = 0.2) -> np.ndarray:
    """Generate a k x k braided maze (odd k >= 3) with rooms at even (2r, 2c). Returns [k, k] uint8 (1=wall, 0=open)."""
    assert k >= 3 and k % 2 == 1, f"sub-maze size must be odd >= 3, got {k}"
    walls = np.ones((k, k), dtype=np.uint8)
    visited = np.zeros((k, k), dtype=bool)

    # Randomized DFS spanning tree over even-indexed room coordinates.
    sr = int(rng.integers(0, (k + 1) // 2)) * 2
    sc = int(rng.integers(0, (k + 1) // 2)) * 2
    walls[sr, sc] = 0
    visited[sr, sc] = True
    stack = [(sr, sc)]
    dirs = [(-2, 0), (0, 2), (2, 0), (0, -2)]

    while stack:
        r, c = stack[-1]
        nbrs = []
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < k and 0 <= nc < k and not visited[nr, nc]:
                nbrs.append((nr, nc, r + dr // 2, c + dc // 2))
        if nbrs:
            nr, nc, wr, wc = nbrs[int(rng.integers(0, len(nbrs)))]
            walls[wr, wc] = 0
            walls[nr, nc] = 0
            visited[nr, nc] = True
            stack.append((nr, nc))
        else:
            stack.pop()

    # Braid: open a fraction of remaining walls between adjacent rooms so loops exist (no trivial wall-following).
    if braid_prob > 0.0:
        for r in range(0, k, 2):
            for c in range(0, k, 2):
                if c + 2 < k and walls[r, c + 1] == 1 and rng.random() < braid_prob:
                    walls[r, c + 1] = 0
                if r + 2 < k and walls[r + 1, c] == 1 and rng.random() < braid_prob:
                    walls[r + 1, c] = 0
    return walls


def embed_maze(walls: np.ndarray, n: int) -> np.ndarray:
    """Embed a k x k maze (k <= n) at the top-left [0:k, 0:k] of an n x n all-walls grid."""
    k = walls.shape[0]
    assert walls.shape == (k, k) and k <= n, (walls.shape, n)
    if k == n:
        return walls.copy()
    padded = np.ones((n, n), dtype=walls.dtype)
    padded[:k, :k] = walls
    return padded


def bfs_distances(walls: np.ndarray, src: tuple[int, int]) -> np.ndarray:
    """Exact shortest-path distances from src to every cell (-1 for walls / unreachable)."""
    k = walls.shape[0]
    dist = np.full((k, k), -1, dtype=np.int16)
    sr, sc = src
    dist[sr, sc] = 0
    q = deque([(sr, sc)])
    while q:
        r, c = q.popleft()
        nd = dist[r, c] + 1
        for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < k and 0 <= nc < k and walls[nr, nc] == 0 and dist[nr, nc] < 0:
                dist[nr, nc] = nd
                q.append((nr, nc))
    return dist


def _sample_instances_from_layouts(
    layouts: list[np.ndarray],
    num_instances: int,
    rng: np.random.Generator,
):
    """Sample `num_instances` (walls, start, goal, opt, num_open) tuples uniformly across `layouts`."""
    k = layouts[0].shape[0]
    open_per_layout = [np.argwhere(w == 0) for w in layouts]
    reachable_states = sum(int(oc.shape[0]) * (int(oc.shape[0]) - 1) for oc in open_per_layout)

    walls_list, start_list, goal_list, opt_list, open_list = [], [], [], [], []
    n_layouts = len(layouts)
    for idx in range(num_instances):
        li = idx % n_layouts
        w = layouts[li]
        oc = open_per_layout[li]
        num_open = int(oc.shape[0])
        i, j = rng.choice(num_open, size=2, replace=False)
        s = (int(oc[i, 0]), int(oc[i, 1]))
        g = (int(oc[j, 0]), int(oc[j, 1]))
        d = int(bfs_distances(w, s)[g[0], g[1]])
        assert d > 0, (s, g, d)
        walls_list.append(w)
        start_list.append(s)
        goal_list.append(g)
        opt_list.append(d)
        open_list.append(num_open)

    return dict(
        walls=np.asarray(walls_list, dtype=np.uint8),
        start=np.asarray(start_list, dtype=np.int16),
        goal=np.asarray(goal_list, dtype=np.int16),
        opt=np.asarray(opt_list, dtype=np.int16),
        num_open=np.asarray(open_list, dtype=np.int16),
        maze_size=np.full((num_instances,), k, dtype=np.int16),
        num_unique_mazes=np.int64(n_layouts),
        num_reachable_states=np.int64(reachable_states),
    )


def build_size_pool(
    k: int,
    train_mazes: int,
    test_mazes: int,
    pairs_per_maze: int,
    braid_prob: float,
    rng: np.random.Generator,
):
    """Generate unique k x k layouts, split strictly disjointly into train/test, and sample balanced instances.

    For small k (e.g. k=3 has only 5 unique braided layouts), stops early once unique layouts saturate and reserves
    at most 20% (at least 1) for test while still emitting the full requested number of instances per split.
    """
    target = train_mazes + test_mazes
    seen: set[bytes] = set()
    layouts: list[np.ndarray] = []
    stale = 0
    # Stop if we hit a long streak of duplicates (tiny k has a small finite layout space).
    max_stale = max(200, min(2000, target))
    while len(layouts) < target and stale < max_stale:
        w = generate_braided_maze(k, rng, braid_prob=braid_prob)
        key = w.tobytes()
        if key in seen:
            stale += 1
            continue
        seen.add(key)
        layouts.append(w)
        stale = 0

    assert len(layouts) >= 2, f"Need at least 2 unique layouts for k={k}, got {len(layouts)}"
    n_test = min(test_mazes, max(1, len(layouts) // 5))
    test_layouts = layouts[:n_test]
    train_layouts = layouts[n_test:]

    train_pool = _sample_instances_from_layouts(train_layouts, train_mazes * pairs_per_maze, rng)
    test_pool = _sample_instances_from_layouts(test_layouts, test_mazes * pairs_per_maze, rng)
    return train_pool, test_pool, {w.tobytes() for w in train_layouts}, {w.tobytes() for w in test_layouts}


def compose_upto_n_bank(pools_by_k: dict[int, dict], n: int, canvas_size: int | None = None) -> dict:
    """Embed all per-size pools with k <= n into a canvas_size x canvas_size (default n x n) all-walls grid."""
    canvas = n if canvas_size is None else int(canvas_size)
    assert canvas >= n, f"canvas_size ({canvas}) must be >= n ({n})"
    ks = sorted(k for k in pools_by_k if k <= n)
    assert ks and ks[-1] == n, f"Missing pools up to n={n}: available={sorted(pools_by_k)}"
    walls_parts = [
        np.stack([embed_maze(w, canvas) for w in pools_by_k[k]['walls']], axis=0)
        for k in ks
    ]
    return dict(
        walls=np.concatenate(walls_parts, axis=0),
        start=np.concatenate([pools_by_k[k]['start'] for k in ks], axis=0),
        goal=np.concatenate([pools_by_k[k]['goal'] for k in ks], axis=0),
        opt=np.concatenate([pools_by_k[k]['opt'] for k in ks], axis=0),
        num_open=np.concatenate([pools_by_k[k]['num_open'] for k in ks], axis=0),
        maze_size=np.concatenate([pools_by_k[k]['maze_size'] for k in ks], axis=0),
        num_unique_mazes=np.int64(sum(int(pools_by_k[k]['num_unique_mazes']) for k in ks)),
        num_reachable_states=np.int64(sum(int(pools_by_k[k]['num_reachable_states']) for k in ks)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sizes', type=int, nargs='+', default=[5, 7, 9, 11, 13], help='Max odd sub-maze sizes N >= 3')
    p.add_argument('--min_size', type=int, default=3, help='Smallest odd sub-maze size k included in every bank')
    p.add_argument(
        '--canvas_size', type=int, default=-1,
        help='Fixed canvas grid size C >= max(sizes) (-1 = max(sizes), 0 = variable C = N per bank)',
    )
    p.add_argument('--train_mazes_per_size', type=int, default=4000, help='Target train layouts per sub-maze size k')
    p.add_argument('--test_mazes_per_size', type=int, default=400, help='Target test layouts per sub-maze size k')
    p.add_argument('--pairs_per_maze', type=int, default=2, help='(start, goal) pairs sampled per layout')
    p.add_argument('--braid_prob', type=float, default=0.2, help='Fraction of extra walls opened to create loops')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out_dir', type=str, default=DATA_DIR)
    args = p.parse_args()

    assert args.min_size >= 3 and args.min_size % 2 == 1, f"min_size must be odd >= 3, got {args.min_size}"
    for n in args.sizes:
        assert n >= args.min_size and n % 2 == 1, f"each size must be odd >= {args.min_size}, got {n}"
    fixed_canvas = max(args.sizes) if args.canvas_size < 0 else args.canvas_size
    if fixed_canvas > 0:
        assert fixed_canvas >= max(args.sizes), f"canvas_size ({fixed_canvas}) must be >= max(sizes) ({max(args.sizes)})"

    rng = np.random.default_rng(args.seed)
    all_ks = list(range(args.min_size, max(args.sizes) + 1, 2))
    train_pools, test_pools = {}, {}
    for k in all_ks:
        tr, te, _, _ = build_size_pool(
            k,
            train_mazes=args.train_mazes_per_size,
            test_mazes=args.test_mazes_per_size,
            pairs_per_maze=args.pairs_per_maze,
            braid_prob=args.braid_prob,
            rng=rng,
        )
        train_pools[k], test_pools[k] = tr, te

    for n in args.sizes:
        canvas = fixed_canvas if fixed_canvas > 0 else n
        train_data = compose_upto_n_bank(train_pools, n, canvas_size=canvas)
        test_data = compose_upto_n_bank(test_pools, n, canvas_size=canvas)
        out_subdir = os.path.join(args.out_dir, f'{canvas}x{canvas}')
        os.makedirs(out_subdir, exist_ok=True)
        tr_name = f'train_upto{n}.npz' if fixed_canvas > 0 else 'train.npz'
        te_name = f'test_upto{n}.npz' if fixed_canvas > 0 else 'test.npz'
        np.savez_compressed(os.path.join(out_subdir, tr_name), **train_data)
        np.savez_compressed(os.path.join(out_subdir, te_name), **test_data)
        ks_str = ','.join(str(k) for k in all_ks if k <= n)
        print(
            f"up to {n}x{n} on {canvas}x{canvas} canvas (k in {{{ks_str}}}): "
            f"train={len(train_data['opt'])} ({int(train_data['num_unique_mazes'])} layouts, "
            f"opt in [{train_data['opt'].min()}, {train_data['opt'].max()}], "
            f"|S|={int(train_data['num_reachable_states']):,}) | "
            f"test={len(test_data['opt'])} ({int(test_data['num_unique_mazes'])} layouts, "
            f"opt in [{test_data['opt'].min()}, {test_data['opt'].max()}])"
        )


if __name__ == '__main__':
    main()
