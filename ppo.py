"""PPO training for a looped Fixed-Point Reasoning Model (FPRM) actor on grid puzzles, with a uniform or variable
per-state think budget (`--act_iters=C:u|v`) and a separate fixed-budget FPRM critic (`--value_iters`).

The actor is a weight-tied looped Transformer with a thought memory (models/fprm_mem_halt.py). With C:u it always acts
with pass C; with C:v it halts by `--halt_criterion`: 'kl' / 'l2' stop once the next pass's policy / readout latent is
within `--halt_threshold` of the current one, 'sigmoid' samples a learned yes/no halt at every pass. The PPO loss is
applied to the acting readout, with full backpropagation through every executed think iteration.

Run:
    python ppo.py --env_id=sokoban-unfiltered_train-unfiltered_valid --act_iters=16:v --halt_criterion=kl --seed=1
"""

import os
import time
import pickle
import pprint
import functools

import numpy as np
import tyro

import jax
import jax.numpy as jnp
import flax
import optax
import distrax

from pathlib import Path
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional
from flax.training.train_state import TrainState

import utils.running_statistics as running_statistics
from utils.wrapper import wrap_env
from utils.weight_stats import singular_value_stats
from utils.evaluation import Evaluator
from envs.utils import make_env
from models.fprm import FPRMConfig
from models.fprm_mem_halt import FPRMMemHaltActorValue
from models.reg_mem_halt import RegMemHaltActorValue
from models.reg_mem_readout_halt import RegMemReadoutHaltActorValue
from models.reg_mem_split_ca_halt import RegMemSplitCAHaltActorValue
from models.transformer_baseline import TransformerActorValue


@dataclass
class Args:
    # experiment
    seed: int = 1
    exp_name: str = os.path.basename(__file__)[: -len(".py")]

    # logging and checkpointing
    track: bool = False                   # log to wandb
    wandb_project_name: str = "looped_actor"
    wandb_entity: Optional[str] = None
    wandb_mode: str = 'online'
    wandb_dir: str = './'
    wandb_group: str = 'default'
    wandb_name_tag: str = ''

    num_eval_steps: int = 50              # number of evaluation / logging / saving steps
    num_reset_steps: int = 50             # number of times to call true resets (env.reset) instead of soft resets (AutoResetWrapper)

    save_checkpoint: bool = True

    # environment
    env_id: str = 'sokoban-unfiltered_train-unfiltered_valid'  # sokoban-<train>-<eval> | rushhour-<train>-<eval> | lightsout-<m>x<n> | minatar-<game> | slidingpuzzle-<N>x<N>[-<train>-<eval>] | maze-<N>x<N>[-<train>-<eval>] | (stack|queue)-(window|full)-<train_len>-<eval_len>
    num_envs: int = 2048
    num_eval_envs: int = 128
    sokoban_max_train_levels: int = 0     # sokoban-*: cap on training levels (0 = whole split)
    sokoban_episode_length: int = 120     # sokoban-*: steps per episode
    sokoban_step_penalty: float = 0.1     # sokoban-*: reward -this per step (0 = no per-step penalty)
    rushhour_max_train_levels: int = 0    # rushhour-*: cap on training levels (0 = whole split)
    rushhour_episode_length: int = 150    # rushhour-*: steps per episode
    rushhour_shaping_weight: float = 1.0  # rushhour-*: potential-based shaping weight (0 = sparse solve reward only)
    lightsout_episode_length: int = 6     # lightsout-*: steps per episode (training resets and eval/train_* episodes)
    lightsout_eval_episode_length: int = 0  # lightsout-*: steps per held-out (eval/test_*) episode; 0 = lightsout_episode_length
    lightsout_optimal_horizon: bool = False  # lightsout-*: an unsolved episode terminates (reward 0) after the optimal number of presses
    lightsout_max_mistakes: int = -1         # lightsout-*: >= 0 terminates unsolved episodes after dist + 2 * this steps (equal mistakes on train & eval)
    lightsout_difficulty_threshold: float = 0.5  # lightsout-*: train goals need < int(m*n*this) presses, eval goals >= it
    minatar_episode_length: int = 1000    # minatar-*: steps per episode (time-out = truncation)
    slidingpuzzle_episode_length: int = 40        # slidingpuzzle-*: steps per episode (training resets and eval/train_* episodes)
    slidingpuzzle_eval_episode_length: int = 0    # slidingpuzzle-*: steps per evaluation (eval/test_*) episode; 0 = slidingpuzzle_episode_length
    slidingpuzzle_optimal_horizon: bool = False   # slidingpuzzle-*: an unsolved episode terminates (reward 0) after the board's optimal length
    slidingpuzzle_max_mistakes: int = -1          # slidingpuzzle-*: >= 0 terminates unsolved episodes after opt + 2 * this steps (equal mistakes on train & eval)
    maze_slip_prob: float = 0.15                  # maze-*: probability of slipping to a perpendicular direction (50/50)
    maze_step_penalty: float = 0.0                # maze-*: reward -this per step (0 = sparse solve reward only)
    maze_episode_length: int = 40                 # maze-*: steps per episode (training resets and eval/train_* episodes)
    maze_eval_episode_length: int = 0             # maze-*: steps per evaluation (eval/test_*) episode; 0 = maze_episode_length
    maze_optimal_horizon: bool = False            # maze-*: an unsolved episode terminates (reward 0) after the maze's optimal length
    maze_max_mistakes: int = -1                   # maze-*: >= 0 terminates unsolved episodes after opt + 2 * this steps
    maze_size_zipf_s: float = -1.0                 # maze-*: >= 0 Zipfian exponent over sorted maze sizes (P(rank r) ~ r^-s); < 0 legacy sampling
    tape_episode_length: int = 0                  # (stack|queue)-*: steps per training episode; 0 = 2 * train_len
    tape_eval_episode_length: int = 0             # (stack|queue)-*: steps per evaluation episode; 0 = 2 * eval_len
    tape_step_penalty: float = 0.0                # (stack|queue)-*: reward -this per step (0 = sparse solve reward only)

    # algorithm
    num_timesteps: int = 50000000
    rollout_length: int = 160
    num_minibatches_per_rollout: int = 32
    num_epochs_per_rollout: int = 8
    learning_rate: float = 1e-4
    # Return G = sum_t discount_act^t * discount_compute^(z_t + c_t - 1) * r_t with z_t = sum_{k<t} (c_k - 1),
    # where c_t is the compute time (think iterations) of decision t. discount_compute = 1 is the
    # standard per-env-step return; discount_compute = discount_act is the RAMDP return.
    discount_act: float = 0.99
    discount_compute: float = 1.0
    entropy_cost: float = 0.01
    reward_scaling: float = 1.0
    gae_lambda: float = 0.95
    clipping_epsilon: float = 0.3
    normalize_advantage: bool = True
    # stabilization (all off by default)
    max_grad_norm: float = 0.0            # 0 = no gradient clipping
    weight_decay: float = 0.0             # decoupled weight decay (AdamW) on every param except the halting head's; 0 = Adam
    optimizer: str = 'adam'               # 'adam' | 'muon': Muon on the 2-D kernels under core/ (actor and critic), Adam(W) on the rest
    target_kl: float = 0.0                # 0 = no KL early stop; else skip remaining minibatch updates in a rollout once approx_kl_action
                                          # (KL of the action policy pi_c(a|s) only, not the think time c) exceeds this
    anneal_lr: bool = False               # linearly decay lr to 0 over training

    # model
    # 'fprm_mem'     — looped FPRM board plus a SEP token and a memory of thought tokens (models/fprm_mem_halt.py); the
    #                  think budget is act_iters, the critic a separate FPRM run for value_iters core calls
    # 'reg_mem'      — register-memory looped actor (models/reg_mem_halt.py): static cell KV cache + N learned
    #                  registers + append-only compute KV cache, same independent FPRM critic & halting
    # 'reg_mem_readout' — reg_mem with decoupled side-channel memory-pool readout (models/reg_mem_readout_halt.py)
    # 'reg_mem_split_ca' — reg_mem with split cell/memory query projections, 1-D temporal RoPE + learned register-ID
    #                      PE on compute keys, pass-invariant <NULL>, and single joint softmax (models/reg_mem_split_ca_halt.py)
    # 'single_block' — FPRM core applied once (no looping)
    # 'multi_block'  — num_blocks FPRM cores without weight tying (~num_blocks x params)
    architecture: str = 'fprm_mem'
    num_registers: int = 8                # reg_mem: number of learned register tokens x_{1:N}
    reg_norm: bool = False                # reg_mem: apply rms_norm to carried registers x^(c+1) after each pass
    reg_cell_conv: bool = False           # reg_mem: add residual 3x3 SAME Conv + GELU on masked cell grid before encode_cell_kv
    reg_state_gate: bool = False          # reg_mem: per-token scalar convex gate g(h) = sigmoid(u.w + b) on SA/CA/MLP residuals
    per_pass_actor_head: bool = False     # reg_mem*: separate Dense(A) action readout head per think pass n = 1..T
    moe_num_experts: int = 0              # reg_mem: >0 enables Puigcerver Soft MoE (E routed experts + 1 always-active shared expert)
    moe_slots_per_expert: int = 1         # reg_mem (Soft MoE): slots per expert (total slots = E * slots_per_expert)
    reg_strat_type_dim: int = 0           # reg_mem: STRAT Type-subspace width d_T (0 = standard unstratified; 0 < d_T < d_model)
    reg_strat_v2t: bool = True            # reg_mem (STRAT): allow bounded tanh(V -> T) summary into the Type MLP
    num_blocks: int = 8                   # blocks of the multi_block baseline
    # observation tokenization (all architectures): 'cell' = one token per grid cell from its channels +
    # geometry; 'flat' = one token per observation dimension; 'conv' = 3x3 conv, one token per output channel
    tokenizer: str = 'cell'
    tokenizer_conv_features: int = 64     # tokenizer='conv': conv output channels (= number of tokens)
    action_head: str = 'readout'          # 'readout' (Dense(A) on readout token) | 'action_tokens' (|A| learned action tokens)
    cell_pos_embed: bool = False          # fprm_mem, tokenizer=cell: learned embedding per cell index added to the actor's cell tokens
    cell_rope: bool = False               # fprm_mem: 2-D RoPE by cell (row, col) on the actor's attention queries / keys
    residual_scaling: bool = True         # --no-residual_scaling: plain pre-norm residuals in the FPRM core (no a1/b1 block scaling, no a2/b2 input mixing) — only sensible for non-looped baselines (no contractivity needed)
    xsa: bool = False                     # exclusive self attention (arXiv:2603.09078) in every FPRM attention layer: drop each token's
                                          # output component along its own value vector (per head, before o_proj)
    ssmax: bool = False                   # SSMax-style adaptive temperature in every FPRM attention layer: multiply logits by
                                          # softplus(ssmax_s) * log(K) per head, K = max(valid_keys, 2)
    mlp_round_to: int = 256               # GELU MLP hidden width rounded up to a multiple of this
    compute_dtype: str = 'float32'        # block computation dtype: 'float32' | 'float16' | 'bfloat16' (params, carried latent, heads stay float32);
                                          # bfloat16 is the safe choice: float16 activations can overflow (inf -> NaN), which loss scaling cannot fix
    dynamic_loss_scale: bool = True       # compute_dtype=float16 only: scale the loss by S so small fp16 gradients do not underflow; a minibatch
                                          # with a nonfinite gradient is skipped and S halved, S doubles after loss_scale_period good steps
    loss_scale_init: float = 4096.0       # initial S (fp16 gradients underflow at S = 1 and overflow at S = 2^16 at initialization)
    loss_scale_period: int = 1000         # good minibatch steps before S is doubled

    # FPRM thinker
    fprm_d_model: int = 128
    fprm_expansion: float = 4.0           # MLP hidden = expansion * d_model (* 2/3 for swiglu), rounded up to mlp_round_to
    fprm_num_heads: int = 4
    fprm_num_layers: int = 1
    act_iters: str = '8:u'                # fprm_mem: '<C>:<V>', C = the think cap (max core calls per decision), V = 'u' (uniform:
                                          # always act with pass C) | 'v' (variable: halt by halt_criterion, at most C passes)
    value_iters: int = 8                  # fprm_mem: core calls of the critic (a separate FPRM, fixed budget)
    min_think_iters: int = 1              # act_iters=C:v: earliest pass that may halt
    halt_criterion: str = 'sigmoid'       # act_iters=C:v: 'kl' | 'l2' (deterministic lookahead) | 'sigmoid' (learned yes/no halt) |
                                          # 'kl_sigmoid' | 'l2_sigmoid' (bounded latent-conditioned soft threshold on lookahead log S_(n+1))
    halt_threshold: float = 1e-3          # 'kl'/'l2': threshold (or init value for halt_thresh_es / kl_sigmoid / l2_sigmoid)
    halt_thresh_alpha: float = 2.0        # 'kl_sigmoid' / 'l2_sigmoid': fixed sharpness alpha > 0 on (log theta(h_n) - log S_(n+1))
    halt_thresh_mod_max: float = 3.0      # 'kl_sigmoid' / 'l2_sigmoid': max latent modulation +/-Delta in nats around base log-threshold
    halt_thresh_es: bool = False          # halt_criterion='kl' / 'l2': adapt log(halt_threshold) by per-env 1-D ES on rollout returns
    halt_thresh_es_sigma: float = 0.5     # log-space perturbation std for per-env thresholds log_theta_b = log_theta + sigma * eps_b
    halt_thresh_es_lr: float = 0.15       # step size on log_theta per rollout (multiplied by corr(eps, fitness) in [-1, 1])
    halt_thresh_es_min: float = 1e-6      # lower clamp on adapted halt_threshold
    halt_thresh_es_max: float = 10.0      # upper clamp on adapted halt_threshold
    halt_head_grad: bool = False          # 'sigmoid': let the halting / Q-head loss backpropagate into the trunk through h_n
    halt_head_grad_scale: float = 1.0     # when halt_head_grad=True: scale factor on gradients entering the trunk from the halting/Q head (head grads stay 1.0x)
    halt_sg_survival: bool = False        # 'sigmoid': log p(c|s) passes no gradient through the continue terms log(1 - h_c'), c' < c
    halt_kl_reverse: bool = False         # KL_n = KL(pi_(n-1) || pi_n), the expectation under the acting policy
    stable_kl: bool = False               # KL from the logit difference, no fp32 rounding floor (models/stable_softmax.py)
    stable_softmax: bool = False          # fprm_mem: collapse-free log-softmax for the action policy (and the halting head)
    policy_param: str = 'last'            # fprm_mem: 'last' = pi_n from pass n's logits l_n | 'sum' = PonderNet style, pi_n from sum_(k<=n) l_k | 'mix' (see mix_weight_stop_grad)
    logit_sum_stop_grad: bool = False     # policy_param='sum': no gradient through l_k for k < c (only the halting pass's l_c)
    mix_weight_stop_grad: bool = False    # policy_param='mix' (sigmoid halting: act with sum_(n<=c) w_n pi_n): no gradient into the halting head through w_n
    readout_token: str = 'thought'        # fprm_mem: readouts from the newest thought | 'sep' (the carried SEP token after the cells, present either way)
    halt_entropy_cost: float = 0.0        # 'sigmoid': entropy bonus on p(c|s) (the action entropy keeps entropy_cost)
    halt_objective: str = 'pg'            # 'sigmoid' halting: 'pg' = log p(c|s) inside PPO's ratio;
                                          # 'sac' = discrete SAC on the thinking MDP with a learned 2-output Q(h_n) critic (passes 1..c only, no IS);
                                          # 'sql' = Soft Q-Learning using Q(h_n) / halt_soft_tau directly as halting logits (no separate halt_linear head)
    halt_soft_tau: float = 1e-3           # halt_objective in ('sac', 'sql'): policy/exploration temperature of the halting decisions
    halt_bellman_tau: Optional[float] = None  # halt_objective='sql': Bellman backup temperature in W_(n+1) (None = halt_soft_tau; 0.0 = hard max)
    halt_q_center: bool = False           # halt_objective in ('sac', 'sql'): center thinking Q(h_n, k) by state value baseline V(s) (exact shifted Bellman targets)
    halt_q_disc_center: bool = False      # halt_objective in ('sac', 'sql'): predict pass-1-discounted advantage Q_bar(h_n, k) = d^(n-1) Q(h_n, k) - V(s) (zero-mean at all passes; removes sunk-cost ramp)
    halt_double_q: bool = False           # halt_objective in ('sac', 'sql'): clipped Double-Q (two disjoint-half-batch Q heads, min(Q1, Q2) for targets & policy)
    halt_q_mlp: bool = False              # halt_objective in ('sac', 'sql'): 2-layer GeLU MLP Q-head instead of a single linear layer
    halt_gae_lambda: Optional[float] = None  # halt_objective in ('sac', 'sql'): GAE lambda for the halting Q return target G (None = gae_lambda; 0.0 = 1-step TD target)
    halt_is_rho_max: float = 0.0          # halt_objective in ('sac', 'sql'): > 0 enables unbiased state-gated IS MSE for Q(halt | h_n) on min_iters <= n < c where max_a pi_n(a|s)/pi_c(a|s) <= this (0 = off, n == c only)
    halt_residual_grad: bool = False      # halt_objective in ('sac', 'sql'): omit stop_gradient on bootstrapped W_(n+1) in q_cont_loss (Bellman residual gradient)
    halt_elliptical_beta: float = 0.0     # reg_mem + halt_objective='sql': >0 enables EMA LinUCB elliptical bonus beta * sqrt(phi^T (C_k + ridge I)^-1 phi) on rollout halting policy
    halt_elliptical_ema: float = 0.99     # EMA decay rho for per-action feature covariances C_halt, C_cont
    halt_elliptical_ridge: float = 1e-2   # ridge lambda in (C_k + lambda I)^-1
    halt_elliptical_init_halt: float = 0.0  # initial diagonal prior alpha_halt on C_{0,halt} = alpha_halt * I (>0 lowers initial halt bonus; fades as ema^t)
    halt_elliptical_init_cont: float = 0.0  # initial diagonal prior alpha_cont on C_{0,cont} = alpha_cont * I (>0 lowers initial continue bonus; fades as ema^t)
    halt_clip: str = 'joint'              # halt_objective='pg': PPO clip of one ratio over log p(path) + log pi_c(a|s) ('joint'),
                                          # or of pi_c(a|s) apart from p(path) as a whole ('path') or from each decision ('each')
    halt_prior_coef: float = 0.0          # 'sigmoid' halting: weight of KL(p_n || q) at every decision pass, decayed linearly
                                          # to 0 over training; q favours continuing (0 = off)
    halt_prior_halt: float = 0.1          # q(halt); q(continue) = 1 - q(halt)
    cot_thought_norm: bool = False        # fprm_mem: RMS-normalize each thought before feeding it back
    null_mem_token: bool = False          # fprm_mem: static <NULL> KV slot at memory index 0 (learned k_null, fixed v_null = 0), valid from pass 0
    init_checkpoint: str = ""             # if set, initializes every param group the checkpoint has (e.g. an iso_mem
                                           # checkpoint's core/actor_head/value_head) instead of a fresh random init;
                                           # groups the checkpoint lacks (e.g. the sigmoid halting head's halt_linear
                                           # on an iso_mem checkpoint) stay freshly initialized. Also loads its
                                           # normalizer_params. Expects the (params, normalizer_params) tuple format
                                           # save_params()/load_params() use.
    halt_adam_b1: float = 0.9             # 'sigmoid' halting: Adam beta_1 / beta_2 of the halting head (halt_linear) only;
    halt_adam_b2: float = 0.999           # the rest keeps optax's 0.9 / 0.999 (arXiv 2601.21739 suggests 0.99 / 0.99)
    freeze_except_halt: bool = False      # 'sigmoid' halting: zero the optimizer update for every param group except
                                           # HALT_PARAMS - trains only the halting head, typically paired
                                           # with init_checkpoint pointed at a halting=False checkpoint
    unfreeze_critic: bool = False         # with freeze_except_halt=True: also train the critic while keeping the actor frozen
    reinit_critic: bool = False           # with init_checkpoint: keep fresh random init for 'critic' instead of loading from checkpoint (avoids loss of plasticity)


@flax.struct.dataclass
class PPOTrainingState(TrainState):
    """Contains training state for the learner."""
    normalizer_params: Any
    env_steps: float
    loss_scale: Any  # () float32, dynamic fp16 loss scale (unused unless compute_dtype=float16 and dynamic_loss_scale)
    loss_scale_good_steps: Any  # () int32, consecutive finite-gradient steps since the last scale change
    log_halt_threshold: Any  # () float32, log(halt_threshold) adapted by halt_thresh_es (constant otherwise)
    halt_cov: Any  # [2, H, H] float32 EMA feature covariances (C_halt, C_cont) for reg_mem elliptical bonus (empty if off)


class Transition(NamedTuple):
    """Container for a transition."""
    observation: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    discount: jnp.ndarray
    next_observation: jnp.ndarray
    extras: jnp.ndarray = ()


def halt_signal_diag(x, gain, mask, head_logit, prefix, n_bins=5, newton_iters=20):
    """Can log S predict gain_n = J_(n+1) - J_n (continue better: gain > 0)? x = log S_(n+1), gain, head_logit (the
    head's halt-minus-continue logit), mask: [T, B]. Fits logit = beta - alpha x by |gain|-weighted logistic regression
    of 1[gain < 0] (cost-sensitive per-decision classification) and scores heads by
    E[p_halt (-gain)] (higher is better; 'const' = the best signal-blind constant p)."""
    x, gain, head_logit = (v.reshape(-1) for v in (x, gain, head_logit))
    m = mask.reshape(-1).astype(jnp.float32)
    n = jnp.maximum(m.sum(), 1.0)
    mean = lambda v: jnp.sum(m * v) / n
    mx, mg = mean(x), mean(gain)
    sx = jnp.sqrt(mean((x - mx) ** 2)) + 1e-8
    z = (x - mx) / sx
    y = (gain < 0).astype(jnp.float32)
    w = m * jnp.abs(gain)
    w = w / jnp.maximum(jnp.sum(w) / n, 1e-12)
    phi = jnp.stack([jnp.ones_like(z), z], -1)

    def newton(b, _):
        p = jax.nn.sigmoid(phi @ b)
        g = phi.T @ (w * (y - p)) / n - 1e-4 * b
        H = (phi * (w * p * (1 - p))[:, None]).T @ phi / n + 1e-4 * jnp.eye(2)
        return b + jnp.linalg.solve(H, g), None

    b, _ = jax.lax.scan(newton, jnp.zeros(2), None, length=newton_iters)
    alpha_fit, beta_fit = -b[1] / sx, b[0] - b[1] * mx / sx
    score = lambda p: mean(p * -gain)
    out = {'alpha_fit': alpha_fit, 'beta_fit': beta_fit, 'corr': mean((x - mx) * (gain - mg)) / (sx * jnp.sqrt(mean((gain - mg) ** 2)) + 1e-12),
           'gain_mean': mg, 'halt_better_frac': mean(y), 'x_mean': mx, 'x_std': sx,
           'obj_head': score(jax.nn.sigmoid(head_logit)), 'obj_fit': score(jax.nn.sigmoid(phi @ b)), 'obj_const': jnp.maximum(-mg, 0.0)}
    edges = jnp.nanpercentile(jnp.where(m > 0, x, jnp.nan), jnp.linspace(0, 100, n_bins + 1)[1:-1])
    bin_id = jnp.searchsorted(edges, x)
    for k in range(n_bins):
        mk = m * (bin_id == k)
        nk = jnp.maximum(mk.sum(), 1.0)
        out.update({f'bin{k}_x': jnp.sum(mk * x) / nk, f'bin{k}_gain': jnp.sum(mk * gain) / nk,
                    f'bin{k}_halt_better': jnp.sum(mk * y) / nk})
    return {f'halt_diag/{prefix}_{k}': jax.lax.stop_gradient(v) for k, v in out.items()}


def sac_halt_losses(
    q_t, lp_t, G, c, d, tau, min_iters,
    baseline=None, sql=False, q_t2=None, residual_grad=False, disc_center=False, bellman_tau=None,
    policy_lp_t=None, action=None, is_rho_max=0.0,
):
    """Discrete SAC / Soft Q-Learning on the thinking MDP using only executed passes 1..c (zero lookahead, no max_c).

    q_t: [T, B, 2] predicted (Q(h_n, halt), Q(h_n, continue)) for pass n = 1..T.
    lp_t: [T, B, 2] halting log-probs (log h_n, log(1 - h_n)).
    G: [B] return target (already carrying d^(c - 1)); c: [B] int32 sampled think time in 1..T.
    baseline: optional [B] state-only V(s) baseline. When given (and disc_center=False), q_t predicts
      centered advantages Q_tilde(h_n, k) = Q(h_n, k) - V(s) with exact shifted Bellman targets:
        halt target:     G * d^(1 - c) - V(s)
        continue target: d * W_tilde_(n+1) - (1 - d) * V(s)
    disc_center: when True, q_t predicts pass-1-discounted advantages Q_bar(h_n, k) = d^(n - 1) Q(h_n, k) - V(s)
      with exact zero-mean targets (eliminating the sunk-cost ramp):
        halt target:     G * d^(n - c) - V(s)  (= G - V(s) at n = c)
        continue target: W_bar_(n+1), with per-pass temperature tau_n = d^(n - 1) * tau.
    sql: when True (Soft Q-Learning, policy is softmax(q_t / tau_n)), uses the exact closed-form
      W_m = tau_b_m * logsumexp(Q_m / tau_b_m) (or max_k Q_m(k) when bellman_tau == 0) and returns pi_loss = 0.0.
    bellman_tau: optional Bellman backup temperature for sql=True (defaults to tau; 0.0 = hard max).
    q_t2: optional second [T, B, 2] Q head for Clipped Double-Q; heads train on disjoint batch halves and
      targets / actor use min(q_t, q_t2).
    residual_grad: when True, do not stop_gradient on the bootstrapped Q values in W_(n+1) for q_cont_loss.
    policy_lp_t: optional [T, B, A] per-pass action log-probs log pi_n(a | s) for state-gated IS MSE.
    action: optional [B] int32 executed action sampled from pi_c(. | s).
    is_rho_max: when > 0, adds unbiased state-gated importance-weighted MSE terms for Q(halt | h_n) on
      min_iters <= n < c where max_a (pi_n(a | s) / pi_c(a | s)) <= is_rho_max.
    Returns (pi_loss, q_loss, metrics).
    """
    T, B = q_t.shape[0], q_t.shape[1]
    n = jnp.arange(1, T + 1)[:, None]  # [T, 1]
    d_pow = d ** (n - 1.0)  # [T, 1]: d^(n - 1)
    tau_n = tau * d_pow if disc_center else jnp.full((T, 1), tau, dtype=q_t.dtype)  # [T, 1]
    c_i = c.astype(jnp.int32)
    b = jnp.zeros_like(G) if baseline is None else jax.lax.stop_gradient(baseline)  # [B]
    q_src = jnp.minimum(q_t, q_t2) if q_t2 is not None else q_t

    # 1. Halt Q-target at the executed halting pass n = c (and optionally state-gated IS passes min_iters <= n < c).
    use_is = is_rho_max > 0.0
    if use_is:
        assert policy_lp_t is not None and action is not None, "is_rho_max > 0 requires policy_lp_t and action"
        c_f = c_i.astype(jnp.float32)[None, :]  # [1, B]
        if disc_center:
            G_target_n = jax.lax.stop_gradient(G[None, :] * (d ** (n - c_f)) - b[None, :])  # [T, B]
        else:
            G_target_n = jax.lax.stop_gradient(G[None, :] * (d ** (1.0 - c_f)) - b[None, :])  # [T, B]
        lp_all = jax.lax.stop_gradient(policy_lp_t.astype(jnp.float32))  # [T, B, A]
        lp_c_all = jnp.take_along_axis(lp_all, (c_i - 1)[None, :, None], axis=0)  # [1, B, A]
        log_rho_all = jnp.where(jnp.isfinite(lp_all), lp_all - lp_c_all, -jnp.inf)  # [T, B, A]
        # State-only gate max_a (pi_n(a|s) / pi_c(a|s)) <= is_rho_max (action-independent => unbiased).
        max_log_rho = jnp.max(log_rho_all, axis=-1)  # [T, B]
        action_i = action.astype(jnp.int32)
        log_rho_a = jnp.take_along_axis(log_rho_all, action_i[None, :, None], axis=-1)[..., 0]  # [T, B]
        at_c = n == c_i[None, :]  # [T, B]
        pre_c = (n >= min_iters) & (n < c_i[None, :])  # [T, B]
        is_gate = pre_c & (max_log_rho <= jnp.log(is_rho_max))  # [T, B]
        rho_a = jnp.exp(jnp.where(is_gate, log_rho_a, 0.0))  # [T, B], safe from overflow off-gate
        halt_active = at_c | is_gate  # [T, B]
        halt_w = jnp.where(at_c, 1.0, jnp.where(is_gate, rho_a, 0.0))  # [T, B]
    else:
        if disc_center:
            G_target = jax.lax.stop_gradient(G - b)  # [B]: zero-mean at every c
        else:
            G_target = jax.lax.stop_gradient(G * d ** (1.0 - c_i.astype(jnp.float32)) - b)  # [B]

    # 2. Continue Q-target at executed continue passes min_iters <= n < c.
    #    At n + 1 == T (forced-halt cap), W_T = Q(h_T, halt); otherwise W_m = sum_k p_m(k) (Q_m(k) - tau_m log p_m(k)).
    q_sg = jax.lax.stop_gradient(q_src)
    q_boot = q_src if residual_grad else q_sg
    if sql:
        b_tau = tau if bellman_tau is None else bellman_tau
        if b_tau == 0.0:
            W_soft = jnp.max(q_boot, axis=-1)
        else:
            b_tau_n = b_tau * d_pow if disc_center else jnp.full((T, 1), b_tau, dtype=q_t.dtype)
            W_soft = b_tau_n * jax.nn.logsumexp(q_boot / b_tau_n[..., None], axis=-1)
    else:
        p_sg = jax.lax.stop_gradient(jnp.exp(lp_t))
        lp_sg = jax.lax.stop_gradient(lp_t)
        W_soft = jnp.sum(p_sg * (q_boot - tau_n[..., None] * lp_sg), axis=-1)
    W = jnp.where(n == T, q_boot[..., 0], W_soft)  # [T, B]
    W_next = jnp.concatenate([W[1:], W[-1:]], axis=0)  # row n - 1 holds W_(n+1)
    cont_mask = (n >= min_iters) & (n < c_i[None])  # [T, B]: passes where we actually continued (so n + 1 <= c)
    cont_target = W_next if disc_center else (d * W_next - (1.0 - d) * b[None])
    if not residual_grad:
        cont_target = jax.lax.stop_gradient(cont_target)

    if q_t2 is None:
        q_halt_c = jnp.take_along_axis(q_t[..., 0], (c_i - 1)[None], axis=0)[0]  # [B]
        if use_is:
            q_halt_err = halt_w * (q_t[..., 0] - G_target_n) ** 2
            q_halt_loss = 0.5 * jnp.sum(jnp.where(halt_active, q_halt_err, 0.0)) / jnp.maximum(jnp.sum(halt_active), 1.0)
        else:
            q_halt_loss = 0.5 * jnp.mean((q_halt_c - G_target) ** 2)
        q_cont_err = (q_t[..., 1] - cont_target) ** 2
        q_cont_loss = 0.5 * jnp.sum(jnp.where(cont_mask, q_cont_err, 0.0)) / jnp.maximum(jnp.sum(cont_mask), 1.0)
    else:
        m1 = (jnp.arange(B) % 2 == 0) | (B == 1)  # [B]
        m2 = (jnp.arange(B) % 2 == 1) | (B == 1)  # [B]
        q1_halt_c = jnp.take_along_axis(q_t[..., 0], (c_i - 1)[None], axis=0)[0]
        q2_halt_c = jnp.take_along_axis(q_t2[..., 0], (c_i - 1)[None], axis=0)[0]
        q_halt_c = jnp.minimum(q1_halt_c, q2_halt_c)
        if use_is:
            hm1 = halt_active & m1[None]
            hm2 = halt_active & m2[None]
            q1_halt_loss = 0.5 * jnp.sum(jnp.where(hm1, halt_w * (q_t[..., 0] - G_target_n) ** 2, 0.0)) / jnp.maximum(jnp.sum(hm1), 1.0)
            q2_halt_loss = 0.5 * jnp.sum(jnp.where(hm2, halt_w * (q_t2[..., 0] - G_target_n) ** 2, 0.0)) / jnp.maximum(jnp.sum(hm2), 1.0)
        else:
            q1_halt_loss = 0.5 * jnp.sum(jnp.where(m1, (q1_halt_c - G_target) ** 2, 0.0)) / jnp.maximum(jnp.sum(m1), 1.0)
            q2_halt_loss = 0.5 * jnp.sum(jnp.where(m2, (q2_halt_c - G_target) ** 2, 0.0)) / jnp.maximum(jnp.sum(m2), 1.0)
        q_halt_loss = 0.5 * (q1_halt_loss + q2_halt_loss)

        cm1 = cont_mask & m1[None]
        cm2 = cont_mask & m2[None]
        q1_cont_loss = 0.5 * jnp.sum(jnp.where(cm1, (q_t[..., 1] - cont_target) ** 2, 0.0)) / jnp.maximum(jnp.sum(cm1), 1.0)
        q2_cont_loss = 0.5 * jnp.sum(jnp.where(cm2, (q_t2[..., 1] - cont_target) ** 2, 0.0)) / jnp.maximum(jnp.sum(cm2), 1.0)
        q_cont_loss = 0.5 * (q1_cont_loss + q2_cont_loss)
    q_loss = q_halt_loss + q_cont_loss

    # 3. Discrete SAC policy update on executed decision passes min_iters <= n <= c (n < T).
    dec_mask = (n >= min_iters) & (n < T) & (n <= c_i[None])  # [T, B]
    if sql:
        pi_loss = jnp.zeros((), dtype=q_loss.dtype)
    else:
        if disc_center:
            per_pass = jnp.sum(jnp.exp(lp_t) * (tau_n[..., None] * lp_t - q_sg), axis=-1)
        else:
            per_pass = d_pow * jnp.sum(jnp.exp(lp_t) * (tau * lp_t - q_sg), axis=-1)
        pi_loss = jnp.sum(jnp.where(dec_mask, per_pass, 0.0)) / c.shape[0]

    n_dec = jnp.maximum(jnp.sum(dec_mask), 1.0)
    metrics = {
        'halt_q_loss': q_loss,
        'halt_q_halt_loss': q_halt_loss,
        'halt_q_cont_loss': q_cont_loss,
        'halt_pi_loss': pi_loss,
        'halt_soft_continue_gain': jnp.sum(jnp.where(dec_mask, q_sg[..., 1] - q_sg[..., 0], 0.0)) / n_dec,
        'halt_q_halt_mean': jnp.mean(q_halt_c),
    }
    if use_is:
        metrics['halt_is_accept_rate'] = jax.lax.stop_gradient(jnp.sum(is_gate) / jnp.maximum(jnp.sum(pre_c), 1.0))
        metrics['halt_is_rho_mean'] = jax.lax.stop_gradient(
            jnp.sum(jnp.where(is_gate, rho_a, 0.0)) / jnp.maximum(jnp.sum(is_gate), 1.0)
        )
    if q_t2 is not None:
        metrics['halt_q_diff'] = jax.lax.stop_gradient(jnp.mean(jnp.abs(q_t - q_t2)))
    return pi_loss, q_loss, metrics


def init_elliptical_cov(H: int, init_halt: float = 0.0, init_cont: float = 0.0):
    """Initialize [2, H, H] float32 feature covariances (C_halt, C_cont) with optional diagonal priors alpha_k * I."""
    assert init_halt >= 0.0 and init_cont >= 0.0, f"init priors must be >= 0, got ({init_halt}, {init_cont})"
    eye = jnp.eye(H, dtype=jnp.float32)
    return jnp.stack([init_halt * eye, init_cont * eye], axis=0)


def elliptical_cov_inv(halt_cov, ridge: float):
    """(C_k + ridge * I)^-1 for k in (halt, continue), shape [2, H, H] float32."""
    H = halt_cov.shape[-1]
    eye = jnp.eye(H, dtype=jnp.float32)[None]
    return jnp.linalg.inv(halt_cov.astype(jnp.float32) + ridge * eye)


def update_elliptical_cov(halt_cov, phi_t, c, min_iters: int, ema: float):
    """EMA update of per-action feature covariances C_halt, C_cont [2, H, H] from unit-norm phi_t [T, B, H].
    Normalized by batch size B (NOT per-action counts) so tr(C_halt) -> 1 and tr(C_cont) -> E[c - min_iters],
    preserving the true visitation-frequency ratio between halting and continuing.
    """
    T, B = phi_t.shape[0], max(phi_t.shape[1], 1)
    n = jnp.arange(1, T + 1)[:, None]
    c_i = c.astype(jnp.int32)[None, :]
    halt_m = (n == c_i).astype(jnp.float32)
    cont_m = ((n >= min_iters) & (n < c_i)).astype(jnp.float32)
    masks = jnp.stack([halt_m, cont_m], axis=0)  # [2, T, B]
    cov_batch = jnp.einsum('ktb,tbi,tbj->kij', masks, phi_t, phi_t) / float(B)
    return ema * halt_cov + (1.0 - ema) * cov_batch


def es_threshold_update(log_theta, eps, fitness, lr, log_min, log_max):
    """1-D ES update on log(halt_threshold) from per-env perturbations `eps` [B] and rollout `fitness` [B]."""
    f_std = jnp.std(fitness)
    z = jnp.where(f_std > 1e-8, (fitness - jnp.mean(fitness)) / (f_std + 1e-8), 0.0)
    corr = jnp.mean(eps * z)
    new_log_theta = jnp.clip(log_theta + lr * corr, log_min, log_max)
    return new_log_theta, corr, f_std


def value_loss(values, targets, mask=None):
    """MSE value loss (0.25 * mean((targets - values)^2)). values [T, B] with mask [T, B]: each
    state's loss is the mean over its masked passes."""
    v_error = targets - values
    loss = v_error * v_error * 0.25
    if mask is None:
        return jnp.mean(loss)
    return jnp.mean(jnp.sum(jnp.where(mask, loss, 0.0), axis=0) / jnp.sum(mask, axis=0))


def compute_gae(
    truncation: jnp.ndarray,
    termination: jnp.ndarray,
    rewards: jnp.ndarray,
    values: jnp.ndarray,
    bootstrap_value: jnp.ndarray,
    lambda_: float = 1.0,
    discount=0.99,
    truncation_values: Optional[jnp.ndarray] = None,
):
    """Standard RAMDP GAE: A_t = delta_t + lambda * discount_t * (1 - term_t) * (1 - trunc_t) * A_{t+1}.

    `discount` is a scalar or a per-step [T, B] array (discount_act * discount_compute^(c_t - 1)).
    `truncation_values` (optional [T, B]): V(final_obs_t) for truncated steps; when provided, truncated steps
    keep their reward and bootstrap from V(final_obs_t) while still resetting the GAE carry at episode boundaries.
    """
    discount = jnp.broadcast_to(discount, termination.shape)
    truncation_mask = 1 - truncation
    values_t_plus_1 = jnp.concatenate(
        [values[1:], jnp.expand_dims(bootstrap_value, 0)], axis=0
    )
    if truncation_values is not None:
        values_t_plus_1 = jnp.where(truncation > 0.5, truncation_values, values_t_plus_1)
    deltas = rewards + discount * (1 - termination) * values_t_plus_1 - values
    if truncation_values is None:
        deltas *= truncation_mask

    acc = jnp.zeros_like(bootstrap_value)

    def compute_vs_minus_v_xs(carry, target_t):
        lambda_, acc = carry
        truncation_mask, delta, termination, discount = target_t
        acc = delta + discount * (1 - termination) * truncation_mask * lambda_ * acc
        return (lambda_, acc), acc

    (_, _), vs_minus_v_xs = jax.lax.scan(
        compute_vs_minus_v_xs,
        (lambda_, acc),
        (truncation_mask, deltas, termination, discount),
        length=int(truncation_mask.shape[0]),
        reverse=True,
    )
    vs = jnp.add(vs_minus_v_xs, values)
    advantages = vs_minus_v_xs
    return jax.lax.stop_gradient(vs), jax.lax.stop_gradient(advantages)


def count_parameters(params):
    return sum(np.prod(p.shape) for p in jax.tree_util.tree_leaves(params))


def save_params(path, params):
    with open(path, 'wb') as fout:
        fout.write(pickle.dumps(params))


def load_params(path):
    with open(path, 'rb') as fin:
        return pickle.loads(fin.read())


def make_inference_fn(actor_critic_network, stochastic_halt: bool = False):
    """Creates params and inference function for the PPO agent.

    stochastic_halt: the network samples its think time c (act_iters=C:v, halt_criterion=sigmoid); the stored log_prob is the joint
    log p(c|s) + log pi_c(a|s), and compute_time = c is replayed in the loss. Deterministic: first pass with p(halt|h_n) >= p(continue|h_n).
    """
    def make_policy(params, deterministic: bool = False):

        def policy(observations, goals, key_sample):
            inputs = jnp.concatenate([observations, goals], axis=-1)
            halt_kw = {}
            if stochastic_halt and not deterministic:
                key_sample, key_halt = jax.random.split(key_sample)
                halt_kw['halt_key'] = key_halt
            if params.get('halt_threshold') is not None:
                halt_kw['halt_threshold'] = params['halt_threshold']
            if params.get('halt_cov_inv') is not None and not deterministic:
                halt_kw['halt_cov_inv'] = params['halt_cov_inv']
            (policy_dist, value), inter = actor_critic_network.apply(
                params['policy'],
                inputs,
                params['normalizer'],
                mutable=['intermediates'],
                **halt_kw,
            )
            # Compute time of this decision = number of think iterations (core calls).
            compute_time = inter['intermediates']['fp_iterations'][0]

            if deterministic:
                return policy_dist.mode(), {'value': value, 'compute_time': compute_time}

            actions = policy_dist.sample(seed=key_sample)
            action_log_prob = policy_dist.log_prob(actions)
            log_prob = action_log_prob
            if stochastic_halt:
                log_prob = log_prob + inter['intermediates']['halt_log_prob'][0]
            extras = {
                'log_prob': log_prob,
                'action_log_prob': action_log_prob,  # log pi_c(a|s) alone (= log_prob without stochastic halting)
                'value': value,
                'compute_time': compute_time,
            }
            if 'halt_path' in inter['intermediates']:  # 'sigmoid' halting: the loss replays the decision passes too
                extras['halt_path'] = inter['intermediates']['halt_path'][0]
                extras['halt_decision_log_probs'] = inter['intermediates']['halt_decision_log_probs'][0]
            return actions, extras

        return policy
    return make_policy


HALT_PARAMS = ('halt_linear', 'halt_q_linear', 'halt_q_linear_2', 'halt_q_hidden', 'halt_q_hidden_2')  # the halting head's (and thinking critic's) param groups


def muon_labels(params):
    """'muon' for the 2-D kernels under a 'core' / 'core_*' (actor, critic, and transformer baselines), 'adam' elsewhere."""
    def label(path, x):
        keys = [getattr(k, 'key', None) for k in path]
        in_core = any(k == 'core' or (isinstance(k, str) and k.startswith('core_')) for k in keys)
        return 'muon' if in_core and keys[-1] == 'kernel' and x.ndim == 2 else 'adam'
    return jax.tree_util.tree_map_with_path(label, params)


def merge_init_checkpoint(init_params, ckpt_params, reinit_critic: bool = False):
    """Merge checkpoint parameter groups into freshly initialized params with strict structure/shape checks.

    Groups present in `init_params` but absent from `ckpt_params` (e.g. newly added halting heads on a
    halting=False checkpoint) keep their fresh initialization. When `reinit_critic=True`, `'critic'` is
    skipped so the critic starts from fresh random initialization.
    """
    init_p = init_params['params']
    ckpt_p = ckpt_params['params']
    extra_keys = sorted(set(ckpt_p) - set(init_p))
    if extra_keys:
        raise ValueError(
            f"init_checkpoint has unexpected param groups not in current model: {extra_keys} "
            f"(model groups: {sorted(init_p)})"
        )
    merged = dict(init_p)
    for k, ckpt_v in ckpt_p.items():
        if reinit_critic and k == 'critic':
            continue
        init_v = init_p[k]
        if jax.tree_util.tree_structure(ckpt_v) != jax.tree_util.tree_structure(init_v):
            raise ValueError(
                f"init_checkpoint param group {k!r} has mismatched pytree structure "
                f"(checkpoint vs current model architecture flags)"
            )
        ckpt_leaves = jax.tree_util.tree_leaves(ckpt_v)
        init_leaves = jax.tree_util.tree_leaves(init_v)
        for idx, (cl, il) in enumerate(zip(ckpt_leaves, init_leaves)):
            if cl.shape != il.shape or cl.dtype != il.dtype:
                raise ValueError(
                    f"init_checkpoint param group {k!r} leaf #{idx} mismatch: "
                    f"checkpoint {(cl.shape, cl.dtype)} != model {(il.shape, il.dtype)}"
                )
        merged[k] = ckpt_v
    return {'params': merged}


def make_optimizer(args, init_params=None):
    """init_params is only needed (and required) when args.freeze_except_halt, weight_decay or the halting head's Adam
    betas are not the defaults - its pytree structure labels the halting head apart from every other param group."""
    if args.anneal_lr:
        total_grad_steps = (
            args.num_training_step
            * args.num_epochs_per_rollout
            * args.num_minibatches_per_rollout
        )
        learning_rate = optax.linear_schedule(
            args.learning_rate, 0.0, total_grad_steps
        )
    else:
        learning_rate = args.learning_rate
    clip = lambda tx: optax.chain(optax.clip_by_global_norm(args.max_grad_norm), tx) if args.max_grad_norm > 0.0 else tx
    halt_tx = optax.adam(learning_rate=learning_rate, b1=args.halt_adam_b1, b2=args.halt_adam_b2)
    halt_betas = (args.halt_adam_b1, args.halt_adam_b2) != (0.9, 0.999)
    # The trunk (every param but the halting head's): AdamW with weight_decay, else Adam; the head is never decayed.
    # optimizer='muon': Muon (Nesterov, consistent RMS 0.2: update RMS ~ AdamW's, so the same learning rate; arXiv
    # 2502.16982) on the core's hidden matrices only; every other trunk param keeps exactly the Adam(W) above (optax's
    # muon would give them NAdam: its nesterov flag is shared).
    assert args.optimizer in ('adam', 'muon'), args.optimizer
    trunk_tx = optax.adamw(learning_rate, weight_decay=args.weight_decay) if args.weight_decay > 0.0 else optax.adam(learning_rate)
    if args.optimizer == 'muon':
        muon_tx = optax.contrib.muon(learning_rate, weight_decay=args.weight_decay, consistent_rms=0.2)
        trunk_tx = optax.multi_transform({'muon': muon_tx, 'adam': trunk_tx}, muon_labels)

    def labels(other):  # 'train' for the halting head's param groups, `other` for the rest
        return {'params': {k: jax.tree_util.tree_map(lambda _: 'train' if k in HALT_PARAMS else other, v)
                           for k, v in init_params['params'].items()}}

    if args.freeze_except_halt:
        assert init_params is not None, "freeze_except_halt needs init_params to build the freeze mask"
        # optax.masked() passes ungated gradients through unchanged for mask=False leaves - not a freeze. Use
        # multi_transform instead: 'frozen' groups get optax.set_to_zero(), an actual zero update.
        if args.unfreeze_critic:
            freeze_labels = {'params': {
                k: jax.tree_util.tree_map(
                    lambda _: 'halt' if k in HALT_PARAMS else ('critic' if k == 'critic' else 'frozen'),
                    v,
                )
                for k, v in init_params['params'].items()
            }}
            return optax.multi_transform(
                {'halt': clip(halt_tx), 'critic': clip(trunk_tx), 'frozen': optax.set_to_zero()},
                freeze_labels,
            )
        return optax.multi_transform({'train': clip(halt_tx), 'frozen': optax.set_to_zero()}, labels('frozen'))
    if halt_betas or args.weight_decay > 0.0:  # the halting head gets its own Adam; clipping stays global over all params
        assert init_params is not None, "halt_adam_b1 / halt_adam_b2 / weight_decay need init_params to label the halting head"
        return clip(optax.multi_transform({'train': halt_tx, 'rest': trunk_tx}, labels('rest')))
    return clip(trunk_tx)  # Adam (with optimizer=muon: Muon on the core matrices, this Adam on the rest incl. the halting head)


def main(args: Args):

    args.num_training_step = args.num_timesteps // (args.num_envs * args.rollout_length)
    args.num_training_steps_per_eval = args.num_training_step // args.num_eval_steps
    args.num_training_steps_per_real_reset = args.num_training_step // max(1, args.num_reset_steps)
    args.minibatch_size = args.num_envs * args.rollout_length // (args.num_minibatches_per_rollout)

    print(f"Total number of training steps = {args.num_training_step}")
    print(f"Total number of gradient steps per training step = {args.num_minibatches_per_rollout * args.num_epochs_per_rollout}")
    print(f"Total number of env steps per training step = {args.num_envs * args.rollout_length}")

    cap, mode = args.act_iters.split(':')
    assert mode in ('u', 'v') and int(cap) >= 1, f"act_iters must be '<C>:u' or '<C>:v', got {args.act_iters!r}"
    args.think_cap, args.variable_budget = int(cap), args.architecture in ('fprm_mem', 'reg_mem', 'reg_mem_readout', 'reg_mem_split_ca') and mode == 'v'

    args.exp_name = f"{args.wandb_name_tag + '__' if args.wandb_name_tag != '' else ''}{args.env_id}__{args.architecture}__{args.seed}__{os.path.basename(__file__)[: -len('.py')]}__{int(time.time())}"

    if args.track:
        import wandb
        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            mode=args.wandb_mode,
            dir=args.wandb_dir,
            group=args.wandb_group,
            name=args.exp_name,
            config=vars(args),
            save_code=True,
        )

    np.random.seed(args.seed)
    key = jax.random.PRNGKey(args.seed)
    key, key_env, key_eval, key_policy = jax.random.split(key, 4)

    # Initialize environment
    env_class, env_config = make_env(args)
    env = wrap_env(env_class(config=env_config), env_config.episode_length)
    eval_env = wrap_env(env_class(config=env_config), env_config.episode_length, train=False)
    episode_length = env_config.episode_length
    # Held-out evaluation episodes may get a longer budget (lightsout: their goals need more presses).
    test_episode_length = env_config.get('eval_episode_length', episode_length)
    test_eval_env = (wrap_env(env_class(config=env_config), test_episode_length, train=False)
                     if test_episode_length != episode_length else eval_env)

    # Initialize checkpoint folder
    if args.save_checkpoint:
        save_path = Path(args.wandb_dir) / f"checkpoints/{args.exp_name}/"
        os.makedirs(save_path, exist_ok=True)

    reset_fn = jax.jit(env.reset)
    key_envs = jax.random.split(key_env, args.num_envs)
    env_state = reset_fn(key_envs)
    obs_size = env.observation_size
    action_size = env.action_size
    goal_size = env.goal_size
    obs_channels = getattr(env, 'obs_channels', 0)          # > 0 = plane-tokenized grid observation (Boxoban, Rush Hour)
    has_cell_mask = getattr(env, 'has_cell_mask', False)    # True = last cell channel is valid_mask (0 = masked padding)
    action_head = args.action_head or getattr(env, 'action_head', 'readout')
    assert action_head in ('readout', 'action_tokens'), f"action_head must be 'readout' or 'action_tokens', got {action_head!r}"
    stochastic_halt = args.variable_budget and args.halt_criterion in ('sigmoid', 'kl_sigmoid', 'l2_sigmoid')
    use_thresh_es = args.variable_budget and args.halt_criterion in ('kl', 'l2') and args.halt_thresh_es
    assert not args.halt_thresh_es or (args.variable_budget and args.halt_criterion in ('kl', 'l2')), \
        "halt_thresh_es requires act_iters=C:v with halt_criterion='kl' or 'l2'"
    assert not use_thresh_es or args.num_envs % 2 == 0, "halt_thresh_es requires even num_envs (antithetic sampling)"
    es_log_min = float(np.log(args.halt_thresh_es_min))
    es_log_max = float(np.log(args.halt_thresh_es_max))
    assert args.halt_objective in ('pg', 'sac', 'sql'), f"halt_objective must be 'pg', 'sac', or 'sql', got {args.halt_objective!r}"
    assert args.halt_objective != 'sql' or (args.halt_prior_coef == 0.0 and args.halt_entropy_cost == 0.0), \
        "halt_objective='sql' derives logits directly from halt_q_linear; halt_prior_coef and halt_entropy_cost must be 0 to avoid biasing Q"
    assert args.halt_bellman_tau is None or (args.halt_objective == 'sql' and args.halt_bellman_tau >= 0.0), \
        f"halt_bellman_tau requires halt_objective='sql' and >= 0, got halt_objective={args.halt_objective!r}, halt_bellman_tau={args.halt_bellman_tau}"
    assert args.halt_gae_lambda is None or (0.0 <= args.halt_gae_lambda <= 1.0), \
        f"halt_gae_lambda must be in [0, 1], got {args.halt_gae_lambda}"
    assert args.halt_is_rho_max == 0.0 or (args.halt_is_rho_max >= 1.0 and args.halt_objective in ('sac', 'sql')), \
        f"halt_is_rho_max must be 0.0 (off) or >= 1.0 with halt_objective in ('sac', 'sql'), got halt_is_rho_max={args.halt_is_rho_max}, halt_objective={args.halt_objective!r}"
    assert args.policy_param != 'mix' or (stochastic_halt and args.halt_objective == 'pg'), \
        "policy_param='mix' needs act_iters=C:v with halt_criterion=sigmoid and halt_objective='pg'"
    assert not args.unfreeze_critic or args.freeze_except_halt, \
        "unfreeze_critic requires freeze_except_halt=True"
    assert not args.reinit_critic or args.init_checkpoint, \
        "reinit_critic requires init_checkpoint to be set"
    assert not (args.freeze_except_halt and args.halt_head_grad), \
        "freeze_except_halt requires --no-halt_head_grad (actor trunk is frozen)"

    # Initialize the actor-critic
    fprm_config = FPRMConfig(
        d_model=args.fprm_d_model,
        expansion=args.fprm_expansion,
        num_heads=args.fprm_num_heads,
        num_layers=args.fprm_num_layers,
        residual_scaling=args.residual_scaling,
        xsa=args.xsa,
        ssmax=args.ssmax,
        mlp_round_to=args.mlp_round_to,
        compute_dtype=args.compute_dtype,
    )
    if args.architecture == 'fprm_mem':
        assert args.halt_clip in ('joint', 'path', 'each'), f"halt_clip must be joint, path or each, got {args.halt_clip}"
        actor_critic_network = FPRMMemHaltActorValue(
            halting=args.variable_budget,
            m=env.m,
            n=env.n,
            config=fprm_config,
            max_think_iters=args.think_cap,
            min_think_iters=args.min_think_iters,
            halt_criterion=args.halt_criterion,
            halt_q_head=stochastic_halt and args.halt_objective in ('sac', 'sql'),
            halt_q_policy=stochastic_halt and args.halt_objective == 'sql',
            halt_double_q=stochastic_halt and args.halt_objective in ('sac', 'sql') and args.halt_double_q,
            halt_q_mlp=stochastic_halt and args.halt_objective in ('sac', 'sql') and args.halt_q_mlp,
            halt_soft_tau=args.halt_soft_tau,
            halt_q_tau_discount=args.discount_compute if (stochastic_halt and args.halt_objective == 'sql' and args.halt_q_disc_center) else 1.0,
            halt_elliptical_beta=args.halt_elliptical_beta if (stochastic_halt and args.halt_objective == 'sql') else 0.0,
            halt_threshold=args.halt_threshold,
            halt_thresh_alpha=args.halt_thresh_alpha,
            halt_thresh_mod_max=args.halt_thresh_mod_max,
            halt_head_grad=args.halt_head_grad,
            halt_head_grad_scale=args.halt_head_grad_scale,
            halt_sg_survival=args.halt_sg_survival,
            halt_kl_reverse=args.halt_kl_reverse,
            stable_kl=args.stable_kl,
            stable_softmax=args.stable_softmax,
            policy_param=args.policy_param,
            logit_sum_stop_grad=args.logit_sum_stop_grad,
            mix_weight_stop_grad=args.mix_weight_stop_grad,
            value_iters=args.value_iters,
            readout_token=args.readout_token,
            output_dim_1=action_size,
            obs_channels=obs_channels,
            action_head=action_head,
            cell_pos_embed=args.cell_pos_embed,
            cell_rope=args.cell_rope,
            has_cell_mask=has_cell_mask,
            tokenizer=args.tokenizer,
            tokenizer_conv_features=args.tokenizer_conv_features,
            thought_norm=args.cot_thought_norm,
            null_mem_token=args.null_mem_token,
        )
    elif args.architecture in ('reg_mem', 'reg_mem_readout', 'reg_mem_split_ca'):
        assert args.halt_clip in ('joint', 'path', 'each'), f"halt_clip must be joint, path or each, got {args.halt_clip}"
        reg_cls = {
            'reg_mem': RegMemHaltActorValue,
            'reg_mem_readout': RegMemReadoutHaltActorValue,
            'reg_mem_split_ca': RegMemSplitCAHaltActorValue,
        }[args.architecture]
        actor_critic_network = reg_cls(
            halting=args.variable_budget,
            m=env.m,
            n=env.n,
            config=fprm_config,
            num_registers=args.num_registers,
            max_think_iters=args.think_cap,
            min_think_iters=args.min_think_iters,
            halt_criterion=args.halt_criterion,
            halt_q_head=stochastic_halt and args.halt_objective in ('sac', 'sql'),
            halt_q_policy=stochastic_halt and args.halt_objective == 'sql',
            halt_double_q=stochastic_halt and args.halt_objective in ('sac', 'sql') and args.halt_double_q,
            halt_q_mlp=stochastic_halt and args.halt_objective in ('sac', 'sql') and args.halt_q_mlp,
            halt_soft_tau=args.halt_soft_tau,
            halt_q_tau_discount=args.discount_compute if (stochastic_halt and args.halt_objective == 'sql' and args.halt_q_disc_center) else 1.0,
            halt_elliptical_beta=args.halt_elliptical_beta if (stochastic_halt and args.halt_objective == 'sql') else 0.0,
            halt_threshold=args.halt_threshold,
            halt_thresh_alpha=args.halt_thresh_alpha,
            halt_thresh_mod_max=args.halt_thresh_mod_max,
            halt_head_grad=args.halt_head_grad,
            halt_head_grad_scale=args.halt_head_grad_scale,
            halt_sg_survival=args.halt_sg_survival,
            halt_kl_reverse=args.halt_kl_reverse,
            stable_kl=args.stable_kl,
            stable_softmax=args.stable_softmax,
            policy_param=args.policy_param,
            logit_sum_stop_grad=args.logit_sum_stop_grad,
            mix_weight_stop_grad=args.mix_weight_stop_grad,
            value_iters=args.value_iters,
            output_dim_1=action_size,
            obs_channels=obs_channels,
            action_head=action_head,
            cell_pos_embed=args.cell_pos_embed,
            cell_rope=args.cell_rope,
            has_cell_mask=has_cell_mask,
            tokenizer=args.tokenizer,
            tokenizer_conv_features=args.tokenizer_conv_features,
            null_mem_token=args.null_mem_token,
            reg_norm=args.reg_norm,
            reg_cell_conv=args.reg_cell_conv,
            reg_state_gate=args.reg_state_gate,
            per_pass_actor_head=args.per_pass_actor_head,
            moe_num_experts=args.moe_num_experts,
            moe_slots_per_expert=args.moe_slots_per_expert,
            strat_type_dim=args.reg_strat_type_dim,
            strat_v2t=args.reg_strat_v2t,
        )
    elif args.architecture in ('single_block', 'multi_block'):
        actor_critic_network = TransformerActorValue(
            m=env.m,
            n=env.n,
            config=fprm_config,
            num_blocks=1 if args.architecture == 'single_block' else args.num_blocks,
            output_dim_1=action_size,
            obs_channels=obs_channels,
            action_head=action_head,
            cell_pos_embed=args.cell_pos_embed,
            tokenizer=args.tokenizer,
            tokenizer_conv_features=args.tokenizer_conv_features,
        )
    else:
        raise ValueError(f"Unknown architecture: {args.architecture}")

    init_params = actor_critic_network.init(key_policy, x=jnp.zeros((1, obs_size + goal_size)))
    init_normalizer = running_statistics.init_state((obs_size + goal_size,))
    if args.init_checkpoint:
        ckpt_params, ckpt_normalizer = load_params(args.init_checkpoint)
        init_params = merge_init_checkpoint(init_params, ckpt_params, reinit_critic=args.reinit_critic)
        init_normalizer = ckpt_normalizer

    use_elliptical = (
        args.architecture in ('reg_mem', 'reg_mem_readout', 'reg_mem_split_ca')
        and stochastic_halt
        and args.halt_objective == 'sql'
        and args.halt_elliptical_beta > 0.0
    )
    halt_phi_dim = 2 * args.fprm_d_model if args.architecture == 'reg_mem_readout' else args.fprm_d_model
    init_halt_cov = (
        init_elliptical_cov(halt_phi_dim, args.halt_elliptical_init_halt, args.halt_elliptical_init_cont)
        if use_elliptical else jnp.zeros((0,), dtype=jnp.float32)
    )

    training_state = PPOTrainingState.create(
        apply_fn=None,
        params=init_params,
        tx=make_optimizer(args, init_params),
        normalizer_params=init_normalizer,
        env_steps=jnp.zeros((), dtype=jnp.float32),
        loss_scale=jnp.asarray(args.loss_scale_init, jnp.float32),
        loss_scale_good_steps=jnp.zeros((), jnp.int32),
        log_halt_threshold=jnp.log(jnp.asarray(args.halt_threshold, jnp.float32)),
        halt_cov=init_halt_cov,
    )
    make_policy = make_inference_fn(actor_critic_network, stochastic_halt)

    print(f'\nNumber of parameters in actor critic network are: {count_parameters(training_state.params)}\n')

    # Evaluators: greedy (eval/: most likely action and think time) and sampled (eval_sample/: the rollout policy)
    eval_kw = dict(num_eval_envs=args.num_eval_envs, episode_length=episode_length, test_eval_env=test_eval_env,
                   test_episode_length=test_episode_length, discount_act=args.discount_act,
                   discount_compute=args.discount_compute)
    evaluator = Evaluator(eval_env, functools.partial(make_policy, deterministic=True), key=key_eval, **eval_kw)
    sample_evaluator = Evaluator(eval_env, make_policy, key=jax.random.fold_in(key_eval, 1), prefix='eval_sample',
                                 **eval_kw)

    def generate_unroll(env, env_state, policy, key, unroll_length, extra_fields):
        """Collect trajectories of given unroll_length."""
        @jax.jit
        def f(carry, unused_t):
            env_state, key = carry
            key, next_key = jax.random.split(key)
            actions, policy_extras = policy(env_state.obs, env_state.info['target_goal'], key)

            next_env_state = env.step(env_state, actions)
            state_extras = {x: next_env_state.info[x] for x in extra_fields}

            transition = Transition(
                observation=jnp.concatenate([env_state.obs, env_state.info['target_goal']], axis=-1),
                action=actions,
                value=policy_extras['value'],
                reward=next_env_state.reward,
                discount=1 - next_env_state.done,
                next_observation=jnp.concatenate([next_env_state.info['final_obs'], next_env_state.info['final_target_goal']], axis=-1),
                extras={'policy_extras': policy_extras, 'state_extras': state_extras},
            )

            return (next_env_state, next_key), transition

        (final_env_state, _), data = jax.lax.scan(
            f, (env_state, key), (), length=unroll_length
        )
        return final_env_state, data

    @jax.jit
    def data_collect_step(training_state, env_state, key_generate_rollout):
        key_rollout, key_es = jax.random.split(key_generate_rollout)
        if use_thresh_es:
            half = jax.random.normal(key_es, (args.num_envs // 2,), dtype=jnp.float32)
            es_eps = jnp.concatenate([half, -half], axis=0)
            theta_b = jnp.exp(jnp.clip(
                training_state.log_halt_threshold + args.halt_thresh_es_sigma * es_eps, es_log_min, es_log_max
            ))
        else:
            es_eps, theta_b = jnp.zeros((args.num_envs,), dtype=jnp.float32), None
        policy = make_policy({
            'policy': training_state.params,
            'normalizer': None,
            'halt_threshold': theta_b,
            'halt_cov_inv': elliptical_cov_inv(training_state.halt_cov, args.halt_elliptical_ridge) if use_elliptical else None,
        })

        env_state, data = generate_unroll(
            env,
            env_state,
            policy,
            key_rollout,
            args.rollout_length,
            extra_fields=('truncation',),
        )

        training_state = training_state.replace(
            env_steps=training_state.env_steps + args.rollout_length * args.num_envs,
        )

        return training_state, env_state, data, es_eps

    def compute_ppo_loss(params, normalizer_params, data, rng, progress, halt_cov=None):
        data, value_targets, advantages, halt_value_targets = data

        sac_halt = stochastic_halt and args.halt_objective in ('sac', 'sql')
        # The rollout's log mu(c, a | s), or log mu(a | s) alone when the halting head uses SAC.
        behaviour_action_log_probs = data.extras['policy_extras']['action_log_prob' if sac_halt else 'log_prob']

        halt_clip = args.halt_clip if stochastic_halt and not sac_halt else 'joint'

        def surrogate(log_rho):  # PPO's clipped surrogate of one ratio
            rho = jnp.exp(log_rho)
            return jnp.minimum(rho * advantages, jnp.clip(rho, 1 - args.clipping_epsilon, 1 + args.clipping_epsilon) * advantages)

        def ppo_terms(policy_dist, baseline, halt_log_prob=0.0, halt_decision_log_probs=None):
            # Policy function loss (stochastic halting: joint log p(c|s) + log pi_c(a|s))
            target_pi_log_probs = policy_dist.log_prob(data.action)
            if args.freeze_except_halt:
                target_pi_log_probs = jax.lax.stop_gradient(target_pi_log_probs)
            target_action_log_probs = target_pi_log_probs + halt_log_prob
            if halt_clip == 'joint':
                policy_loss = -jnp.mean(surrogate(target_action_log_probs - behaviour_action_log_probs))
            else:  # the action's surrogate, plus the halting path's ('path') or each decision's ('each')
                mu_pi = data.extras['policy_extras']['action_log_prob']
                policy_loss = -jnp.mean(surrogate(target_pi_log_probs - mu_pi))
                if halt_clip == 'path':
                    policy_loss -= jnp.mean(surrogate(halt_log_prob - (behaviour_action_log_probs - mu_pi)))
                else:
                    mu_dec = data.extras['policy_extras']['halt_decision_log_probs']  # [B, T]
                    dec = data.extras['policy_extras']['halt_path']  # [B, T] bool
                    s_dec = jax.vmap(surrogate, in_axes=1, out_axes=1)(halt_decision_log_probs - mu_dec)
                    policy_loss -= jnp.mean(jnp.sum(jnp.where(dec, s_dec, 0.0), axis=-1))

            v_loss = value_loss(baseline, value_targets)
            if args.freeze_except_halt and not args.unfreeze_critic:
                v_loss = jax.lax.stop_gradient(v_loss)

            # Entropy loss
            entropy = jnp.mean(policy_dist.entropy())
            if args.freeze_except_halt:
                entropy = jax.lax.stop_gradient(entropy)
            entropy_loss = args.entropy_cost * -entropy

            # k3 estimator of KL(behaviour || target), Schulman (2020): of the joint (c, a) policy, and of the action
            # policy pi_c(a|s) alone (at the replayed c; the target_kl early stop uses this one).
            def k3(log_rho):
                return jax.lax.stop_gradient(jnp.mean(jnp.exp(log_rho) - 1.0 - log_rho))
            approx_kl = k3(target_action_log_probs - behaviour_action_log_probs)
            approx_kl_action = k3(target_pi_log_probs - data.extras['policy_extras']['action_log_prob'])
            return policy_loss, v_loss, entropy_loss, approx_kl, approx_kl_action

        # PPO loss on the final actor / value readout. Halted examples freeze
        # inside the network, so their readout is the one they halted at.
        # Stochastic halting: replay the rollout's think time c.
        halt_kw = {'halt_steps': data.extras['policy_extras']['compute_time']} if args.variable_budget else {}  # replay c
        (policy_dist, values), inter = actor_critic_network.apply(
            params, data.observation, normalizer_params,
            mutable=['intermediates'],
            **halt_kw,
        )
        halt_metrics = {}
        if stochastic_halt:
            halt_log_prob = inter['intermediates']['halt_log_prob'][0]
            halt_entropy = jnp.mean(inter['intermediates']['halt_entropy'][0])
            halt_metrics = {'halt_entropy': halt_entropy}
            # Spread over states of E[c | s]: 0 iff every state gets the same expected think time (halt_entropy is within a state)
            ec = inter['intermediates']['halt_expected_c'][0].reshape(-1)
            q10, q50, q90 = jnp.percentile(ec, jnp.array([10.0, 50.0, 90.0]))
            halt_metrics.update({'halt_ec_mean': jnp.mean(ec), 'halt_ec_std': jnp.std(ec), 'halt_ec_p10': q10, 'halt_ec_p50': q50, 'halt_ec_p90': q90})
            # mean p(k) over passes and states, and the number of decisions per state
            p_k = jnp.mean(inter['intermediates']['halt_step_probs'][0], axis=(0, 1))
            halt_metrics.update({f'halt_step_prob/k{k}': p_k[k] for k in range(p_k.shape[0])})
            path = data.extras['policy_extras']['halt_path']
            halt_metrics['halt_decisions'] = jnp.mean(jnp.sum(path, axis=-1).astype(jnp.float32))
            # Per-pass mean p_i(k = 0), the halting probability at a decision at pass i, in its own wandb section.
            mean_h = jnp.mean(inter['intermediates']['halt_prob'][0], axis=-1)
            halt_metrics.update({f'halt_prob/pass_{i + 1:02d}': mean_h[i] for i in range(mean_h.shape[0])})
            # Latent residual between consecutive passes at the sampled (halted) c.
            c_idx = (data.extras['policy_extras']['compute_time'] - 1).astype(jnp.int32)
            res_c = jnp.take_along_axis(inter['intermediates']['latent_residual_t'][0], c_idx[None], axis=0)
            halt_metrics['latent_res_at_c'] = jnp.mean(res_c)
            hp = params['params']
            if 'halt_linear' in hp:
                halt_metrics['halt_bias'] = hp['halt_linear']['bias'][0]
                halt_metrics['halt_kernel_norm'] = jnp.linalg.norm(hp['halt_linear']['kernel'])
            elif 'halt_q_linear' in hp:
                halt_metrics['halt_bias'] = (hp['halt_q_linear']['bias'][0] - hp['halt_q_linear']['bias'][1]) / args.halt_soft_tau
                halt_metrics['halt_kernel_norm'] = jnp.linalg.norm(hp['halt_q_linear']['kernel'])
        else:
            halt_log_prob, halt_entropy = 0.0, 0.0
        halt_loss = 0.0
        if sac_halt:
            c = data.extras['policy_extras']['compute_time'].astype(jnp.int32)
            lp_t = inter['intermediates']['halt_step_log_probs'][0]  # [T, B, 2]
            q_t = inter['intermediates']['halt_q_t'][0]              # [T, B, 2]
            q_t2 = inter['intermediates']['halt_q_t2'][0] if args.halt_double_q else None
            pi_loss, q_loss, sac_metrics = sac_halt_losses(
                q_t, lp_t, halt_value_targets, c, args.discount_compute, args.halt_soft_tau, args.min_think_iters,
                baseline=data.value if (args.halt_q_center or args.halt_q_disc_center) else None,
                sql=(args.halt_objective == 'sql'),
                q_t2=q_t2,
                residual_grad=args.halt_residual_grad,
                disc_center=args.halt_q_disc_center,
                bellman_tau=args.halt_bellman_tau,
                policy_lp_t=inter['intermediates']['policy_log_probs_t'][0] if args.halt_is_rho_max > 0.0 else None,
                action=data.action if args.halt_is_rho_max > 0.0 else None,
                is_rho_max=args.halt_is_rho_max,
            )
            halt_loss = pi_loss + q_loss
            halt_metrics.update(sac_metrics)
            halt_metrics['halt_loss'] = halt_loss
            halt_log_prob = 0.0
        if stochastic_halt and args.halt_prior_coef > 0:
            # Prior on the halting head favouring "continue": KL(p_n || q) at every pass that can decide
            # (min_think_iters .. T - 1), q(halt) = halt_prior_halt, weighted by
            # halt_prior_coef * (1 - progress), so it fades out by the end of training.
            lp = inter['intermediates']['halt_step_log_probs'][0][args.min_think_iters - 1:-1]  # [decision passes, B, 2]
            log_q = jnp.log(jnp.array([args.halt_prior_halt, 1 - args.halt_prior_halt]))
            prior_kl = jnp.mean(jnp.sum(jnp.exp(lp) * (lp - log_q), axis=-1))
            prior_coef = args.halt_prior_coef * jnp.maximum(1.0 - progress, 0.0)
            halt_loss = halt_loss + prior_coef * prior_kl
            halt_metrics.update({'halt_prior_kl': prior_kl, 'halt_prior_coef': prior_coef})
        if 'policy_kl_t' in inter['intermediates']:  # fprm_mem / reg_mem
            # Per-pass means, each in its own wandb section: log10 of the policy KL_i between passes i and i-1 (KL spans
            # decades, so the mean of the log) and the latent residual.
            log_kl = jnp.mean(jnp.log10(jnp.maximum(inter['intermediates']['policy_kl_t'][0], 0.0) + 1e-10), axis=-1)
            halt_metrics.update({f'halt_log10_kl/pass_{i + 1:02d}': log_kl[i] for i in range(log_kl.shape[0])})
            mean_res = jnp.mean(inter['intermediates']['latent_residual_t'][0], axis=-1)
            halt_metrics.update({f'latent_res/pass_{i + 1:02d}': mean_res[i] for i in range(mean_res.shape[0])})
        if 'policy_log_probs_t' in inter['intermediates']:  # fprm_mem / reg_mem (uniform & variable)
            # Distinguish distribution sharpening from genuine argmax action changes across compute passes.
            lp_all = jax.lax.stop_gradient(inter['intermediates']['policy_log_probs_t'][0].astype(jnp.float32))  # [T, B, A]
            p_all = jnp.exp(lp_all)
            ent_t = jnp.mean(-jnp.sum(p_all * lp_all, axis=-1), axis=-1)          # [T]
            max_p_t = jnp.mean(jnp.max(p_all, axis=-1), axis=-1)                  # [T]
            argmax_t = jnp.argmax(lp_all, axis=-1)                                # [T, B]
            chosen_p_t = jnp.mean(jnp.take_along_axis(p_all, data.action.astype(jnp.int32)[None, :, None], axis=-1)[..., 0], axis=-1)  # [T]
            final_a_p_t = jnp.mean(jnp.take_along_axis(p_all, argmax_t[-1][None, :, None], axis=-1)[..., 0], axis=-1)                  # [T]
            T_passes = lp_all.shape[0]
            halt_metrics.update({f'policy_entropy/pass_{i + 1:02d}': ent_t[i] for i in range(T_passes)})
            halt_metrics.update({f'policy_max_prob/pass_{i + 1:02d}': max_p_t[i] for i in range(T_passes)})
            halt_metrics.update({f'policy_chosen_prob/pass_{i + 1:02d}': chosen_p_t[i] for i in range(T_passes)})
            halt_metrics.update({f'policy_final_argmax_prob/pass_{i + 1:02d}': final_a_p_t[i] for i in range(T_passes)})
            if T_passes > 1:
                flip_t = jnp.mean((argmax_t[1:] != argmax_t[:-1]).astype(jnp.float32), axis=-1)       # [T - 1]
                match_final_t = jnp.mean((argmax_t[:-1] == argmax_t[-1:]).astype(jnp.float32), axis=-1)  # [T - 1]
                halt_metrics.update({f'policy_argmax_flip/pass_{i + 2:02d}': flip_t[i] for i in range(T_passes - 1)})
                halt_metrics.update({f'policy_argmax_match_final/pass_{i + 1:02d}': match_final_t[i] for i in range(T_passes - 1)})
        if 'register_norm_t' in inter['intermediates']:  # reg_mem / reg_mem_readout
            rn = jax.lax.stop_gradient(inter['intermediates']['register_norm_t'][0])  # [T, B]
            halt_metrics.update({f'register_norm/pass_{i + 1:02d}': jnp.mean(rn[i]) for i in range(rn.shape[0])})
        if 'readout_attn_ent_t' in inter['intermediates']:  # reg_mem_readout
            ro_ent = jax.lax.stop_gradient(inter['intermediates']['readout_attn_ent_t'][0])
            ro_curr = jax.lax.stop_gradient(inter['intermediates']['readout_curr_mass_t'][0])
            halt_metrics.update({f'readout_attn_ent/pass_{i + 1:02d}': ro_ent[i] for i in range(ro_ent.shape[0])})
            halt_metrics.update({f'readout_curr_mass/pass_{i + 1:02d}': ro_curr[i] for i in range(ro_curr.shape[0])})
            if 'readout_null_mass_t' in inter['intermediates']:
                ro_null = jax.lax.stop_gradient(inter['intermediates']['readout_null_mass_t'][0])
                halt_metrics.update({f'readout_null_mass/pass_{i + 1:02d}': ro_null[i] for i in range(ro_null.shape[0])})
        if 'state_gate_t' in inter['intermediates']:  # reg_mem with --reg_state_gate
            gt = jax.lax.stop_gradient(inter['intermediates']['state_gate_t'][0])  # [T, B]
            halt_metrics.update({f'state_gate_mean/pass_{i + 1:02d}': jnp.mean(gt[i]) for i in range(gt.shape[0])})
            halt_metrics.update({f'state_gate_std/pass_{i + 1:02d}': jnp.std(gt[i]) for i in range(gt.shape[0])})
        if 'state_gate_sub_t' in inter['intermediates']:  # [T, B, 3] for (sa, ca, mlp)
            gs = jax.lax.stop_gradient(inter['intermediates']['state_gate_sub_t'][0])
            for k_idx, k_name in enumerate(('sa', 'ca', 'mlp')):
                halt_metrics.update({f'state_gate_{k_name}_mean/pass_{i + 1:02d}': jnp.mean(gs[i, :, k_idx]) for i in range(gs.shape[0])})
                halt_metrics.update({f'state_gate_{k_name}_std/pass_{i + 1:02d}': jnp.std(gs[i, :, k_idx]) for i in range(gs.shape[0])})
        if 'moe_dispatch_ent_t' in inter['intermediates']:  # reg_mem with --moe_num_experts > 0 (Puigcerver Soft MoE)
            disp_m = jax.lax.stop_gradient(inter['intermediates']['moe_dispatch_ent_t'][0])  # [T]
            comb_m = jax.lax.stop_gradient(inter['intermediates']['moe_combine_ent_t'][0])   # [T]
            frac_m = jax.lax.stop_gradient(inter['intermediates']['moe_expert_frac_t'][0])   # [T, E]
            mean_frac = jnp.mean(frac_m, axis=0)                                             # [E]
            halt_metrics.update({f'moe_dispatch_ent/pass_{i + 1:02d}': disp_m[i] for i in range(disp_m.shape[0])})
            halt_metrics.update({f'moe_combine_ent/pass_{i + 1:02d}': comb_m[i] for i in range(comb_m.shape[0])})
            halt_metrics.update({f'moe_expert_frac/e{e:02d}': mean_frac[e] for e in range(mean_frac.shape[0])})
        policy_loss, v_loss, entropy_loss, approx_kl, approx_kl_action = ppo_terms(
            policy_dist, values, halt_log_prob,
            inter['intermediates']['halt_decision_log_probs'][0] if halt_clip == 'each' else None,
        )
        entropy_loss = entropy_loss - args.halt_entropy_cost * halt_entropy

        think_iters = inter['intermediates']['fp_iterations'][0]

        new_halt_cov = halt_cov
        if use_elliptical and 'halt_phi_t' in inter['intermediates']:
            phi_t = jax.lax.stop_gradient(inter['intermediates']['halt_phi_t'][0].astype(jnp.float32))
            c_el = data.extras['policy_extras']['compute_time'].astype(jnp.int32)
            cov_inv = elliptical_cov_inv(halt_cov, args.halt_elliptical_ridge)
            quad = jnp.einsum('tbi,kij,tbj->tbk', phi_t, cov_inv, phi_t)
            bon = args.halt_elliptical_beta * jnp.sqrt(jnp.maximum(quad, 0.0))
            halt_metrics['halt_ellip_bonus_halt'] = jnp.mean(bon[..., 0])
            halt_metrics['halt_ellip_bonus_cont'] = jnp.mean(bon[..., 1])
            halt_metrics['halt_ellip_bonus_diff'] = jnp.mean(bon[..., 1] - bon[..., 0])
            new_halt_cov = update_elliptical_cov(halt_cov, phi_t, c_el, args.min_think_iters, args.halt_elliptical_ema)

        total_loss = policy_loss + v_loss + entropy_loss + halt_loss

        return total_loss, ({
            **halt_metrics,
            'total_loss': total_loss,
            'policy_loss': policy_loss,
            'v_loss': v_loss,
            'entropy_loss': entropy_loss,
            'approx_kl': approx_kl,
            'approx_kl_action': approx_kl_action,
            'think_iters': jnp.mean(think_iters.astype(jnp.float32)),
            # Mean predicted value vs. mean (lambda-return) target.
            'value_mean': jnp.mean(values),
            'value_target_mean': jnp.mean(value_targets),
        }, new_halt_cov)

    use_loss_scale = args.compute_dtype == 'float16' and args.dynamic_loss_scale

    def progress(training_state):  # fraction of training done, in [0, 1]
        return (training_state.env_steps / args.num_timesteps).astype(jnp.float32)

    @jax.jit
    def learn_step(training_state, data, key_sgd, es_eps):

        def _train_minibatch_step(training_state, key_loss, data):
            if use_loss_scale:
                scale = training_state.loss_scale

                def scaled_loss(*a):
                    loss, aux = compute_ppo_loss(*a)
                    return loss * scale, aux

                (_, (metrics, new_halt_cov)), grads = jax.value_and_grad(scaled_loss, has_aux=True)(
                    training_state.params, None, data, key_loss, progress(training_state), training_state.halt_cov
                )
                grads = jax.tree_util.tree_map(lambda g: g / scale, grads)
                finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves(grads)]))
                # Zero a nonfinite gradient so the (discarded) update below stays finite.
                grads = jax.tree_util.tree_map(lambda g: jnp.where(finite, g, 0.0), grads)
            else:
                (_, (metrics, new_halt_cov)), grads = jax.value_and_grad(compute_ppo_loss, has_aux=True)(
                    training_state.params, None, data, key_loss, progress(training_state), training_state.halt_cov
                )
            grad_norm = optax.global_norm(grads)  # pre-clip
            metrics['grad_norm'] = grad_norm
            if args.max_grad_norm > 0.0:
                metrics['grad_clip_frac'] = (grad_norm > args.max_grad_norm).astype(jnp.float32)
            new_training_state = training_state.apply_gradients(grads=grads)
            if use_elliptical:
                new_training_state = new_training_state.replace(halt_cov=new_halt_cov)
            if use_loss_scale:
                # Skip the update on a nonfinite gradient and halve the scale; double it after loss_scale_period
                # consecutive finite steps.
                new_training_state = jax.tree_util.tree_map(
                    lambda new, old: jnp.where(finite, new, old), new_training_state, training_state
                )
                good = jnp.where(finite, training_state.loss_scale_good_steps + 1, 0)
                grow = good >= args.loss_scale_period
                new_scale = jnp.where(finite, jnp.where(grow, scale * 2.0, scale), jnp.maximum(scale / 2.0, 1.0))
                new_training_state = new_training_state.replace(
                    loss_scale=new_scale, loss_scale_good_steps=jnp.where(grow, 0, good)
                )
                metrics['loss_scale'] = scale
                metrics['nonfinite_grad_frac'] = (~finite).astype(jnp.float32)
            return new_training_state, metrics

        # calculate gae
        terminal_obs = jax.tree_util.tree_map(lambda x: x[-1], data.next_observation)
        _, bootstrap_value = actor_critic_network.apply(
            training_state.params, terminal_obs, None
        )

        rewards = data.reward * args.reward_scaling
        truncation = data.extras['state_extras']['truncation']
        termination = (1 - data.discount) * (1 - truncation)

        # A decision taking c_t think iterations spends c_t - 1 extra compute steps before
        # its reward: r_t is discounted by discount_compute^(c_t - 1), and the bootstrap by
        # discount_act * discount_compute^(c_t - 1), so the cumulative discount at step t is
        # discount_act^t * discount_compute^z_t.
        compute_time = data.extras['policy_extras']['compute_time'].astype(jnp.float32)
        compute_discount = args.discount_compute ** (compute_time - 1)
        rewards = rewards * compute_discount
        discount = args.discount_act * compute_discount

        # True pre-reset next-state values on truncated steps (t = T - 1 already uses bootstrap_value).
        def _trunc_val(_, inp):
            obs_next, v_next, trunc = inp
            v_trunc = jax.lax.cond(
                jnp.any(trunc > 0.5),
                lambda _: actor_critic_network.apply(
                    training_state.params, obs_next, None
                )[1],
                lambda _: v_next,
                operand=None,
            )
            return None, jnp.where(trunc > 0.5, v_trunc, v_next)

        _, prev_trunc_vals = jax.lax.scan(
            _trunc_val, None, (data.next_observation[:-1], data.value[1:], truncation[:-1])
        )
        truncation_values = jnp.concatenate([prev_trunc_vals, jnp.expand_dims(bootstrap_value, 0)], axis=0)

        value_targets, advantages = compute_gae(
            truncation=truncation,
            termination=termination,
            rewards=rewards,
            values=data.value,
            bootstrap_value=bootstrap_value,
            lambda_=args.gae_lambda,
            discount=discount,
            truncation_values=truncation_values,
        )
        if args.halt_gae_lambda is not None and args.halt_gae_lambda != args.gae_lambda:
            halt_value_targets, _ = compute_gae(
                truncation=truncation,
                termination=termination,
                rewards=rewards,
                values=data.value,
                bootstrap_value=bootstrap_value,
                lambda_=args.halt_gae_lambda,
                discount=discount,
                truncation_values=truncation_values,
            )
        else:
            halt_value_targets = value_targets
        if args.normalize_advantage:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Epochs of shuffled minibatch updates. With target_kl > 0, the first update whose approx_kl_action exceeds the target is
        # the last one of this rollout: both loops exit, so the skipped updates are never computed. Metrics are the mean
        # over the updates that ran; kl_stop_frac is the fraction skipped.
        batch_data = (data, value_targets, advantages, halt_value_targets)
        num_updates = args.num_epochs_per_rollout * args.num_minibatches_per_rollout
        minibatch = jax.tree_util.tree_map(
            lambda x: x.reshape((args.num_minibatches_per_rollout, -1) + x.shape[2:])[0], batch_data)
        metric_shapes = jax.eval_shape(_train_minibatch_step, training_state, key_sgd, minibatch)[1]
        zero_metrics = jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape, s.dtype), metric_shapes)

        def _epoch(carry):
            training_state, key, kl_stop, epoch, n, metric_sum = carry
            key, key_perm, key_grad = jax.random.split(key, 3)
            shuffled_batch_data = jax.tree_util.tree_map(
                lambda x: jax.random.permutation(
                    key_perm, x.reshape((-1,) + x.shape[2:])
                ).reshape((args.num_minibatches_per_rollout, -1) + x.shape[2:]),
                batch_data)

            def _minibatch(carry):
                training_state, key, kl_stop, i, n, metric_sum = carry
                key, key_loss = jax.random.split(key)
                training_state, metrics = _train_minibatch_step(
                    training_state, key_loss, jax.tree_util.tree_map(lambda x: x[i], shuffled_batch_data))
                if args.target_kl > 0.0:
                    kl_stop = metrics['approx_kl_action'] > args.target_kl
                metric_sum = jax.tree_util.tree_map(jnp.add, metric_sum, metrics)
                return training_state, key, kl_stop, i + 1, n + 1, metric_sum

            training_state, _, kl_stop, _, n, metric_sum = jax.lax.while_loop(
                lambda c: (c[3] < args.num_minibatches_per_rollout) & ~c[2], _minibatch,
                (training_state, key_grad, kl_stop, 0, n, metric_sum))
            return training_state, key, kl_stop, epoch + 1, n, metric_sum

        training_state, _, _, _, n, metric_sum = jax.lax.while_loop(
            lambda c: (c[3] < args.num_epochs_per_rollout) & ~c[2], _epoch,
            (training_state, key_sgd, jnp.zeros((), bool), 0, 0, zero_metrics))
        metrics = jax.tree_util.tree_map(lambda s: s / n, metric_sum)
        if args.variable_budget and not args.freeze_except_halt and 'core' in training_state.params['params']:
            # Once per rollout (<1.5% overhead): measure cosine similarity between actor core gradients
            # on c == 1 transitions vs c > 1 transitions to directly test multi-pass gradient interference.
            mb_data, _, mb_adv, _ = minibatch
            mb_c = mb_data.extras['policy_extras']['compute_time'].astype(jnp.int32)
            mb_mu_lp = mb_data.extras['policy_extras']['action_log_prob']

            def _masked_actor_loss(p, mask):
                dist, _ = actor_critic_network.apply(p, mb_data.observation, None, halt_steps=mb_c)
                log_rho = dist.log_prob(mb_data.action) - mb_mu_lp
                rho = jnp.exp(log_rho)
                surr = jnp.minimum(
                    rho * mb_adv,
                    jnp.clip(rho, 1.0 - args.clipping_epsilon, 1.0 + args.clipping_epsilon) * mb_adv,
                )
                ent = dist.entropy()
                m_f = mask.astype(jnp.float32)
                denom = jnp.maximum(jnp.sum(m_f), 1.0)
                return -jnp.sum(m_f * (surr + args.entropy_cost * ent)) / denom

            g1 = jax.grad(_masked_actor_loss)(training_state.params, mb_c == 1)['params']['core']
            g2 = jax.grad(_masked_actor_loss)(training_state.params, mb_c > 1)['params']['core']
            leaves1 = jax.tree_util.tree_leaves(g1)
            leaves2 = jax.tree_util.tree_leaves(g2)
            dot = sum(jnp.sum(a.astype(jnp.float32) * b.astype(jnp.float32)) for a, b in zip(leaves1, leaves2))
            n1 = jnp.sqrt(sum(jnp.sum(a.astype(jnp.float32) ** 2) for a in leaves1))
            n2 = jnp.sqrt(sum(jnp.sum(b.astype(jnp.float32) ** 2) for b in leaves2))
            metrics['grad_cos_c1_vs_cgt1'] = jnp.where((n1 > 1e-12) & (n2 > 1e-12), dot / (n1 * n2 + 1e-12), 0.0)
            metrics['grad_norm_core_c1'] = n1
            metrics['grad_norm_core_cgt1'] = n2
            metrics['frac_c1'] = jnp.mean((mb_c == 1).astype(jnp.float32))
        if args.target_kl > 0.0:
            metrics['kl_stop_frac'] = 1.0 - n / num_updates
        if use_thresh_es:
            # Score each perturbed per-env threshold by its mean rollout compute-discounted return target.
            fitness = jnp.mean(value_targets, axis=0)  # [num_envs]
            new_log_theta, es_corr, es_fit_std = es_threshold_update(
                training_state.log_halt_threshold, es_eps, fitness,
                args.halt_thresh_es_lr, es_log_min, es_log_max,
            )
            training_state = training_state.replace(log_halt_threshold=new_log_theta)
            metrics['halt_threshold'] = jnp.exp(new_log_theta)
            metrics['halt_thresh_es_corr'] = es_corr
            metrics['halt_thresh_es_fit_std'] = es_fit_std

        return training_state, metrics

    training_walltime, data_collect_step_time, learn_step_time = 0, 0, 0
    xt = time.time()
    metrics = None
    for ts in range(1, args.num_training_step + 1):

        key_sgd, key_generate_unroll, key = jax.random.split(key, 3)

        data_collect_start = time.time()
        training_state, env_state, training_data, es_eps = data_collect_step(training_state, env_state, key_generate_unroll)
        jax.block_until_ready(training_data)
        data_collect_step_time += time.time() - data_collect_start

        learn_step_start = time.time()
        training_state, training_metrics = learn_step(training_state, training_data, key_sgd, es_eps)
        jax.block_until_ready(training_metrics)
        learn_step_time += time.time() - learn_step_start

        if metrics is None:
            metrics = training_metrics
        else:
            metrics = jax.tree_util.tree_map(
                lambda x, y: x + y, metrics, training_metrics
            )

        if args.num_reset_steps > 0 and ts % args.num_training_steps_per_real_reset == 0:
            key_env, key = jax.random.split(key, 2)
            key_envs = jax.random.split(key_env, args.num_envs)
            env_state = reset_fn(key_envs)

        if ts % args.num_training_steps_per_eval == 0:
            es = ts // args.num_training_steps_per_eval

            metrics = jax.tree_util.tree_map(
                lambda x: x / args.num_training_steps_per_eval, metrics
            )
            metrics = jax.tree_util.tree_map(jnp.mean, metrics)
            jax.tree_util.tree_map(lambda x: x.block_until_ready(), metrics)

            training_step_time = time.time() - xt
            training_walltime += training_step_time

            sps = (
                args.num_training_steps_per_eval
                * args.num_envs * args.rollout_length
            ) / training_step_time

            metrics = {
                'training/sps': sps,
                'training/walltime': training_walltime,
                'training/data_collection_time_fraction': data_collect_step_time / training_step_time,
                'training/learning_time_fraction': learn_step_time / training_step_time,
                'training/env_steps': training_state.env_steps,
                **{name if '/' in name else f'training/{name}': value for name, value in metrics.items()},  # 'a/b': own section
                **singular_value_stats(training_state.params),
            }

            eval_params = {
                'policy': training_state.params,
                'normalizer': None,
                'halt_threshold': jnp.exp(training_state.log_halt_threshold) if use_thresh_es else None,
            }
            metrics = evaluator.run_evaluation(policy_params=eval_params, training_metrics=metrics)
            metrics = sample_evaluator.run_evaluation(policy_params=eval_params, training_metrics=metrics)

            print(f'\nEvaluation step {es}:\n')
            pprint.pprint(metrics)
            if args.track:
                import wandb
                wandb.log(metrics, step=es)
            metrics = None

            if args.save_checkpoint:
                save_params(
                    f"{save_path}/params_{es}.pkl",
                    params=(
                        training_state.params,
                        training_state.normalizer_params,
                    ),
                )

            xt, data_collect_step_time, learn_step_time = time.time(), 0, 0

    if args.track:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    args = tyro.cli(Args)
    main(args)
