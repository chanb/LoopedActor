"""Register-Memory Looped Actor with Decoupled Side-Channel Memory-Pool Readout (`reg_mem_readout`).

Identical recurrent core, static cell KV cache, learned registers, append-only compute KV cache,
and independent FPRM critic as `models/reg_mem_halt.py` (`reg_mem`), except:
  - Instead of reading `actor_head` directly from the carried register `x^(c+1)_1` (which forces
    register 0 to simultaneously sit on the action-logit manifold for early halting and act as a
    live search register for subsequent passes), a non-recurrent 1-query cross-attention head
    (`readout_q`, `readout_o_proj` [+ `readout_ssmax_s`]) pools the last layer's compute KV cache
    `mem_k[-1], mem_v[-1]` across all slots written up to and including pass `c`.
  - The pooled readout `h_readout^(c)` is strictly side-channel (never fed back into `x_reg` or
    `mem_kv`), so the recurrent registers remain free to evolve across passes.
  - The halting / Q-head receives `concat([norm(h_readout^(c)), norm(x^(c+1)_1)])` (dim `2 * H`),
    seeing both the decoded action representation and the current search-register state.
"""

import math

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp

from models import stable_softmax
from models.fprm import (
    FPRMConfig,
    STOP_CONVERGED,
    STOP_ITERATION_CAP,
    STOP_NONFINITE,
    SSMAX_INIT,
    compute_residuals,
    rms_norm,
    ssmax_scale,
    trunc_normal_init,
)
from models.fprm_mem_halt import (
    _KL_EPS,
    _decision_passes,
    c_log_probs,
    decision_log_probs,
    decision_mask,
    mix_log_weights,
    sample_c,
)
from models.fprm_thinker import FPRMThinkerActorValue, tokenize
from models.reg_mem_halt import (
    RegMemCore,
    _check_strat_dims,
    _strat_rms_norm,
    encode_cell_kv,
    reg_mem_step,
)
from models.tokenizers import ObsTokenizer, check_tokenizer, core_config, token_grid_shape


def _readout_pool(
    params, x_next, mem_k_last, mem_v_last, readout_valid, cfg: FPRMConfig,
    strat_type_dim: int, out_dtype,
):
    """Side-channel 1-query cross-attention over last-layer compute KV slots valid through pass c.

    x_next: [B, N, H]; mem_k_last: [B, S, nh, key_hd] (cdt); mem_v_last: [B, S, nh, hd] (cdt);
    readout_valid: [S] bool.
    Returns (h_readout [B, H] in out_dtype, r_probs [B, nh, S] fp32).
    """
    B, S, nh, key_hd = mem_k_last.shape
    hd = mem_v_last.shape[-1]
    H = nh * hd
    cdt = mem_k_last.dtype

    scale = 1.0 / (math.sqrt(key_hd) * cfg.softmax_temp)
    mask = readout_valid[None, None, :]  # [1, 1, S]

    # Use elementwise multiply + sum in fp32 (instead of an M=1 bf16 batched einsum) to avoid
    # XLA GPU Triton's scf.if type-mismatch bug on degenerate M=1 bf16 GEMM fusions.
    mem_k_f32 = mem_k_last.astype(jnp.float32)  # [B, S, nh, key_hd]
    if 'readout_q_proj' in params:
        # Barrier prevents XLA GPU Triton from fusing rms_norm(x_next[:, 0, :d_T]) backwards into
        # reg_mem_step's scalar state_gate (bf16 [B,N,1] * [B,N,d_T]), which triggers an scf.if bug.
        x_ro = jax.lax.optimization_barrier(x_next)
        # State-conditioned query from x_next[:, 0] (strictly Type-only under STRAT)
        q_src = x_ro[:, 0, :strat_type_dim] if strat_type_dim > 0 else x_ro[:, 0]
        q_in = rms_norm(q_src, cfg.rms_norm_eps).astype(cdt)
        qp = params['readout_q_proj']
        rq = (q_in @ qp['kernel'].astype(cdt) + qp['bias'].astype(cdt)).reshape(B, 1, nh, key_hd).astype(jnp.float32)
    else:
        # Backwards-compatible fallback for static readout_q checkpoints
        rq = params['readout_q'][None].astype(jnp.float32)  # [1, 1, nh, key_hd]

    r_logits = jnp.swapaxes(jnp.sum(rq * mem_k_f32, axis=-1) * scale, 1, 2)  # [B, nh, S] fp32
    if cfg.ssmax:
        r_logits = r_logits * ssmax_scale(params['readout_ssmax_s'], mask[:, :, None, :])[:, :, 0, :]
    r_logits = jnp.where(mask, r_logits, -jnp.inf)
    r_probs = jax.nn.softmax(r_logits, axis=-1)  # [B, nh, S] fp32
    r_out = jnp.sum(
        jnp.swapaxes(r_probs, 1, 2)[..., None] * mem_v_last.astype(jnp.float32),
        axis=1,
    ).astype(cdt)  # [B, nh, hd]

    if strat_type_dim == 0:
        h_ro = r_out.reshape(B, H) @ params['readout_o_proj']['kernel'].astype(cdt)
    else:
        d_T = strat_type_dim
        d_V = H - d_T
        hd_t = d_T // nh
        ro_t = r_out[..., :hd_t].reshape(B, d_T) @ params['readout_o_t_proj']['kernel'].astype(cdt)
        ro_v = r_out[..., hd_t:].reshape(B, d_V) @ params['readout_o_v_proj']['kernel'].astype(cdt)
        h_ro = jnp.concatenate([ro_t, ro_v], axis=-1)

    return h_ro.astype(out_dtype), r_probs


class RegMemReadoutHaltActorValue(nn.Module):
    """Register-memory looped actor with decoupled side-channel memory-pool readout,
    uniform or learned SQL/SAC/PG halting, and an independent fixed-budget FPRMThinker critic."""

    m: int = 3
    n: int = 3
    config: FPRMConfig = FPRMConfig()
    num_registers: int = 8
    max_think_iters: int = 8
    min_think_iters: int = 1
    halting: bool = True
    halt_criterion: str = 'sigmoid'
    halt_q_head: bool = False
    halt_q_policy: bool = False
    halt_double_q: bool = False
    halt_q_mlp: bool = False
    halt_soft_tau: float = 1e-3
    halt_q_tau_discount: float = 1.0
    halt_elliptical_beta: float = 0.0
    halt_threshold: float = 1e-3
    halt_thresh_alpha: float = 2.0
    halt_thresh_mod_max: float = 3.0
    halt_head_grad: bool = False
    halt_head_grad_scale: float = 1.0
    halt_sg_survival: bool = False
    halt_kl_reverse: bool = False
    stable_kl: bool = False
    stable_softmax: bool = False
    policy_param: str = 'last'
    logit_sum_stop_grad: bool = False
    mix_weight_stop_grad: bool = False
    value_iters: int = 2
    output_dim_1: int = 4
    output_dim_2: int = 1
    obs_channels: int = 0
    action_head: str = 'readout'
    cell_pos_embed: bool = False
    cell_rope: bool = False
    has_cell_mask: bool = False
    remat: bool = True
    null_mem_token: bool = False
    reg_norm: bool = False
    reg_cell_conv: bool = False
    reg_state_gate: bool = False
    per_pass_actor_head: bool = False
    moe_num_experts: int = 0
    moe_slots_per_expert: int = 1
    strat_type_dim: int = 0
    strat_v2t: bool = True
    tokenizer: str = 'cell'
    tokenizer_conv_features: int = 64

    def setup(self):
        assert self.action_head == 'readout', f"reg_mem_readout supports action_head='readout', got {self.action_head!r}"
        assert self.num_registers >= 1, self.num_registers
        assert self.max_think_iters >= 1 and self.value_iters >= 1, (self.max_think_iters, self.value_iters)
        assert self.halt_criterion in ('kl', 'l2', 'sigmoid', 'kl_sigmoid', 'l2_sigmoid'), self.halt_criterion
        assert self.policy_param in ('last', 'sum', 'mix'), self.policy_param
        is_learned_halt = self.halting and self.halt_criterion in ('sigmoid', 'kl_sigmoid', 'l2_sigmoid')
        assert self.policy_param != 'mix' or is_learned_halt, \
            "policy_param='mix' needs a learned stochastic halting head"
        assert not self.halt_q_policy or (is_learned_halt and self.halt_q_head and self.halt_criterion == 'sigmoid'), \
            "halt_q_policy requires halting=True, halt_criterion='sigmoid', and halt_q_head=True"
        assert not self.halt_q_policy or self.halt_soft_tau > 0.0, f"halt_soft_tau must be > 0, got {self.halt_soft_tau}"
        assert self.halt_head_grad_scale >= 0.0, f"halt_head_grad_scale must be >= 0, got {self.halt_head_grad_scale}"

        H = self.config.d_model
        nh = self.config.num_heads
        cdt = jnp.dtype(self.config.compute_dtype)
        d_T = self.strat_type_dim

        if is_learned_halt:
            if not self.halt_q_policy:
                self.halt_linear = nn.Dense(1, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros)
            if self.halt_q_head:
                q_init = nn.initializers.normal(stddev=1e-5) if self.halt_double_q else nn.initializers.zeros
                if self.halt_q_mlp:
                    self.halt_q_hidden = nn.Dense(H, bias_init=nn.initializers.zeros)
                self.halt_q_linear = nn.Dense(2, kernel_init=q_init, bias_init=nn.initializers.zeros)
                if self.halt_double_q:
                    if self.halt_q_mlp:
                        self.halt_q_hidden_2 = nn.Dense(H, bias_init=nn.initializers.zeros)
                    self.halt_q_linear_2 = nn.Dense(2, kernel_init=q_init, bias_init=nn.initializers.zeros)

        check_tokenizer(self.tokenizer, self.action_head, self.obs_channels)
        _check_strat_dims(self.config, d_T, self.cell_rope)
        if self.moe_num_experts > 0:
            assert self.moe_slots_per_expert >= 1, f"moe_slots_per_expert must be >= 1, got {self.moe_slots_per_expert}"
        self.cell_projection = nn.Dense(H)
        if self.reg_cell_conv:
            assert self.tokenizer == 'cell', 'reg_cell_conv needs tokenizer=cell'
            self.cell_conv = nn.Conv(H, (3, 3), padding='SAME', name='cell_conv')
        if self.tokenizer != 'cell':
            self.obs_tokenizer = ObsTokenizer(
                self.tokenizer, self.m, self.n, self.obs_channels, H, self.tokenizer_conv_features,
            )
        if self.cell_pos_embed:
            assert self.tokenizer == 'cell', 'cell_pos_embed needs tokenizer=cell'
            self.cell_pos = self.param('cell_pos_embed', nn.initializers.normal(stddev=0.02), (self.m * self.n, H))

        # Learned initial register tokens x^(0)_{1:N}
        self.reg_init = self.param('reg_init', nn.initializers.normal(stddev=0.02), (self.num_registers, H))

        key_hd = (d_T if d_T > 0 else H) // nh
        if self.null_mem_token:
            self.null_k = self.param(
                'null_k',
                nn.initializers.normal(stddev=0.02),
                (self.config.num_layers, nh, key_hd),
            )

        # Side-channel memory-pool readout parameters (state-conditioned query from x_next[:, 0])
        q_dim = d_T if d_T > 0 else H
        self.readout_q_proj = nn.Dense(
            q_dim, use_bias=True,
            kernel_init=trunc_normal_init(1.0 / math.sqrt(q_dim)),
            bias_init=nn.initializers.zeros,
            dtype=cdt, name='readout_q_proj',
        )
        if self.config.ssmax:
            self.readout_ssmax_s = self.param('readout_ssmax_s', nn.initializers.constant(SSMAX_INIT), (nh,))
        if d_T == 0:
            self.readout_o_proj = nn.Dense(
                H, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(H)), dtype=cdt, name='readout_o_proj',
            )
        else:
            d_V = H - d_T
            self.readout_o_t_proj = nn.Dense(
                d_T, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_T)), dtype=cdt, name='readout_o_t_proj',
            )
            self.readout_o_v_proj = nn.Dense(
                d_V, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_V)), dtype=cdt, name='readout_o_v_proj',
            )

        self.core = RegMemCore(
            core_config(self.config, self.tokenizer),
            strat_type_dim=d_T,
            strat_v2t=self.strat_v2t,
            state_gate=self.reg_state_gate,
            moe_num_experts=self.moe_num_experts,
            moe_slots_per_expert=self.moe_slots_per_expert,
        )
        if self.per_pass_actor_head:
            self.actor_head = nn.vmap(
                nn.Dense,
                variable_axes={'params': 0},
                split_rngs={'params': True},
            )(self.output_dim_1, bias_init=nn.initializers.zeros)
        else:
            self.actor_head = nn.Dense(self.output_dim_1, bias_init=nn.initializers.zeros)

        # Independent fixed-budget plain-FPRM critic (identical to RegMemHaltActorValue).
        self.critic = FPRMThinkerActorValue(
            m=self.m, n=self.n, config=self.config, max_think_iters=self.value_iters, min_think_iters=self.value_iters,
            halt_criterion='latent_residual', halt_residual_thresh=-1.0, output_dim_1=1,
            output_dim_2=self.output_dim_2, obs_channels=self.obs_channels, action_head='readout',
            cell_pos_embed=self.cell_pos_embed or (self.cell_rope and self.tokenizer == 'cell'),
            has_cell_mask=self.has_cell_mask,
            tokenizer=self.tokenizer, tokenizer_conv_features=self.tokenizer_conv_features,
        )

    def __call__(self, x, normalizer_params=None, halt_key=None, halt_steps=None, halt_threshold=None, halt_cov_inv=None):
        _, value = self.critic(x, normalizer_params)
        raw_x_flat = x.reshape(-1, x.shape[-1])
        if normalizer_params is not None:
            x = (x - normalizer_params.mean) / normalizer_params.std

        cfg = core_config(self.config, self.tokenizer)
        input_shape = x.shape
        x_flat = x.reshape(-1, input_shape[-1])
        B = x_flat.shape[0]
        H = cfg.d_model
        N = self.num_registers
        T = self.max_think_iters
        d_T = self.strat_type_dim
        offset = 1 if self.null_mem_token else 0
        S = T * N + offset
        sigmoid_head = self.halting and self.halt_criterion in ('sigmoid', 'kl_sigmoid', 'l2_sigmoid')
        latent_thresh_head = self.halting and self.halt_criterion in ('kl_sigmoid', 'l2_sigmoid')

        cell_mask = None
        if self.tokenizer == 'cell':
            cell_feats = tokenize(x_flat, self.m, self.n, self.obs_channels)
            cells = self.cell_projection(cell_feats)
            if self.has_cell_mask:
                assert self.obs_channels > 0, 'has_cell_mask requires obs_channels > 0'
                cell_mask = tokenize(raw_x_flat, self.m, self.n, self.obs_channels)[..., -1] > 0.5
            if self.reg_cell_conv:
                conv_in = jnp.where(cell_mask[..., None], cell_feats, 0.0) if cell_mask is not None else cell_feats
                conv_out = jax.nn.gelu(self.cell_conv(conv_in.reshape(B, self.m, self.n, -1)))
                cells = cells + conv_out.reshape(B, self.m * self.n, H)
            if self.cell_pos_embed:
                cells = cells + self.cell_pos.astype(cells.dtype)
        else:
            cells = self.obs_tokenizer(x_flat)
        grid_shape = token_grid_shape(self.tokenizer, self.m, self.n, x_flat.shape[-1], self.tokenizer_conv_features)

        if self.is_initializing():
            cdt = jnp.dtype(cfg.compute_dtype)
            self.core(jnp.zeros((1, N, H), cells.dtype), cells[:1])
            q_dim = d_T if d_T > 0 else H
            self.readout_q_proj(jnp.zeros((1, q_dim), cdt))
            if d_T == 0:
                self.readout_o_proj(jnp.zeros((1, H), cdt))
            else:
                self.readout_o_t_proj(jnp.zeros((1, d_T), cdt))
                self.readout_o_v_proj(jnp.zeros((1, H - d_T), cdt))
            if self.per_pass_actor_head:
                self.actor_head(jnp.zeros((self.max_think_iters, 1, H)))
            else:
                self.actor_head(jnp.zeros((1, H)))
            if sigmoid_head:
                if not self.halt_q_policy:
                    self.halt_linear(jnp.zeros((1, 2 * H)))
                if self.halt_q_head:
                    if self.halt_q_mlp:
                        self.halt_q_hidden(jnp.zeros((1, 2 * H)))
                    self.halt_q_linear(jnp.zeros((1, 2 * H)))
                    if self.halt_double_q:
                        if self.halt_q_mlp:
                            self.halt_q_hidden_2(jnp.zeros((1, 2 * H)))
                        self.halt_q_linear_2(jnp.zeros((1, 2 * H)))

        params = self.variables['params']
        core_p, actor_p = params['core'], params['actor_head']

        cell_k, cell_v = encode_cell_kv(
            core_p, cells, grid_shape, cfg, rope=self.cell_rope, strat_type_dim=d_T,
        )

        key_hd = (d_T if d_T > 0 else H) // cfg.num_heads
        mem_k0 = jnp.zeros((cfg.num_layers, B, S, cfg.num_heads, key_hd), cfg.compute_dtype)
        mem_v0 = jnp.zeros((cfg.num_layers, B, S, cfg.num_heads, H // cfg.num_heads), cfg.compute_dtype)
        if self.null_mem_token:
            null_k = jnp.broadcast_to(
                self.null_k[:, None].astype(cfg.compute_dtype),
                (cfg.num_layers, B, cfg.num_heads, key_hd),
            )
            mem_k0 = mem_k0.at[:, :, 0].set(null_k)
        memory = (mem_k0, mem_v0)

        reg0 = jnp.broadcast_to(self.reg_init[None].astype(cells.dtype), (B, N, H))
        h_ro_init = jnp.zeros((B, H), cells.dtype)
        logits_init = jnp.zeros((B, self.output_dim_1), cells.dtype)
        reg_mask = jnp.ones((B, N), bool)

        def gate_trunk_grad(v):
            if not self.halt_head_grad or self.halt_head_grad_scale == 0.0:
                return jax.lax.stop_gradient(v)
            if self.halt_head_grad_scale == 1.0:
                return v
            sg_v = jax.lax.stop_gradient(v)
            return sg_v + self.halt_head_grad_scale * (v - sg_v)

        def halt_head(halt_feat, finite):
            p = self.variables['params']['halt_linear']
            logit = (gate_trunk_grad(halt_feat) @ p['kernel'] + p['bias'])[:, 0]
            return jnp.where(finite[:, None], jnp.stack([logit, jnp.zeros_like(logit)], axis=-1), 0.0)

        def body(carry, i):
            x_reg, h_ro_prev, logits_prev, nonfinite, (mem_k, mem_v) = carry
            mem_valid = jnp.arange(S) < (offset + i * N)
            x_next, (yk, yv), gate_sub, moe_stats = reg_mem_step(
                core_p, x_reg, reg0, cell_k, cell_v, cell_mask, mem_k, mem_v, mem_valid, cfg,
                strat_type_dim=d_T, strat_v2t=self.strat_v2t,
                state_gate=self.reg_state_gate, return_gate=True,
                moe_num_experts=self.moe_num_experts, return_moe=True,
            )
            # Write y^(c)_{1:N} K/V into slots [offset + i*N : offset + (i+1)*N]
            write_start = offset + i * N
            mem_k = jax.lax.dynamic_update_slice(mem_k, yk, (0, 0, write_start, 0, 0))
            mem_v = jax.lax.dynamic_update_slice(mem_v, yv, (0, 0, write_start, 0, 0))

            # Side-channel memory-pool readout over all compute KV slots written through pass i
            readout_valid = jnp.arange(S) < (offset + (i + 1) * N)
            h_ro, r_probs = _readout_pool(
                params, x_next, mem_k[-1], mem_v[-1], readout_valid, cfg, d_T, x_reg.dtype,
            )
            h_ro_norm = _strat_rms_norm(h_ro, d_T, cfg.rms_norm_eps)
            if self.per_pass_actor_head:
                head_idx = jnp.minimum(i, actor_p['kernel'].shape[0] - 1)
                k_i, b_i = actor_p['kernel'][head_idx], actor_p['bias'][head_idx]
            else:
                k_i, b_i = actor_p['kernel'], actor_p['bias']
            logits = h_ro_norm @ k_i + b_i

            finite = (
                jnp.all(jnp.isfinite(logits), axis=-1)
                & jnp.all(jnp.isfinite(x_next), axis=(-2, -1))
                & jnp.all(jnp.isfinite(h_ro), axis=-1)
            )
            x_next = jnp.where(finite[:, None, None], x_next, x_reg)
            if self.reg_norm:
                x_next = _strat_rms_norm(x_next, d_T, cfg.rms_norm_eps)
            h_ro = jnp.where(finite[:, None], h_ro, h_ro_prev)
            logits = jnp.where(finite[:, None], logits, logits_prev)

            h_ro_norm_new = _strat_rms_norm(h_ro, d_T, cfg.rms_norm_eps).astype(jnp.float32)
            h_ro_norm_prev = _strat_rms_norm(h_ro_prev, d_T, cfg.rms_norm_eps).astype(jnp.float32)
            h_reg_norm_new = _strat_rms_norm(x_next[:, 0], d_T, cfg.rms_norm_eps).astype(jnp.float32)
            halt_feat = jnp.concatenate([h_ro_norm_new, h_reg_norm_new], axis=-1)  # [B, 2*H]

            latent_res, _, _ = compute_residuals(x_reg, x_next, reg_mask, cfg.eps)
            l2 = jnp.linalg.norm(jax.lax.stop_gradient(h_ro_norm_new - h_ro_norm_prev), axis=-1)
            logits_k = (
                halt_head(halt_feat, finite)
                if (sigmoid_head and not latent_thresh_head and not self.halt_q_policy)
                else jnp.zeros((B, 1), jnp.float32)
            )
            reg_norm_val = jnp.mean(jnp.linalg.norm(jax.lax.stop_gradient(x_next).astype(jnp.float32), axis=-1), axis=-1)

            # Lightweight readout attention diagnostics (stop_gradient)
            r_p_sg = jax.lax.stop_gradient(r_probs)  # [B, nh, S]
            ro_ent = -jnp.mean(jnp.sum(r_p_sg * jnp.log(jnp.maximum(r_p_sg, 1e-10)), axis=-1))
            curr_slot_mask = (jnp.arange(S) >= write_start) & (jnp.arange(S) < write_start + N)
            ro_curr_mass = jnp.mean(jnp.sum(jnp.where(curr_slot_mask[None, None, :], r_p_sg, 0.0), axis=-1))
            ro_null_mass = jnp.mean(r_p_sg[..., 0]) if self.null_mem_token else jnp.zeros((), jnp.float32)
            ro_stats = (ro_ent, ro_curr_mass, ro_null_mass)

            nonfinite = nonfinite | ~finite
            carry = (x_next, h_ro, logits, nonfinite, (mem_k, mem_v))
            return carry, (logits, logits_k, l2, nonfinite, latent_res, h_ro, halt_feat, gate_sub, reg_norm_val, moe_stats, ro_stats)

        if self.remat:
            body = jax.checkpoint(body, prevent_cse=False)
        init = (reg0, h_ro_init, logits_init, jnp.zeros((B,), bool), memory)
        _, (
            logits_t, head_t, l2_t, nonfinite_t, latent_res_t, readout_latent_t,
            halt_feat_t, gate_sub_t, reg_norm_t, moe_stats_t, ro_stats_t,
        ) = jax.lax.scan(body, init, jnp.arange(T))

        self.sow('intermediates', 'register_norm_t', reg_norm_t)
        ro_ent_t, ro_curr_t, ro_null_t = ro_stats_t
        self.sow('intermediates', 'readout_attn_ent_t', ro_ent_t)
        self.sow('intermediates', 'readout_curr_mass_t', ro_curr_t)
        if self.null_mem_token:
            self.sow('intermediates', 'readout_null_mass_t', ro_null_t)
        if self.reg_state_gate:
            self.sow('intermediates', 'state_gate_t', jnp.mean(gate_sub_t, axis=-1))
            self.sow('intermediates', 'state_gate_sub_t', gate_sub_t)
        if self.moe_num_experts > 0:
            moe_disp_t, moe_comb_t, moe_frac_t = moe_stats_t
            self.sow('intermediates', 'moe_dispatch_ent_t', moe_disp_t)
            self.sow('intermediates', 'moe_combine_ent_t', moe_comb_t)
            self.sow('intermediates', 'moe_expert_frac_t', moe_frac_t)

        if self.policy_param == 'sum':
            csum = jnp.cumsum(logits_t, axis=0)
            logits_t = (jax.lax.stop_gradient(csum - logits_t) + logits_t) if self.logit_sum_stop_grad else csum

        prev_t = jnp.concatenate([jnp.zeros_like(logits_t[:1]), logits_t[:-1]], axis=0)
        z_q, z_p = (prev_t, logits_t) if self.halt_kl_reverse else (logits_t, prev_t)
        if self.stable_kl:
            kl_t = stable_softmax.kl(z_q, z_p)
        else:
            lp_q, lp_p = jax.nn.log_softmax(z_q, axis=-1), jax.nn.log_softmax(z_p, axis=-1)
            kl_t = jnp.sum(jnp.exp(lp_q) * (lp_q - lp_p), axis=-1)
        kl_t = jax.lax.stop_gradient(kl_t).astype(jnp.float32)
        sig_t = l2_t if self.halting and self.halt_criterion in ('l2', 'l2_sigmoid') else kl_t
        sig_next = jnp.concatenate([sig_t[1:], sig_t[-1:]], axis=0)

        if latent_thresh_head:
            p = self.variables['params']['halt_linear']
            h_in = gate_trunk_grad(halt_feat_t)
            log_theta = (
                math.log(max(self.halt_threshold, _KL_EPS))
                + p['bias'][0]
                + self.halt_thresh_mod_max * jnp.tanh((h_in @ p['kernel'])[..., 0])
            )
            log_sig = jnp.log(jnp.maximum(sig_next, 0.0) + _KL_EPS)
            logit = self.halt_thresh_alpha * (log_theta - log_sig)
            head_t = jnp.where(~nonfinite_t[..., None], jnp.stack([logit, jnp.zeros_like(logit)], axis=-1), 0.0)

        self.sow('intermediates', 'policy_kl_t', kl_t)
        self.sow('intermediates', 'halt_signal_t', sig_t)
        min_iters = 1 if T == 1 else self.min_think_iters
        if not self.halting:
            c = jnp.full((B,), T, jnp.int32)
        elif halt_steps is not None:
            c = jnp.asarray(halt_steps, jnp.int32).reshape(B)
        elif not sigmoid_head:
            n, dec = _decision_passes(T, min_iters)
            thresh = self.halt_threshold if halt_threshold is None else jnp.asarray(halt_threshold, jnp.float32).reshape(1, -1)
            c = jnp.min(jnp.where(dec & (sig_next < thresh), n, T), axis=0).astype(jnp.int32)
        else:
            c = None

        if sigmoid_head and self.halt_q_head:
            q_in = gate_trunk_grad(halt_feat_t)  # [T, B, 2*H]
            if self.halt_elliptical_beta > 0.0:
                phi_raw = jax.lax.stop_gradient(q_in)
                phi_t = phi_raw * jax.lax.rsqrt(jnp.maximum(jnp.sum(phi_raw * phi_raw, axis=-1, keepdims=True), 1e-12))
                self.sow('intermediates', 'halt_phi_t', phi_t)

            def _eval_q(hidden_name, linear_name):
                h_q = q_in
                if self.halt_q_mlp:
                    hp = self.variables['params'][hidden_name]
                    h_q = jax.nn.gelu(h_q @ hp['kernel'] + hp['bias'])
                lp = self.variables['params'][linear_name]
                return h_q @ lp['kernel'] + lp['bias']

            q_t = _eval_q('halt_q_hidden', 'halt_q_linear')
            self.sow('intermediates', 'halt_q_t', q_t)
            if self.halt_double_q:
                q_t2 = _eval_q('halt_q_hidden_2', 'halt_q_linear_2')
                self.sow('intermediates', 'halt_q_t2', q_t2)
                q_pol = jnp.minimum(q_t, q_t2)
            else:
                q_pol = q_t
            if self.halt_q_policy:
                d_pow_n = (self.halt_q_tau_discount ** jnp.arange(T, dtype=jnp.float32))[:, None, None]
                tau_n = self.halt_soft_tau * d_pow_n
                if self.halt_elliptical_beta > 0.0 and halt_cov_inv is not None and halt_key is not None:
                    quad = jnp.einsum('tbi,kij,tbj->tbk', phi_t, halt_cov_inv.astype(jnp.float32), phi_t)
                    ellip_bonus = self.halt_elliptical_beta * d_pow_n * jnp.sqrt(jnp.maximum(quad, 0.0))
                    q_pol = q_pol + ellip_bonus
                head_t = jnp.where(~nonfinite_t[..., None], q_pol / tau_n, 0.0)

        if sigmoid_head:
            c, lp_halt_t = self._halt(head_t, sig_next, halt_key, c, B, T, input_shape[:-1])
        self.sow('intermediates', 'policy_log_probs_t',
                 (stable_softmax.log_softmax if self.stable_softmax else jax.nn.log_softmax)(logits_t))

        idx = c - 1
        sig_c = jnp.take_along_axis(sig_next.T, idx[:, None], axis=-1)[:, 0]
        logits = jnp.take_along_axis(logits_t, idx[None, :, None], axis=0)[0]
        if self.policy_param == 'mix':
            log_w = mix_log_weights(lp_halt_t, c, min_iters)
            log_w = jax.lax.stop_gradient(log_w) if self.mix_weight_stop_grad else log_w
            log_pi = (stable_softmax.log_softmax if self.stable_softmax else jax.nn.log_softmax)(logits_t.astype(jnp.float32))
            logits = jax.nn.logsumexp(log_w[..., None] + log_pi, axis=0)
        nonfinite = jnp.take_along_axis(nonfinite_t.T, idx[:, None], axis=-1)[:, 0]

        logits = logits.reshape(input_shape[:-1] + (-1,))
        self.sow('intermediates', 'logits', logits)
        self.sow('intermediates', 'value', value)
        self.sow('intermediates', 'latent_residual_t', latent_res_t)
        self.sow('intermediates', 'readout_latent_t', readout_latent_t)

        reason = jnp.where(c >= T, STOP_ITERATION_CAP, STOP_CONVERGED)
        reason = jnp.where(nonfinite, STOP_NONFINITE, reason)
        self.sow('intermediates', 'fp_iterations', c)
        self.sow('intermediates', 'fp_residual', sig_c)
        self.sow('intermediates', 'fp_converged', reason == STOP_CONVERGED)
        self.sow('intermediates', 'fp_stop_reason', reason)

        return (stable_softmax.Categorical if self.stable_softmax else distrax.Categorical)(logits=logits), value

    def _halt(self, head_t, sig_next, halt_key, halt_steps, B, T, batch_shape):
        self.sow('intermediates', 'halt_log_sig_t', jnp.log(jnp.maximum(sig_next, 0.0) + _KL_EPS))
        lp_t = (stable_softmax.log_softmax if self.stable_softmax else jax.nn.log_softmax)(head_t)
        min_iters = 1 if T == 1 else self.min_think_iters
        lp_c = c_log_probs(lp_t, min_iters)
        if halt_steps is not None:
            c = halt_steps
        elif halt_key is not None:
            c = sample_c(lp_t, min_iters, halt_key)
        else:
            n, dec = _decision_passes(T, min_iters)
            c = jnp.min(jnp.where(dec & (lp_t[..., 0] >= lp_t[..., 1]), n, T), axis=0).astype(jnp.int32)
        halt_decision_log_probs = decision_log_probs(lp_t, c, min_iters, self.halt_sg_survival)
        p_c = jnp.exp(lp_c)
        self.sow('intermediates', 'halt_path', decision_mask(c, T, min_iters).reshape(batch_shape + (T,)))
        self.sow('intermediates', 'halt_step_probs', jnp.exp(lp_t))
        self.sow('intermediates', 'halt_log_prob', jnp.sum(halt_decision_log_probs, axis=0).reshape(batch_shape))
        self.sow('intermediates', 'halt_decision_log_probs', halt_decision_log_probs.T.reshape(batch_shape + (T,)))
        self.sow('intermediates', 'halt_entropy', -jnp.sum(p_c * lp_c, axis=0).reshape(batch_shape))
        self.sow('intermediates', 'halt_expected_c', jnp.sum(p_c * jnp.arange(1, T + 1)[:, None], axis=0).reshape(batch_shape))
        self.sow('intermediates', 'halt_prob', jnp.exp(lp_t[..., 0]))
        self.sow('intermediates', 'halt_step_log_probs', lp_t)
        return c, lp_t
