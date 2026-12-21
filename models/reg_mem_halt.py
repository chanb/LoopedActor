"""Register-Memory Looped Actor (`reg_mem`) with a static cell KV cache, learned registers,
append-only per-layer compute KV cache, and an independent fixed-budget FPRM critic.

Overview (N registers, C = max_think_iters compute passes, L = num_layers):
  Pre-loop (computed once per decision):
    - Cell tokens `cells = cell_projection(obs_cells)` [B, P, H] (+ optional `cell_pos_embed`).
    - For each layer l = 0..L-1, project `rms_norm(cells)` to static cell K/V [B, P, nh, hd]
      (applying 2-D RoPE to both cell keys and cell values if `cell_rope=True`).
    - Preallocate per-layer compute KV cache `mem_k, mem_v` [L, B, S, nh, hd], with optional
      static `<NULL>` slot at index 0 (learned `null_k`, fixed `v_null = 0`).
    - Initialize registers `x^(0)` to learned `reg_init` [N, H].

  Pass c = 0 .. C-1 (rematerialized via `jax.checkpoint` inside `jax.lax.scan`):
    - Optional coupled residual input mixing: h = a2 * x^(c) + b2 * reg_init (3*L sub-blocks).
    - For each layer l = 0..L-1:
        1. Register Self-Attention over x_{1:N} (O(N^2), SSMax, optional XSA).
        2. Cross-Attention: queries = x_{1:N}, keys/values = [cell_kv[l], (<NULL>), y^(0..c-1)_kv[l]]
           (O(N * (P + c*N)), SSMax, `cell_mask` + causal compute-slot mask).
        3. GELU MLP over x_{1:N}.
        4. Dedicated write head: `(k_y, v_y) = write_kv(rms_norm(h))` [B, N, nh, hd], appended to
           layer l's compute KV cache for subsequent passes > c.
    - Next registers `x^(c+1) = h` (cast back to fp32).
    - Action head and halting head (incl. discount-centered SQL Q-MLP) read `rms_norm(x^(c+1)_1)`
      (the first register token).

Critic:
  Separate `FPRMThinkerActorValue` (own parameters) run for a fixed `value_iters` core calls,
  identical to `FPRMMemHaltActorValue`.
"""

import math

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp

from models.fprm import (
    FPRMConfig,
    STOP_CONVERGED,
    STOP_ITERATION_CAP,
    STOP_NONFINITE,
    SSMAX_INIT,
    _logit,
    compute_residuals,
    exclusive_self_attention,
    mlp_hidden_dim,
    rms_norm,
    round_up_to_multiple,
    ssmax_scale,
    trunc_normal_init,
)
from models import stable_softmax
from models.fprm_mem_halt import (
    _KL_EPS,
    _decision_passes,
    _mixed_precision_input,
    _mlp,
    _qkv,
    c_log_probs,
    decision_log_probs,
    decision_mask,
    make_state_dropout_masks,
    mix_log_weights,
    rope_2d,
    sample_c,
)
from models.fprm_thinker import FPRMThinkerActorValue, tokenize
from models.tokenizers import ObsTokenizer, check_tokenizer, core_config, token_grid_shape


# ---------------------------------------------------------------------------
# RegMemCore parameter container (routed to Muon via `core/**/kernel` 2-D rule)
# ---------------------------------------------------------------------------

def _reg_residual_scales(params, cfg: FPRMConfig):
    """(a1, b1, a2, b2) for coupled residual scaling across 3 * num_layers sub-blocks
    (Self-Attention, Cross-Attention, MLP per layer)."""
    if not cfg.residual_scaling:
        return 1.0, 1.0, 1.0, 1.0
    a1 = jax.nn.sigmoid(params['alpha_1_logit'])
    a2 = jax.nn.sigmoid(params['alpha_2_logit'])
    three_l = 3 * cfg.num_layers
    b2 = 1.0 - a2 * a1**three_l
    b1 = b2 * (1.0 - a1) / (1.0 - a1**three_l + 1e-5)
    return a1, b1, a2, b2


def _check_strat_dims(cfg: FPRMConfig, strat_type_dim: int, cell_rope: bool = False):
    """Validate STRAT Type/Value subspace partition dims when strat_type_dim > 0."""
    if strat_type_dim == 0:
        return
    H = cfg.d_model
    nh = cfg.num_heads
    assert 0 < strat_type_dim < H, f"strat_type_dim must satisfy 0 < d_T < d_model ({H}), got {strat_type_dim}"
    d_V = H - strat_type_dim
    assert strat_type_dim % nh == 0 and d_V % nh == 0, (
        f"strat_type_dim ({strat_type_dim}) and d_V ({d_V}) must be divisible by num_heads ({nh})"
    )
    if cell_rope:
        assert (strat_type_dim // nh) % 4 == 0 and (d_V // nh) % 4 == 0, (
            f"cell_rope=True requires per-head Type dim ({strat_type_dim // nh}) and "
            f"Value dim ({d_V // nh}) to be divisible by 4"
        )


def _strat_rms_norm(x, strat_type_dim: int, eps: float):
    """RMSNorm; when strat_type_dim > 0, normalize Type [..., :d_T] and Value [..., d_T:] independently."""
    if strat_type_dim == 0:
        return rms_norm(x, eps)
    return jnp.concatenate(
        [rms_norm(x[..., :strat_type_dim], eps), rms_norm(x[..., strat_type_dim:], eps)],
        axis=-1,
    )


def _split_scale(s, d_T: int):
    """Split a per-channel residual scale [H] into ([d_T], [d_V]), or pass a scalar through."""
    if isinstance(s, float):
        return s, s
    return s[:d_T], s[d_T:]


class RegMemSelfAttn(nn.Module):
    """Bias-free multi-head self-attention over the N register tokens (standard or STRAT-partitioned)."""
    config: FPRMConfig
    strat_type_dim: int = 0

    @nn.compact
    def __call__(self, x):
        cfg = self.config
        H = cfg.d_model
        cdt = jnp.dtype(cfg.compute_dtype)
        d_T = self.strat_type_dim
        if d_T == 0:
            _ = nn.Dense(3 * H, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(H)), dtype=cdt, name='qkv_proj')(x)
            if cfg.ssmax:
                _ = self.param('ssmax_s', nn.initializers.constant(SSMAX_INIT), (cfg.num_heads,))
            return nn.Dense(H, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(H)), dtype=cdt, name='o_proj')(x)
        d_V = H - d_T
        x_t, x_v = x[..., :d_T], x[..., d_T:]
        _ = nn.Dense(3 * d_T, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_T)), dtype=cdt, name='qkv_t_proj')(x_t)
        _ = nn.Dense(d_V, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_V)), dtype=cdt, name='v_v_proj')(x_v)
        if cfg.ssmax:
            _ = self.param('ssmax_s', nn.initializers.constant(SSMAX_INIT), (cfg.num_heads,))
        ot = nn.Dense(d_T, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_T)), dtype=cdt, name='o_t_proj')(x_t)
        ov = nn.Dense(d_V, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_V)), dtype=cdt, name='o_v_proj')(x_v)
        return jnp.concatenate([ot, ov], axis=-1)


class RegMemCrossAttn(nn.Module):
    """Bias-free cross-attention: register queries attending to cell + compute KV cache (standard or STRAT)."""
    config: FPRMConfig
    strat_type_dim: int = 0

    @nn.compact
    def __call__(self, x, cells):
        cfg = self.config
        H = cfg.d_model
        cdt = jnp.dtype(cfg.compute_dtype)
        d_T = self.strat_type_dim
        if d_T == 0:
            _ = nn.Dense(H, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(H)), dtype=cdt, name='q_proj')(x)
            _ = nn.Dense(2 * H, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(H)), dtype=cdt, name='cell_kv_proj')(cells)
            if cfg.ssmax:
                _ = self.param('ssmax_s', nn.initializers.constant(SSMAX_INIT), (cfg.num_heads,))
            return nn.Dense(H, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(H)), dtype=cdt, name='o_proj')(x)
        d_V = H - d_T
        x_t, x_v = x[..., :d_T], x[..., d_T:]
        _ = nn.Dense(d_T, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_T)), dtype=cdt, name='q_proj')(x_t)
        _ = nn.Dense(d_T, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(H)), dtype=cdt, name='cell_k_proj')(cells)
        _ = nn.Dense(d_T, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(H)), dtype=cdt, name='cell_vt_proj')(cells)
        _ = nn.Dense(d_V, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(H)), dtype=cdt, name='cell_vv_proj')(cells)
        if cfg.ssmax:
            _ = self.param('ssmax_s', nn.initializers.constant(SSMAX_INIT), (cfg.num_heads,))
        ot = nn.Dense(d_T, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_T)), dtype=cdt, name='o_t_proj')(x_t)
        ov = nn.Dense(d_V, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_V)), dtype=cdt, name='o_v_proj')(x_v)
        return jnp.concatenate([ot, ov], axis=-1)


class RegMemMLP(nn.Module):
    """GELU MLP (standard), Puigcerver Soft MoE + 1 shared expert, or STRAT partitioned MLP."""
    config: FPRMConfig
    strat_type_dim: int = 0
    strat_v2t: bool = True
    moe_num_experts: int = 0
    moe_slots_per_expert: int = 1

    @nn.compact
    def __call__(self, x):
        cfg = self.config
        H = cfg.d_model
        cdt = jnp.dtype(cfg.compute_dtype)
        d_T = self.strat_type_dim
        if d_T == 0:
            inter = mlp_hidden_dim(cfg)
            if self.moe_num_experts > 0:
                d_exp = max(inter // 2, 1)
                E = self.moe_num_experts
                P_s = self.moe_slots_per_expert
                # 1 always-active shared expert (2-D kernels -> Muon)
                ys = nn.Dense(d_exp, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(H)), dtype=cdt, name='shared_up_proj')(x)
                out = nn.Dense(H, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_exp)), dtype=cdt, name='shared_down_proj')(ys)
                # Puigcerver et al. (ICLR 2024) Soft MoE: slot embeddings phi [H, E, P_s], learned scale, stacked experts
                _ = self.param('phi', trunc_normal_init(1.0 / math.sqrt(H)), (H, E, P_s))
                _ = self.param('phi_scale', nn.initializers.ones, (1,))
                _ = self.param('experts_up', trunc_normal_init(1.0 / math.sqrt(H)), (E, H, d_exp))
                _ = self.param('experts_down', trunc_normal_init(1.0 / math.sqrt(d_exp)), (E, d_exp, H))
                return out
            y = nn.Dense(inter, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(H)), dtype=cdt, name='up_proj')(x)
            return nn.Dense(H, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(inter)), dtype=cdt, name='down_proj')(y)
        d_V = H - d_T
        x_t, x_v = x[..., :d_T], x[..., d_T:]
        inter_t = round_up_to_multiple(round(cfg.expansion * d_T), cfg.mlp_round_to)
        inter_v = round_up_to_multiple(round(cfg.expansion * d_V), cfg.mlp_round_to)
        if self.strat_v2t:
            v_sum = nn.Dense(d_T, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_V)), dtype=cdt, name='v2t_proj')(x_v)
            t_in = jnp.concatenate([x_t, v_sum], axis=-1)
            t_in_dim = 2 * d_T
        else:
            t_in = x_t
            t_in_dim = d_T
        if self.moe_num_experts > 0:
            d_exp_t = max(inter_t // 2, 1)
            d_exp_v = max(inter_v // 2, 1)
            E = self.moe_num_experts
            P_s = self.moe_slots_per_expert
            # Always-active shared STRAT expert (2-D kernels -> Muon)
            yt = nn.Dense(d_exp_t, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(t_in_dim)), dtype=cdt, name='t_up_proj')(t_in)
            ot = nn.Dense(d_T, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_exp_t)), dtype=cdt, name='t_down_proj')(yt)
            g = nn.Dense(
                d_exp_v, use_bias=True, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_T)),
                bias_init=nn.initializers.zeros, dtype=cdt, name='v_gate_proj',
            )(x_t)
            u = nn.Dense(d_exp_v, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_V)), dtype=cdt, name='v_val_proj')(x_v)
            ov = nn.Dense(d_V, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_exp_v)), dtype=cdt, name='v_down_proj')(g * u)
            # Strict Type-only Soft MoE routing (phi [d_T, E, P_s]) + stacked STRAT experts (Adam)
            _ = self.param('phi', trunc_normal_init(1.0 / math.sqrt(d_T)), (d_T, E, P_s))
            _ = self.param('phi_scale', nn.initializers.ones, (1,))
            _ = self.param('experts_t_up', trunc_normal_init(1.0 / math.sqrt(t_in_dim)), (E, t_in_dim, d_exp_t))
            _ = self.param('experts_t_down', trunc_normal_init(1.0 / math.sqrt(d_exp_t)), (E, d_exp_t, d_T))
            _ = self.param('experts_v_gate', trunc_normal_init(1.0 / math.sqrt(d_T)), (E, d_T, d_exp_v))
            _ = self.param('experts_v_gate_b', nn.initializers.zeros, (E, 1, d_exp_v))
            _ = self.param('experts_v_val', trunc_normal_init(1.0 / math.sqrt(d_V)), (E, d_V, d_exp_v))
            _ = self.param('experts_v_down', trunc_normal_init(1.0 / math.sqrt(d_exp_v)), (E, d_exp_v, d_V))
            return jnp.concatenate([ot, ov], axis=-1)
        yt = nn.Dense(inter_t, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(t_in_dim)), dtype=cdt, name='t_up_proj')(t_in)
        ot = nn.Dense(d_T, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(inter_t)), dtype=cdt, name='t_down_proj')(yt)
        g = nn.Dense(
            inter_v, use_bias=True, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_T)),
            bias_init=nn.initializers.zeros, dtype=cdt, name='v_gate_proj',
        )(x_t)
        u = nn.Dense(inter_v, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_V)), dtype=cdt, name='v_val_proj')(x_v)
        ov = nn.Dense(d_V, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(inter_v)), dtype=cdt, name='v_down_proj')(g * u)
        return jnp.concatenate([ot, ov], axis=-1)


def _soft_moe_mlp(mp, x, eps: float = 1e-6):
    """Puigcerver et al. (ICLR 2024) Soft MoE + 1 always-active shared expert.

    x: [B, N, H] in compute_dtype.
    Returns (out [B, N, H], dispatch_ent (), combine_ent (), expert_frac [E]).
    """
    cdt = x.dtype
    B, N, H = x.shape

    # 1. Always-active shared expert
    y_shared = jax.nn.gelu(x @ mp['shared_up_proj']['kernel'].astype(cdt)) @ mp['shared_down_proj']['kernel'].astype(cdt)

    # 2. L2-normalized tokens & slot embeddings + learned logit scale (in fp32)
    x32 = x.astype(jnp.float32)
    phi32 = mp['phi'].astype(jnp.float32)  # [H, E, P_s]
    x_norm = x32 * jax.lax.rsqrt(jnp.maximum(jnp.sum(x32 * x32, axis=-1, keepdims=True), eps * eps))
    phi_norm = phi32 * jax.lax.rsqrt(jnp.maximum(jnp.sum(phi32 * phi32, axis=0, keepdims=True), eps * eps))
    scale = mp['phi_scale'].astype(jnp.float32)  # [1]
    logits = scale * jnp.einsum('bnh,hep->bnep', x_norm, phi_norm)  # [B, N, E, P_s]

    # 3. Dispatch weights D: softmax over tokens N (axis=1) -> soft input slots [B, E, P_s, H]
    D = jax.nn.softmax(logits, axis=1)  # [B, N, E, P_s]
    x_slots = jnp.einsum('bnep,bnh->beph', D.astype(cdt), x)

    # 4. Each expert e processes only its P_s slots
    h_slots = jax.nn.gelu(jnp.einsum('beph,ehd->bepd', x_slots, mp['experts_up'].astype(cdt)))
    y_slots = jnp.einsum('bepd,edh->beph', h_slots, mp['experts_down'].astype(cdt))

    # 5. Combine weights C: softmax over all E * P_s slots (axes=(2, 3)) -> [B, N, H]
    E, P_s = logits.shape[2], logits.shape[3]
    C = jax.nn.softmax(logits.reshape(B, N, E * P_s), axis=-1).reshape(B, N, E, P_s)
    y_routed = jnp.einsum('bnep,beph->bnh', C.astype(cdt), y_slots)

    # Diagnostics (stop_gradient): dispatch entropy over N, combine entropy over E*P_s, mean combine mass per expert
    dispatch_ent = -jnp.mean(jnp.sum(D * jnp.log(jnp.maximum(D, 1e-10)), axis=1))
    C_flat = C.reshape(B, N, E * P_s)
    combine_ent = -jnp.mean(jnp.sum(C_flat * jnp.log(jnp.maximum(C_flat, 1e-10)), axis=-1))
    expert_frac = jnp.mean(jnp.sum(C, axis=-1), axis=(0, 1))  # [E], sums to 1
    return (
        y_shared + y_routed,
        jax.lax.stop_gradient(dispatch_ent),
        jax.lax.stop_gradient(combine_ent),
        jax.lax.stop_gradient(expert_frac),
    )


def _strat_soft_moe_mlp(mp, nt, nv, strat_v2t: bool, eps: float = 1e-6):
    """STRAT-compatible Puigcerver Soft MoE + 1 always-active shared STRAT expert.

    Dispatch D and combine C are computed strictly from L2-normalized Type tokens `nt`
    (preserving exact V->T and V->routing isolation when strat_v2t=False).
    Returns (mlp_t [B, N, d_T], mlp_v [B, N, d_V], dispatch_ent (), combine_ent (), expert_frac [E]).
    """
    cdt = nt.dtype
    B, N, _ = nt.shape
    if strat_v2t:
        v_sum = jnp.tanh(nv @ mp['v2t_proj']['kernel'].astype(cdt))
        t_in = jnp.concatenate([nt, v_sum], axis=-1)
    else:
        t_in = nt

    # 1. Always-active shared STRAT expert
    shared_t = jax.nn.gelu(t_in @ mp['t_up_proj']['kernel'].astype(cdt)) @ mp['t_down_proj']['kernel'].astype(cdt)
    gate_logits = nt @ mp['v_gate_proj']['kernel'].astype(cdt) + mp['v_gate_proj']['bias'].astype(cdt)
    gate = jax.nn.sigmoid(gate_logits.astype(jnp.float32)).astype(cdt)
    shared_v = (gate * (nv @ mp['v_val_proj']['kernel'].astype(cdt))) @ mp['v_down_proj']['kernel'].astype(cdt)

    # 2. Strict Type-only Soft MoE routing (in fp32)
    nt32 = nt.astype(jnp.float32)
    phi32 = mp['phi'].astype(jnp.float32)  # [d_T, E, P_s]
    nt_norm = nt32 * jax.lax.rsqrt(jnp.maximum(jnp.sum(nt32 * nt32, axis=-1, keepdims=True), eps * eps))
    phi_norm = phi32 * jax.lax.rsqrt(jnp.maximum(jnp.sum(phi32 * phi32, axis=0, keepdims=True), eps * eps))
    logits = mp['phi_scale'].astype(jnp.float32) * jnp.einsum('bnt,tep->bnep', nt_norm, phi_norm)  # [B, N, E, P_s]

    D = jax.nn.softmax(logits, axis=1)  # [B, N, E, P_s]
    E, P_s = logits.shape[2], logits.shape[3]
    C = jax.nn.softmax(logits.reshape(B, N, E * P_s), axis=-1).reshape(B, N, E, P_s)
    D_c, C_c = D.astype(cdt), C.astype(cdt)

    # 3. Dispatch Type & Value into slots, run partitioned STRAT experts, combine back with C
    t_in_slots = jnp.einsum('bnep,bnt->bept', D_c, t_in)
    nt_slots = jnp.einsum('bnep,bnt->bept', D_c, nt)
    nv_slots = jnp.einsum('bnep,bnv->bepv', D_c, nv)

    ht_slots = jax.nn.gelu(jnp.einsum('bept,etd->bepd', t_in_slots, mp['experts_t_up'].astype(cdt)))
    yt_slots = jnp.einsum('bepd,edt->bept', ht_slots, mp['experts_t_down'].astype(cdt))

    gv_logits = jnp.einsum('bept,etd->bepd', nt_slots, mp['experts_v_gate'].astype(cdt)) + mp['experts_v_gate_b'].astype(cdt)
    gv = jax.nn.sigmoid(gv_logits.astype(jnp.float32)).astype(cdt)
    uv = jnp.einsum('bepv,evd->bepd', nv_slots, mp['experts_v_val'].astype(cdt))
    yv_slots = jnp.einsum('bepd,edv->bepv', gv * uv, mp['experts_v_down'].astype(cdt))

    mlp_t = shared_t + jnp.einsum('bnep,bept->bnt', C_c, yt_slots)
    mlp_v = shared_v + jnp.einsum('bnep,bepv->bnv', C_c, yv_slots)

    dispatch_ent = -jnp.mean(jnp.sum(D * jnp.log(jnp.maximum(D, 1e-10)), axis=1))
    C_flat = C.reshape(B, N, E * P_s)
    combine_ent = -jnp.mean(jnp.sum(C_flat * jnp.log(jnp.maximum(C_flat, 1e-10)), axis=-1))
    expert_frac = jnp.mean(jnp.sum(C, axis=-1), axis=(0, 1))
    return (
        mlp_t,
        mlp_v,
        jax.lax.stop_gradient(dispatch_ent),
        jax.lax.stop_gradient(combine_ent),
        jax.lax.stop_gradient(expert_frac),
    )


def _scalar_gate(u, w, b):
    """Per-token scalar convex gate g = sigmoid(u . w + b) in [B, N, 1] (computed in fp32, cast to u.dtype)."""
    logit = jnp.einsum('bnh,h->bn', u.astype(jnp.float32), w.astype(jnp.float32)) + b.astype(jnp.float32)
    return jax.nn.sigmoid(logit)[..., None].astype(u.dtype)


class RegMemBlock(nn.Module):
    """Parameter container for one layer: Self-Attn + Cross-Attn + MLP + dedicated KV write head."""
    config: FPRMConfig
    strat_type_dim: int = 0
    strat_v2t: bool = True
    state_gate: bool = False
    moe_num_experts: int = 0
    moe_slots_per_expert: int = 1

    @nn.compact
    def __call__(self, x, cells):
        cfg = self.config
        H = cfg.d_model
        cdt = jnp.dtype(cfg.compute_dtype)
        d_T = self.strat_type_dim
        _ = RegMemSelfAttn(cfg, strat_type_dim=d_T, name='self_attn')(x)
        _ = RegMemCrossAttn(cfg, strat_type_dim=d_T, name='cross_attn')(x, cells)
        _ = RegMemMLP(
            cfg, strat_type_dim=d_T, strat_v2t=self.strat_v2t,
            moe_num_experts=self.moe_num_experts, moe_slots_per_expert=self.moe_slots_per_expert, name='mlp',
        )(x)
        if self.state_gate:
            # 1-D gate_w (H,) + gate_b (1,) per sub-block -> routed to Adam (avoids Muon on 1-col matrices).
            g_bias_init = nn.initializers.constant(_logit(0.35))
            for prefix in ('sa', 'ca', 'mlp'):
                _ = self.param(f'{prefix}_gate_w', nn.initializers.zeros, (H,))
                _ = self.param(f'{prefix}_gate_b', g_bias_init, (1,))
        if d_T == 0:
            _ = nn.Dense(2 * H, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(H)), dtype=cdt, name='write_kv')(x)
        else:
            d_V = H - d_T
            _ = nn.Dense(2 * d_T, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_T)), dtype=cdt, name='write_kt_proj')(x[..., :d_T])
            _ = nn.Dense(d_V, use_bias=False, kernel_init=trunc_normal_init(1.0 / math.sqrt(d_V)), dtype=cdt, name='write_vv_proj')(x[..., d_T:])
        return x


class RegMemCore(nn.Module):
    """Parameter container for the weight-tied register-memory core (routed to Muon via `core`)."""
    config: FPRMConfig
    strat_type_dim: int = 0
    strat_v2t: bool = True
    state_gate: bool = False
    moe_num_experts: int = 0
    moe_slots_per_expert: int = 1

    @nn.compact
    def __call__(self, x, cells):
        cfg = self.config
        H = cfg.d_model
        if cfg.residual_scaling:
            _ = self.param('alpha_1_logit', nn.initializers.constant(_logit(cfg.alpha_1_init)), (H,))
            _ = self.param('alpha_2_logit', nn.initializers.constant(_logit(cfg.alpha_2_init)), (H,))
        for i in range(cfg.num_layers):
            x = RegMemBlock(
                cfg, strat_type_dim=self.strat_type_dim, strat_v2t=self.strat_v2t,
                state_gate=self.state_gate, moe_num_experts=self.moe_num_experts,
                moe_slots_per_expert=self.moe_slots_per_expert, name=f'block_{i}',
            )(x, cells)
        return x


# ---------------------------------------------------------------------------
# Functional pre-loop cell KV encoder & per-step register recurrence
# ---------------------------------------------------------------------------

def encode_cell_kv(core_p, cells, grid_shape, cfg: FPRMConfig, rope: bool = False, strat_type_dim: int = 0):
    """Project static cell tokens once into per-layer K/V tensors in compute_dtype.

    Standard (`strat_type_dim == 0`): cell_k, cell_v each [L, B, P, nh, hd].
    STRAT (`strat_type_dim > 0`):     cell_k [L, B, P, nh, hd_T], cell_v [L, B, P, nh, hd_T + hd_V].
    """
    B, P, H = cells.shape
    nh = cfg.num_heads
    hd = H // nh
    cdt = jnp.dtype(cfg.compute_dtype)
    cells_norm = rms_norm(cells, cfg.rms_norm_eps).astype(cdt)
    ks, vs = [], []
    if strat_type_dim == 0:
        for i in range(cfg.num_layers):
            w_kv = core_p[f'block_{i}']['cross_attn']['cell_kv_proj']['kernel'].astype(cdt)
            kv = (cells_norm @ w_kv).reshape(B, P, 2 * nh, hd)
            ck, cv = jnp.split(kv, 2, axis=-2)
            if rope:
                ck, cv = rope_2d(ck, grid_shape, P), rope_2d(cv, grid_shape, P)
            ks.append(ck)
            vs.append(cv)
    else:
        hd_t = strat_type_dim // nh
        hd_v = (H - strat_type_dim) // nh
        for i in range(cfg.num_layers):
            ca = core_p[f'block_{i}']['cross_attn']
            ck = (cells_norm @ ca['cell_k_proj']['kernel'].astype(cdt)).reshape(B, P, nh, hd_t)
            cvt = (cells_norm @ ca['cell_vt_proj']['kernel'].astype(cdt)).reshape(B, P, nh, hd_t)
            cvv = (cells_norm @ ca['cell_vv_proj']['kernel'].astype(cdt)).reshape(B, P, nh, hd_v)
            if rope:
                ck = rope_2d(ck, grid_shape, P)
                cvt = rope_2d(cvt, grid_shape, P)
                cvv = rope_2d(cvv, grid_shape, P)
            cv = jnp.concatenate([cvt, cvv], axis=-1)
            ks.append(ck)
            vs.append(cv)
    return jnp.stack(ks, axis=0), jnp.stack(vs, axis=0)


def reg_mem_step(
    core_p, x_reg, reg_init, cell_k, cell_v, cell_mask, mem_k, mem_v, mem_valid, cfg: FPRMConfig,
    return_attn: bool = False, strat_type_dim: int = 0, strat_v2t: bool = True,
    state_gate: bool = False, return_gate: bool = False,
    moe_num_experts: int = 0, return_moe: bool = False,
    mlp_masks=None,
):
    """One recurrent step over N registers attending to themselves and cross-attending to [cells, mem].

    x_reg: [B, N, H] (fp32); reg_init: [B, N, H] (fp32);
    cell_k: [L, B, P, nh, key_hd] (cdt); cell_v: [L, B, P, nh, hd] (cdt); cell_mask: optional [B, P] bool;
    mem_k: [L, B, S, nh, key_hd] (cdt); mem_v: [L, B, S, nh, hd] (cdt); mem_valid: [S] bool.
    Returns (x_next [B, N, H] fp32, (yk_stack, yv_stack)),
    or (..., (sa_probs [L, B, nh, N, N], ca_probs [L, B, nh, N, P+S])) when return_attn=True.
    """
    B, N, H = x_reg.shape
    nh = cfg.num_heads
    hd = H // nh
    P = cell_k.shape[2]
    S = mem_k.shape[2]

    a1, b1, a2, b2 = _reg_residual_scales(core_p, cfg)
    mixed = a2 * x_reg + b2 * reg_init if cfg.residual_scaling else x_reg
    h, a1, b1 = _mixed_precision_input(mixed, a1, b1, cfg)

    self_mask = jnp.ones((1, 1, 1, N), bool)
    if cell_mask is not None:
        key_valid = jnp.concatenate([cell_mask, jnp.broadcast_to(mem_valid[None, :], (B, S))], axis=1)
        cross_key_mask = key_valid[:, None, None, :]  # [B, 1, 1, P + S]
    else:
        cross_key_mask = jnp.concatenate([jnp.ones((P,), bool), mem_valid])[None, None, None, :]  # [1, 1, 1, P + S]

    yk_list, yv_list = [], []
    sa_list, ca_list = [], []
    gate_list = []
    moe_disp_list, moe_comb_list, moe_frac_list = [], [], []

    if strat_type_dim == 0:
        scale = 1.0 / (math.sqrt(hd) * cfg.softmax_temp)
        for i in range(cfg.num_layers):
            p = core_p[f'block_{i}']

            # 1. Self-Attention over N registers
            sa = p['self_attn']
            u_sa = rms_norm(h, cfg.rms_norm_eps)
            q, k, v = _qkv(sa, u_sa, cfg)  # [B, N, nh, hd]
            sa_logits = (jnp.einsum('bqhd,bkhd->bhqk', q, k) * scale).astype(jnp.float32)
            if cfg.ssmax:
                sa_logits = sa_logits * ssmax_scale(sa['ssmax_s'], self_mask)
            sa_probs = jax.nn.softmax(sa_logits, axis=-1).astype(h.dtype)
            if return_attn:
                sa_list.append(sa_probs.astype(jnp.float32))
            sa_out = jnp.einsum('bhqk,bkhd->bqhd', sa_probs, v)
            if cfg.xsa:
                sa_out = exclusive_self_attention(sa_out, v)
            sa_out = sa_out.reshape(B, N, H) @ sa['o_proj']['kernel'].astype(h.dtype)
            if state_gate:
                g_sa = _scalar_gate(u_sa, p['sa_gate_w'], p['sa_gate_b'])
                h = (1.0 - g_sa) * h + g_sa * sa_out
                if return_gate:
                    gate_list.append(jnp.mean(g_sa.astype(jnp.float32), axis=(1, 2)))
            else:
                h = a1 * h + b1 * sa_out

            # 2. Cross-Attention: queries = registers, keys/values = [static cells, compute KV cache]
            ca = p['cross_attn']
            u_ca = rms_norm(h, cfg.rms_norm_eps)
            cq = (u_ca.astype(h.dtype) @ ca['q_proj']['kernel'].astype(h.dtype)).reshape(B, N, nh, hd)
            all_k = jnp.concatenate([cell_k[i], mem_k[i]], axis=1)  # [B, P + S, nh, hd]
            all_v = jnp.concatenate([cell_v[i], mem_v[i]], axis=1)  # [B, P + S, nh, hd]
            ca_logits = (jnp.einsum('bqhd,bkhd->bhqk', cq, all_k) * scale).astype(jnp.float32)
            if cfg.ssmax:
                ca_logits = ca_logits * ssmax_scale(ca['ssmax_s'], cross_key_mask)
            ca_logits = jnp.where(cross_key_mask, ca_logits, -jnp.inf)
            ca_probs = jax.nn.softmax(ca_logits, axis=-1).astype(h.dtype)
            if return_attn:
                ca_list.append(ca_probs.astype(jnp.float32))
            ca_out = jnp.einsum('bhqk,bkhd->bqhd', ca_probs, all_v)
            ca_out = ca_out.reshape(B, N, H) @ ca['o_proj']['kernel'].astype(h.dtype)
            if state_gate:
                g_ca = _scalar_gate(u_ca, p['ca_gate_w'], p['ca_gate_b'])
                h = (1.0 - g_ca) * h + g_ca * ca_out
                if return_gate:
                    gate_list.append(jnp.mean(g_ca.astype(jnp.float32), axis=(1, 2)))
            else:
                h = a1 * h + b1 * ca_out

            # 3. GELU MLP (or Puigcerver Soft MoE + shared expert) over N registers
            u_mlp = rms_norm(h, cfg.rms_norm_eps)
            if moe_num_experts > 0:
                mlp_out, m_disp, m_comb, m_frac = _soft_moe_mlp(p['mlp'], u_mlp)
                if return_moe:
                    moe_disp_list.append(m_disp)
                    moe_comb_list.append(m_comb)
                    moe_frac_list.append(m_frac)
            else:
                mlp_out = _mlp(p['mlp'], u_mlp, cfg, mlp_mask=None if mlp_masks is None else mlp_masks[i])
            if state_gate:
                g_mlp = _scalar_gate(u_mlp, p['mlp_gate_w'], p['mlp_gate_b'])
                h = (1.0 - g_mlp) * h + g_mlp * mlp_out
                if return_gate:
                    gate_list.append(jnp.mean(g_mlp.astype(jnp.float32), axis=(1, 2)))
            else:
                h = a1 * h + b1 * mlp_out

            # 4. Dedicated KV write projection for compute tokens y^(c)_{1:N}
            w_kv = p['write_kv']['kernel'].astype(h.dtype)
            y_kv = (rms_norm(h, cfg.rms_norm_eps).astype(h.dtype) @ w_kv).reshape(B, N, 2 * nh, hd)
            yk, yv = jnp.split(y_kv, 2, axis=-2)
            yk_list.append(yk)
            yv_list.append(yv)
    else:
        d_T = strat_type_dim
        d_V = H - d_T
        hd_t = d_T // nh
        hd_v = d_V // nh
        scale_t = 1.0 / (math.sqrt(hd_t) * cfg.softmax_temp)
        a1_t, a1_v = _split_scale(a1, d_T)
        b1_t, b1_v = _split_scale(b1, d_T)
        h_t, h_v = h[..., :d_T], h[..., d_T:]
        cdt = h.dtype

        for i in range(cfg.num_layers):
            p = core_p[f'block_{i}']

            # 1. Stratified Self-Attention: Q, K strictly from h_T; V split into (v_T, v_V)
            sa = p['self_attn']
            nt = rms_norm(h_t, cfg.rms_norm_eps).astype(cdt)
            nv = rms_norm(h_v, cfg.rms_norm_eps).astype(cdt)
            qkv_t = (nt @ sa['qkv_t_proj']['kernel'].astype(cdt)).reshape(B, N, 3 * nh, hd_t)
            q, k, v_t = jnp.split(qkv_t, 3, axis=-2)
            v_v = (nv @ sa['v_v_proj']['kernel'].astype(cdt)).reshape(B, N, nh, hd_v)

            sa_logits = (jnp.einsum('bqhd,bkhd->bhqk', q, k) * scale_t).astype(jnp.float32)
            if cfg.ssmax:
                sa_logits = sa_logits * ssmax_scale(sa['ssmax_s'], self_mask)
            sa_probs = jax.nn.softmax(sa_logits, axis=-1).astype(cdt)
            if return_attn:
                sa_list.append(sa_probs.astype(jnp.float32))
            sa_out_t = jnp.einsum('bhqk,bkhd->bqhd', sa_probs, v_t)
            sa_out_v = jnp.einsum('bhqk,bkhd->bqhd', sa_probs, v_v)
            if cfg.xsa:
                sa_out_t = exclusive_self_attention(sa_out_t, v_t)
                sa_out_v = exclusive_self_attention(sa_out_v, v_v)
            sa_o_t = sa_out_t.reshape(B, N, d_T) @ sa['o_t_proj']['kernel'].astype(cdt)
            sa_o_v = sa_out_v.reshape(B, N, d_V) @ sa['o_v_proj']['kernel'].astype(cdt)
            if state_gate:
                g_sa = _scalar_gate(jnp.concatenate([nt, nv], axis=-1), p['sa_gate_w'], p['sa_gate_b'])
                h_t = (1.0 - g_sa) * h_t + g_sa * sa_o_t
                h_v = (1.0 - g_sa) * h_v + g_sa * sa_o_v
                if return_gate:
                    gate_list.append(jnp.mean(g_sa.astype(jnp.float32), axis=(1, 2)))
            else:
                h_t = a1_t * h_t + b1_t * sa_o_t
                h_v = a1_v * h_v + b1_v * sa_o_v

            # 2. Stratified Cross-Attention: queries strictly from h_T; values split across [hd_t, hd_v]
            ca = p['cross_attn']
            nt = rms_norm(h_t, cfg.rms_norm_eps).astype(cdt)
            nv_ca = rms_norm(h_v, cfg.rms_norm_eps).astype(cdt) if state_gate else None
            cq = (nt @ ca['q_proj']['kernel'].astype(cdt)).reshape(B, N, nh, hd_t)
            all_k = jnp.concatenate([cell_k[i], mem_k[i]], axis=1)  # [B, P + S, nh, hd_t]
            all_v = jnp.concatenate([cell_v[i], mem_v[i]], axis=1)  # [B, P + S, nh, hd_t + hd_v]
            ca_logits = (jnp.einsum('bqhd,bkhd->bhqk', cq, all_k) * scale_t).astype(jnp.float32)
            if cfg.ssmax:
                ca_logits = ca_logits * ssmax_scale(ca['ssmax_s'], cross_key_mask)
            ca_logits = jnp.where(cross_key_mask, ca_logits, -jnp.inf)
            ca_probs = jax.nn.softmax(ca_logits, axis=-1).astype(cdt)
            if return_attn:
                ca_list.append(ca_probs.astype(jnp.float32))
            ca_out = jnp.einsum('bhqk,bkhd->bqhd', ca_probs, all_v)
            ca_out_t = ca_out[..., :hd_t].reshape(B, N, d_T) @ ca['o_t_proj']['kernel'].astype(cdt)
            ca_out_v = ca_out[..., hd_t:].reshape(B, N, d_V) @ ca['o_v_proj']['kernel'].astype(cdt)
            if state_gate:
                g_ca = _scalar_gate(jnp.concatenate([nt, nv_ca], axis=-1), p['ca_gate_w'], p['ca_gate_b'])
                h_t = (1.0 - g_ca) * h_t + g_ca * ca_out_t
                h_v = (1.0 - g_ca) * h_v + g_ca * ca_out_v
                if return_gate:
                    gate_list.append(jnp.mean(g_ca.astype(jnp.float32), axis=(1, 2)))
            else:
                h_t = a1_t * h_t + b1_t * ca_out_t
                h_v = a1_v * h_v + b1_v * ca_out_v

            # 3. Stratified MLP (dense or Type-routed Puigcerver Soft MoE + shared STRAT expert)
            mp = p['mlp']
            nt = rms_norm(h_t, cfg.rms_norm_eps).astype(cdt)
            nv = rms_norm(h_v, cfg.rms_norm_eps).astype(cdt)
            if moe_num_experts > 0:
                mlp_t, mlp_v, m_disp, m_comb, m_frac = _strat_soft_moe_mlp(mp, nt, nv, strat_v2t)
                if return_moe:
                    moe_disp_list.append(m_disp)
                    moe_comb_list.append(m_comb)
                    moe_frac_list.append(m_frac)
            else:
                if strat_v2t:
                    v_sum = jnp.tanh(nv @ mp['v2t_proj']['kernel'].astype(cdt))
                    t_in = jnp.concatenate([nt, v_sum], axis=-1)
                else:
                    t_in = nt
                t_hidden = jax.nn.gelu(t_in @ mp['t_up_proj']['kernel'].astype(cdt))
                if mlp_masks is not None:
                    t_hidden = t_hidden * mlp_masks[0][i].astype(cdt)
                mlp_t = t_hidden @ mp['t_down_proj']['kernel'].astype(cdt)
                gate_logits = nt @ mp['v_gate_proj']['kernel'].astype(cdt) + mp['v_gate_proj']['bias'].astype(cdt)
                gate = jax.nn.sigmoid(gate_logits.astype(jnp.float32)).astype(cdt)
                val_h = nv @ mp['v_val_proj']['kernel'].astype(cdt)
                v_hidden = gate * val_h
                if mlp_masks is not None:
                    v_hidden = v_hidden * mlp_masks[1][i].astype(cdt)
                mlp_v = v_hidden @ mp['v_down_proj']['kernel'].astype(cdt)
            if state_gate:
                g_mlp = _scalar_gate(jnp.concatenate([nt, nv], axis=-1), p['mlp_gate_w'], p['mlp_gate_b'])
                h_t = (1.0 - g_mlp) * h_t + g_mlp * mlp_t
                h_v = (1.0 - g_mlp) * h_v + g_mlp * mlp_v
                if return_gate:
                    gate_list.append(jnp.mean(g_mlp.astype(jnp.float32), axis=(1, 2)))
            else:
                h_t = a1_t * h_t + b1_t * mlp_t
                h_v = a1_v * h_v + b1_v * mlp_v

            # 4. Stratified KV write head: keys yk strictly from h_T; values yv = [yv_T, yv_V]
            nt = rms_norm(h_t, cfg.rms_norm_eps).astype(cdt)
            nv = rms_norm(h_v, cfg.rms_norm_eps).astype(cdt)
            y_kt = (nt @ p['write_kt_proj']['kernel'].astype(cdt)).reshape(B, N, 2 * nh, hd_t)
            yk, yv_t = jnp.split(y_kt, 2, axis=-2)
            yv_v = (nv @ p['write_vv_proj']['kernel'].astype(cdt)).reshape(B, N, nh, hd_v)
            yv = jnp.concatenate([yv_t, yv_v], axis=-1)
            yk_list.append(yk)
            yv_list.append(yv)

        h = jnp.concatenate([h_t, h_v], axis=-1)

    kv_out = (jnp.stack(yk_list, axis=0), jnp.stack(yv_list, axis=0))
    gate_mean = jnp.mean(jnp.stack(gate_list, axis=0), axis=0) if (return_gate and gate_list) else jnp.zeros((B,), jnp.float32)
    if return_attn:
        return h.astype(x_reg.dtype), kv_out, (jnp.stack(sa_list, axis=0), jnp.stack(ca_list, axis=0))
    if return_moe:
        if moe_disp_list:
            moe_stats = (
                jnp.mean(jnp.stack(moe_disp_list, axis=0)),
                jnp.mean(jnp.stack(moe_comb_list, axis=0)),
                jnp.mean(jnp.stack(moe_frac_list, axis=0), axis=0),
            )
        else:
            moe_stats = (jnp.zeros((), jnp.float32), jnp.zeros((), jnp.float32), jnp.zeros((max(moe_num_experts, 1),), jnp.float32))
        if return_gate:
            return h.astype(x_reg.dtype), kv_out, gate_mean, moe_stats
        return h.astype(x_reg.dtype), kv_out, moe_stats
    if return_gate:
        return h.astype(x_reg.dtype), kv_out, gate_mean
    return h.astype(x_reg.dtype), kv_out


# ---------------------------------------------------------------------------
# Full Actor-Critic Module (drop-in counterpart to FPRMMemHaltActorValue)
# ---------------------------------------------------------------------------

class RegMemHaltActorValue(nn.Module):
    """Register-memory looped actor with uniform or learned SQL/SAC/PG halting,
    and an independent fixed-budget FPRMThinker critic."""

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
    halt_elliptical_beta: float = 0.0  # >0: EMA LinUCB elliptical bonus beta * sqrt(phi^T C_k^{-1} phi) on rollout SQL halting policy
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
    reg_norm: bool = False         # apply rms_norm to carried registers x^(c+1) at the end of each pass
    reg_cell_conv: bool = False    # add residual 3x3 SAME Conv + GELU on masked cell grid before encode_cell_kv
    reg_state_gate: bool = False   # per-token scalar convex gate g(h) = sigmoid(u.w + b) on SA/CA/MLP residuals
    moe_num_experts: int = 0       # >0: Puigcerver Soft MoE (E routed experts + 1 always-active shared expert)
    moe_slots_per_expert: int = 1  # Soft MoE: number of input/output slots per expert (total slots = E * P_s)
    strat_type_dim: int = 0        # STRAT Type-subspace width d_T (0 = standard unstratified; 0 < d_T < d_model)
    strat_v2t: bool = True         # STRAT: allow bounded tanh(V -> T) summary into the Type MLP
    state_dropout_rate: float = 0.0  # >0: deterministic state-hashed MLP hidden dropout mask (fixed across passes for each state)
    tokenizer: str = 'cell'
    tokenizer_conv_features: int = 64

    def setup(self):
        assert self.action_head == 'readout', f"reg_mem supports action_head='readout', got {self.action_head!r}"
        assert 0.0 <= self.state_dropout_rate < 1.0, f"state_dropout_rate must be in [0, 1), got {self.state_dropout_rate}"
        assert self.state_dropout_rate == 0.0 or self.moe_num_experts == 0, \
            "state_dropout_rate > 0 currently supports dense MLP only (moe_num_experts=0)"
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
        _check_strat_dims(self.config, self.strat_type_dim, self.cell_rope)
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

        # Learned initial register tokens x^(0)_{1:N} (randomly initialized).
        self.reg_init = self.param('reg_init', nn.initializers.normal(stddev=0.02), (self.num_registers, H))

        if self.null_mem_token:
            key_hd = (self.strat_type_dim if self.strat_type_dim > 0 else H) // self.config.num_heads
            self.null_k = self.param(
                'null_k',
                nn.initializers.normal(stddev=0.02),
                (self.config.num_layers, self.config.num_heads, key_hd),
            )

        self.core = RegMemCore(
            core_config(self.config, self.tokenizer),
            strat_type_dim=self.strat_type_dim,
            strat_v2t=self.strat_v2t,
            state_gate=self.reg_state_gate,
            moe_num_experts=self.moe_num_experts,
            moe_slots_per_expert=self.moe_slots_per_expert,
        )
        self.actor_head = nn.Dense(self.output_dim_1, bias_init=nn.initializers.zeros)

        # Independent fixed-budget plain-FPRM critic (identical to FPRMMemHaltActorValue).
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
        offset = 1 if self.null_mem_token else 0
        S = T * N + offset  # in-bounds for dynamic_update_slice on every c in 0..T-1
        sigmoid_head = self.halting and self.halt_criterion in ('sigmoid', 'kl_sigmoid', 'l2_sigmoid')
        latent_thresh_head = self.halting and self.halt_criterion in ('kl_sigmoid', 'l2_sigmoid')

        cell_mask = None
        if self.tokenizer == 'cell':
            cell_feats = tokenize(x_flat, self.m, self.n, self.obs_channels)
            cells = self.cell_projection(cell_feats)
            if self.has_cell_mask:
                assert self.obs_channels > 0, 'has_cell_mask requires obs_channels > 0'
                cell_mask = tokenize(raw_x_flat, self.m, self.n, self.obs_channels)[..., -1] > 0.5  # [B, P]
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
            self.core(jnp.zeros((1, N, H), cells.dtype), cells[:1])
            self.actor_head(jnp.zeros((1, H)))
            if sigmoid_head:
                if not self.halt_q_policy:
                    self.halt_linear(jnp.zeros((1, H)))
                if self.halt_q_head:
                    if self.halt_q_mlp:
                        self.halt_q_hidden(jnp.zeros((1, H)))
                    self.halt_q_linear(jnp.zeros((1, H)))
                    if self.halt_double_q:
                        if self.halt_q_mlp:
                            self.halt_q_hidden_2(jnp.zeros((1, H)))
                        self.halt_q_linear_2(jnp.zeros((1, H)))

        params = self.variables['params']
        core_p, actor_p = params['core'], params['actor_head']

        # Pre-loop: project static cell tokens into per-layer K/V cache once.
        cell_k, cell_v = encode_cell_kv(
            core_p, cells, grid_shape, cfg, rope=self.cell_rope, strat_type_dim=self.strat_type_dim,
        )

        # Preallocate per-layer compute KV cache.
        key_hd = (self.strat_type_dim if self.strat_type_dim > 0 else H) // cfg.num_heads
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
        logits_init = jnp.zeros((B, self.output_dim_1), cells.dtype)
        reg_mask = jnp.ones((B, N), bool)
        if self.state_dropout_rate > 0.0 and self.strat_type_dim > 0:
            d_T = self.strat_type_dim
            d_V = H - d_T
            inter_t = round_up_to_multiple(round(cfg.expansion * d_T), cfg.mlp_round_to)
            inter_v = round_up_to_multiple(round(cfg.expansion * d_V), cfg.mlp_round_to)
            mlp_masks = (
                make_state_dropout_masks(raw_x_flat, cfg, self.state_dropout_rate, cell_mask=cell_mask, obs_channels=self.obs_channels, width=inter_t, seed_offset=0),
                make_state_dropout_masks(raw_x_flat, cfg, self.state_dropout_rate, cell_mask=cell_mask, obs_channels=self.obs_channels, width=inter_v, seed_offset=1000),
            )
        else:
            mlp_masks = make_state_dropout_masks(raw_x_flat, cfg, self.state_dropout_rate, cell_mask=cell_mask, obs_channels=self.obs_channels)

        def gate_trunk_grad(v):
            if not self.halt_head_grad or self.halt_head_grad_scale == 0.0:
                return jax.lax.stop_gradient(v)
            if self.halt_head_grad_scale == 1.0:
                return v
            sg_v = jax.lax.stop_gradient(v)
            return sg_v + self.halt_head_grad_scale * (v - sg_v)

        def halt_head(h, finite):
            p = self.variables['params']['halt_linear']
            logit = (gate_trunk_grad(_strat_rms_norm(h, self.strat_type_dim, cfg.rms_norm_eps).astype(jnp.float32)) @ p['kernel'] + p['bias'])[:, 0]
            return jnp.where(finite[:, None], jnp.stack([logit, jnp.zeros_like(logit)], axis=-1), 0.0)

        def body(carry, i):
            x_reg, logits_prev, nonfinite, (mem_k, mem_v) = carry
            mem_valid = jnp.arange(S) < (offset + i * N)
            x_next, (yk, yv), gate_mean, moe_stats = reg_mem_step(
                core_p, x_reg, reg0, cell_k, cell_v, cell_mask, mem_k, mem_v, mem_valid, cfg,
                strat_type_dim=self.strat_type_dim, strat_v2t=self.strat_v2t,
                state_gate=self.reg_state_gate, return_gate=True,
                moe_num_experts=self.moe_num_experts, return_moe=True,
                mlp_masks=mlp_masks,
            )
            # Write y^(c)_{1:N} K/V into slots [offset + i*N : offset + (i+1)*N]
            write_start = offset + i * N
            mem_k = jax.lax.dynamic_update_slice(mem_k, yk, (0, 0, write_start, 0, 0))
            mem_v = jax.lax.dynamic_update_slice(mem_v, yv, (0, 0, write_start, 0, 0))

            h_readout = x_next[:, 0]  # x^(c+1)_1
            logits = _strat_rms_norm(h_readout, self.strat_type_dim, cfg.rms_norm_eps) @ actor_p['kernel'] + actor_p['bias']
            finite = jnp.all(jnp.isfinite(logits), axis=-1) & jnp.all(jnp.isfinite(x_next), axis=(-2, -1))
            x_next = jnp.where(finite[:, None, None], x_next, x_reg)
            if self.reg_norm:
                x_next = _strat_rms_norm(x_next, self.strat_type_dim, cfg.rms_norm_eps)
            logits = jnp.where(finite[:, None], logits, logits_prev)
            h_prev = x_reg[:, 0]
            h_new = x_next[:, 0]

            latent_res, _, _ = compute_residuals(x_reg, x_next, reg_mask, cfg.eps)
            dh = _strat_rms_norm(h_new, self.strat_type_dim, cfg.rms_norm_eps) - _strat_rms_norm(h_prev, self.strat_type_dim, cfg.rms_norm_eps)
            l2 = jnp.linalg.norm(jax.lax.stop_gradient(dh).astype(jnp.float32), axis=-1)
            logits_k = (
                halt_head(h_new, finite)
                if (sigmoid_head and not latent_thresh_head and not self.halt_q_policy)
                else jnp.zeros((B, 1), jnp.float32)
            )
            nonfinite = nonfinite | ~finite
            carry = (x_next, logits, nonfinite, (mem_k, mem_v))
            return carry, (logits, logits_k, l2, nonfinite, latent_res, h_new, gate_mean, moe_stats)

        if self.remat:
            body = jax.checkpoint(body, prevent_cse=False)
        init = (reg0, logits_init, jnp.zeros((B,), bool), memory)
        _, (logits_t, head_t, l2_t, nonfinite_t, latent_res_t, readout_latent_t, gate_mean_t, moe_stats_t) = jax.lax.scan(body, init, jnp.arange(T))
        if self.reg_state_gate:
            self.sow('intermediates', 'state_gate_t', gate_mean_t)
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
            h_in = gate_trunk_grad(_strat_rms_norm(readout_latent_t, self.strat_type_dim, cfg.rms_norm_eps).astype(jnp.float32))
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
            q_in = gate_trunk_grad(_strat_rms_norm(readout_latent_t, self.strat_type_dim, cfg.rms_norm_eps).astype(jnp.float32))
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
