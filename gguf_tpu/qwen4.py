"""Qwen4-MoE (GGUF `general.architecture` = "qwen4exp"), mirroring llama.cpp src/models/qwen4exp.cpp.

What is different from the other architectures in this library:
  * hyper-connections: the residual is `hc` parallel streams (B, T, hc*n_embd). Every attention / MLP block
    reads a gated mean of the streams (build_hc_mix) and writes back into each stream with its own
    weight 2*sigmoid(.) (build_hc_combine). The final mixer replaces the output norm.
  * Gated DeltaNet layers (3 of 4) as in Qwen3.5 but with a sigmoid output gate; full attention layers
    with a sigmoid output gate and q/k norms.
  * every MLP is a routed MoE (softmax top-k) plus a shared expert scaled by sigmoid(h . ffn_gate_inp_shexp).
  * PLE: one layer adds a hashed n-gram embedding, gated per stream and mixed with a dilated causal conv.

Limits: QSA sparse attention (indexer top-k over pooled key blocks) is run as DENSE causal attention. That
is exact while the sequence fits inside the indexer budget (`attention.indexer.top_k` tokens), so the context
length is clamped to the budget and longer inputs are refused. The MTP head and the vision tower are not run.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp

from .meta import HParams
from .quant import mm, mm_rows_t, take_rows
from .spec import GATE_SOFTMAX, LayerCfg, ModelSpec, RopeCfg, _attn_scale, _base, _rope_globals


@dataclass(frozen=True)
class Q4Spec:
    hc: int
    hc_lr: int
    budget: int                   # indexer top-k: dense attention is exact up to this many tokens
    ple_layer: int = -1           # layer that injects the n-gram embedding (-1: none)
    ngram: int = 0
    heads_per_ngram: int = 0
    conv_k: int = 0
    eos: int = 0
    mult: tuple = ()
    offsets: tuple = ()
    vocab_sizes: tuple = ()
    row_dim: int = 0


def build_qwen4exp(hp: HParams, meta, names):
    n, n_embd, heads, kvs, d_k, d_v, common = _base(hp, meta, names)
    n_rot = int(hp.get("rope.dimension_count", d_k))
    sections = hp.get("rope.dimension_sections") or []
    sections = tuple(int(x) for x in (list(sections) + [0, 0, 0, 0])[:4])
    rope = replace(_rope_globals(hp, n_rot, "neox"), imrope=sections if any(sections) else ())
    recr = hp.get("attention.recurrent_layers")
    if isinstance(recr, list) and recr:
        is_recr = [bool(x) for x in recr[:n]]
    else:
        interval = int(hp.get("full_attention_interval", 4) or 4)
        is_recr = [(i + 1) % interval != 0 for i in range(n)]
    hv = int(hp.get("ssm.time_step_rank"))
    d_state = int(hp.get("ssm.state_size"))
    gdn = dict(gdn_hk=int(hp.get("ssm.group_count")), gdn_hv=hv, gdn_dk=d_state,
               gdn_dv=int(hp.get("ssm.inner_size")) // hv, gdn_conv=int(hp.get("ssm.conv_kernel")))
    hc = int(hp.get("hyper_connection.count"))
    ple_layers = [int(x) for x in (hp.get("ple.layers") or [])]
    if len(ple_layers) > 1:
        raise NotImplementedError("more than one PLE layer")
    ple_layer = ple_layers[0] if ple_layers else -1
    n_exp = int(hp.get("expert_count", 0) or 0)
    ctx = int(common["context_length"])
    budget = int(hp.get("attention.indexer.top_k"))
    common = dict(common, context_length=min(ctx, budget))          # dense attention is exact only inside the budget
    moe = dict(ffn="moe", n_expert=n_exp, n_used=int(hp.get("expert_used_count", 0) or 0), gating=GATE_SOFTMAX,
               norm_w=True, w_scale=float(hp.get("expert_weights_scale", 0.0) or 0.0))
    layers = []
    for i in range(n):
        if is_recr[i]:
            layers.append(LayerCfg(n_head=heads[i], n_kv=kvs[i], d_k=d_k, d_v=d_v, rope=RopeCfg(n_rot=0, kind="none"),
                                   attn_scale=1.0, kind="gdn", hc=hc, ple4=(i == ple_layer), **gdn, **moe))
        else:
            layers.append(LayerCfg(n_head=heads[i], n_kv=kvs[i], d_k=d_k, d_v=d_v, rope=rope, attn_scale=_attn_scale(hp, d_k),
                                   q_gate=True, hc=hc, ple4=(i == ple_layer), **moe))
    q4 = Q4Spec(hc=hc, hc_lr=int(hp.get("hyper_connection.low_rank")), budget=budget, ple_layer=ple_layer)
    if ple_layer >= 0:
        q4 = replace(q4, ngram=int(hp.get("ple.ngram_size")), heads_per_ngram=int(hp.get("ple.heads_per_ngram")),
                     conv_k=int(hp.get("ple.conv_kernel")), eos=int(hp.get("ple.eos_token_id")),
                     mult=tuple(int(x) for x in hp.get("ple.layer_multipliers")),
                     offsets=tuple(int(x) for x in hp.get("ple.head_offsets")),
                     vocab_sizes=tuple(int(x) for x in hp.get("ple.head_vocab_sizes")),
                     row_dim=int(hp.get("embedding_length_per_layer_input")))
    return ModelSpec(layers=tuple(layers), q4=q4, **common)


# ------------------------------------------------------------------ pieces
def _rms(x, w, eps):
    xf = x.astype(jnp.float32)
    xf = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return xf if w is None else xf * w.astype(jnp.float32)


def _gnorm(x, w, eps, hc, E):
    """Grouped RMSNorm over one stream at a time; w (hc, E) already holds the final gammas. -> (..., hc, E) float32."""
    xf = x.astype(jnp.float32).reshape(*x.shape[:-1], hc, E)
    return _rms(xf, w.reshape(hc, E), eps)


def hc_mix(x, wn, down, up, inject, down_inject, hc_lr, spec, p):
    """build_hc_mix. x (B,T,hc*E). Returns mixed (B,T,E) and the stream weights (B,T,hc) (None for the head mixer)."""
    hc, E, dt = spec.q4.hc, spec.n_embd, x.dtype
    xn = _gnorm(x, p[wn], spec.eps, hc, E)
    xin = xn.reshape(*x.shape).astype(dt)
    inj = None
    if down_inject is not None and down_inject in p:
        li = mm(xin, p[down_inject]).astype(jnp.float32)
        lo, inj = li[..., :hc_lr], li[..., hc_lr:]
    else:
        lo = mm(xin, p[down]).astype(jnp.float32)
        if inject is not None:
            inj = mm(xin, p[inject]).astype(jnp.float32)
    lo = jax.nn.silu(lo / hc)
    gate = mm(lo.astype(dt), p[up]).astype(jnp.float32).reshape(*x.shape[:-1], hc, E)
    mixed = jnp.mean(xn * jax.nn.sigmoid(gate), axis=-2)
    if inj is not None:
        inj = 2.0 * jax.nn.sigmoid(inj / hc)
    return mixed.astype(dt), inj


def hc_combine(res, block_out, inj, spec):
    """build_hc_combine: every stream adds the block output scaled by its own weight."""
    hc, E = spec.q4.hc, spec.n_embd
    r = res.astype(jnp.float32).reshape(*res.shape[:-1], hc, E)
    add = block_out.astype(jnp.float32)[..., None, :] * inj[..., :, None]
    return (r + add).reshape(res.shape).astype(res.dtype)


# ------------------------------------------------------------------ PLE (n-gram hash embedding)
def ple_rows(tokens, tok_hist, q4: Q4Spec):
    """Row indices (B,T,heads) of the n-gram table, exactly the Hugging Face hash. tok_hist (B, ngram-1) previous ids."""
    ctx = jax.enable_x64(True) if hasattr(jax, "enable_x64") else __import__("jax.experimental", fromlist=["enable_x64"]).enable_x64()
    with ctx:
        hist = jnp.concatenate([tok_hist.astype(jnp.int64), tokens.astype(jnp.int64)], axis=1)      # (B, n-1+T)
        Bn, S = hist.shape
        eos = q4.eos
        pos = jnp.arange(S, dtype=jnp.int64)
        eos_pos = jnp.where(hist == eos, pos, -1)
        prev_inc = jax.lax.cummax(eos_pos, axis=1)
        prev_eos = jnp.concatenate([jnp.full((Bn, 1), -1, jnp.int64), prev_inc[:, :-1]], axis=1)
        seg_start = prev_eos + 1
        in_seg = pos[None, :] - seg_start

        def shifted(shift):
            if shift == 0:
                return hist
            src = pos - shift
            g = jnp.take_along_axis(hist, jnp.broadcast_to(jnp.maximum(src, 0)[None, :], (Bn, S)), axis=1)
            valid = (in_seg >= shift) & (src[None, :] >= 0)
            return jnp.where(valid, g, eos)

        sh = [shifted(s) for s in range(q4.ngram)]
        mult = [jnp.int64(m) for m in q4.mult]
        blocks = []
        for ngram in range(2, q4.ngram + 1):
            a = (ngram - 2) * q4.heads_per_ngram
            b = a + q4.heads_per_ngram
            mixed = sh[0] * mult[0]
            for k in range(1, ngram):
                mixed = jnp.bitwise_xor(mixed, sh[k] * mult[k])
            vs = jnp.asarray(q4.vocab_sizes[a:b], jnp.int64)
            off = jnp.asarray(q4.offsets[a:b], jnp.int64)
            blocks.append(jnp.remainder(mixed[..., None], vs[None, None, :]) + off[None, None, :])
        rows = jnp.concatenate(blocks, axis=-1)[:, -tokens.shape[1]:]
        return rows.astype(jnp.int32)


HOST_TABLES = {}          # n-gram table kept in host RAM (id(params) is not stable, so one table per process)


def move_ple_to_host(params):
    """The n-gram table is 20-40 GB and is only read a few rows per token: keep it in host RAM, off the accelerator.
    Rows are fetched with a host callback inside the compiled step (GGUF_TPU_PLE_DEVICE=1 keeps it on the device)."""
    import numpy as np
    t = params.get("per_layer_token_embd")
    if t is None or os.environ.get("GGUF_TPU_PLE_DEVICE") == "1":
        return
    HOST_TABLES["ple"] = jax.tree_util.tree_map(np.asarray, t)
    del params["per_layer_token_embd"]
    del t


def _host_rows(rows, row_dim):
    import numpy as np
    t = HOST_TABLES["ple"]

    def fn(r):
        r = np.asarray(r)
        if isinstance(t, dict):
            q, sc = t["q"][r], t["s"][r]
            g = q.shape[-1] // sc.shape[-1]
            return (q.astype(np.float32).reshape(*q.shape[:-1], sc.shape[-1], g) * sc[..., None]).reshape(q.shape)
        return t[r].astype(np.float32)
    return jax.pure_callback(fn, jax.ShapeDtypeStruct((*rows.shape, row_dim), jnp.float32), rows)


def ple_forward(p, params, spec, xh, tokens, ple_cache, valid):
    """Qwen4MoeTextPLELayer.forward. xh (B,T,hc*E) -> addition of the same shape, new PLE cache."""
    q4, hc, E, eps, dt = spec.q4, spec.q4.hc, spec.n_embd, spec.eps, xh.dtype
    B, T, _ = xh.shape
    rows = ple_rows(tokens, ple_cache["tok"], q4)
    if "per_layer_token_embd" in params:
        emb = take_rows(params["per_layer_token_embd"], rows.reshape(B, -1), jnp.float32).reshape(B, T, -1)
    else:
        emb = _host_rows(rows.reshape(B, -1), q4.row_dim).reshape(B, T, -1)
    if "per_layer_token_embd.scale" in params:
        emb = emb * params["per_layer_token_embd.scale"].astype(jnp.float32).reshape(())
    emb = emb.astype(dt)
    key = _gnorm(mm(emb, p["ple_key"]), p["ple_norm_key"], eps, hc, E)                 # (B,T,hc,E)
    value = mm(emb, p["ple_value"]).astype(jnp.float32)                                # (B,T,E)
    query = _gnorm(xh, p["ple_norm_query"], eps, hc, E)
    gate = jnp.sum(key * query, axis=-1, keepdims=True) / math.sqrt(E)
    gate = jnp.sqrt(jnp.maximum(jnp.abs(gate), 1e-6)) * jnp.sign(gate)
    gv = jax.nn.sigmoid(gate) * value[:, :, None, :]                                    # (B,T,hc,E)
    gvn = _gnorm(gv.reshape(B, T, hc * E), p["ple_norm_conv"], eps, hc, E).reshape(B, T, hc * E)
    gv = gv.reshape(B, T, hc * E)
    if valid is not None:
        gv, gvn = gv * valid[..., None], gvn * valid[..., None]
    C, K, dil = hc * E, q4.conv_k, q4.ngram
    w = p["ple_conv1d"].astype(jnp.float32).reshape(C, K)
    xcat = jnp.concatenate([ple_cache["conv"].astype(jnp.float32), gvn], axis=1)       # (B,(K-1)*dil+T,C)
    conv = sum(xcat[:, j * dil:j * dil + T, :] * w[:, j] for j in range(K))
    out = gv + jax.nn.silu(conv)
    n_hist = (K - 1) * dil
    nv = jnp.full((B,), T, jnp.int32) if valid is None else valid.sum(axis=1).astype(jnp.int32)
    take = lambda a, w: jax.vmap(lambda r, s: jax.lax.dynamic_slice_in_dim(r, s, w, 0))(a, nv)   # last w rows before the padding
    new_conv = take(xcat, n_hist) if n_hist else xcat[:, :0]
    new_tok = take(jnp.concatenate([ple_cache["tok"], tokens], axis=1), q4.ngram - 1)
    return out.astype(dt), {"tok": new_tok.astype(jnp.int32), "conv": new_conv}


# ------------------------------------------------------------------ blocks
def _attn_block(cfg, spec, p, h, kc, vc, start_pos, positions, rope_tabs):
    from .model import apply_rope, attention
    B, T, _ = h.shape
    eps, dt = spec.eps, h.dtype
    H, KV, Dk, Dv = cfg.n_head, cfg.n_kv, cfg.d_k, cfg.d_v
    cos, sin = rope_tabs
    if "attn_qkv" in p:
        qkv = mm(h, p["attn_qkv"])
        qd = H * Dk * 2
        q, k, v = jnp.split(qkv, [qd, qd + KV * Dk], axis=-1)
    else:
        q, k, v = mm(h, p["attn_q"]), mm(h, p["attn_k"]), mm(h, p["attn_v"])
    qg = q.reshape(B, T, H, 2 * Dk)
    q, o_gate = qg[..., :Dk], qg[..., Dk:]
    q = _rms(q, p["attn_q_norm"], eps).astype(dt)
    k = _rms(k.reshape(B, T, KV, Dk), p["attn_k_norm"], eps).astype(dt)
    v = v.reshape(B, T, KV, Dv)
    q = apply_rope(q, cos, sin, cfg.rope)
    k = apply_rope(k, cos, sin, cfg.rope)

    def write(c, new, pos):
        return jax.lax.dynamic_update_slice(c, new.astype(c.dtype), (pos, 0, 0))
    kc = jax.vmap(write)(kc, k, start_pos)
    vc = jax.vmap(write)(vc, v, start_pos)
    o = attention(q, kc, vc, positions, cfg, None)
    o = (o.astype(jnp.float32) * jax.nn.sigmoid(o_gate.astype(jnp.float32))).astype(dt)
    return mm(o.reshape(B, T, H * Dv), p["attn_output"]), kc, vc


def _gdn_block(cfg, spec, p, h, conv_st, ssm_st, valid):
    B, T, _ = h.shape
    eps, dt, f32 = spec.eps, h.dtype, jnp.float32
    Hk, Hv, Dk, Dv, K = cfg.gdn_hk, cfg.gdn_hv, cfg.gdn_dk, cfg.gdn_dv, cfg.gdn_conv
    n_qkv = 2 * Hk * Dk + Hv * Dv
    if "attn_qkv_gate" in p:
        qkvz = mm(h, p["attn_qkv_gate"])
        qkv, z = qkvz[..., :n_qkv], qkvz[..., n_qkv:]
    else:
        qkv, z = mm(h, p["attn_qkv"]), mm(h, p["attn_gate"])
    if "ssm_beta_alpha" in p:
        ba = mm(h, p["ssm_beta_alpha"]).astype(f32)
        beta, alpha = ba[..., :Hv], ba[..., Hv:]
    else:
        beta, alpha = mm(h, p["ssm_beta"]).astype(f32), mm(h, p["ssm_alpha"]).astype(f32)
    beta = jax.nn.sigmoid(beta)
    gate = jax.nn.softplus(alpha + p["ssm_dt.bias"].astype(f32)) * p["ssm_a"].astype(f32)
    xcat = jnp.concatenate([conv_st.astype(f32), qkv.astype(f32)], axis=1)
    w = p["ssm_conv1d"].astype(f32)
    conv = jax.nn.silu(sum(xcat[:, j:j + T, :] * w[:, j] for j in range(K)))
    if valid is None:
        new_conv = xcat[:, T:T + K - 1]
    else:
        n = valid.sum(axis=1).astype(jnp.int32)
        new_conv = jax.vmap(lambda xc, s: jax.lax.dynamic_slice_in_dim(xc, s, K - 1, 0))(xcat, n)
    q = conv[..., :Hk * Dk].reshape(B, T, Hk, Dk)
    k = conv[..., Hk * Dk:2 * Hk * Dk].reshape(B, T, Hk, Dk)
    v = conv[..., 2 * Hk * Dk:].reshape(B, T, Hv, Dv)
    q = q * jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + eps)
    k = k * jax.lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + eps)
    rep = jnp.arange(Hv) % Hk
    q, k = q[:, :, rep], k[:, :, rep]
    scale = 1.0 / math.sqrt(Dv)
    mask = jnp.ones((B, T), bool) if valid is None else valid

    def step(S, xs):
        qt, kt, vt, gt, bt, mt = xs
        Sd = S * jnp.exp(gt)[:, :, None, None]
        pred = jnp.sum(Sd * kt[..., :, None], axis=-2)
        delta = (vt - pred) * bt[..., None]
        Sn = Sd + kt[..., :, None] * delta[..., None, :]
        o = jnp.sum(Sn * qt[..., :, None], axis=-2) * scale
        return jnp.where(mt[:, None, None, None], Sn, S), o

    tm = lambda a: jnp.moveaxis(a, 1, 0)
    S_out, o = jax.lax.scan(step, ssm_st.astype(f32), (tm(q), tm(k), tm(v), tm(gate), tm(beta), tm(mask)))
    o = jnp.moveaxis(o, 0, 1)
    o = _rms(o, p["ssm_norm"], eps) * jax.nn.sigmoid(z.astype(f32).reshape(B, T, Hv, Dv))      # sigmoid gate (Qwen3.5: silu)
    return mm(o.reshape(B, T, Hv * Dv).astype(dt), p["ssm_out"]), new_conv, S_out


def _moe_block(cfg, spec, p, h):
    from .model import dense_ffn, moe_ffn
    f = moe_ffn(h, p, cfg)
    sh = dense_ffn(h, p, "silu", "_shexp")
    g = jax.nn.sigmoid(h.astype(jnp.float32) @ p["ffn_gate_inp_shexp"].astype(jnp.float32).reshape(-1, 1))   # (B,T,1)
    return f + (sh.astype(jnp.float32) * g).astype(h.dtype)


def layer_q4(cfg, spec, p, xh, kc, vc, conv, ssm, start_pos, positions, rope_tabs, valid, params, tokens, ple_cache):
    """One decoder layer on the hc-wide residual xh (B,T,hc*E)."""
    lr = spec.q4.hc_lr
    if cfg.ple4:
        add, ple_cache = ple_forward(p, params, spec, xh, tokens, ple_cache, valid)
        xh = xh + add
    h, inj = hc_mix(xh, "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject", "hc_attn_down_inject", lr, spec, p)
    if cfg.kind == "gdn":
        o, conv, ssm = _gdn_block(cfg, spec, p, h, conv, ssm, valid)
    else:
        o, kc, vc = _attn_block(cfg, spec, p, h, kc, vc, start_pos, positions, rope_tabs)
    xh = hc_combine(xh, o, inj, spec)
    h, inj = hc_mix(xh, "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject", "hc_ffn_down_inject", lr, spec, p)
    xh = hc_combine(xh, _moe_block(cfg, spec, p, h), inj, spec)
    return xh, kc, vc, conv, ssm, ple_cache


# ------------------------------------------------------------------ model
def init_cache_q4(spec: ModelSpec, segments, batch, max_len, dtype=jnp.bfloat16):
    q4 = spec.q4
    segs = []
    for a, b in segments:
        c = spec.layers[a]
        n = b - a
        if c.kind == "gdn":
            C = 2 * c.gdn_hk * c.gdn_dk + c.gdn_hv * c.gdn_dv
            segs.append({"conv": jnp.zeros((n, batch, c.gdn_conv - 1, C), jnp.float32),
                         "ssm": jnp.zeros((n, batch, c.gdn_hv, c.gdn_dk, c.gdn_dv), jnp.float32)})
        else:
            segs.append({"k": jnp.zeros((n, batch, max_len, c.n_kv, c.d_k), dtype),
                         "v": jnp.zeros((n, batch, max_len, c.n_kv, c.d_v), dtype)})
    cache = {"segments": segs, "dtype_probe": jnp.zeros((), dtype)}
    if q4.ple_layer >= 0:
        cache["ple"] = {"tok": jnp.full((batch, q4.ngram - 1), q4.eos, jnp.int32),
                        "conv": jnp.zeros((batch, (q4.conv_k - 1) * q4.ngram, q4.hc * spec.n_embd), jnp.float32)}
    return cache


def forward_q4(params, cache, tokens, start_pos, spec: ModelSpec, segments, n_valid=None,
               return_hidden=False, return_layers=False):
    from .model import rope_cos_sin
    if return_layers:
        raise NotImplementedError("per-layer hidden states are not available for qwen4exp (the residual has several streams)")
    q4 = spec.q4
    B, T = tokens.shape
    dt, E, hc = cache["dtype_probe"].dtype, spec.n_embd, q4.hc
    x = take_rows(params["token_embd"], tokens, dt)
    xh = jnp.tile(x, (1, 1, hc))                                           # hc identical copies of the embedding
    positions = start_pos[:, None] + jnp.arange(T, dtype=jnp.int32)[None, :]
    valid = None if n_valid is None else (jnp.arange(T, dtype=jnp.int32)[None, :] < n_valid[:, None])
    rope = next((c.rope for c in spec.layers if c.kind != "gdn"), None)
    tabs = rope_cos_sin(rope, positions, None) if rope is not None else None
    ple_cache = cache.get("ple")
    new_segs = []
    for si, (a, b) in enumerate(segments):
        cfg = spec.layers[a]
        p_seg, c_seg = params["segments"][si], cache["segments"][si]
        if cfg.kind == "gdn":
            def body(carry, xs, cfg=cfg):
                xh, pc = carry
                p, cs, ss = xs
                xh, _, _, cs, ss, pc = layer_q4(cfg, spec, p, xh, None, None, cs, ss, start_pos, positions, tabs, valid, params, tokens, pc)
                return (xh, pc), (cs, ss)
            (xh, ple_cache), (cn, sn) = jax.lax.scan(body, (xh, ple_cache), (p_seg, c_seg["conv"], c_seg["ssm"]))
            new_segs.append({"conv": cn, "ssm": sn})
        else:
            def body(carry, xs, cfg=cfg):
                xh, pc = carry
                p, kc, vc = xs
                xh, kc, vc, _, _, pc = layer_q4(cfg, spec, p, xh, kc, vc, None, None, start_pos, positions, tabs, valid, params, tokens, pc)
                return (xh, pc), (kc, vc)
            (xh, ple_cache), (kn, vn) = jax.lax.scan(body, (xh, ple_cache), (p_seg, c_seg["k"], c_seg["v"]))
            new_segs.append({"k": kn, "v": vn})
    head_p = {"output_hc_norm": params["output_hc_norm"], "output_hc_down": params["output_hc_down"], "output_hc_up": params["output_hc_up"]}
    h, _ = hc_mix(xh, "output_hc_norm", "output_hc_down", "output_hc_up", None, None, q4.hc_lr, spec, head_p)
    new_cache = {"segments": new_segs, "dtype_probe": cache["dtype_probe"]}
    if ple_cache is not None:
        new_cache["ple"] = ple_cache
    if return_hidden:
        return h.astype(jnp.float32), new_cache
    if "output" in params:
        logits = mm(h, params["output"]).astype(jnp.float32)
    else:
        logits = mm_rows_t(h, params["token_embd"])
    return logits, new_cache


def layer_states(model, ids):
    """Debug: the hc-wide residual stream after every layer for one prompt (eager, layer by layer). Returns (n_layers, T, hc*E) float32."""
    import numpy as np
    from .model import rope_cos_sin
    spec, segments, params = model.spec, model.segments, model.params
    q4 = spec.q4
    toks = jnp.asarray(np.asarray(ids, np.int32)[None, :])
    B, T = toks.shape
    cache = init_cache_q4(spec, segments, 1, max(T, 8))
    dt = cache["dtype_probe"].dtype
    xh = jnp.tile(take_rows(params["token_embd"], toks, dt), (1, 1, q4.hc))
    start = jnp.zeros((1,), jnp.int32)
    positions = start[:, None] + jnp.arange(T, dtype=jnp.int32)[None, :]
    rope = next((c.rope for c in spec.layers if c.kind != "gdn"), None)
    tabs = rope_cos_sin(rope, positions, None)
    ple_cache = cache.get("ple")
    outs = []
    for si, (a, b) in enumerate(segments):
        cfg = spec.layers[a]
        for j in range(b - a):
            p = jax.tree_util.tree_map(lambda x: x[j], params["segments"][si])
            c = {k: v[j] for k, v in cache["segments"][si].items()}
            if cfg.kind == "gdn":
                xh, _, _, _, _, ple_cache = layer_q4(cfg, spec, p, xh, None, None, c["conv"], c["ssm"], start, positions, tabs, None, params, toks, ple_cache)
            else:
                xh, _, _, _, _, ple_cache = layer_q4(cfg, spec, p, xh, c["k"], c["v"], None, None, start, positions, tabs, None, params, toks, ple_cache)
            outs.append(np.asarray(xh.astype(jnp.float32))[0])
    return np.stack(outs)
