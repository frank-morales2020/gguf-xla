"""Image input: Gemma 4 vision encoder, loaded from a llama.cpp `mmproj` GGUF (projector `gemma4v`).

Mirrors llama.cpp tools/mtmd (mtmd-image.cpp: aspect-preserving bicubic resize; models/gemma4v.cpp: ViT with
2-D RoPE, clipped linear layers, 3x3 average pooling, projection). The encoder turns an image into rows of
text-model embeddings; model.forward uses them in place of the token embeddings at the image positions.

Patches are ordered in 3x3 blocks and padded to one fixed length, so every image size shares one compile.
"""
from __future__ import annotations

import os

import gguf
import jax
import jax.numpy as jnp
import numpy as np

from .loader import _dequant_rows

MARKER = "<|image|>"                               # where the image goes in a prompt
SUPPORTED_PROJECTORS = ("gemma4v",)
ROPE_THETA = 100.0
MIN_TOKENS, DEFAULT_MAX_TOKENS = 70, 280


# ------------------------------------------------------------------ image -> patches
def load_image(image):
    """File path, PIL image or (H, W, 3) uint8 array -> RGB PIL image. Photo rotation (EXIF) is applied."""
    try:
        from PIL import Image, ImageOps
    except ImportError as e:
        raise ImportError("Image input needs `pip install pillow`.") from e
    if isinstance(image, (str, os.PathLike)):
        image = Image.open(image)
    elif isinstance(image, np.ndarray):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("an image array must be (height, width, 3) uint8")
        image = Image.fromarray(image)
    elif not isinstance(image, Image.Image):
        raise TypeError("image must be a file path, a PIL image or a (height, width, 3) uint8 array")
    return ImageOps.exif_transpose(image).convert("RGB")


def target_size(w: int, h: int, align: int, min_px: int, max_px: int):
    """llama.cpp calc_size_preserved_ratio: keep the aspect ratio, align both sides, respect the pixel limits."""
    f = np.float32
    near = lambda x: int(np.floor(f(x) / f(align) + f(0.5))) * align
    down = lambda x: int(np.floor(f(x) / f(align))) * align
    up = lambda x: int(np.ceil(f(x) / f(align))) * align
    W, H = max(align, near(w)), max(align, near(h))
    if W * H > max_px:
        beta = np.sqrt(f(h) * f(w) / f(max_px))
        W, H = max(align, down(f(w) / beta)), max(align, down(f(h) / beta))
    elif W * H < min_px:
        beta = np.sqrt(f(min_px) / (f(h) * f(w)))
        W, H = up(f(w) * beta), up(f(h) * beta)
    if W * H > max_px:                                          # very thin images: cut the long side
        if W > H:
            W = max(align, max_px // H // align * align)
        else:
            H = max(align, max_px // W // align * align)
    return W, H


# ------------------------------------------------------------------ encoder
def _rms(x, w, eps):
    x = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + eps)
    return x if w is None else x * w


def _lin(x, p, name):
    """Gemma4ClippableLinear: clamp the input, multiply, clamp the output."""
    lim = lambda s, d: p.get(f"{name}.{s}", d)
    x = jnp.clip(x, lim("input_min", -jnp.inf), lim("input_max", jnp.inf))
    return jnp.clip(x @ p[name + ".weight"].astype(jnp.float32).T, lim("output_min", -jnp.inf), lim("output_max", jnp.inf))


def _rope_half(x, pos):
    """NeoX RoPE over all of x's last dim. x (N, heads, d), pos (N,)."""
    d = x.shape[-1]
    a = pos[:, None].astype(jnp.float32) * ROPE_THETA ** (-jnp.arange(0, d, 2, dtype=jnp.float32) / d)
    c, s = jnp.cos(a)[:, None], jnp.sin(a)[:, None]
    u, v = x[..., :d // 2], x[..., d // 2:]
    return jnp.concatenate([u * c - v * s, u * s + v * c], axis=-1)


def _encode(p, patches, px, py, n, n_head, eps, merge):
    """patches (N, 3*P*P) in [-1, 1], block-ordered and padded; n = real patches. -> (N / merge^2, text n_embd)"""
    f32 = jnp.float32
    with jax.default_matmul_precision("float32"):
        N = patches.shape[0]
        ok = jnp.arange(N) < n
        x = patches @ p["patch_embd"].astype(f32).T + p["pos"][0][px] + p["pos"][1][py]
        E = x.shape[-1]
        half = E // n_head // 2
        rot = lambda t: jnp.concatenate([_rope_half(t[..., :half], px), _rope_half(t[..., half:], py)], axis=-1)

        def block(x, q):
            h = _rms(x, q["ln1.weight"], eps)
            Q, K, V = (_lin(h, q, k).reshape(N, n_head, -1) for k in ("attn_q", "attn_k", "attn_v"))
            Q, K, V = rot(_rms(Q, q["attn_q_norm.weight"], eps)), rot(_rms(K, q["attn_k_norm.weight"], eps)), _rms(V, None, eps)
            a = jnp.einsum("thd,shd->hts", Q, K)
            a = jax.nn.softmax(jnp.where(ok[None, None, :], a, -jnp.inf), axis=-1)
            h = _lin(jnp.einsum("hts,shd->thd", a, V).reshape(N, E), q, "attn_out")
            x = x + _rms(h, q["attn_post_norm.weight"], eps)
            h = _rms(x, q["ln2.weight"], eps)
            h = _lin(jax.nn.gelu(_lin(h, q, "ffn_gate"), approximate=True) * _lin(h, q, "ffn_up"), q, "ffn_down")
            return x + _rms(h, q["ffn_post_norm.weight"], eps), None

        x, _ = jax.lax.scan(block, x, p["blk"])
        x = x.reshape(N // merge ** 2, merge ** 2, E).mean(1) * np.sqrt(E).astype(np.float32)
        if "std_bias" in p:
            x = (x - p["std_bias"]) * p["std_scale"]
        return _lin(_rms(x, None, eps), p, "proj")


class VisionEncoder:
    """v = VisionEncoder("mmproj.gguf"); rows = v.encode("photo.jpg")  -> (tokens, n_embd) float32"""
    begin, end = "<|image>", "<image|>"            # Gemma 4's tokens around an image

    def __init__(self, path: str, max_tokens: int = DEFAULT_MAX_TOKENS):
        r = gguf.GGUFReader(path)
        kv = {k: f.contents() for k, f in r.fields.items() if k.startswith("clip.")}
        if not kv.get("clip.has_vision_encoder"):
            raise ValueError("this mmproj file has no image encoder")
        self.projector = kv.get("clip.vision.projector_type") or kv.get("clip.projector_type")
        if self.projector not in SUPPORTED_PROJECTORS:
            raise NotImplementedError(f"image projector '{self.projector}' is not supported yet. "
                                      f"Supported: {list(SUPPORTED_PROJECTORS)}")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        v = "clip.vision."
        self.patch, self.n_layers = int(kv[v + "patch_size"]), int(kv[v + "block_count"])
        self.merge = int(kv.get(v + "projector.scale_factor", 3))
        n_head, eps = int(kv[v + "attention.head_count"]), float(kv[v + "attention.layer_norm_epsilon"])
        self.mean = np.asarray(kv[v + "image_mean"], np.float32)
        self.std = np.asarray(kv[v + "image_std"], np.float32)
        area = (self.patch * self.merge) ** 2
        self.max_tokens = max_tokens
        self.max_px, self.min_px = max_tokens * area, min(MIN_TOKENS, max_tokens) * area

        tensors = {t.name: t for t in r.tensors}
        keep = {gguf.GGMLQuantizationType.BF16: jnp.bfloat16, gguf.GGMLQuantizationType.F32: jnp.float32}

        def get(name):
            t = tensors[name]
            x = _dequant_rows(t, 0, None).reshape([int(d) for d in reversed(t.shape)])
            return x.astype(keep.get(t.tensor_type, np.float16) if x.ndim > 1 else np.float32)

        put = lambda name: jnp.asarray(get(name))
        pe = get("v.patch_embd.weight")
        p = {"patch_embd": jnp.asarray(pe.reshape(pe.shape[0], -1)), "pos": put("v.position_embd.weight").astype(jnp.float32)}
        for n in tensors:
            if n.startswith("mm.input_projection."):
                p["proj." + n[len("mm.input_projection."):]] = put(n)
        if "v.std_bias" in tensors and "v.std_scale" in tensors:
            p["std_bias"], p["std_scale"] = put("v.std_bias"), put("v.std_scale")
        names = [n[len("v.blk.0."):] for n in tensors if n.startswith("v.blk.0.")]
        p["blk"] = {n: jnp.asarray(np.stack([get(f"v.blk.{i}.{n}") for i in range(self.n_layers)])) for n in names}
        self.params, self.n_embd = p, int(p["proj.weight"].shape[0])
        self._run = jax.jit(lambda p, x, px, py, n: _encode(p, x, px, py, n, n_head, eps, self.merge))

    def patches(self, image):
        """-> (patches (N, 3*P*P) scaled to [-1, 1], x positions, y positions), in merge x merge blocks"""
        from PIL import Image
        img, P, m = load_image(image), self.patch, self.merge
        size = target_size(*img.size, P * m, self.min_px, self.max_px)
        # width first, then height, like llama.cpp: newer Pillow picks the order itself, which changes pixels
        for wh in ((size[0], img.size[1]), size):
            if img.size != wh:
                img = img.resize(wh, Image.Resampling.BICUBIC)
        x = ((np.asarray(img, np.float32) / 255.0 - self.mean) / self.std * 2.0 - 1.0).transpose(2, 0, 1)
        gw, gh = size[0] // P, size[1] // P
        x = x.reshape(3, gh, P, gw, P).transpose(1, 3, 0, 2, 4)                              # (gh, gw, 3, P, P)
        blocks = lambda a: a.reshape(gh // m, m, gw // m, m, *a.shape[2:]).swapaxes(1, 2).reshape(gh * gw, *a.shape[2:])
        py, px = np.mgrid[:gh, :gw]
        return blocks(x).reshape(gh * gw, -1), blocks(px), blocks(py)

    def encode(self, image) -> np.ndarray:
        x, px, py = self.patches(image)
        n, N = len(x), self.max_tokens * self.merge ** 2
        pad = lambda a: np.pad(a, [(0, N - n)] + [(0, 0)] * (a.ndim - 1))
        out = self._run(self.params, jnp.asarray(pad(x)), jnp.asarray(pad(px).astype(np.int32)),
                        jnp.asarray(pad(py).astype(np.int32)), n)
        return np.asarray(out)[: n // self.merge ** 2]
