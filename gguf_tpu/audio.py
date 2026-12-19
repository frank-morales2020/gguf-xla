"""Audio input: Whisper-style encoder + Ultravox projector, loaded from a llama.cpp `mmproj` GGUF.

Mirrors llama.cpp tools/mtmd (mtmd-audio.cpp: Whisper log-mel; models/whisper-enc.cpp: encoder and
UltravoxProjector). The encoder turns 16 kHz mono audio into rows of text-model embeddings; model.forward
uses them in place of the token embeddings at the audio positions.
"""
from __future__ import annotations

import os
import shutil
import subprocess

import gguf
import jax
import jax.numpy as jnp
import numpy as np

from .loader import _dequant_rows

SAMPLE_RATE = 16000
N_FFT, HOP, CHUNK_FRAMES = 400, 160, 3000          # 25 ms window, 10 ms hop, 30 s per encoder pass
MARKER = "<|audio|>"                               # where the audio goes in a prompt
SUPPORTED_PROJECTORS = ("ultravox",)


# ------------------------------------------------------------------ audio -> log-mel
def load_audio(audio) -> np.ndarray:
    """File path (anything ffmpeg reads) or 16 kHz mono samples in [-1, 1] -> float32 samples at 16 kHz."""
    if isinstance(audio, (str, os.PathLike)):
        path = os.fspath(audio)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("Reading audio files needs ffmpeg. Or pass 16 kHz mono float samples.")
        r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1",
                            "-ar", str(SAMPLE_RATE), "-"], capture_output=True)
        if r.returncode:
            raise RuntimeError("ffmpeg could not read the audio:\n" + r.stderr.decode(errors="replace")[-500:])
        x = np.frombuffer(r.stdout, np.float32)
    else:
        x = np.asarray(audio)
        if x.ndim != 1 or not np.issubdtype(x.dtype, np.floating):
            raise ValueError("audio samples must be a 1-D float array (16 kHz, mono, -1 to 1)")
        x = x.astype(np.float32)
    if x.size == 0:
        raise ValueError("empty audio")
    return x


def _mel_filters(n_mel: int) -> np.ndarray:
    """Slaney mel filterbank with area normalisation (librosa's default) -> (n_mel, N_FFT/2+1)."""
    step = np.log(6.4) / 27.0
    top = SAMPLE_RATE / 2
    mel_max = 15.0 + np.log(top / 1000.0) / step
    mels = np.linspace(0.0, mel_max, n_mel + 2)
    hz = np.where(mels < 15.0, mels / 0.015, 1000.0 * np.exp((mels - 15.0) * step))
    f = np.arange(N_FFT // 2 + 1) * (SAMPLE_RATE / N_FFT)
    lo, mid, hi = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    tri = np.maximum(0.0, np.minimum((f - lo) / (mid - lo), (hi - f) / (hi - mid)))
    return tri * (2.0 / (hi - lo))


def log_mel(samples: np.ndarray, n_mel: int) -> np.ndarray:
    """Whisper log-mel, 30 s of silence appended, cut into 30 s windows -> (chunks, n_mel, 3000)."""
    half = N_FFT // 2
    x = np.asarray(samples, np.float64)
    if x.size < half + 1:
        x = np.pad(x, (0, half + 1 - x.size))
    n = x.size
    padded = np.concatenate([x[1:half + 1][::-1], x, np.zeros(SAMPLE_RATE * 30 + half)])
    n_len = (padded.size - N_FFT) // HOP + 1
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP][:n_len]
    hann = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(N_FFT) / N_FFT))
    filt = _mel_filters(n_mel)
    mel = np.empty((n_mel, n_len), np.float32)
    for a in range(0, n_len, CHUNK_FRAMES):
        spec = np.abs(np.fft.rfft(frames[a:a + CHUNK_FRAMES] * hann, axis=-1)) ** 2
        mel[:, a:a + CHUNK_FRAMES] = np.log10(np.maximum(spec @ filt.T, 1e-10)).T
    mel = (np.maximum(mel, mel.max() - 8.0) + 4.0) / 4.0
    n_audio = (n - 1) // HOP + 1
    chunks = [mel[:, o:o + CHUNK_FRAMES] for o in range(0, n_audio, CHUNK_FRAMES) if o + CHUNK_FRAMES <= n_len]
    return np.stack(chunks)


# ------------------------------------------------------------------ encoder
def _layer_norm(x, w, b, eps):
    x = x - x.mean(-1, keepdims=True)
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + eps) * w + b


def _rms_norm(x, w, eps=1e-6):
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + eps) * w


def _encode(p, mel, n_head, eps, stack):
    """mel (n_mel, frames) -> (tokens, text n_embd). Weights are stored as float16 and computed in float32."""
    f32 = jnp.float32

    def conv(x, name, stride):
        y = jax.lax.conv_general_dilated(x[None], p[name + ".weight"].astype(f32), (stride,), [(1, 1)],
                                         dimension_numbers=("NCH", "OIH", "NCH"))[0]
        return jax.nn.gelu(y + p[name + ".bias"].reshape(-1, 1), approximate=False)

    with jax.default_matmul_precision("float32"):
        x = conv(conv(mel.astype(f32), "conv1d.1", 1), "conv1d.2", 2).T                 # (T, E)
        T, E = x.shape
        x = x + p["position_embd.weight"][:T].astype(f32)

        def block(x, q):
            lin = lambda h, n: h @ q[n + ".weight"].astype(f32).T + q.get(n + ".bias", 0.0)
            h = _layer_norm(x, q["ln1.weight"], q["ln1.bias"], eps)
            Q, K, V = (lin(h, n).reshape(T, n_head, -1) for n in ("attn_q", "attn_k", "attn_v"))
            a = jax.nn.softmax(jnp.einsum("thd,shd->hts", Q, K) / np.sqrt(E // n_head), axis=-1)
            x = x + lin(jnp.einsum("hts,shd->thd", a, V).reshape(T, E), "attn_out")
            h = _layer_norm(x, q["ln2.weight"], q["ln2.bias"], eps)
            return x + lin(jax.nn.gelu(lin(h, "ffn_up"), approximate=False), "ffn_down"), None

        x, _ = jax.lax.scan(block, x, p["blk"])
        x = _layer_norm(x, p["post_ln.weight"], p["post_ln.bias"], eps)
        x = jnp.pad(x, ((0, -T % stack), (0, 0))).reshape(-1, E * stack)                # stack audio frames
        x = _rms_norm(x, p["norm_pre"]) @ p["mlp.1"].astype(f32).T
        a, b = jnp.split(x, 2, axis=-1)
        return _rms_norm(a * jax.nn.silu(b), p["norm_mid"]) @ p["mlp.2"].astype(f32).T


class AudioEncoder:
    """m = AudioEncoder("mmproj.gguf"); rows = m.encode("speech.wav")  -> (tokens, n_embd) float32"""

    def __init__(self, path: str):
        r = gguf.GGUFReader(path)
        kv = {k: f.contents() for k, f in r.fields.items() if k.startswith("clip.")}
        self.projector = kv.get("clip.audio.projector_type") or kv.get("clip.projector_type")
        if not kv.get("clip.has_audio_encoder"):
            raise ValueError("this mmproj file has no audio encoder")
        if self.projector not in SUPPORTED_PROJECTORS:
            raise NotImplementedError(f"audio projector '{self.projector}' is not supported yet. "
                                      f"Supported: {list(SUPPORTED_PROJECTORS)}")
        a = "clip.audio."
        self.n_mel, self.n_layers = int(kv[a + "num_mel_bins"]), int(kv[a + "block_count"])
        n_head, eps = int(kv[a + "attention.head_count"]), float(kv[a + "attention.layer_norm_epsilon"])
        stack = int(kv[a + "projector.stack_factor"])

        tensors = {t.name: t for t in r.tensors}

        def get(name):
            t = tensors[name]
            x = _dequant_rows(t, 0, None).reshape([int(d) for d in reversed(t.shape)])
            return x.astype(np.float16) if name.endswith(".weight") and min(x.shape) > 1 and x.ndim > 1 else x

        p = {n: jnp.asarray(get("a." + n)) for c in ("conv1d.1", "conv1d.2", "post_ln") for n in (c + ".weight", c + ".bias")}
        p["position_embd.weight"] = jnp.asarray(get("a.position_embd.weight"))
        p["norm_pre"], p["norm_mid"] = jnp.asarray(get("mm.a.norm_pre.weight")), jnp.asarray(get("mm.a.norm_mid.weight"))
        p["mlp.1"], p["mlp.2"] = jnp.asarray(get("mm.a.mlp.1.weight")), jnp.asarray(get("mm.a.mlp.2.weight"))
        names = [n[len("a.blk.0."):] for n in tensors if n.startswith("a.blk.0.")]
        p["blk"] = {n: jnp.asarray(np.stack([get(f"a.blk.{i}.{n}") for i in range(self.n_layers)])) for n in names}
        if p["blk"]["ffn_up.weight"].shape[-1] != p["position_embd.weight"].shape[-1]:    # old files swap up/down
            for s in (".weight", ".bias"):
                p["blk"]["ffn_up" + s], p["blk"]["ffn_down" + s] = p["blk"]["ffn_down" + s], p["blk"]["ffn_up" + s]
        self.params = p
        self.n_embd = int(p["mlp.2"].shape[0])
        self._run = jax.jit(lambda p, mel: _encode(p, mel, n_head, eps, stack))

    def encode(self, audio) -> np.ndarray:
        mels = log_mel(load_audio(audio), self.n_mel)
        return np.concatenate([np.asarray(self._run(self.params, jnp.asarray(m))) for m in mels])
