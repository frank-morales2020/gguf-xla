"""Audio input against llama.cpp's libmtmd (needs `pip install llama-cpp-python`).

Builds a tiny random Ultravox model (llama text model + Whisper encoder + projector) as two real GGUF
files, then compares the audio embeddings and greedy decoding for several audio lengths.

Frame stacking is tested with factors 4 (no padding) and 16 (padded). Ultravox itself uses 8, but the
llama.cpp in llama-cpp-python 0.3.38 expects 187 rows there while its own graph makes 188, and aborts;
newer llama.cpp expects 188. Factor 8 is therefore only checked for its shape.

Run:  python tests/test_audio.py [speech.wav ...]
"""
from __future__ import annotations

import ctypes
import os
import sys
import tempfile

import gguf
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_vs_llamacpp import D, load_vocab, zoo_llama  # noqa: E402

E_, HEADS, LAYERS, MEL, HID = 64, 4, 2, 128, 96


def write_mmproj(path, stack):
    r = np.random.default_rng(1)
    mat = lambda *s: (r.standard_normal(s) * 0.6 / np.sqrt(s[-1])).astype(np.float16)
    vec = lambda n, one=0.0: (one + 0.1 * r.standard_normal(n)).astype(np.float32)
    w = gguf.GGUFWriter(path, "clip")
    w.add_type("mmproj"); w.add_file_type(1)
    w.add_bool("clip.has_audio_encoder", True); w.add_string("clip.projector_type", "ultravox")
    for k, v in (("projection_dim", D), ("embedding_length", E_), ("feed_forward_length", 128), ("block_count", LAYERS),
                 ("attention.head_count", HEADS), ("num_mel_bins", MEL), ("projector.stack_factor", stack)):
        w.add_uint32("clip.audio." + k, v)
    w.add_float32("clip.audio.attention.layer_norm_epsilon", 1e-5)
    t = {"a.conv1d.1.weight": mat(E_, MEL, 3), "a.conv1d.1.bias": vec((E_, 1)), "a.conv1d.2.weight": mat(E_, E_, 3),
         "a.conv1d.2.bias": vec((E_, 1)), "a.position_embd.weight": vec((1500, E_)), "a.post_ln.weight": vec(E_, 1.0),
         "a.post_ln.bias": vec(E_), "mm.a.norm_pre.weight": vec(E_ * stack, 1.0), "mm.a.mlp.1.weight": mat(2 * HID, E_ * stack),
         "mm.a.norm_mid.weight": vec(HID, 1.0), "mm.a.mlp.2.weight": mat(D, HID)}
    for i in range(LAYERS):
        b = f"a.blk.{i}."
        for n, s in (("attn_q", (E_, E_)), ("attn_k", (E_, E_)), ("attn_v", (E_, E_)), ("attn_out", (E_, E_)),
                     ("ffn_up", (128, E_)), ("ffn_down", (E_, 128))):
            t[b + n + ".weight"] = mat(*s)
            if n != "attn_k":
                t[b + n + ".bias"] = vec(s[0])
        for n in ("ln1", "ln2"):
            t[b + n + ".weight"], t[b + n + ".bias"] = vec(E_, 1.0), vec(E_)
    for k, v in t.items():
        w.add_tensor(k, v)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


class LlamaCppAudio:
    def __init__(self, text_path, mmproj_path):
        from llama_cpp import Llama, llama_cpp, mtmd_cpp
        self.m, self.n_embd = mtmd_cpp, D
        self.llm = Llama(model_path=text_path, n_ctx=2048, logits_all=False, verbose=False, flash_attn=False, type_k=0, type_v=0)
        p = mtmd_cpp.mtmd_context_params_default()
        p.use_gpu, p.print_timings, p.warmup = False, False, False
        self.ctx = mtmd_cpp.mtmd_init_from_file(mmproj_path.encode(), self.llm.model, p)
        assert self.ctx, "llama.cpp could not load the mmproj"

    def run(self, samples, before, after, n_gen):
        m = self.m
        buf = (ctypes.c_float * len(samples))(*samples.tolist())
        bmp = m.mtmd_bitmap_init_from_audio(len(samples), buf)
        chunks = m.mtmd_input_chunks_init()
        text = before.encode() + m.mtmd_default_marker() + after.encode()
        inp = m.mtmd_input_text(text, len(text), True, True)
        assert m.mtmd_tokenize(self.ctx, chunks, ctypes.byref(inp), (m.mtmd_bitmap_p_ctypes * 1)(bmp), 1) == 0
        embd = []
        for i in range(m.mtmd_input_chunks_size(chunks)):
            c = m.mtmd_input_chunks_get(chunks, i)
            if m.mtmd_input_chunk_get_type(c) != 0:                      # 0 = text
                assert m.mtmd_encode_chunk(self.ctx, c) == 0
                n = m.mtmd_input_chunk_get_n_tokens(c)
                embd.append(np.ctypeslib.as_array(m.mtmd_get_output_embd(self.ctx), (n, self.n_embd)).copy())
        self.llm.reset(); self.llm._ctx.kv_cache_clear()
        past = ctypes.c_int32(0)
        assert m.mtmd_helper_eval_chunks(self.ctx, self.llm.ctx, chunks, 0, 0, 512, True, ctypes.byref(past)) == 0
        from llama_cpp import llama_cpp as L
        out, pos = [], past.value
        for _ in range(n_gen):
            lg = np.ctypeslib.as_array(L.llama_get_logits_ith(self.llm.ctx, -1), (self.llm.n_vocab(),))
            out.append(int(lg.argmax()))
            tok = (ctypes.c_int32 * 1)(out[-1])
            assert L.llama_decode(self.llm.ctx, L.llama_batch_get_one(tok, 1)) == 0
        m.mtmd_input_chunks_free(chunks); m.mtmd_bitmap_free(bmp)
        return np.concatenate(embd), past.value, out


def main(files):
    from gguf_tpu import GGUFModel
    from gguf_tpu.audio import MARKER, load_audio
    tmp = tempfile.mkdtemp()
    text = os.path.join(tmp, "text.gguf")
    b = zoo_llama()
    b.k("context_length", 2048)
    b.write(text, load_vocab())
    m = GGUFModel.from_file(text, weight_dtype="float32", max_seq_len=2048, verbose=False, shard=False)
    rng, fails = np.random.default_rng(0), 0
    tone = lambda s: (0.3 * np.sin(2 * np.pi * 440 * np.arange(int(s * 16000)) / 16000)
                      + 0.05 * rng.standard_normal(int(s * 16000))).astype(np.float32)
    cases = [(f"{s:g} s", tone(s)) for s in (0.005, 1, 12.34, 30, 61)] + [(os.path.basename(f), load_audio(f)) for f in files]
    prompt = f"Listen:{MARKER} What was said?"
    for stack in (4, 16):
        mm = os.path.join(tmp, f"mmproj-{stack}.gguf")
        write_mmproj(mm, stack)
        ref = LlamaCppAudio(text, mm)
        m.load_audio(mm)
        for name, x in cases:
            label = f"stack {stack:2d}  {name:12s}"
            want, n_past, gen = ref.run(x, "Listen:", " What was said?", 8)
            got = m.audio.encode(x)
            if got.shape != want.shape:
                print(f"FAIL  {label} shape {got.shape} vs llama.cpp {want.shape}"); fails += 1; continue
            cos = ((got * want).sum(-1) / np.linalg.norm(got, axis=-1) / np.linalg.norm(want, axis=-1)).min()
            n_ids = len(m._media_prompt(prompt, audio=x)[0])
            ours = list(m.stream(prompt, 8, temperature=0.0, stop_ids=[], audio=x))
            ok = cos > 0.9999 and ours == gen and n_ids == n_past
            fails += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {label} rows={len(got):4d} min_cos={cos:.6f} prompt {n_ids}/{n_past} tokens  "
                  f"greedy {'same' if ours == gen else f'DIFF {ours} vs {gen}'}", flush=True)
    mm = os.path.join(tmp, "mmproj-8.gguf")
    write_mmproj(mm, 8)
    rows = m.load_audio(mm).audio.encode(cases[1][1])
    ok = rows.shape == (188, D) and np.isfinite(rows).all()
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  stack  8  shape {rows.shape}")
    print("\nALL PASSED" if not fails else f"\n{fails} FAILURE(S)")
    return fails


if __name__ == "__main__":
    sys.exit(bool(main(sys.argv[1:])))
