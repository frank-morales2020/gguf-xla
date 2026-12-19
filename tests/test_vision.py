"""Gemma 4 image input against llama.cpp's libmtmd (needs `pip install llama-cpp-python pillow`).

Builds a tiny random Gemma 4 text model (n_embd 1536 like E2B, so llama.cpp decodes images causally) and a
tiny vision mmproj with clipped linear layers as real GGUF files, then compares the image embeddings and
greedy decoding for several image sizes.

Run:  python tests/test_vision.py [photo.jpg ...]
"""
from __future__ import annotations

import ctypes
import os
import sys
import tempfile

import gguf
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_vs_llamacpp as T  # noqa: E402

T.D = D = 1536
E_, HEADS, LAYERS, FF, PATCH = 96, 4, 3, 160, 16


def write_mmproj(path, std=False):
    r = np.random.default_rng(2)
    mat = lambda *s: (r.standard_normal(s) * 0.7 / np.sqrt(s[-1])).astype(np.float16)
    norm = lambda n: (1.0 + 0.1 * r.standard_normal(n)).astype(np.float32)
    w = gguf.GGUFWriter(path, "clip")
    w.add_type("mmproj"); w.add_file_type(1); w.add_bool("clip.use_gelu", True)
    w.add_bool("clip.has_vision_encoder", True); w.add_string("clip.vision.projector_type", "gemma4v")
    for k, v in (("projection_dim", D), ("image_size", 224), ("patch_size", PATCH), ("embedding_length", E_),
                 ("feed_forward_length", FF), ("block_count", LAYERS), ("attention.head_count", HEADS)):
        w.add_uint32("clip.vision." + k, v)
    w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
    w.add_array("clip.vision.image_mean", [0.0, 0.0, 0.0]); w.add_array("clip.vision.image_std", [1.0, 1.0, 1.0])
    t = {"v.patch_embd.weight": mat(E_, 3, PATCH, PATCH).astype(np.float32),
         "v.position_embd.weight": (0.2 * r.standard_normal((2, 10240, E_))).astype(np.float32),
         "mm.input_projection.weight": mat(D, E_)}
    if std:
        t["v.std_bias"], t["v.std_scale"] = norm(E_) - 1.0, norm(E_)
    for i in range(LAYERS):
        b = f"v.blk.{i}."
        for n, s in (("attn_q", (E_, E_)), ("attn_k", (E_, E_)), ("attn_v", (E_, E_)), ("attn_out", (E_, E_)),
                     ("ffn_gate", (FF, E_)), ("ffn_up", (FF, E_)), ("ffn_down", (E_, FF))):
            t[b + n + ".weight"] = mat(*s)
            for lim, v in (("input", 1.5 + 0.1 * i), ("output", 0.9 + 0.1 * i)):        # tight enough to clip
                t[f"{b}{n}.{lim}_max"], t[f"{b}{n}.{lim}_min"] = np.float32([v]), np.float32([-v])
        for n in ("ln1", "ln2", "attn_post_norm", "ffn_post_norm"):
            t[b + n + ".weight"] = norm(E_)
        for n in ("attn_q_norm", "attn_k_norm"):
            t[b + n + ".weight"] = norm(E_ // HEADS)
    for k, v in t.items():
        w.add_tensor(k, v)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


class LlamaCppVision:
    def __init__(self, text_path, mmproj_path):
        from llama_cpp import Llama, mtmd_cpp
        self.m = mtmd_cpp
        self.llm = Llama(model_path=text_path, n_ctx=1024, n_batch=1024, n_ubatch=1024, verbose=False, flash_attn=False, type_k=0, type_v=0)
        p = mtmd_cpp.mtmd_context_params_default()
        p.use_gpu, p.print_timings, p.warmup = False, False, False
        p.flash_attn_type, p.image_max_tokens = 0, 280
        self.ctx = mtmd_cpp.mtmd_init_from_file(mmproj_path.encode(), self.llm.model, p)
        assert self.ctx, "llama.cpp could not load the mmproj"

    def run(self, imgs, parts, n_gen):
        from llama_cpp import llama_cpp as L
        m = self.m
        bmps = []
        for a in imgs:
            raw = a.tobytes()
            bmps.append(m.mtmd_bitmap_init(a.shape[1], a.shape[0], (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)))
        chunks = m.mtmd_input_chunks_init()
        text = m.mtmd_default_marker().join(p.encode() for p in parts)
        inp = m.mtmd_input_text(text, len(text), True, True)
        assert m.mtmd_tokenize(self.ctx, chunks, ctypes.byref(inp), (m.mtmd_bitmap_p_ctypes * len(bmps))(*bmps), len(bmps)) == 0
        embd = []
        for i in range(m.mtmd_input_chunks_size(chunks)):
            c = m.mtmd_input_chunks_get(chunks, i)
            if m.mtmd_input_chunk_get_type(c) != 0:
                assert m.mtmd_encode_chunk(self.ctx, c) == 0
                n = m.mtmd_input_chunk_get_n_tokens(c)
                embd.append(np.ctypeslib.as_array(m.mtmd_get_output_embd(self.ctx), (n, D)).copy())
        self.llm._ctx.kv_cache_clear()
        past = ctypes.c_int32(0)
        assert m.mtmd_helper_eval_chunks(self.ctx, self.llm.ctx, chunks, 0, 0, 1024, True, ctypes.byref(past)) == 0
        out, n_past = [], past.value
        for _ in range(n_gen):
            lg = np.ctypeslib.as_array(L.llama_get_logits_ith(self.llm.ctx, -1), (self.llm.n_vocab(),))
            out.append(int(lg.argmax()))
            assert L.llama_decode(self.llm.ctx, L.llama_batch_get_one((ctypes.c_int32 * 1)(out[-1]), 1)) == 0
        m.mtmd_input_chunks_free(chunks)
        for b in bmps:
            m.mtmd_bitmap_free(b)
        return embd, n_past, out


def main(files):
    from gguf_tpu import GGUFModel
    from gguf_tpu.vision import MARKER, load_image
    tmp = tempfile.mkdtemp()
    text = os.path.join(tmp, "text.gguf")
    b = T.zoo_gemma4()
    b.k("context_length", 1024)
    b.write(text, T.load_vocab())
    m = GGUFModel.from_file(text, weight_dtype="float32", max_seq_len=1024, verbose=False, shard=False)
    rng, fails = np.random.default_rng(0), 0

    def picture(w, h):
        y, x = np.mgrid[:h, :w]
        a = np.stack([x * 255 / w, y * 255 / h, 127 + 120 * np.sin(x / 9) * np.cos(y / 13)], -1) + rng.normal(0, 12, (h, w, 3))
        return a.clip(0, 255).astype(np.uint8)

    sizes = [(768, 768), (480, 336), (1000, 400), (333, 777), (64, 64), (1920, 1080), (2000, 40)]
    cases = [(f"{w}x{h}", [picture(w, h)]) for w, h in sizes]
    cases += [("two images", [picture(400, 300), picture(300, 500)])]
    cases += [(os.path.basename(f), [np.asarray(load_image(f))]) for f in files]
    for std in (False, True):
        mm = os.path.join(tmp, f"mmproj-{std}.gguf")
        write_mmproj(mm, std)
        ref = LlamaCppVision(text, mm)
        m.load_vision(mm)
        for name, imgs in (cases if not std else cases[:2]):
            parts = ["Look:"] + [" and"] * (len(imgs) - 1) + [" What is it?"]
            want, n_past, gen = ref.run(imgs, parts, 8)
            got = [m.vision.encode(a) for a in imgs]
            shapes = [g.shape for g in got], [w.shape for w in want]
            if shapes[0] != shapes[1]:
                print(f"FAIL  {name:12s} shapes {shapes[0]} vs llama.cpp {shapes[1]}"); fails += 1; continue
            g, w = np.concatenate(got), np.concatenate(want)
            cos = ((g * w).sum(-1) / np.linalg.norm(g, axis=-1) / np.linalg.norm(w, axis=-1)).min()
            prompt = MARKER.join(parts)
            n_ids = len(m._media_prompt(prompt, image=imgs)[0])
            ours = list(m.stream(prompt, 8, temperature=0.0, stop_ids=[], image=imgs))
            ok = cos > 0.9999 and ours == gen and n_ids == n_past
            fails += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {name:12s}{' std' if std else '    '} rows={len(g):3d} min_cos={cos:.6f} "
                  f"prompt {n_ids}/{n_past} tokens  greedy {'same' if ours == gen else f'DIFF {ours} vs {gen}'}", flush=True)
    print("\nALL PASSED" if not fails else f"\n{fails} FAILURE(S)")
    return fails


if __name__ == "__main__":
    sys.exit(bool(main(sys.argv[1:])))
