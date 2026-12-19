"""Gemma 1-3, Phi-3 and Granite tokenizer handling vs llama.cpp, on vocabularies built from tests/data."""
import os, random, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gguf import GGUFReader, GGUFValueType as VT, GGUFWriter
from llama_cpp import Llama
from gguf_tpu.tokenizer import load_tokenizer

K = "tokenizer.ggml."
SPM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "vocab-llama-spm.gguf")
TEXTS = ["Hello World", " Hello", "Hello,  world!\n\n  x = 3.14159", "def f(x):\n\treturn x**2  # 12345",
         "Ünïcödé 中文 привет 🚀", "   lead", "trail   ", "a     b\n\n\n\nc\t\t\td", "x<turn>\n y</turn>  \n\nz"]
rng = random.Random(0)
TEXTS += ["".join(rng.choice("abc XYZ 019 \n\t.,'!-é中🚀_()") for _ in range(rng.randint(1, 40))) for _ in range(200)]


def spm(path, arch, name):
    r = GGUFReader(SPM)
    toks, scores, types = [r.fields[K + x].contents() for x in ("tokens", "scores", "token_type")]
    if arch == "gemma3":                      # Gemma files store multi-space tokens as real spaces, user-defined
        for i, t in enumerate(toks):
            if len(t) > 1 and set(t) == {"▁"}:
                toks[i], types[i], scores[i] = " " * len(t), 4, -1000.0
        for t in ("\n\n", "\n\n\n", "\t\t"):
            toks.append(t); types.append(4); scores.append(-1000.0)
    for t in ("<turn>", "</turn>", "<|endoftext|>"):
        toks.append(t); types.append(3); scores.append(-1000.0)
    w = GGUFWriter(path, arch)
    w.add_string("general.name", name)
    for k, f in r.fields.items():
        if k.startswith("tokenizer.") and k not in {K + x for x in ("tokens", "scores", "token_type", "add_space_prefix")}:
            w.add_key_value(k, f.contents(), f.types[0], f.types[-1] if f.types[0] == VT.ARRAY else None)
    w.add_bool(K + "add_space_prefix", arch != "gemma3")
    w.add_token_list(toks); w.add_token_scores(scores); w.add_token_types(types)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.close()


def bpe(path, arch, name):                    # byte-level vocab with a few merges, StarCoder split (Granite)
    b2u = [i for i in range(256) if 33 <= i <= 126 or 161 <= i <= 172 or i >= 174]
    chars = [chr(i) for i in b2u] + [chr(256 + n) for n in range(256 - len(b2u))]
    merges = ["1 2", "0 1", "Ġ 1", "Ġ a", "a b", "Ġ Ġ", "ĠĠ Ġ", "Ċ Ċ", "Ġa b", "' s"]
    toks = chars + [m.replace(" ", "") for m in merges] + ["<turn>", "</turn>"]
    w = GGUFWriter(path, arch)
    w.add_string("general.name", name)
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("refact")
    w.add_token_list(toks); w.add_token_types([1] * (len(toks) - 2) + [3, 3]); w.add_token_merges(merges)
    w.add_bos_token_id(len(toks) - 2); w.add_eos_token_id(len(toks) - 1)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.close()


ok = True
for build, arch, name in ((spm, "gemma3", "gemma"), (spm, "phi3", "Phi-3 mini"), (spm, "phi3", "other"),
                          (bpe, "granite", "granite")):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "v.gguf")
        build(p, arch, name)
        ll, tok = Llama(model_path=p, vocab_only=True, verbose=False), load_tokenizer(p)
        bad = [t for t in TEXTS if ll.tokenize(t.encode(), add_bos=False, special=True)
               != list(tok.encode(t, add_special_tokens=False))]
        ok &= not bad
        print("FAIL" if bad else "PASS", f"{arch:8s} {name:11s} {len(TEXTS) - len(bad)}/{len(TEXTS)} texts identical", bad[:2])
print("ALL PASSED" if ok else "FAILURES")
sys.exit(not ok)
