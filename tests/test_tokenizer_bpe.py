"""Byte-level BPE tokenizers (DeepSeek, GLM-4) vs llama.cpp, on llama.cpp's own vocab files.

Two bugs fixed in 0.7.1:
  * DeepSeek: special tokens such as <\uff5cUser\uff5c> got ids past the end of the vocabulary (NaN logits, "!!!!" output).
  * GLM-4: " 240" was split as " 2" + "40", because the split rule for "glm4" and "chatglm-bpe" was missing.

The vocab files are taken from LLAMA_CPP_DIR/models, or downloaded once.
Run:  python tests/test_tokenizer_bpe.py      (needs transformers and llama-cpp-python)
"""
import os, random, sys, tempfile
from urllib.request import urlretrieve
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gguf import GGUFReader, GGUFValueType as VT, GGUFWriter
from llama_cpp import Llama
from gguf_tpu.tokenizer import load_tokenizer

K = "tokenizer.ggml."
URL = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/models/"
CACHE = os.path.join(tempfile.gettempdir(), "gguf_xla_vocabs")
BAR, GAP = "\uff5c", "\u2581"
BOS, EOS = f"<{BAR}begin{GAP}of{GAP}sentence{BAR}>", f"<{BAR}end{GAP}of{GAP}sentence{BAR}>"
USER, ASSISTANT = f"<{BAR}User{BAR}>", f"<{BAR}Assistant{BAR}>"
GLM = ["[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>"]

TEXTS = ["Hello World", " Hello", "A baker makes 240 loaves at $3.50, then 1,204 more.", " 240", "x=12345 67 8",
         "I'm, I'M, we'LL", "Ünïcödé 中文 привет 🚀", "def f(x):\n\treturn x**2  # 12345", "a     b\n\n\n\nc\t\t\td",
         "   lead", "trail   ", "don't  stop\r\n\r\n  now"]
rng = random.Random(0)
TEXTS += ["".join(rng.choice("abc XYZ 0123 \n\t.,'!-é中🚀_()") for _ in range(rng.randint(1, 40))) for _ in range(300)]
DEEPSEEK = [BOS + USER + "What is 240 + 531?" + ASSISTANT + "<think>\n", "a" + EOS + " b", USER + " 12 " + ASSISTANT]
GLM_CHAT = ["[gMASK]<sop><|user|>\nWhat is 240 + 531?<|assistant|>\n", "<|user|> 12 <|observation|>"]


def vocab_file(name):
    local = os.path.join(os.environ.get("LLAMA_CPP_DIR", ""), "models", name)
    if os.path.exists(local):
        return local
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        urlretrieve(URL + name, path + ".part")
        os.replace(path + ".part", path)
    return path


def relabel(src, dst, pre, arch, names):
    """Copy a vocab file with another pre-tokenizer name, and rename its last control tokens."""
    r = GGUFReader(src)
    toks, types = (list(r.fields[K + x].contents()) for x in ("tokens", "token_type"))
    free = [i for i, t in enumerate(types) if t == 3][-len(names):]
    for i, t in zip(free, names):
        toks[i] = t
    w = GGUFWriter(dst, arch)
    skip = {K + "tokens", K + "token_type", K + "pre", K + "bos_token_id", K + "eos_token_id"}
    for k, f in r.fields.items():
        if k.startswith("tokenizer.") and k not in skip:
            w.add_key_value(k, f.contents(), f.types[0], f.types[-1] if f.types[0] == VT.ARRAY else None)
    w.add_tokenizer_pre(pre); w.add_token_list(toks); w.add_token_types(types)
    w.add_bos_token_id(free[0]); w.add_eos_token_id(free[1])
    w.write_header_to_file(); w.write_kv_data_to_file(); w.close()


def check(name, path, special):
    ll, tok = Llama(model_path=path, vocab_only=True, verbose=False), load_tokenizer(path)
    texts, n = TEXTS + special, ll.n_vocab()
    bad, outside, decoded = [], 0, 0
    for t in texts:
        want = ll.tokenize(t.encode(), add_bos=False, special=True)
        got = list(tok.encode(t, add_special_tokens=False))
        outside += any(i >= n for i in got)
        if got != want:
            bad.append(t)
    for t in special:
        decoded += tok.decode(tok.encode(t, add_special_tokens=False), skip_special_tokens=False) == t
    ok = not bad and not outside and decoded == len(special)
    print("PASS" if ok else "FAIL", f"{name:28s} {len(texts) - len(bad)}/{len(texts)} texts identical, "
          f"{outside} with ids outside the vocabulary, {decoded}/{len(special)} chat texts decode back", bad[:2], flush=True)
    return ok


def main():
    llama3, results = vocab_file("ggml-vocab-llama-bpe.gguf"), []
    results.append(check("deepseek-llm", vocab_file("ggml-vocab-deepseek-llm.gguf"), [BOS + "Hi 12" + EOS]))
    results.append(check("deepseek-coder", vocab_file("ggml-vocab-deepseek-coder.gguf"), [BOS + "Hi 12" + EOS]))
    with tempfile.TemporaryDirectory() as d:
        for name, pre, arch, names, special in (
                ("DeepSeek-R1 (Llama vocab)", "llama-bpe", "llama", [BOS, EOS, USER, ASSISTANT], DEEPSEEK),
                ("GLM-4 (glm4)", "glm4", "glm4", GLM, GLM_CHAT),
                ("GLM-4 (chatglm-bpe)", "chatglm-bpe", "glm4", GLM, GLM_CHAT)):
            path = os.path.join(d, f"{pre}-{arch}.gguf")
            relabel(llama3, path, pre, arch, names)
            results.append(check(name, path, special))
    results.append(check("Llama 3 (unchanged)", llama3, ["<|begin_of_text|>Hi 12<|eot_id|>"]))
    results.append(check("Qwen2 (unchanged)", vocab_file("ggml-vocab-qwen2.gguf"), ["<|im_start|>user\nHi 12<|im_end|>\n"]))
    print("ALL PASSED" if all(results) else "FAILURES")
    return not all(results)


if __name__ == "__main__":
    sys.exit(main())
