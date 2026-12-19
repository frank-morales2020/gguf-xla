"""Stop tokens against llama.cpp's llama_vocab_is_eog (needs `pip install llama-cpp-python`).

Many GGUF files name only one end token in their metadata; Gemma 4 files, for example, do not name <turn|>.
Each case writes the end-token names of one model family into a real vocab and compares the whole set.

Run:  python tests/test_stop_tokens.py
"""
from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_vs_llamacpp import load_vocab, zoo_llama  # noqa: E402

CASES = {
    "plain llama": [],
    "llama 3": ["<|eot_id|>", "<|eom_id|>", "<|end_of_text|>"],
    "qwen": ["<|im_end|>", "<|endoftext|>"],
    "gemma 3": ["<end_of_turn>", "<eos>"],
    "gemma 4": ["<turn|>", "<eos>", "<|tool_response>"],
    "gpt-oss": ["<|return|>", "<|call|>", "<|end|>", "<|endoftext|>"],
    "phi (end only)": ["<|end|>", "<|endoftext|>"],
    "kimi": ["[EOT]", "[EOS]", "<|im_end|>"],
    "deepseek": ["<\uff5cend\u2581of\u2581sentence\uff5c>", "<|EOT|>"],
}


def main():
    from llama_cpp import Llama, llama_cpp as L

    from gguf_tpu.meta import read_metadata
    from gguf_tpu.spec import stop_token_ids
    tmp, fails = tempfile.mkdtemp(), 0
    for n, (name, extra) in enumerate(CASES.items()):
        vocab = load_vocab()
        vocab = {k: list(v) for k, v in vocab.items()}
        for i, t in enumerate(extra):
            vocab["tokens"][20000 + i], vocab["types"][20000 + i] = t, 3                  # control token
        path = os.path.join(tmp, f"{n}.gguf")
        zoo_llama().write(path, vocab)
        llm = Llama(model_path=path, vocab_only=True, verbose=False)
        v = L.llama_model_get_vocab(llm.model)
        want = tuple(i for i in range(len(vocab["tokens"])) if L.llama_vocab_is_eog(v, i))
        got = stop_token_ids(read_metadata(path))
        ok = got == want
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:15s} {[vocab['tokens'][i] for i in got]}"
              + ("" if ok else f"  llama.cpp: {[vocab['tokens'][i] for i in want]}"), flush=True)
    print("\nALL PASSED" if not fails else f"\n{fails} FAILURE(S)")
    return fails


if __name__ == "__main__":
    sys.exit(bool(main()))
