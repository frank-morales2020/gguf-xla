# gguf-xla

**gguf-xla is a universal GGUF runtime across hardware: the same file runs on TPU, GPU and CPU, in pure JAX, with no llama.cpp runtime.**

**Why I built it:** by 20 December 2026 I had published 47 continual learning models on Hugging Face, and more than 80% of their downloads were GGUF files. GGUF is the format people choose, because it runs on the computers they already have. But standard llama.cpp can't run those files on a TPU, even though Google offers TPUs in Colab. So I built gguf-xla: the same GGUF file, on a TPU, a GPU or a CPU.

- **17 model architectures**, each run with a real model ([list](#supported-architectures-verified-against-llamacpp-except-qwen4))
- **17 of 23 GGUF repositories passed on a single TPU chip**, with no failures; the other 6 were skipped: 3 too large for the chip, 2 with unsupported architectures, and 1 adapter file ([benchmark](#tpu-benchmark-23-gguf-repositories-on-one-chip))
- **11 models passed on a TPU, a GPU and a CPU:** 33 runs, no failures ([results](#11-models-on-tpu-gpu-and-cpu))
- **The same model gave the same text on CPU, GPU and TPU** ([results](#one-file-three-platforms), [notebook](https://github.com/frank-morales2020/AST/blob/main/GGUF_MP.ipynb))
- **Text, audio, images and LoRA adapters** ([notebook](https://colab.research.google.com/github/frank-morales2020/AST/blob/main/gguf_xla_070.ipynb))

Files are read with the `gguf` Python package and run in a pure-JAX engine. The design follows llama.cpp's compute graphs, and the tests compare against llama.cpp for every supported architecture except Qwen4.

The project is named `gguf-xla`; the Python package is still imported as `gguf_tpu`.

**Paper (version 2, gguf-xla 0.7.1):** F. Morales Aguilera, *gguf-xla: One GGUF File on TPU, GPU and CPU (formerly gguf-tpu)*, Zenodo, 2026.
[https://zenodo.org/records/25470143](https://zenodo.org/records/25470143) ·
DOI [10.5281/zenodo.25470143](https://doi.org/10.5281/zenodo.25470143) (see [Citation](#citation)).

**Version 1 (gguf-tpu 0.3.2):** F. Morales Aguilera, *gguf-tpu: Running GGUF Models on Google TPUs with JAX*, Zenodo, 2026.
DOI [10.5281/zenodo.25105120](https://doi.org/10.5281/zenodo.25105120).

**Try it in Colab:** [`TPU_TEST.ipynb`](https://github.com/frank-morales2020/AST/blob/main/TPU_TEST.ipynb)
(the *github-test* section installs the package and runs CellGemma end-to-end).

**Audio and Qwen3 demo:** on a [TPU v5e](https://colab.research.google.com/github/frank-morales2020/AST/blob/main/gguf-xla-complete-tpu.ipynb) or an [NVIDIA L4](https://colab.research.google.com/github/frank-morales2020/AST/blob/main/gguf_xla_complete.ipynb)
(Ultravox on a sound file, and Qwen3-4B).

**Image demo:** [Gemma 4 E2B on a TPU v5e](https://colab.research.google.com/github/frank-morales2020/AST/blob/main/gguf_xla_image_tpu.ipynb).

## How it works

TPUs can't run llama.cpp's quantized kernels (Q4_K, Q6_K, MXFP4, ...). So `gguf-xla`:

1. **Reads any GGUF file** and unpacks every llama.cpp quant type with `gguf-py`. Large tensors are processed in chunks on all CPU cores.
2. **Re-encodes the weights for the TPU** in one of three formats:
   - `bf16`: best quality
   - `int8`: half the memory
   - `int4`: a quarter of the memory, with group scales
   - `auto` (the default) picks the best format that fits.
3. **Runs a pure-JAX transformer that mirrors llama.cpp's compute graphs.** Each layer has its own configuration. Runs of identical layers are stacked and run with `lax.scan`, which keeps compile time low.
4. **Splits models across all TPU chips** automatically, with tensor parallelism for attention/FFN and expert parallelism for MoE.
5. **Builds the tokenizer from the vocab inside the GGUF file.** It matches llama.cpp on its official tokenizer test files, and PyTorch isn't needed. Gemma vocabularies are built natively (no transformers at all), and user-defined tokens, such as the gene names added by CellGemma, are matched whole before BPE, as in llama.cpp.

## Supported architectures (verified against llama.cpp, except Qwen4)

| GGUF `general.architecture` | Models | Notable features |
|---|---|---|
| `llama` | Llama 1/2/3/3.1+, Mistral 7B, Mixtral (MoE) | RoPE frequency factors, MoE |
| `qwen2`, `qwen3` | Qwen1.5/2/2.5, Qwen3 dense | QKV bias, Q/K norm |
| `qwen3moe` | Qwen3 MoE (30B-A3B, 235B-A22B, Coder) | Q/K norm, softmax-routed experts in every layer |
| `deepseek` | DeepSeek-MoE 16B | shared experts, dense first layers |
| `deepseek2` | DeepSeek-V2/V3-style MLA, Kimi-VL (text) | Multi-head Latent Attention (both tensor layouts), YaRN, sigmoid routing, expert groups |
| `gpt-oss` | gpt-oss-20b/120b | attention sinks, alternating sliding window, YaRN, `swiglu_oai`, expert biases |
| `gemma4` | Gemma 4 E2B/E4B/26B-A4B/31B, CellGemma E4B (gene vocabulary, see below) | per-layer embeddings, shared KV, mixed head sizes, dense + MoE branch, logit softcap |
| `gemma3` | Gemma 3 (text) | sliding-window and full layers with separate RoPE settings, Q/K norm, pre and post norms |
| `phi3` | Phi-3, Phi-3.5, Phi-4, Phi-4-mini | fused QKV, fused SwiGLU, LongRoPE factors (long or short set chosen by `max_seq_len`, as llama.cpp does by context size), partial RoPE |
| `granite` | Granite 3.x dense | embedding, attention, residual and logit multipliers |
| `glm4` | GLM-4-0414 | fused gate/up, post-norms, partial RoPE |
| `mistral3` | Mistral 3, Voxtral realtime (text decoder) | attention temperature, ada-norm |
| `muse-glimmer` | Muse Glimmer 30B (text) | sliding-window layers with RoPE, full layers without, output gate, pre and post norms, scaled and soft-capped logits |
| `bailingmoe2` | Ling/Ring 2.0, Sarvam | fused QKV, grouped sigmoid routing, expert bias |
| `qwen35` | Qwen3.5 dense (0.8B-27B) | Gated DeltaNet recurrent layers, gated attention, interleaved M-RoPE, padding-safe recurrent state |
| `qwen4exp` | Qwen4 MoE, text only (see notes) | hyper-connections, Gated DeltaNet + gated attention, shared expert, hashed n-gram embeddings |

**Every architecture in this table has been run with at least one real model:** eleven on a TPU (see the [TPU benchmark](#tpu-benchmark-23-gguf-repositories-on-one-chip) and, for `qwen3`, [this notebook](https://colab.research.google.com/github/frank-morales2020/AST/blob/main/gguf-xla-complete-tpu.ipynb)), and six on NVIDIA GPUs: `qwen4exp`, `muse-glimmer` ([notebook](https://colab.research.google.com/github/frank-morales2020/AST/blob/main/muse_glimmer_gguf_xla.ipynb)), and `gemma3`, `phi3`, `granite` and `qwen3moe` ([notebook](https://colab.research.google.com/github/frank-morales2020/AST/blob/main/gguf_xla_070.ipynb)).

**Qwen4 notes:**
- The scripts in `tests/qwen4/` compare a tiny random model with Hugging Face Transformers, not with llama.cpp.
- A full fine-tuned Qwen4-35B-A3B (60 GB Q8_0 GGUF, run as int8) generates text on one NVIDIA GPU (64 GB usable by JAX) at about 44 tok/s (greedy). Loading took about 12 minutes. Its output has not been compared with llama.cpp.
- Sparse attention runs as dense attention, so context is capped at the model's `attention.indexer.top_k`.
- The n-gram table stays in host RAM. Set `GGUF_TPU_PLE_DEVICE=1` to keep it on the accelerator.
- The MTP head, vision tower and `hidden_states()` are not supported.

**Not supported yet:**
- **Other recurrent hybrids:** `granitehybrid` (Mamba-2), `qwen35moe`.
- **Other MoE variants:** `granitemoe`, `phimoe`.
- **Custom architectures that llama.cpp doesn't have.**
- **Image encoders other than Gemma 4 E2B/E4B** ([Image input](#image-input)) **and audio encoders other than Ultravox** ([Audio input](#audio-input)): only the text decoder of those models runs.

## Install

**Colab (TPU, GPU or CPU) and machines where JAX already works:**

```bash
pip install git+https://github.com/frank-morales2020/gguf-xla.git transformers huggingface_hub
```

Colab TPU runtimes already ship JAX for TPU. Don't reinstall `jax[tpu]` there.

**Machines without JAX:** the command above installs JAX for CPU. For an accelerator, use one of these:

```bash
pip install "gguf-xla[tpu] @ git+https://github.com/frank-morales2020/gguf-xla.git" transformers huggingface_hub   # Cloud TPU VM
pip install "gguf-xla[gpu] @ git+https://github.com/frank-morales2020/gguf-xla.git" transformers huggingface_hub   # NVIDIA GPU (CUDA 13)
```

## Use

Every Python example downloads what it needs and can be pasted into a Colab cell. In a notebook, put `!` before the shell commands. Restart the session before loading a different model, so the previous one frees its memory.

```python
!wget -nc -q --show-progress -P /content https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf

from gguf_tpu import GGUFModel

m = GGUFModel.from_file("/content/Qwen3-4B-Q4_K_M.gguf")
print(m.generate("The capital of France is", max_new_tokens=50, temperature=0.0))
```

From the command line:

```bash
hf download Qwen/Qwen3-4B-GGUF Qwen3-4B-Q4_K_M.gguf --local-dir .
python -m gguf_tpu Qwen3-4B-Q4_K_M.gguf "Explain TPUs in one paragraph" --chat -n 200
python -m gguf_tpu Qwen3-4B-Q4_K_M.gguf "Hello" --dtype int4 --ctx 4096
```

**Tokenizer only:** `tests/data/vocab-llama-spm.gguf` has a vocabulary and no weights, so it can tokenize but not generate text:

```python
!git clone -q https://github.com/frank-morales2020/gguf-xla.git /content/gguf-xla

from gguf_tpu.tokenizer import load_tokenizer

tok = load_tokenizer("/content/gguf-xla/tests/data/vocab-llama-spm.gguf")
ids = tok.encode("The capital of France is", add_special_tokens=False)
print(ids)                                             # [450, 7483, 310, 3444, 338]
print(tok.decode(ids))                                 # The capital of France is
```

**LoRA adapters** (llama.cpp's GGUF adapter format, applied at run time exactly like llama.cpp, so the
base weights stay loaded and adapters can be swapped):

```python
from huggingface_hub import hf_hub_download
from gguf_tpu import GGUFModel

REPO = "frankmorales2020/gov-mask-qwen3p5-4b-text13-gguf"
base   = hf_hub_download(REPO, "base/Qwen3.5-4B-Q4_K_M.gguf")
task03 = hf_hub_download(REPO, "seed125/adapters/task_03-f32.gguf")
task07 = hf_hub_download(REPO, "seed125/adapters/task_07-f32.gguf")

m = GGUFModel.from_file(base, lora=task03, max_seq_len=512)

ids = m.tokenizer.encode("The stock market rose sharply today", add_special_tokens=False)
a = m.logits(ids)

m.set_lora(task07)      # swap adapter
b = m.logits(ids)

m.set_lora(None)        # remove it: back to the base model
c = m.logits(ids)

print("task_03 vs task_07, max difference:", abs(a - b).max())
print("task_07 vs base,    max difference:", abs(b - c).max())
```

These are the [13 classification adapters for Qwen3.5-4B](#qwen35-4b-with-13-lora-adapters-classification). A class label also needs the task's linear head from `seed125/heads.pt`.

**Embeddings**: per-token final hidden states, the same values as llama.cpp with
`embedding=True, pooling_type=LLAMA_POOLING_TYPE_NONE`:

```python
E = m.embeddings(m.encode("some text"))      # m: any loaded model; (n_tokens, n_embd), float32
```

**Hidden states of every layer**, in the Hugging Face `output_hidden_states` layout
(`[0]` = input embeddings, `[i]` = output of layer i-1, `[-1]` = final normed states):

```python
H = m.hidden_states(m.encode("some text"))   # (n_layers + 1, n_tokens, n_embd), float32
mid_mean = H[H.shape[0] // 2].mean(0)       # e.g. mean-pooled mid-layer features
```

## Audio input

Ask questions about a sound file with an [Ultravox](https://huggingface.co/ggml-org/ultravox-v0_5-llama-3_2-1b-GGUF) model: a text GGUF plus its `mmproj` audio encoder. Files are read with `ffmpeg`; you can also pass 16 kHz mono samples.

```python
from urllib.request import urlretrieve
from huggingface_hub import hf_hub_download
from gguf_tpu import GGUFModel

REPO = "ggml-org/ultravox-v0_5-llama-3_2-1b-GGUF"
urlretrieve("https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/test-2.mp3", "speech.mp3")   # or your own file
m = GGUFModel.from_file(hf_hub_download(REPO, "Llama-3.2-1B-Instruct-Q8_0.gguf"))
m.load_audio(hf_hub_download(REPO, "mmproj-ultravox-v0_5-llama-3_2-1b-f16.gguf"))
answer = m.chat("What is being said?", audio="speech.mp3")
```

```bash
hf download ggml-org/ultravox-v0_5-llama-3_2-1b-GGUF Llama-3.2-1B-Instruct-Q8_0.gguf mmproj-ultravox-v0_5-llama-3_2-1b-f16.gguf --local-dir .
python -m gguf_tpu Llama-3.2-1B-Instruct-Q8_0.gguf "What is being said?" --mmproj mmproj-ultravox-v0_5-llama-3_2-1b-f16.gguf --audio speech.mp3
```

Every 30 seconds of audio uses 188 tokens of context. In `tests/test_audio.py`, tiny random models match llama.cpp's audio embeddings (cosine ≥ 0.999999 in float32) and greedy decoding.

The real Ultravox 0.5 (Llama 3.2 1B, Q8_0 run as bf16) on one short MP3, from the [TPU](https://colab.research.google.com/github/frank-morales2020/AST/blob/main/gguf-xla-complete-tpu.ipynb) and [GPU](https://colab.research.google.com/github/frank-morales2020/AST/blob/main/gguf_xla_complete.ipynb) notebooks:

| Request | TPU v5e (1 chip) | NVIDIA L4 |
|---|---|---|
| Transcribe the audio (first request, includes compiling) | 199.3 tok/s, first token after 18.4 s | 48.8 tok/s, first token after 48.5 s |
| Answer a question about it | 199.0 tok/s, first token after 0.24 s | 49.3 tok/s, first token after 0.62 s |

Both gave the same text for both requests. This output has not been compared with llama.cpp. Other audio models (Voxtral, Gemma 4, Qwen) are not supported yet.

## Image input

Ask questions about a picture with Gemma 4 E2B or E4B: the text GGUF plus its `mmproj` file, for example from [`ggml-org/gemma-4-E2B-it-GGUF`](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF). Needs `pillow`.

```python
from urllib.request import urlretrieve
from huggingface_hub import hf_hub_download
from gguf_tpu import GGUFModel

REPO = "ggml-org/gemma-4-E2B-it-GGUF"
urlretrieve("https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/mtmd/test-1.jpeg", "photo.jpg")   # or your own file
m = GGUFModel.from_file(hf_hub_download(REPO, "gemma-4-E2B-it-Q8_0.gguf"))
m.load_vision(hf_hub_download(REPO, "mmproj-gemma-4-E2B-it-BF16.gguf"))
answer = m.chat("What is the main headline in this image?", image="photo.jpg")     # or a list of images
```

```bash
hf download ggml-org/gemma-4-E2B-it-GGUF gemma-4-E2B-it-Q8_0.gguf mmproj-gemma-4-E2B-it-BF16.gguf --local-dir .
python -m gguf_tpu gemma-4-E2B-it-Q8_0.gguf "Describe this image." --mmproj mmproj-gemma-4-E2B-it-BF16.gguf --image photo.jpg
```

An image uses 70 to 280 tokens of context; `load_vision(..., max_tokens=...)` changes the upper limit. In `tests/test_vision.py`, tiny random models match llama.cpp's image embeddings (cosine ≥ 0.999999 in float32) and greedy decoding for seven image sizes, two images in one prompt, and a photo.

The real Gemma 4 E2B (Q8_0 run as bf16) on one TPU v5e chip read the headline of a [newspaper front page](https://github.com/ggml-org/llama.cpp/blob/master/tools/mtmd/test-1.jpeg) correctly at about 127 tok/s (first token after 15 s including compiling, 0.08 s for the next question; [notebook](https://colab.research.google.com/github/frank-morales2020/AST/blob/main/gguf_xla_image_tpu.ipynb)). It got a smaller detail wrong when describing the page, and this output has not been compared with llama.cpp.

Not supported yet: images with the larger Gemma 4 models, and Gemma 4's audio encoder.

## Memory guide (weights only; the KV cache comes on top)

| Params | bf16 | int8 | int4 | One v5e chip (16 GB)? |
|---|---|---|---|---|
| 0.5–3B | 1–6 GB | 0.5–3 GB | 0.3–1.7 GB | ✅ bf16 |
| 7–8B | ~16 GB | ~8 GB | ~4.5 GB | ✅ int8 |
| 16–21B (MoE) | 32–42 GB | 16–21 GB | 9–12 GB | ✅ int4 |
| 25–32B | 50–64 GB | 25–32 GB | 14–18 GB | ⚠️ int4 borderline; use v5e-4/8 |
| 70B+ | 140 GB+ | 70 GB+ | 39 GB+ | ❌ needs a multi-chip slice |

**Large models on a GPU:** JAX uses 75% of a GPU's memory by default. If a model almost fits, set these before importing JAX. This is how the 28B Muse Glimmer ran on an L4 ([notebook](https://colab.research.google.com/github/frank-morales2020/AST/blob/main/muse_glimmer_gguf_xla.ipynb)):

```python
import os
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.95"
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"
```

## One file, three platforms

The same GGUF file and script on CPU, GPU and TPU in Colab: Llama-3.2-3B-Instruct (Q8_0, run as bf16), 64 new tokens, greedy:

| Platform | Device | Load | First run (compile) | Speed |
|---|---|---|---|---|
| CPU | Colab CPU | 50 s | 22.9 s | about 0.4 tok/s |
| GPU | NVIDIA L4 | 57 s | 9.0 s | about 18 tok/s |
| TPU | TPU v5e (1 chip) | 49 s | 2.4 s | about 98 tok/s |

All three produced the same text, with finite embeddings and per-layer hidden states. Speeds are new tokens divided by total generation time, including the prompt, from a single run. Run with version 0.3.2 (`gguf-tpu`); version 0.3.3 adds Qwen4 and does not change the code for other models.

[Notebook with the code and output](https://github.com/frank-morales2020/AST/blob/main/GGUF_MP.ipynb). Its printed speeds are lower because the script subtracts the prompt tokens from the count; the table uses all 64 new tokens.

## 11 models on TPU, GPU and CPU

Eleven GGUF models, each run in its own process on three Colab machines on 20 December 2026. **All 33 runs passed** (speeds in tokens per second):

| Model | Design | Weights | TPU v5e (1 chip) | NVIDIA L4 | CPU (8 threads) |
|---|---|---|---:|---:|---:|
| Qwen3-4B | dense | bf16 | **54.9** | 11.1 | 0.35 |
| Qwen3-8B | dense | int8 | **51.0** | 11.5 | 0.14 |
| Llama-3.2-3B | dense | bf16 | **69.0** | 14.8 | 0.26 |
| Gemma-4-E4B | dense | int8 | **40.1** | 24.8 | 0.26 |
| Mistral-7B-v0.3 | dense | int8 | **59.8** | 11.5 | 0.19 |
| DeepSeek-R1-8B | dense | int8 | **52.8** | 11.3 | 0.17 |
| GLM-4-9B | dense | int8 | **46.2** | 10.1 | 0.16 |
| Sarvam-1 | dense | bf16 | **81.4** | 17.7 | 0.40 |
| DeepSeek-Coder-V2-Lite | mixture of experts | int4 | 20.5 | **25.5** | 0.14 |
| Kimi-VL-A3B-Thinking | mixture of experts | int4 | 20.4 | **25.4** | 0.15 |
| GPT-OSS-20B | mixture of experts | int4 | 22.9 | **45.7** | 0.32 |

- **Dense models were faster on the TPU:** all eight, by 1.6 to 5.2 times over the L4.
- **Mixture-of-experts models were faster on the L4:** all three, by 1.2 to 2.0 times. They are also the only models here that ran as int4.
- **What "passed" means:** the model loaded and gave the right answer. The TPU and GPU runs used a multi-step arithmetic problem (Sarvam-1, a base model, continued short texts instead). The CPU runs used a simpler question.
- **Speeds:** greedy, one sequence at a time. TPU and GPU figures are the median of 3 runs with a 4,096-token context; Sarvam-1's are approximate, because its reply was only 11 tokens. CPU figures come from one 8-token run with a 512-token context, so they show that the models run, not a like-for-like comparison.
- **Tokenizer fixes:** these runs used version 0.7.0 with two small tokenizer fixes in the benchmark scripts, for DeepSeek-R1-8B and GLM-4-9B. Version 0.7.1 includes both fixes, so `m.chat()` no longer needs them; both real models were checked with it on an NVIDIA GPU.

Notebooks with the code and output: [TPU](https://github.com/frank-morales2020/AST/blob/main/gguf_xla_11_models_tpu.ipynb) · [GPU](https://github.com/frank-morales2020/AST/blob/main/gguf_xla_11_models_gpu.ipynb) · [CPU](https://github.com/frank-morales2020/AST/blob/main/gguf_xla_11_models_cpu.ipynb)

## TPU benchmark: 23 GGUF repositories on one chip

Every GGUF repository in one Hugging Face registry ([`frankmorales2020`](https://huggingface.co/frankmorales2020)), run on a single TPU v6e chip (33.6 GB) on 12 December 2026 with version 0.3.2, when the project was named `gguf-tpu`:

| Outcome | Repositories |
|---|---|
| Passed | 17 (10 architectures, 0.49B to 32.57B parameters) |
| Skipped: larger than 34 GB even at int4 | 3 |
| Skipped: architecture not supported | 2 |
| Skipped: adapter file, not a model | 1 |
| Failed | 0 |

A selection of the passing models, plus Qwen3, Muse Glimmer and Qwen4, which were run separately (greedy, one sequence at a time). `auto` chose the format, except for Qwen4, where int8 was set by hand:

| Model | Arch | Params | Run on | Format | Speed |
|---|---|---|---|---|---|
| qwen2.5-0.5b-topo-governed | `qwen2` | 0.49B | TPU v6e | bf16 | 660.8 tok/s |
| gov-mask-qwen3p5-4b-text13 | `qwen35` | 4.33B | TPU v6e | bf16 | 121.3 tok/s |
| mistral-7b-text-to-sql | `llama` | 7.24B | TPU v6e | bf16 | 73.5 tok/s |
| gemma-4-e4b-unesco-optimized | `gemma4` | 7.52B | TPU v6e | bf16 | 109.8 tok/s |
| deepseek-moe-16b-topo-cbp-merged | `deepseek` | 16.38B | TPU v6e | int8 | 19.0 tok/s |
| gpt-oss-20b-topo-governed | `gpt-oss` | 20.91B | TPU v6e | int8 | 14.3 tok/s |
| qwen3.8-27b-topocbp | `qwen35` | 26.90B | TPU v6e | int4 | 9.1 tok/s |
| GLM-4-32B-0414-topo-triton | `glm4` | 32.57B | TPU v6e | int4 | 7.5 tok/s |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-GGUF) | `qwen3` | 4B | TPU v5e | bf16 | 64.3 tok/s |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-GGUF) | `qwen3` | 4B | NVIDIA L4 | bf16 | 12.4 tok/s |
| muse-glimmer-30b-topo-governed-cbp-fineweb | `muse-glimmer` | 27.85B | NVIDIA L4 | int4 | 1.6 tok/s |
| gov-mask-qwen4-35b-a3b-seed125 | `qwen4exp` | 35B + n-gram table | NVIDIA GPU, 64 GB usable | int8 | about 44 tok/s |
| [Gemma 3 1B](https://huggingface.co/unsloth/gemma-3-1b-it-GGUF) | `gemma3` | 1B | NVIDIA GPU | bf16 | about 82 tok/s |
| [Phi-4-mini](https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF) | `phi3` | 3.8B | NVIDIA GPU | bf16 | about 10.7 tok/s |
| [Granite 3.3 2B](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct-GGUF) | `granite` | 2.5B | NVIDIA GPU | bf16 | about 22.8 tok/s |
| [Qwen3-30B-A3B](https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF) | `qwen3moe` | 30.5B | NVIDIA GPU | int4 | 114.9 tok/s (8 tokens only) |

- **What "passed" means:** the model loaded, generated text, and returned finite logits, embeddings and per-layer hidden states. This benchmark did not compare outputs with llama.cpp; see [Tests](#tests) for that.
- **Two passes have caveats:** `sarvam-30b` ran from token ids because its tokenizer could not be rebuilt, and `voxtral-mini-4b` gave an empty reply to a text-only chat prompt.
- **The rows marked NVIDIA were not part of this TPU benchmark.** Muse Glimmer (skipped there, supported since 0.6.0), Qwen4, Gemma 3, Phi-4-mini, Granite 3.3 and Qwen3-30B-A3B have only been run on GPUs so far. The last four were run in [this notebook](https://colab.research.google.com/github/frank-morales2020/AST/blob/main/gguf_xla_070.ipynb); their output has not been compared with llama.cpp.

[Paper](https://doi.org/10.5281/zenodo.25129465) · [Results](https://github.com/frank-morales2020/AST/blob/main/tpu_registry_results.json) · [Script](https://github.com/frank-morales2020/AST/blob/main/tpu-registry-test-v2.py)

<details>
<summary><b>All 25 GGUF models in the registry (19 December 2026): 20 have been run with this library</b></summary>

The 23 benchmarked repositories plus two published later.

| Model | Arch | Params | Run on | Result |
|---|---|---|---|---|
| [`qwen2.5-0.5b-topo-governed-cbp-fineweb-GGUF`](https://huggingface.co/frankmorales2020/qwen2.5-0.5b-topo-governed-cbp-fineweb-GGUF) | `qwen2` | 0.49B | TPU v6e | bf16, 660.8 tok/s |
| [`TOPO2026-gov_mask_tf5-taskfree-Qwen2.5-0.5B-13tasks-GGUF`](https://huggingface.co/frankmorales2020/TOPO2026-gov_mask_tf5-taskfree-Qwen2.5-0.5B-13tasks-GGUF) | `qwen2` | 0.63B | TPU v6e | bf16, 646.3 tok/s |
| [`voxtral-mini-4b-realtime-2602-topo-triton-GGUF`](https://huggingface.co/frankmorales2020/voxtral-mini-4b-realtime-2602-topo-triton-GGUF) | `mistral3` | 3.43B | TPU v6e | bf16, 146.1 tok/s; empty reply to a text-only chat prompt |
| [`gov-mask-tpu-qwen3p5-4b-text13-gguf`](https://huggingface.co/frankmorales2020/gov-mask-tpu-qwen3p5-4b-text13-gguf) | `qwen35` | 4B | TPU v5e | 87.86% mean accuracy over 13 tasks (Q4_K_M) |
| [`gov-mask-qwen3p5-4b-text13-gguf`](https://huggingface.co/frankmorales2020/gov-mask-qwen3p5-4b-text13-gguf) | `qwen35` | 4.33B | TPU v6e | bf16, 121.3 tok/s |
| [`mistral-7b-text-to-sql-topo-Q8_0-GGUF`](https://huggingface.co/frankmorales2020/mistral-7b-text-to-sql-topo-Q8_0-GGUF) | `llama` | 7.24B | TPU v6e | bf16, 73.5 tok/s |
| [`gemma-4-e4b-unesco-optimized-GGUF`](https://huggingface.co/frankmorales2020/gemma-4-e4b-unesco-optimized-GGUF) | `gemma4` | 7.52B | TPU v6e | bf16, 109.8 tok/s |
| [`nemotron-3.5-bolt-e4b-topo-governed-fineweb-gguf`](https://huggingface.co/frankmorales2020/nemotron-3.5-bolt-e4b-topo-governed-fineweb-gguf) | `gemma4` | 7.52B | TPU v6e | bf16, 109.6 tok/s |
| [`certified-scorpion-topo-cbp-qwen-master-GGUF`](https://huggingface.co/frankmorales2020/certified-scorpion-topo-cbp-qwen-master-GGUF) | `qwen2` | 7.62B | TPU v6e | bf16, 75.2 tok/s |
| [`Kimi-VL-A3B-Instruct-alpaca-ft-GGUF`](https://huggingface.co/frankmorales2020/Kimi-VL-A3B-Instruct-alpaca-ft-GGUF) | `deepseek2` | 15.96B | TPU v6e | int8, 18.9 tok/s |
| [`deepseek-moe-16b-topo-cbp-merged-gguf`](https://huggingface.co/frankmorales2020/deepseek-moe-16b-topo-cbp-merged-gguf) | `deepseek` | 16.38B | TPU v6e | int8, 19.0 tok/s |
| [`deepseek-moe-16b-base-ast-aligned-nolora-GGUF`](https://huggingface.co/frankmorales2020/deepseek-moe-16b-base-ast-aligned-nolora-GGUF) | `deepseek` | 16.38B | TPU v6e | int8, 19.0 tok/s |
| [`deepseek-moe-16b-base-ast-aligned-nolora-GGUF-pnas`](https://huggingface.co/frankmorales2020/deepseek-moe-16b-base-ast-aligned-nolora-GGUF-pnas) | `deepseek` | 16.38B | TPU v6e | int8, 19.0 tok/s |
| [`gpt-oss-20b-topo-governed-cbp-new-version2-gguf`](https://huggingface.co/frankmorales2020/gpt-oss-20b-topo-governed-cbp-new-version2-gguf) | `gpt-oss` | 20.91B | TPU v6e | int8, 14.3 tok/s |
| [`Gemma-4-26B-A4B-alpaca-topo-epoch-1-Q8_0-GGUF`](https://huggingface.co/frankmorales2020/Gemma-4-26B-A4B-alpaca-topo-epoch-1-Q8_0-GGUF) | `gemma4` | 25.23B | TPU v6e | int8, 11.8 tok/s |
| [`qwen3.8-27b-topocbp-gguf`](https://huggingface.co/frankmorales2020/qwen3.8-27b-topocbp-gguf) | `qwen35` | 26.90B | TPU v6e | int4, 9.1 tok/s |
| [`sarvam-30b-topo-governed-gguf`](https://huggingface.co/frankmorales2020/sarvam-30b-topo-governed-gguf) | `bailingmoe2` | 32.15B | TPU v6e | int4, 16.5 tok/s; token ids only, tokenizer not rebuilt |
| [`GLM-4-32B-0414-topo-triton-Q8_0-GGUF`](https://huggingface.co/frankmorales2020/GLM-4-32B-0414-topo-triton-Q8_0-GGUF) | `glm4` | 32.57B | TPU v6e | int4, 7.5 tok/s |
| [`muse-glimmer-30b-topo-governed-cbp-fineweb-gguf`](https://huggingface.co/frankmorales2020/muse-glimmer-30b-topo-governed-cbp-fineweb-gguf) | `muse-glimmer` | 27.85B | NVIDIA L4 | int4, 1.6 tok/s |
| [`gov-mask-qwen4-35b-a3b-seed125-gguf`](https://huggingface.co/frankmorales2020/gov-mask-qwen4-35b-a3b-seed125-gguf) | `qwen4exp` | 35B + n-gram table | NVIDIA GPU, 64 GB usable | int8, about 44 tok/s |

**Not run:**

| Model | Reason |
|---|---|
| [`deepseek-r1-distill-llama-70b-topo-governed-q8_0-gguf`](https://huggingface.co/frankmorales2020/deepseek-r1-distill-llama-70b-topo-governed-q8_0-gguf) | larger than 34 GB even at int4; needs several chips |
| [`mixtral-8x22b-instruct-v0.1-topo-cbp-GGUF`](https://huggingface.co/frankmorales2020/mixtral-8x22b-instruct-v0.1-topo-cbp-GGUF) | larger than 34 GB even at int4; needs several chips |
| [`TOPO2026-gov_mask-STL10-13tasks-Q8_0-GGUF`](https://huggingface.co/frankmorales2020/TOPO2026-gov_mask-STL10-13tasks-Q8_0-GGUF) | adapter file, not a standalone model |
| [`llama-3.1-70b-topo-governed-gguf`](https://huggingface.co/frankmorales2020/llama-3.1-70b-topo-governed-gguf) | larger than 34 GB even at int4; needs several chips |
| [`granite-4.0-h-small-topo-triton-Q8_0-GGUF`](https://huggingface.co/frankmorales2020/granite-4.0-h-small-topo-triton-Q8_0-GGUF) | architecture `granitehybrid` not supported yet |

</details>

## GGUF model portfolio

Download statistics for all 25 public GGUF models published by [`frankmorales2020`](https://huggingface.co/frankmorales2020) on Hugging Face, as of 20 December 2026. Over the last 30 days they were downloaded about 607 times a day. Of these, 24 belong to a collection of 47 continual learning models, where GGUF files account for 82% of all downloads.

| Model | All-Time | Recent (30D) | 30D Share (%) | Age (Days) | Downloads/Day | Created |
|---|---:|---:|---:|---:|---:|---|
| [`gemma-4-e4b-unesco-optimized-GGUF`](https://huggingface.co/frankmorales2020/gemma-4-e4b-unesco-optimized-GGUF) | 4,074 | 4,074 | 100.0% | 18 | 226.33 | 2026-12-02 |
| [`gov-mask-tpu-qwen3p5-4b-text13-gguf`](https://huggingface.co/frankmorales2020/gov-mask-tpu-qwen3p5-4b-text13-gguf) | 2,550 | 2,550 | 100.0% | 5 | 510.00 | 2026-12-14 |
| [`gov-mask-qwen3p5-4b-text13-gguf`](https://huggingface.co/frankmorales2020/gov-mask-qwen3p5-4b-text13-gguf) | 1,849 | 1,849 | 100.0% | 9 | 205.44 | 2026-12-11 |
| [`gov-mask-qwen4-35b-a3b-seed125-gguf`](https://huggingface.co/frankmorales2020/gov-mask-qwen4-35b-a3b-seed125-gguf) | 1,401 | 1,401 | 100.0% | 2 | 700.50 | 2026-12-18 |
| [`certified-scorpion-topo-cbp-qwen-master-GGUF`](https://huggingface.co/frankmorales2020/certified-scorpion-topo-cbp-qwen-master-GGUF) | 1,105 | 243 | 22.0% | 56 | 19.73 | 2026-10-25 |
| [`deepseek-moe-16b-topo-cbp-merged-gguf`](https://huggingface.co/frankmorales2020/deepseek-moe-16b-topo-cbp-merged-gguf) | 1,067 | 324 | 30.4% | 38 | 28.08 | 2026-11-12 |
| [`nemotron-3.5-bolt-e4b-topo-governed-fineweb-gguf`](https://huggingface.co/frankmorales2020/nemotron-3.5-bolt-e4b-topo-governed-fineweb-gguf) | 958 | 354 | 37.0% | 54 | 17.74 | 2026-10-27 |
| [`qwen2.5-0.5b-topo-governed-cbp-fineweb-GGUF`](https://huggingface.co/frankmorales2020/qwen2.5-0.5b-topo-governed-cbp-fineweb-GGUF) | 818 | 818 | 100.0% | 18 | 45.44 | 2026-12-02 |
| [`Kimi-VL-A3B-Instruct-alpaca-ft-GGUF`](https://huggingface.co/frankmorales2020/Kimi-VL-A3B-Instruct-alpaca-ft-GGUF) | 805 | 805 | 100.0% | 27 | 29.81 | 2026-11-23 |
| [`muse-glimmer-30b-topo-governed-cbp-fineweb-gguf`](https://huggingface.co/frankmorales2020/muse-glimmer-30b-topo-governed-cbp-fineweb-gguf) | 778 | 329 | 42.3% | 51 | 15.25 | 2026-10-30 |
| [`TOPO2026-gov_mask_tf5-taskfree-Qwen2.5-0.5B-13tasks-GGUF`](https://huggingface.co/frankmorales2020/TOPO2026-gov_mask_tf5-taskfree-Qwen2.5-0.5B-13tasks-GGUF) | 752 | 752 | 100.0% | 19 | 39.58 | 2026-12-01 |
| [`voxtral-mini-4b-realtime-2602-topo-triton-GGUF`](https://huggingface.co/frankmorales2020/voxtral-mini-4b-realtime-2602-topo-triton-GGUF) | 739 | 739 | 100.0% | 26 | 28.42 | 2026-11-24 |
| [`deepseek-r1-distill-llama-70b-topo-governed-q8_0-gguf`](https://huggingface.co/frankmorales2020/deepseek-r1-distill-llama-70b-topo-governed-q8_0-gguf) | 643 | 308 | 47.9% | 42 | 15.31 | 2026-11-08 |
| [`mixtral-8x22b-instruct-v0.1-topo-cbp-GGUF`](https://huggingface.co/frankmorales2020/mixtral-8x22b-instruct-v0.1-topo-cbp-GGUF) | 627 | 190 | 30.3% | 46 | 13.63 | 2026-11-04 |
| [`TOPO2026-gov_mask-STL10-13tasks-Q8_0-GGUF`](https://huggingface.co/frankmorales2020/TOPO2026-gov_mask-STL10-13tasks-Q8_0-GGUF) | 594 | 594 | 100.0% | 18 | 33.00 | 2026-12-01 |
| [`gpt-oss-20b-topo-governed-cbp-new-version2-gguf`](https://huggingface.co/frankmorales2020/gpt-oss-20b-topo-governed-cbp-new-version2-gguf) | 588 | 233 | 39.6% | 50 | 11.76 | 2026-10-31 |
| [`llama-3.1-70b-topo-governed-gguf`](https://huggingface.co/frankmorales2020/llama-3.1-70b-topo-governed-gguf) | 562 | 231 | 41.1% | 47 | 11.96 | 2026-11-02 |
| [`Gemma-4-26B-A4B-alpaca-topo-epoch-1-Q8_0-GGUF`](https://huggingface.co/frankmorales2020/Gemma-4-26B-A4B-alpaca-topo-epoch-1-Q8_0-GGUF) | 551 | 551 | 100.0% | 29 | 19.00 | 2026-11-21 |
| [`GLM-4-32B-0414-topo-triton-Q8_0-GGUF`](https://huggingface.co/frankmorales2020/GLM-4-32B-0414-topo-triton-Q8_0-GGUF) | 520 | 520 | 100.0% | 28 | 18.57 | 2026-11-22 |
| [`qwen3.8-27b-topocbp-gguf`](https://huggingface.co/frankmorales2020/qwen3.8-27b-topocbp-gguf) | 399 | 263 | 65.9% | 35 | 11.40 | 2026-11-14 |
| [`sarvam-30b-topo-governed-gguf`](https://huggingface.co/frankmorales2020/sarvam-30b-topo-governed-gguf) | 365 | 194 | 53.2% | 42 | 8.69 | 2026-11-07 |
| [`granite-4.0-h-small-topo-triton-Q8_0-GGUF`](https://huggingface.co/frankmorales2020/granite-4.0-h-small-topo-triton-Q8_0-GGUF) | 345 | 345 | 100.0% | 27 | 12.78 | 2026-11-23 |
| [`mistral-7b-text-to-sql-topo-Q8_0-GGUF`](https://huggingface.co/frankmorales2020/mistral-7b-text-to-sql-topo-Q8_0-GGUF) | 257 | 173 | 67.3% | 31 | 8.29 | 2026-11-19 |
| [`deepseek-moe-16b-base-ast-aligned-nolora-GGUF`](https://huggingface.co/frankmorales2020/deepseek-moe-16b-base-ast-aligned-nolora-GGUF) | 206 | 206 | 100.0% | 26 | 7.92 | 2026-11-24 |
| [`deepseek-moe-16b-base-ast-aligned-nolora-GGUF-pnas`](https://huggingface.co/frankmorales2020/deepseek-moe-16b-base-ast-aligned-nolora-GGUF-pnas) | 158 | 158 | 100.0% | 25 | 6.32 | 2026-11-25 |
| **TOTAL** | **22,711** | **18,204** | **80.2%** | N/A | N/A | N/A |

## Tests

```bash
git clone https://github.com/frank-morales2020/gguf-xla.git
cd gguf-xla
pip install -e . transformers pillow llama-cpp-python
python tests/test_against_reference.py   # NumPy reference (no llama.cpp needed)
python tests/test_vs_llamacpp.py          # every architecture except Qwen4 vs llama.cpp
python tests/test_lora_embed.py           # LoRA adapters + embeddings vs llama.cpp
python tests/test_hidden_states.py        # per-layer hidden states vs llama.cpp's l_out tensors
python tests/test_audio.py                # audio input vs llama.cpp's libmtmd
python tests/test_vision.py               # image input vs llama.cpp's libmtmd
python tests/test_tokenizer_gemma3.py     # Gemma 1-3, Phi-3 and Granite tokenizers vs llama.cpp
python tests/test_tokenizer_bpe.py        # DeepSeek and GLM-4 tokenizers vs llama.cpp
python tests/test_stop_tokens.py          # end-of-answer tokens vs llama.cpp
python tests/test_tokenizer_gemma4.py     # native Gemma 4 tokenizer + user-defined (gene) tokens vs llama.cpp
```

`test_vs_llamacpp.py` builds tiny random models of each architecture except Qwen4 as real GGUF files, using llama.cpp's own tensor names, shapes and metadata. For each one it checks:
- **Accuracy:** gguf-xla matches llama.cpp to cosine 1.000000 in float32, with identical greedy decoding (KV cache and MoE decode path).
- **Weight formats:** bf16 (2-device sharded), int8 and int4 all stay close to llama.cpp.

All 102 checks pass. (`tests/data/vocab-llama-spm.gguf` is llama.cpp's MIT-licensed tokenizer test vocab.)

`test_lora_embed.py` checks LoRA adapters (every matmul, token_embd, output, mixed ranks) and
per-token embeddings against llama.cpp on a `qwen35` and a `llama` model: cosine 1.000000 in float32,
identical greedy decoding with the adapter, and `set_lora(None)` restores the base model.

`test_hidden_states.py` captures every layer's output tensor (`l_out-i`) from llama.cpp's compute
graph and compares it with `hidden_states()` on `gemma4`, `llama` and `qwen35` models: cosine
1.000000 in float32 and ≥ 0.9995 in bf16 for every layer.

`test_tokenizer_bpe.py` (added in 0.7.1) compares DeepSeek and GLM-4 tokenization with llama.cpp, using
llama.cpp's own vocab files: more than 300 texts per vocabulary, including chat prompts with special
tokens, all give identical token ids.

`test_tokenizer_gemma4.py` uses llama.cpp's Gemma 4 tokenizer test vocab (taken from a local
llama.cpp checkout or downloaded once): llama.cpp's own 46 test cases, 300 random texts against
llama-cpp-python, and a CellGemma-style vocab with gene names appended as user-defined tokens
(every gene is one token; 503/503 gene lists identical to llama.cpp).

**Models whose added tokens live inside the main vocabulary** (CellGemma's gene names, for
example) are written by llama.cpp's converter as ordinary tokens, so llama.cpp and gguf-xla would
split them. Mark them `USER_DEFINED` in the GGUF's `tokenizer.ggml.token_type` (a metadata-only
edit) and both tokenize like the model's `tokenizer.json`.

### Real models, checked against llama.cpp (Colab TPU)

```python
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")

!git clone -q https://github.com/frank-morales2020/gguf-xla.git /content/gguf-xla
%cd /content/gguf-xla
!pip install -q gguf transformers sentencepiece huggingface_hub llama-cpp-python
%run tests/real_model_test.py             # all supported registry models that fit one chip
# or pick models:  %run tests/real_model_test.py gpt-oss-20b-topo-governed-cbp-new-version2-gguf
```

Results on a single TPU v5e chip, version 0.1 (before int4 and the new architectures):

| Model | Arch | Mode | Match with llama.cpp | Speed |
|---|---|---|---|---|
| qwen2.5-0.5b-topo-governed | qwen2 | bf16 | cos 0.9992 | 234 tok/s |
| TOPO2026 Qwen2.5-0.5B 13tasks | qwen2 | bf16 | cos 0.9993 | 228 tok/s |
| mistral-7b-text-to-sql (Q8_0) | llama | int8 | cos 1.0000 | 83 tok/s |
| certified-scorpion (BF16) | qwen2 | int8 | cos 0.9992 | 77 tok/s |

### Qwen3.5-4B with 13 LoRA adapters (classification)

[`gov-mask-qwen3p5-4b-text13-gguf`](https://huggingface.co/frankmorales2020/gov-mask-qwen3p5-4b-text13-gguf)
is one Qwen3.5-4B base GGUF with a rank-16 LoRA adapter and a linear head per task. On one TPU v5e
chip the Q4_K_M base loads once (bf16, 43 s) and `set_lora` swaps the adapter per task:

| Check | Result |
|---|---|
| Same base + adapter vs llama-cpp-python (3 tasks × 3 texts) | identical token ids, 9/9 same class, feature cos 0.9988–0.9993 |
| Mean accuracy, 13 tasks (500 test examples each) | 87.28% on the TPU vs 87.13% in the author's llama.cpp evaluation |
| Speed | 23 ms per text (median); adapter swap 0.1–4.8 s incl. download |

### CellGemma on the TPU (`google/cellgemma-e4b`)

CellGemma is Gemma 4 E4B with about 20,000 gene names added to its vocabulary (20,256 added tokens; 282,240 in all). Its
architecture is plain `gemma4`, so gguf-xla runs it. Two things in the conversion need fixing:

1. **Converting to GGUF.** llama.cpp's `convert_hf_to_gguf.py` stops on CellGemma's
   `tokenizer_config.json`: it was saved with transformers 5.x, which stores `extra_special_tokens`
   as a list, and the older transformers that the converter installs expects a dict. Remove that
   key in a copy of the model folder (the tokens are also in `tokenizer.json`), then convert. Run
   `git clone https://github.com/ggml-org/llama.cpp` and
   `pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt` first:

   ```python
   import os, json, shutil, subprocess
   from huggingface_hub import snapshot_download
   src, fix = snapshot_download("google/cellgemma-e4b"), "/content/cellgemma-src"
   shutil.rmtree(fix, ignore_errors=True); os.makedirs(fix)
   for f in os.listdir(src):
       if f != "tokenizer_config.json":
           os.symlink(os.path.realpath(os.path.join(src, f)), os.path.join(fix, f))
   tc = json.load(open(os.path.join(src, "tokenizer_config.json"))); tc.pop("extra_special_tokens", None)
   json.dump(tc, open(os.path.join(fix, "tokenizer_config.json"), "w"))
   subprocess.run(["python", "llama.cpp/convert_hf_to_gguf.py", fix, "--outtype", "bf16",
                   "--outfile", "cellgemma-e4b-bf16.gguf"], check=True)
   ```

2. **Gene tokens.** In `tokenizer.json` the gene names are added tokens (matched whole), but they
   also sit in the main vocabulary, so the converter writes them as ordinary tokens and both
   llama.cpp and gguf-xla would split `XBP1` into `X`, `BP`, `1`. Mark them `USER_DEFINED`; this
   edits only the token-type metadata, in place:

   ```python
   import json, gguf
   tj = json.load(open(f"{src}/tokenizer.json"))
   rd = gguf.GGUFReader("cellgemma-e4b-bf16.gguf", "r+")
   tt = rd.fields["tokenizer.ggml.token_type"]
   for t in tj["added_tokens"]:
       cell = tt.parts[tt.data[t["id"]]]
       if not t["special"] and cell[0] == gguf.TokenType.NORMAL:
           cell[0] = gguf.TokenType.USER_DEFINED
   rd.data.flush()
   ```

Then use it like any other model. `hidden_states()` gives every layer for feature extraction:

```python
from gguf_tpu import GGUFModel
m = GGUFModel.from_file("cellgemma-e4b-bf16.gguf")          # int8 on one v5e chip (16 GB)
ids = m.encode("+XBP1 -HSPA5 +ATF4 -DDIT3")                 # each gene is one token
H = m.hidden_states(ids)                                   # (43, n_tokens, 2560)
features = [H[-1][-1], H[-1].mean(0), H[21].mean(0), H[31].mean(0)]
```

Checked on a TPU v5e chip (int8 weights) against llama.cpp 0.3.38 on the CPU, 21-token input:

| Check | Result |
|---|---|
| gguf-xla and llama.cpp tokenization vs `tokenizer.json` | identical (503/503 test texts for llama.cpp) |
| Layers 1–41 vs llama.cpp's `l_out` tensors | cos ≥ 0.99905 |
| Final normed hidden states | cos 0.9914 |
| Last-token / mean features (final, layer 21, layer 31) | cos ≥ 0.9984 |
| Speed | 17–18 ms per input (all 43 hidden states) |

## Project layout

```
gguf_tpu/
  meta.py       GGUF metadata reader
  spec.py       per-architecture hparams -> ModelSpec / LayerCfg (mirrors llama.cpp)
  quant.py      bf16 / int8 / int4 weight formats and matmuls
  loader.py     chunked, parallel dequant + direct-to-device stacked layer weights
  model.py      JAX transformer: attention variants, MLA, MoE, Gemma 4 extras
  sharding.py   tensor/expert parallel layout across TPU chips
  tokenizer.py  tokenizer from the GGUF vocab, aligned with llama.cpp
  qwen4.py      Qwen4 MoE: hyper-connections, n-gram embeddings
  lora.py       llama.cpp LoRA adapters, applied at run time
  audio.py      audio input: log-mel, Whisper encoder, Ultravox projector
  vision.py     image input: Gemma 4 vision encoder
  api.py        GGUFModel: from_file / generate / stream / logits / embeddings /
                hidden_states / set_lora
tests/
  test_vs_llamacpp.py, test_against_reference.py, test_lora_embed.py,
  test_hidden_states.py, test_tokenizer_gemma4.py, test_tokenizer_gemma3.py, test_tokenizer_bpe.py, test_audio.py,
  test_vision.py, test_stop_tokens.py, real_model_test.py
  qwen4/        tiny-model comparison with Hugging Face Transformers
```

## Next steps

- **More architectures:** `granitehybrid` (Mamba-2) and `qwen35moe`; a chunked parallel form of the Gated DeltaNet scan for faster prefill.
- **More encoders:** Gemma 4 audio, Voxtral, and images for the larger Gemma 4 models.
- **True 4-bit memory savings:** a Pallas kernel that keeps GGUF's 4-bit blocks packed in HBM.
- **Throughput:** batched / continuous-batching generation and a paged KV cache.

## Related work

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)**: the reference GGUF runtime, and the one gguf-xla is tested against.
- **[ggml-tpu](https://github.com/xbill9/ggml-tpu)**: an unofficial backend that lets llama.cpp itself run on a TPU through XLA. Use it for llama.cpp's own tools and server on a TPU. gguf-xla is a standalone Python library with per-layer hidden states, embeddings and run-time LoRA swapping.

## Citation

If you use gguf-xla, please cite the paper:

```bibtex
@misc{moralesaguilera2026ggufXLA,
  author    = {Morales Aguilera, Frank},
  title     = {gguf-xla: One GGUF File on TPU, GPU and CPU (formerly gguf-tpu)},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25470143},
  url       = {https://zenodo.org/records/25470143}
}
```

Version 1 of the paper, for gguf-tpu 0.3.2:

```bibtex
@misc{moralesaguilera2026ggufTPU,
  author    = {Morales Aguilera, Frank},
  title     = {gguf-tpu: Running GGUF Models on Google TPUs with JAX},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25105120},
  url       = {https://zenodo.org/records/25105120}
}
```

### Related papers

- Morales Aguilera, F. (2026). *Running a GGUF Model Registry on Google TPUs: A 23-Model Benchmark of gguf-tpu*. Zenodo. [https://doi.org/10.5281/zenodo.25129465](https://doi.org/10.5281/zenodo.25129465)
- Morales Aguilera, F. (2026). *Running gov\_mask and gov\_mask\_tf5 fully on a Cloud TPU, from training to GGUF deployment*. Zenodo. [https://doi.org/10.5281/zenodo.25210602](https://doi.org/10.5281/zenodo.25210602)
- Morales Aguilera, F. (2026). *gov\_mask and gov\_mask\_tf5 on Qwen3.5-4B: training, certification and GGUF deployment*. Zenodo. [https://doi.org/10.5281/zenodo.25094354](https://doi.org/10.5281/zenodo.25094354)

```bibtex
@misc{moralesaguilera2026registry,
  author    = {Morales Aguilera, Frank},
  title     = {Running a GGUF Model Registry on Google TPUs: A 23-Model Benchmark of gguf-tpu},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25129465},
  url       = {https://doi.org/10.5281/zenodo.25129465}
}

@misc{moralesaguilera2026govmaskTPU,
  author    = {Morales Aguilera, Frank},
  title     = {Running gov\_mask and gov\_mask\_tf5 fully on a Cloud TPU, from training to GGUF deployment},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25210602},
  url       = {https://doi.org/10.5281/zenodo.25210602}
}

@misc{moralesaguilera2026govmaskQwen,
  author    = {Morales Aguilera, Frank},
  title     = {gov\_mask and gov\_mask\_tf5 on Qwen3.5-4B: training, certification and GGUF deployment},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25094354},
  url       = {https://doi.org/10.5281/zenodo.25094354}
}
```
