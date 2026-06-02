# Mellum2-12B-A2.5B-Instruct GGUF Quantization & Evaluation

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Model](https://img.shields.io/badge/🤗_HuggingFace-Mellum2--12B-yellow)](https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Instruct)
[![Architecture](https://img.shields.io/badge/Architecture-MoE_(64E%2F8A)-green)](https://arxiv.org/abs/2605.31268)

Scripts and tools for converting [JetBrains/Mellum2-12B-A2.5B-Instruct](https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Instruct) to GGUF format with quantization (Q8_0 and Q4_K_M), plus evaluation scripts for reproducing published benchmarks locally.

## 🏗️ Model Architecture

Mellum2-12B-A2.5B-Instruct is a **Mixture-of-Experts (MoE)** model based on the Qwen3 architecture:

| Property | Value |
|---|---|
| **Total Parameters** | 12B |
| **Active Parameters** | 2.5B per token |
| **Experts** | 64 total, 8 active per token |
| **Layers** | 28 |
| **Hidden Size** | 2304 |
| **Context Length** | 131,072 tokens (128K) |
| **Attention** | GQA (32 query / 4 KV heads) + Sliding Window |
| **Precision** | bfloat16 |
| **License** | Apache 2.0 |
| **Technical Report** | [arXiv:2605.31268](https://arxiv.org/abs/2605.31268) |

## 📊 Published Benchmarks (Instruct Variant)

| Benchmark | Score |
|---|---|
| **EvalPlus** (HumanEval+ / MBPP+ mean) | **78.4%** |
| **LiveCodeBench v6** (pass@1) | **37.2%** |
| **MultiPL-E** (mean) | **67.1%** |
| **BFCL v3** | **66.3%** |
| **BFCL v4** | **44.2%** |
| **AIME 2025+2026** (mean) | **41.7%** |

See [evals/expected_results.md](evals/expected_results.md) for detailed per-language and per-benchmark breakdowns.

## 🚀 Quick Start

### Prerequisites

- **Python** 3.10+
- **Git**, **CMake**, **Make** (for building llama.cpp)
- **~50GB disk space** (model download + GGUF files)
- **~32GB RAM** (for conversion)
- **GPU** (optional, for faster inference during evals)

### 🐳 Option A: Docker (Recommended — no local dependencies)

```bash
# Full pipeline (download → convert → quantize → verify)
docker compose run quantize

# With HuggingFace token (for gated models)
HF_TOKEN=hf_xxx docker compose run quantize

# Run individual steps
docker compose run quantize download
docker compose run quantize convert
docker compose run quantize quantize
docker compose run quantize verify

# Interactive shell for debugging
docker compose run quantize shell
```

GGUFs are saved to `./models/` on your host via volume mount.

---

### 🔧 Option B: Manual (local install)

#### 1. Download the Model

```bash
./scripts/01_download_model.sh
```

#### 2. Setup llama.cpp

```bash
./scripts/02_setup_llama_cpp.sh
```

> **Note:** This script handles the llama.cpp PR [#23966](https://github.com/ggml-org/llama.cpp/pull/23966) which adds Mellum2 architecture support. If the PR has been merged, it will use the main branch automatically.

#### 3. Convert to GGUF (F16)

```bash
./scripts/03_convert_to_gguf.sh
```

#### 4. Quantize

```bash
./scripts/04_quantize.sh
```

This produces two quantized files:
- `models/Mellum2-12B-A2.5B-Instruct-Q8_0.gguf` (~12-13 GB)
- `models/Mellum2-12B-A2.5B-Instruct-Q4_K_M.gguf` (~6-7 GB)

#### 5. Verify

```bash
./scripts/05_verify_model.sh
```

## 🧪 Running Evaluations

Evaluations use **vLLM** as the inference backend with an OpenAI-compatible API.

### Setup

```bash
# 1. Install eval frameworks
./evals/setup_evals.sh

# 2. Start vLLM server (in a separate terminal)
./configs/vllm_server.sh

# 3. Run evaluations
./evals/run_evalplus.sh        # EvalPlus (HumanEval+ / MBPP+)
./evals/run_livecodebench.sh   # LiveCodeBench v6
./evals/run_multiple.sh        # MultiPL-E (multi-language)
./evals/run_bfcl.sh            # Berkeley Function Calling v3/v4
./evals/run_aime.sh            # AIME 2025+2026
```

See [evals/README.md](evals/README.md) for detailed instructions.

## 📁 Repository Structure

```
├── scripts/
│   ├── 01_download_model.sh      # Download model from HuggingFace
│   ├── 02_setup_llama_cpp.sh     # Build llama.cpp with Mellum2 support
│   ├── 03_convert_to_gguf.sh     # Convert HF → GGUF F16
│   ├── 04_quantize.sh            # Quantize to Q8_0 and Q4_K_M
│   └── 05_verify_model.sh        # Sanity check GGUF models
├── evals/
│   ├── setup_evals.sh            # Install evaluation frameworks
│   ├── run_evalplus.sh           # EvalPlus benchmark
│   ├── run_livecodebench.sh      # LiveCodeBench v6
│   ├── run_multiple.sh           # MultiPL-E multi-language
│   ├── run_bfcl.sh               # Berkeley Function Calling
│   ├── run_aime.sh               # AIME math evaluation
│   └── expected_results.md       # Published benchmark results
├── configs/
│   ├── llama_server.sh           # llama.cpp server config
│   └── vllm_server.sh           # vLLM server config
├── requirements.txt
├── LICENSE
└── README.md
```

## ⚙️ Inference Servers

### vLLM (recommended for evals)

```bash
./configs/vllm_server.sh
# API available at http://localhost:8000/v1
```

### llama.cpp (for GGUF inference)

```bash
./configs/llama_server.sh
# Or specify a GGUF file:
./configs/llama_server.sh ./models/Mellum2-12B-A2.5B-Instruct-Q8_0.gguf
# API available at http://localhost:8080/v1
```

## 📜 License

This project is licensed under the Apache 2.0 License — see the [LICENSE](LICENSE) file for details.

The original model [JetBrains/Mellum2-12B-A2.5B-Instruct](https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Instruct) is also released under Apache 2.0.

## 🔗 References

- [Mellum2 Technical Report (arXiv:2605.31268)](https://arxiv.org/abs/2605.31268)
- [JetBrains Mellum2 on HuggingFace](https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Instruct)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [llama.cpp Mellum2 PR #23966](https://github.com/ggml-org/llama.cpp/pull/23966)
- [vLLM](https://github.com/vllm-project/vllm)
- [EvalPlus](https://github.com/evalplus/evalplus)
- [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench)
- [MultiPL-E / BigCode Evaluation Harness](https://github.com/bigcode-project/bigcode-evaluation-harness)
- [Berkeley Function Calling Leaderboard](https://github.com/ShishirPatil/gorilla)
