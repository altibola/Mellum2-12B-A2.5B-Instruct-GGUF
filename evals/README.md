# Mellum2-12B-A2.5B-Instruct — Evaluation Suite

Comprehensive evaluation scripts for **JetBrains/Mellum2-12B-A2.5B-Instruct** across
multiple coding and reasoning benchmarks.

---

## Overview of Benchmarks

| # | Benchmark | Script | What it measures |
|---|-----------|--------|-----------------|
| 1 | **EvalPlus** (HumanEval+ / MBPP+) | `run_evalplus.sh` | Python code generation correctness |
| 2 | **LiveCodeBench v6** | `run_livecodebench.sh` | Competitive-programming style coding |
| 3 | **MultiPL-E** | `run_multiple.sh` | Multi-language code generation (Python, TS, C#, C++, Shell, Java) |
| 4 | **BFCL v3 / v4** | `run_bfcl.sh` | Function-calling / tool-use accuracy |
| 5 | **AIME 2025+2026** | `run_aime.sh` | Advanced math reasoning |

All scripts talk to a **vLLM** server running an OpenAI-compatible API on
`localhost:8000`.

---

## Prerequisites

| Requirement | Minimum |
|-------------|---------|
| Python | 3.10+ |
| GPU VRAM | ≥ 24 GB (A100 / H100 recommended; 2×A6000 also works) |
| vLLM | 0.8+ (installed separately) |
| CUDA | 12.x |
| Disk | ~30 GB free for model weights + eval repos |

### Python packages installed by `setup_evals.sh`

- `evalplus`
- `LiveCodeBench` (from source)
- `bigcode-evaluation-harness` (from source)
- `gorilla / BFCL` (from source)
- `lm-eval` (lm-evaluation-harness)

---

## Quick-Start

```bash
# 1. Start the vLLM server (in a separate terminal / tmux pane)
bash ../configs/vllm_server.sh

# 2. One-time setup — create venv & install all eval frameworks
bash evals/setup_evals.sh

# 3. Run an individual eval (example: EvalPlus)
bash evals/run_evalplus.sh

# 4. Or run them all sequentially
for script in run_evalplus.sh run_livecodebench.sh run_multiple.sh run_bfcl.sh run_aime.sh; do
  bash "evals/${script}"
done
```

---

## Starting the vLLM Server

The server configuration lives in `../configs/vllm_server.sh`. A typical
invocation looks like:

```bash
vllm serve JetBrains/Mellum2-12B-A2.5B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --max-model-len 16384 \
  --dtype auto \
  --trust-remote-code
```

> **Tip:** Wait until the server prints `Uvicorn running on http://0.0.0.0:8000`
> before launching any eval script. Every eval script includes a health-check
> that verifies the server is reachable.

---

## Running Each Evaluation

### 1. EvalPlus (HumanEval+ & MBPP+)

```bash
bash evals/run_evalplus.sh          # runs both HumanEval+ and MBPP+
bash evals/run_evalplus.sh --help   # show options
```

- **Method:** Uses `evalplus.evaluate` CLI with the OpenAI backend.
- **Settings:** pass@1, greedy (temperature=0), max_tokens=1024.
- **Results:** `./evals/results/evalplus/`
- **Expected score:** **78.4 %** (mean of HumanEval+ and MBPP+).

### 2. LiveCodeBench v6

```bash
bash evals/run_livecodebench.sh
```

- **Method:** LiveCodeBench CLI with vLLM backend.
- **Settings:** pass@1, temperature=0.
- **Results:** `./evals/results/livecodebench/`
- **Expected score:** **37.2 %**.

### 3. MultiPL-E

```bash
bash evals/run_multiple.sh
```

- **Method:** bigcode-evaluation-harness with vLLM backend.
- **Languages:** Python, TypeScript, C#, C++, Shell, Java.
- **Settings:** pass@1, temperature=0.2, n_samples=1.
- **Results:** `./evals/results/multiple/`
- **Expected mean score:** **67.1 %**.

### 4. BFCL (Berkeley Function Calling Leaderboard)

```bash
bash evals/run_bfcl.sh
```

- **Method:** gorilla/BFCL framework with vLLM backend.
- **Versions:** v3 and v4.
- **Results:** `./evals/results/bfcl/`
- **Expected:** v3 = **66.3 %**, v4 = **44.2 %**.

### 5. AIME 2025+2026

```bash
bash evals/run_aime.sh
```

- **Method:** lm-evaluation-harness (`lm_eval`) with OpenAI backend.
- **Results:** `./evals/results/aime/`
- **Expected mean:** **41.7 %**.

---

## Expected Results (Instruct Variant)

| Benchmark | Expected Score |
|-----------|---------------|
| EvalPlus (HumanEval+ / MBPP+ mean) | 78.4 % |
| LiveCodeBench v6 (pass@1) | 37.2 % |
| MultiPL-E (mean, 6 languages) | 67.1 % |
| BFCL v3 | 66.3 % |
| BFCL v4 | 44.2 % |
| AIME 2025+2026 (mean) | 41.7 % |

> See `evals/expected_results.md` for full tables including the Thinking variant
> and competitor comparisons.

---

## Troubleshooting

### vLLM server not reachable

```
ERROR: vLLM server is not reachable at http://localhost:8000
```

- Make sure the server is running: `curl http://localhost:8000/v1/models`
- Check that port 8000 is not blocked by a firewall.
- If the model is still loading, wait and retry — large models can take 1-3 min
  to load.

### Out-of-memory (OOM)

- Reduce `--max-model-len` (e.g., 8192) in the vLLM server config.
- Use `--tensor-parallel-size 2` if you have multiple GPUs.
- Ensure no other GPU-heavy processes are running.

### evalplus: `ModuleNotFoundError`

- Make sure the venv is activated: `source evals/.venv/bin/activate`
- Re-run `bash evals/setup_evals.sh` to reinstall.

### LiveCodeBench / bigcode-evaluation-harness import errors

- These are installed from source. Try:
  ```bash
  cd evals/LiveCodeBench && pip install -e ".[all]"
  cd evals/bigcode-evaluation-harness && pip install -e ".[all]"
  ```

### BFCL issues

- The gorilla repo structure changes frequently. Check
  `evals/gorilla/berkeley-function-call-leaderboard/` for the latest layout.
- Ensure you ran `pip install -e .` inside the BFCL directory.

### lm_eval task not found

- Run `lm_eval --tasks list` to see available tasks.
- The AIME 2025 / 2026 tasks may need a newer lm-eval version:
  `pip install --upgrade lm-eval`.

### General tips

1. **Always activate the venv first:**
   `source evals/.venv/bin/activate`
2. **Check GPU status:** `nvidia-smi`
3. **Logs:** Every script prints timestamped output; redirect to a file with
   `bash evals/run_evalplus.sh 2>&1 | tee eval_log.txt`.
4. **Re-run safely:** Scripts create results directories idempotently;
   re-running overwrites previous results in the same output folder.
