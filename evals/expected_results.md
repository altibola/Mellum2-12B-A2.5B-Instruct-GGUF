# Mellum2-12B-A2.5B — Expected Evaluation Results

Published benchmark scores from the JetBrains model card for both the
**Instruct** and **Thinking** variants of Mellum2-12B-A2.5B.

---

## Mellum2-12B-A2.5B-Instruct

| Benchmark | Score |
|---|---|
| EvalPlus (HumanEval+ / MBPP+ mean) | 78.4% |
| LiveCodeBench v6 (pass@1) | 37.2% |
| MultiPL-E (mean, 6 languages) | 67.1% |
| BFCL v3 | 66.3% |
| BFCL v4 | 44.2% |
| AIME 2025+2026 (mean) | 41.7% |

---

## Mellum2-12B-A2.5B-Thinking

| Benchmark | Score |
|---|---|
| LiveCodeBench v6 | 69.9% |
| EvalPlus | 78.4% |
| BFCL v3 | 69.4% |
| BFCL v4 | 45.6% |
| AIME 2025+2026 (Mean) | 58.4% |
| MMLU-Redux | 86.2% |
| GSM-Plus | 58.4% |
| GPQA (Diamond) | 57.6% |

---

## MultiPL-E Per-Language Breakdown (Instruct)

| Language | Pass@1 |
|---|---|
| Python | 67.1% |
| TypeScript | 77.0% |
| C# | 71.5% |
| C++ | 64.6% |
| Shell | 51.0% |
| Java | 36.1% |

---

## Comparison with Competitors

| Benchmark | Mellum2 Instruct | Qwen3.5 9B | Ministral 3 14B | OLMo-3 7B |
|---|---|---|---|---|
| LiveCodeBench v6 | 37.2 | 63.7 | 42.4 | 28.2 |
| EvalPlus | 78.4 | 71.8 | 74.1 | 67.3 |
| MultiPL-E | 67.1 | 67.1 | 71.5 | 36.1 |

---

## Notes

- **Instruct** scores use greedy decoding (temperature=0) unless otherwise
  noted. MultiPL-E uses temperature=0.2 per standard practice.
- **Thinking** variant enables extended chain-of-thought reasoning, yielding
  significantly higher scores on reasoning-heavy benchmarks (LiveCodeBench,
  AIME, GPQA).
- All results are pass@1 unless stated otherwise.
- BFCL = Berkeley Function Calling Leaderboard.
- AIME = American Invitational Mathematics Examination.
- GPQA = Graduate-level Physics Questions and Answers.
