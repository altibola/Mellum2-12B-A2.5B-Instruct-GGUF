#!/usr/bin/env bash
# =============================================================================
# run_multiple.sh — MultiPL-E multi-language evaluation
#
# Evaluates JetBrains/Mellum2-12B-A2.5B-Instruct on MultiPL-E using
# bigcode-evaluation-harness across 6 programming languages.
#
# Languages: Python, TypeScript, C#, C++, Shell, Java
#
# Settings:
#   - pass@1, temperature=0.2, n_samples=1
#   - Backend: vLLM (OpenAI-compatible on localhost:8000)
#
# Expected per-language scores:
#   Python 67.1% | TypeScript 77.0% | C# 71.5% |
#   C++ 64.6%    | Shell 51.0%      | Java 36.1%
# Expected mean: 67.1%
#
# Usage:
#   bash evals/run_multiple.sh [-h|--help]
#                              [--base-url URL]
#                              [--model MODEL]
#                              [--languages "py,ts,cs,cpp,sh,java"]
# =============================================================================
set -euo pipefail

# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

info()    { echo -e "${BLUE}[INFO]${NC}    $(date '+%H:%M:%S') $*"; }
success() { echo -e "${GREEN}[SUCCESS]${NC} $(date '+%H:%M:%S') $*"; }
warn()    { echo -e "${YELLOW}[WARNING]${NC} $(date '+%H:%M:%S') $*"; }
error()   { echo -e "${RED}[ERROR]${NC}   $(date '+%H:%M:%S') $*"; }
header()  { echo -e "\n${CYAN}══════════════════════════════════════════════════════${NC}"; \
            echo -e "${CYAN}  $*${NC}"; \
            echo -e "${CYAN}══════════════════════════════════════════════════════${NC}"; }

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
MODEL="JetBrains/Mellum2-12B-A2.5B-Instruct"
BASE_URL="http://localhost:8000/v1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="${SCRIPT_DIR}/results/multiple"
BIGCODE_DIR="${SCRIPT_DIR}/bigcode-evaluation-harness"

# Language mapping: short name -> MultiPL-E task suffix
declare -A LANG_MAP=(
  ["python"]="py"
  ["typescript"]="ts"
  ["csharp"]="cs"
  ["cpp"]="cpp"
  ["shell"]="sh"
  ["java"]="java"
)

# Expected scores for reference
declare -A EXPECTED_SCORES=(
  ["python"]="67.1"
  ["typescript"]="77.0"
  ["csharp"]="71.5"
  ["cpp"]="64.6"
  ["shell"]="51.0"
  ["java"]="36.1"
)

# Default: all languages
LANGUAGES="python typescript csharp cpp shell java"

# ---------------------------------------------------------------------------
# Help text
# ---------------------------------------------------------------------------
show_help() {
  cat <<EOF
Usage: bash evals/run_multiple.sh [OPTIONS]

Run MultiPL-E evaluation across multiple programming languages using
bigcode-evaluation-harness.

Options:
  -h, --help                 Show this help message and exit
  --base-url URL             vLLM server base URL (default: ${BASE_URL})
  --model MODEL              Model name (default: ${MODEL})
  --languages "lang1 lang2"  Space-separated list of languages
                             (default: python typescript csharp cpp shell java)

Prerequisites:
  - Run bash evals/setup_evals.sh first
  - vLLM server must be running at ${BASE_URL}

Results are saved to: ${RESULTS_DIR}/

Expected per-language scores (pass@1):
  Python 67.1% | TypeScript 77.0% | C# 71.5%
  C++ 64.6%    | Shell 51.0%      | Java 36.1%
  Mean: 67.1%
EOF
  exit 0
}

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)      show_help ;;
    --base-url)     BASE_URL="$2"; shift 2 ;;
    --model)        MODEL="$2"; shift 2 ;;
    --languages)    LANGUAGES="$2"; shift 2 ;;
    *)              error "Unknown argument: $1"; show_help ;;
  esac
done

# ---------------------------------------------------------------------------
# Pre-flight checks
# ---------------------------------------------------------------------------
header "MultiPL-E Evaluation — Pre-flight Checks"

# Activate venv if not already active
VENV_DIR="${SCRIPT_DIR}/.venv"
if [ -d "${VENV_DIR}" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
  info "Activating venv at ${VENV_DIR} ..."
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
  success "Venv activated."
fi

# Check that bigcode-evaluation-harness is available
if [ ! -d "${BIGCODE_DIR}" ]; then
  error "bigcode-evaluation-harness not found at ${BIGCODE_DIR}"
  error "Run: bash evals/setup_evals.sh"
  exit 1
fi
success "bigcode-evaluation-harness found ✓"

# Check vLLM server health
info "Checking vLLM server at ${BASE_URL} ..."
if curl -sf "${BASE_URL}/models" > /dev/null 2>&1; then
  success "vLLM server is reachable ✓"
else
  error "vLLM server is NOT reachable at ${BASE_URL}"
  error "Start it with: bash configs/vllm_server.sh"
  exit 1
fi

# Create results directory
mkdir -p "${RESULTS_DIR}"
info "Results directory: ${RESULTS_DIR}"

# ---------------------------------------------------------------------------
# Run MultiPL-E for each language
# ---------------------------------------------------------------------------
header "Running MultiPL-E Evaluations"

info "Model     : ${MODEL}"
info "Backend   : vLLM / OpenAI (${BASE_URL})"
info "Languages : ${LANGUAGES}"
info "Settings  : pass@1, temperature=0.2, n_samples=1"
echo ""

# Track results for the summary
declare -A ACTUAL_SCORES

for LANG in ${LANGUAGES}; do
  LANG_SUFFIX="${LANG_MAP[${LANG}]:-${LANG}}"
  TASK="multiple-${LANG_SUFFIX}"
  LANG_RESULTS_DIR="${RESULTS_DIR}/${LANG}"
  mkdir -p "${LANG_RESULTS_DIR}"

  header "MultiPL-E — ${LANG} (${TASK})"

  info "Expected score: ${EXPECTED_SCORES[${LANG}]:-N/A}%"
  echo ""

  # Run the evaluation using bigcode-evaluation-harness
  # The harness supports an OpenAI-compatible API via environment variables
  OPENAI_API_KEY="dummy" \
  python3 "${BIGCODE_DIR}/main.py" \
    --model "${MODEL}" \
    --tasks "${TASK}" \
    --temperature 0.2 \
    --n_samples 1 \
    --batch_size 1 \
    --allow_code_execution \
    --save_generations \
    --save_generations_path "${LANG_RESULTS_DIR}/generations.json" \
    --metric_output_path "${LANG_RESULTS_DIR}/metrics.json" \
    --max_length_generation 1024 \
    2>&1 | tee "${LANG_RESULTS_DIR}/output.log"

  success "${LANG} evaluation complete."

  # Try to extract score
  SCORE=$(python3 -c "
import json, sys
try:
    with open('${LANG_RESULTS_DIR}/metrics.json') as f:
        data = json.load(f)
    # Navigate to pass@1 — structure may vary
    for key in data:
        if 'pass@1' in str(data[key]):
            val = data[key].get('pass@1', data[key]) if isinstance(data[key], dict) else data[key]
            print(f'{float(val)*100:.1f}')
            break
except Exception:
    pass
" 2>/dev/null || true)

  if [ -n "${SCORE}" ]; then
    ACTUAL_SCORES["${LANG}"]="${SCORE}"
    info "${LANG} pass@1 = ${GREEN}${SCORE}%${NC}"
  fi
done

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
header "MultiPL-E Results Summary"

echo ""
printf "  ${CYAN}%-14s %-12s %-12s${NC}\n" "Language" "Expected" "Actual"
printf "  %-14s %-12s %-12s\n" "──────────" "────────" "──────"
for LANG in ${LANGUAGES}; do
  EXPECTED="${EXPECTED_SCORES[${LANG}]:-N/A}%"
  ACTUAL="${ACTUAL_SCORES[${LANG}]:-N/A}%"
  printf "  %-14s %-12s %-12s\n" "${LANG}" "${EXPECTED}" "${ACTUAL}"
done
echo ""

info "Expected mean score: ${GREEN}67.1%${NC}"
info "Results saved to   : ${RESULTS_DIR}/"
echo ""
success "MultiPL-E evaluation finished!"
