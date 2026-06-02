#!/usr/bin/env bash
# =============================================================================
# run_evalplus.sh — EvalPlus (HumanEval+ & MBPP+) evaluation
#
# Evaluates JetBrains/Mellum2-12B-A2.5B-Instruct on HumanEval+ and MBPP+
# using the evalplus CLI with an OpenAI-compatible vLLM backend.
#
# Settings:
#   - pass@1, greedy decoding (temperature=0)
#   - max_tokens = 1024
#   - Backend: OpenAI-compatible (vLLM on localhost:8000)
#
# Expected score: 78.4% (mean of HumanEval+ and MBPP+)
#
# Usage:
#   bash evals/run_evalplus.sh [-h|--help]
#                              [--base-url URL]
#                              [--model MODEL]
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
RESULTS_DIR="${SCRIPT_DIR}/results/evalplus"

# ---------------------------------------------------------------------------
# Help text
# ---------------------------------------------------------------------------
show_help() {
  cat <<EOF
Usage: bash evals/run_evalplus.sh [OPTIONS]

Run EvalPlus (HumanEval+ & MBPP+) against the vLLM server.

Options:
  -h, --help           Show this help message and exit
  --base-url URL       vLLM server base URL (default: ${BASE_URL})
  --model MODEL        Model name (default: ${MODEL})

Results are saved to: ${RESULTS_DIR}/

Expected score: 78.4% (mean of HumanEval+ and MBPP+)
EOF
  exit 0
}

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)    show_help ;;
    --base-url)   BASE_URL="$2"; shift 2 ;;
    --model)      MODEL="$2"; shift 2 ;;
    *)            error "Unknown argument: $1"; show_help ;;
  esac
done

# ---------------------------------------------------------------------------
# Pre-flight checks
# ---------------------------------------------------------------------------
header "EvalPlus Evaluation — Pre-flight Checks"

# Activate venv if not already active
VENV_DIR="${SCRIPT_DIR}/.venv"
if [ -d "${VENV_DIR}" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
  info "Activating venv at ${VENV_DIR} ..."
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
  success "Venv activated."
fi

# Check that evalplus is available
if ! command -v evalplus &>/dev/null && ! python3 -m evalplus --help &>/dev/null 2>&1; then
  error "evalplus is not installed. Run: bash evals/setup_evals.sh"
  exit 1
fi
success "evalplus found ✓"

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
# Run HumanEval+
# ---------------------------------------------------------------------------
header "Running HumanEval+"

info "Model    : ${MODEL}"
info "Backend  : openai (${BASE_URL})"
info "Settings : greedy (temperature=0), max_tokens=1024"
echo ""

evalplus.evaluate \
  --model "${MODEL}" \
  --backend openai \
  --base-url "${BASE_URL}" \
  --dataset humaneval \
  --greedy \
  2>&1 | tee "${RESULTS_DIR}/humaneval_plus_output.log"

success "HumanEval+ evaluation complete."

# ---------------------------------------------------------------------------
# Run MBPP+
# ---------------------------------------------------------------------------
header "Running MBPP+"

evalplus.evaluate \
  --model "${MODEL}" \
  --backend openai \
  --base-url "${BASE_URL}" \
  --dataset mbpp \
  --greedy \
  2>&1 | tee "${RESULTS_DIR}/mbpp_plus_output.log"

success "MBPP+ evaluation complete."

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
header "EvalPlus Results Summary"

info "HumanEval+ log : ${RESULTS_DIR}/humaneval_plus_output.log"
info "MBPP+ log      : ${RESULTS_DIR}/mbpp_plus_output.log"
echo ""
info "Expected mean score: ${GREEN}78.4%${NC} (HumanEval+ / MBPP+ average)"
echo ""

# Try to extract pass@1 scores from logs
for dataset in humaneval mbpp; do
  LOG="${RESULTS_DIR}/${dataset}_plus_output.log"
  if [ -f "${LOG}" ]; then
    SCORE=$(grep -oP 'pass@1:\s*\K[\d.]+' "${LOG}" 2>/dev/null || true)
    if [ -n "${SCORE}" ]; then
      info "${dataset}+ pass@1 = ${GREEN}${SCORE}%${NC}"
    fi
  fi
done

success "EvalPlus evaluation finished! Check ${RESULTS_DIR}/ for full results."
