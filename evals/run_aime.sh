#!/usr/bin/env bash
# =============================================================================
# run_aime.sh — AIME 2025+2026 Math Evaluation
#
# Evaluates JetBrains/Mellum2-12B-A2.5B-Instruct on AIME 2025 and AIME 2026
# math problems using lm-evaluation-harness (lm_eval) with the OpenAI backend
# connecting to a vLLM server.
#
# Expected mean score: 41.7%
#
# Usage:
#   bash evals/run_aime.sh [-h|--help]
#                          [--base-url URL]
#                          [--model MODEL]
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
RESULTS_DIR="${SCRIPT_DIR}/results/aime"

# AIME tasks to run — both 2025 and 2026
AIME_TASKS="aime_2025,aime_2026"

# ---------------------------------------------------------------------------
# Help text
# ---------------------------------------------------------------------------
show_help() {
  cat <<EOF
Usage: bash evals/run_aime.sh [OPTIONS]

Run AIME 2025+2026 math evaluation using lm-evaluation-harness (lm_eval).

Options:
  -h, --help           Show this help message and exit
  --base-url URL       vLLM server base URL (default: ${BASE_URL})
  --model MODEL        Model name (default: ${MODEL})

Prerequisites:
  - Run bash evals/setup_evals.sh first to install lm-eval
  - vLLM server must be running at ${BASE_URL}

Results are saved to: ${RESULTS_DIR}/

Expected mean score: 41.7%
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
header "AIME 2025+2026 — Pre-flight Checks"

# Activate venv if not already active
VENV_DIR="${SCRIPT_DIR}/.venv"
if [ -d "${VENV_DIR}" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
  info "Activating venv at ${VENV_DIR} ..."
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
  success "Venv activated."
fi

# Check that lm_eval is available
if ! command -v lm_eval &>/dev/null; then
  error "lm_eval is not installed. Run: bash evals/setup_evals.sh"
  exit 1
fi
success "lm_eval found ✓ ($(lm_eval --version 2>/dev/null || echo 'version unknown'))"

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
# Run AIME 2025
# ---------------------------------------------------------------------------
header "Running AIME 2025"

info "Model    : ${MODEL}"
info "Backend  : openai (${BASE_URL})"
info "Task     : aime_2025"
echo ""

# lm_eval uses the OPENAI_API_KEY env var; set a dummy value for vLLM
OPENAI_API_KEY="dummy" \
lm_eval \
  --model openai-chat-completions \
  --model_args "model=${MODEL},base_url=${BASE_URL}" \
  --tasks aime_2025 \
  --batch_size auto \
  --output_path "${RESULTS_DIR}/aime_2025" \
  --log_samples \
  2>&1 | tee "${RESULTS_DIR}/aime_2025_output.log"

success "AIME 2025 evaluation complete."

# ---------------------------------------------------------------------------
# Run AIME 2026
# ---------------------------------------------------------------------------
header "Running AIME 2026"

info "Task     : aime_2026"
echo ""

OPENAI_API_KEY="dummy" \
lm_eval \
  --model openai-chat-completions \
  --model_args "model=${MODEL},base_url=${BASE_URL}" \
  --tasks aime_2026 \
  --batch_size auto \
  --output_path "${RESULTS_DIR}/aime_2026" \
  --log_samples \
  2>&1 | tee "${RESULTS_DIR}/aime_2026_output.log"

success "AIME 2026 evaluation complete."

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
header "AIME Results Summary"

echo ""
info "AIME 2025 results : ${RESULTS_DIR}/aime_2025/"
info "AIME 2026 results : ${RESULTS_DIR}/aime_2026/"
echo ""

# Try to extract scores from the lm_eval output
extract_score() {
  local log_file="$1"
  local task_name="$2"
  if [ -f "${log_file}" ]; then
    # lm_eval typically prints a results table; try to grab accuracy
    local score
    score=$(grep -oP "(acc|exact_match).*?│\s*\K[\d.]+" "${log_file}" 2>/dev/null | head -1 || true)
    if [ -z "${score}" ]; then
      # Alternative format
      score=$(grep -oP '"acc[^"]*":\s*\K[\d.]+' "${log_file}" 2>/dev/null | head -1 || true)
    fi
    if [ -n "${score}" ]; then
      # Convert to percentage if it's a fraction
      local pct
      pct=$(python3 -c "v=${score}; print(f'{v*100:.1f}' if v <= 1 else f'{v:.1f}')" 2>/dev/null || echo "${score}")
      info "${task_name} score = ${GREEN}${pct}%${NC}"
    fi
  fi
}

extract_score "${RESULTS_DIR}/aime_2025_output.log" "AIME 2025"
extract_score "${RESULTS_DIR}/aime_2026_output.log" "AIME 2026"

echo ""
info "Expected mean score (2025+2026): ${GREEN}41.7%${NC}"
echo ""
success "AIME evaluation finished! Check ${RESULTS_DIR}/ for full results."
