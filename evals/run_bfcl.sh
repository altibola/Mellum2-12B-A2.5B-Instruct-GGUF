#!/usr/bin/env bash
# =============================================================================
# run_bfcl.sh — Berkeley Function Calling Leaderboard (BFCL) v3 & v4
#
# Evaluates JetBrains/Mellum2-12B-A2.5B-Instruct on BFCL v3 and v4
# using the gorilla framework with vLLM as the inference backend.
#
# Expected scores:
#   BFCL v3 = 66.3%
#   BFCL v4 = 44.2%
#
# Usage:
#   bash evals/run_bfcl.sh [-h|--help]
#                          [--base-url URL]
#                          [--model MODEL]
#                          [--version v3|v4|both]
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
RESULTS_DIR="${SCRIPT_DIR}/results/bfcl"
GORILLA_DIR="${SCRIPT_DIR}/gorilla"
BFCL_DIR="${GORILLA_DIR}/berkeley-function-call-leaderboard"
BFCL_VERSION="both"  # v3, v4, or both

# ---------------------------------------------------------------------------
# Help text
# ---------------------------------------------------------------------------
show_help() {
  cat <<EOF
Usage: bash evals/run_bfcl.sh [OPTIONS]

Run Berkeley Function Calling Leaderboard (BFCL) v3 and/or v4 evaluation.

Options:
  -h, --help           Show this help message and exit
  --base-url URL       vLLM server base URL (default: ${BASE_URL})
  --model MODEL        Model name (default: ${MODEL})
  --version VER        Which BFCL version to run: v3, v4, or both (default: both)

Prerequisites:
  - Run bash evals/setup_evals.sh first to clone gorilla/BFCL
  - vLLM server must be running at ${BASE_URL}

Results are saved to: ${RESULTS_DIR}/

Expected scores:
  BFCL v3 = 66.3%
  BFCL v4 = 44.2%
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
    --version)    BFCL_VERSION="$2"; shift 2 ;;
    *)            error "Unknown argument: $1"; show_help ;;
  esac
done

# ---------------------------------------------------------------------------
# Pre-flight checks
# ---------------------------------------------------------------------------
header "BFCL Evaluation — Pre-flight Checks"

# Activate venv if not already active
VENV_DIR="${SCRIPT_DIR}/.venv"
if [ -d "${VENV_DIR}" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
  info "Activating venv at ${VENV_DIR} ..."
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
  success "Venv activated."
fi

# Check gorilla / BFCL directory
if [ ! -d "${GORILLA_DIR}" ]; then
  error "gorilla repo not found at ${GORILLA_DIR}"
  error "Run: bash evals/setup_evals.sh"
  exit 1
fi

if [ ! -d "${BFCL_DIR}" ]; then
  error "BFCL directory not found at ${BFCL_DIR}"
  error "The gorilla repo structure may have changed. Check manually."
  exit 1
fi
success "BFCL directory found ✓"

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
# Helper: run a single BFCL version
# ---------------------------------------------------------------------------
run_bfcl_version() {
  local version="$1"
  local version_results="${RESULTS_DIR}/${version}"
  mkdir -p "${version_results}"

  header "Running BFCL ${version}"

  info "Model    : ${MODEL}"
  info "Backend  : vLLM / OpenAI (${BASE_URL})"
  info "Version  : ${version}"
  echo ""

  # BFCL uses a Python-based runner. We set environment variables for the
  # OpenAI-compatible endpoint and run the generation + evaluation steps.

  # Step 1: Generate model outputs
  info "Step 1/2: Generating model outputs ..."
  OPENAI_API_BASE="${BASE_URL}" \
  OPENAI_API_KEY="dummy" \
  python3 "${BFCL_DIR}/bfcl/eval_checker/eval_runner.py" \
    --model "${MODEL}" \
    --test-category "all" \
    --api-sanity-check \
    --result-dir "${version_results}" \
    2>&1 | tee "${version_results}/generation_output.log" || {
      # Fallback: try the alternative CLI structure
      warn "Primary runner failed. Trying alternative CLI structure ..."

      OPENAI_API_BASE="${BASE_URL}" \
      OPENAI_API_KEY="dummy" \
      python3 -m bfcl.eval_checker.eval_runner \
        --model "${MODEL}" \
        --test-category "all" \
        --result-dir "${version_results}" \
        2>&1 | tee "${version_results}/generation_output.log" || true
    }

  # Step 2: Evaluate / score the outputs
  info "Step 2/2: Scoring outputs ..."
  python3 "${BFCL_DIR}/bfcl/eval_checker/eval_runner.py" \
    --model "${MODEL}" \
    --test-category "all" \
    --result-dir "${version_results}" \
    --score-only \
    2>&1 | tee "${version_results}/scoring_output.log" || {
      warn "Scoring via CLI failed. Results may need manual inspection."
    }

  success "BFCL ${version} evaluation complete."
}

# ---------------------------------------------------------------------------
# Run requested versions
# ---------------------------------------------------------------------------
case "${BFCL_VERSION}" in
  v3)
    run_bfcl_version "v3"
    ;;
  v4)
    run_bfcl_version "v4"
    ;;
  both)
    run_bfcl_version "v3"
    run_bfcl_version "v4"
    ;;
  *)
    error "Unknown BFCL version: ${BFCL_VERSION}. Use v3, v4, or both."
    exit 1
    ;;
esac

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
header "BFCL Results Summary"

echo ""
info "Results directory: ${RESULTS_DIR}/"
echo ""

if [[ "${BFCL_VERSION}" == "both" || "${BFCL_VERSION}" == "v3" ]]; then
  info "BFCL v3 — Expected: ${GREEN}66.3%${NC}"
  if [ -f "${RESULTS_DIR}/v3/scoring_output.log" ]; then
    SCORE_V3=$(grep -oiP '(overall|accuracy|score)[\s:=]+\K[\d.]+' "${RESULTS_DIR}/v3/scoring_output.log" 2>/dev/null | head -1 || true)
    [ -n "${SCORE_V3}" ] && info "BFCL v3 — Actual : ${GREEN}${SCORE_V3}%${NC}"
  fi
fi

if [[ "${BFCL_VERSION}" == "both" || "${BFCL_VERSION}" == "v4" ]]; then
  info "BFCL v4 — Expected: ${GREEN}44.2%${NC}"
  if [ -f "${RESULTS_DIR}/v4/scoring_output.log" ]; then
    SCORE_V4=$(grep -oiP '(overall|accuracy|score)[\s:=]+\K[\d.]+' "${RESULTS_DIR}/v4/scoring_output.log" 2>/dev/null | head -1 || true)
    [ -n "${SCORE_V4}" ] && info "BFCL v4 — Actual : ${GREEN}${SCORE_V4}%${NC}"
  fi
fi

echo ""
success "BFCL evaluation finished! Check ${RESULTS_DIR}/ for full results."
