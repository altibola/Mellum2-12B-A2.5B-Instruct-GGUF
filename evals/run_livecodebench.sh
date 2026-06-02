#!/usr/bin/env bash
# =============================================================================
# run_livecodebench.sh — LiveCodeBench v6 evaluation
#
# Evaluates JetBrains/Mellum2-12B-A2.5B-Instruct on LiveCodeBench v6
# using the LiveCodeBench framework with vLLM as the inference backend.
#
# Settings:
#   - pass@1, temperature=0
#   - Backend: vLLM (OpenAI-compatible on localhost:8000)
#
# Expected score: 37.2%
#
# Usage:
#   bash evals/run_livecodebench.sh [-h|--help]
#                                    [--base-url URL]
#                                    [--model MODEL]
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
RESULTS_DIR="${SCRIPT_DIR}/results/livecodebench"
LCB_DIR="${SCRIPT_DIR}/LiveCodeBench"

# ---------------------------------------------------------------------------
# Help text
# ---------------------------------------------------------------------------
show_help() {
  cat <<EOF
Usage: bash evals/run_livecodebench.sh [OPTIONS]

Run LiveCodeBench v6 evaluation against the vLLM server.

Options:
  -h, --help           Show this help message and exit
  --base-url URL       vLLM server base URL (default: ${BASE_URL})
  --model MODEL        Model name (default: ${MODEL})

Prerequisites:
  - Run bash evals/setup_evals.sh first to clone & install LiveCodeBench
  - vLLM server must be running at ${BASE_URL}

Results are saved to: ${RESULTS_DIR}/

Expected score: 37.2% (pass@1)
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
header "LiveCodeBench v6 — Pre-flight Checks"

# Activate venv if not already active
VENV_DIR="${SCRIPT_DIR}/.venv"
if [ -d "${VENV_DIR}" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
  info "Activating venv at ${VENV_DIR} ..."
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
  success "Venv activated."
fi

# Check that LiveCodeBench repo exists
if [ ! -d "${LCB_DIR}" ]; then
  error "LiveCodeBench not found at ${LCB_DIR}"
  error "Run: bash evals/setup_evals.sh"
  exit 1
fi
success "LiveCodeBench repo found ✓"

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
# Run LiveCodeBench v6
# ---------------------------------------------------------------------------
header "Running LiveCodeBench v6"

info "Model    : ${MODEL}"
info "Backend  : vLLM / OpenAI (${BASE_URL})"
info "Settings : pass@1, temperature=0"
echo ""

# LiveCodeBench supports running via its Python API.
# The exact CLI depends on the version; we use the Python entry point.
python3 -m lcb_runner.runner.main \
  --model "${MODEL}" \
  --scenario codegeneration \
  --evaluate \
  --n 1 \
  --temperature 0 \
  --output_dir "${RESULTS_DIR}" \
  --api_url "${BASE_URL}" \
  2>&1 | tee "${RESULTS_DIR}/livecodebench_output.log"

success "LiveCodeBench v6 evaluation complete."

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
header "LiveCodeBench v6 Results Summary"

info "Output log : ${RESULTS_DIR}/livecodebench_output.log"
info "Results    : ${RESULTS_DIR}/"
echo ""
info "Expected score: ${GREEN}37.2%${NC} (pass@1)"
echo ""

# Try to extract score from log
SCORE=$(grep -oiP '(pass@1|accuracy)[\s:=]+\K[\d.]+' "${RESULTS_DIR}/livecodebench_output.log" 2>/dev/null || true)
if [ -n "${SCORE}" ]; then
  info "Detected pass@1 = ${GREEN}${SCORE}%${NC}"
fi

success "LiveCodeBench evaluation finished! Check ${RESULTS_DIR}/ for full results."
