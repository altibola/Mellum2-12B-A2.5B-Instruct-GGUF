#!/usr/bin/env bash
# =============================================================================
# setup_evals.sh — One-time setup for Mellum2 evaluation frameworks
#
# Creates a Python virtual environment at ./evals/.venv and installs:
#   1. evalplus          (HumanEval+ / MBPP+)
#   2. LiveCodeBench     (LiveCodeBench v6)
#   3. bigcode-evaluation-harness  (MultiPL-E)
#   4. gorilla / BFCL    (Berkeley Function Calling Leaderboard)
#   5. lm-evaluation-harness       (AIME 2025+2026)
#
# Usage:
#   bash evals/setup_evals.sh [-h|--help]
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
NC='\033[0m' # No Color

info()    { echo -e "${BLUE}[INFO]${NC}    $*"; }
success() { echo -e "${GREEN}[SUCCESS]${NC} $*"; }
warn()    { echo -e "${YELLOW}[WARNING]${NC} $*"; }
error()   { echo -e "${RED}[ERROR]${NC}   $*"; }
step()    { echo -e "\n${CYAN}══════════════════════════════════════════════════════${NC}"; \
            echo -e "${CYAN}  STEP $1: $2${NC}"; \
            echo -e "${CYAN}══════════════════════════════════════════════════════${NC}"; }

# ---------------------------------------------------------------------------
# Help text
# ---------------------------------------------------------------------------
show_help() {
  cat <<'EOF'
Usage: bash evals/setup_evals.sh [OPTIONS]

Create a Python venv and install all evaluation frameworks for
JetBrains/Mellum2-12B-A2.5B-Instruct.

Options:
  -h, --help    Show this help message and exit

The venv is created at ./evals/.venv. If it already exists it will be
reused (packages are upgraded / reinstalled).

Frameworks installed:
  1. evalplus                       — HumanEval+ / MBPP+
  2. LiveCodeBench                  — LiveCodeBench v6
  3. bigcode-evaluation-harness     — MultiPL-E
  4. gorilla / BFCL                 — Function Calling Leaderboard
  5. lm-evaluation-harness (lm_eval) — AIME 2025+2026
EOF
  exit 0
}

# Parse arguments
for arg in "$@"; do
  case "$arg" in
    -h|--help) show_help ;;
  esac
done

# ---------------------------------------------------------------------------
# Resolve paths (script is expected to run from the repo root)
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVALS_DIR="${SCRIPT_DIR}"
VENV_DIR="${EVALS_DIR}/.venv"

info "Evals directory : ${EVALS_DIR}"
info "Venv directory  : ${VENV_DIR}"

# ---------------------------------------------------------------------------
# Pre-flight checks
# ---------------------------------------------------------------------------
if ! command -v python3 &>/dev/null; then
  error "python3 is not installed or not on PATH. Please install Python 3.10+."
  exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
info "Detected Python ${PYTHON_VERSION}"

if python3 -c 'import sys; exit(0 if sys.version_info >= (3, 10) else 1)'; then
  success "Python version is 3.10+ ✓"
else
  error "Python 3.10+ is required. Found ${PYTHON_VERSION}."
  exit 1
fi

if ! command -v git &>/dev/null; then
  error "git is not installed. Please install git."
  exit 1
fi

# ---------------------------------------------------------------------------
# Step 0: Create / activate venv
# ---------------------------------------------------------------------------
step "0" "Create & activate Python virtual environment"

if [ ! -d "${VENV_DIR}" ]; then
  info "Creating venv at ${VENV_DIR} ..."
  python3 -m venv "${VENV_DIR}"
  success "Venv created."
else
  warn "Venv already exists at ${VENV_DIR} — reusing."
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
success "Venv activated ($(python3 --version))"

# Upgrade pip first
info "Upgrading pip, setuptools, wheel ..."
pip install --upgrade pip setuptools wheel -q
success "pip upgraded."

# ---------------------------------------------------------------------------
# Step 1: evalplus
# ---------------------------------------------------------------------------
step "1/5" "Install evalplus (HumanEval+ / MBPP+)"

if pip install "evalplus[vllm]" -q; then
  success "evalplus installed."
else
  warn "pip install evalplus failed — attempting from source ..."
  EVALPLUS_DIR="${EVALS_DIR}/evalplus"
  if [ ! -d "${EVALPLUS_DIR}" ]; then
    git clone https://github.com/evalplus/evalplus.git "${EVALPLUS_DIR}"
  else
    info "evalplus repo already cloned."
    git -C "${EVALPLUS_DIR}" pull --ff-only || true
  fi
  pip install -e "${EVALPLUS_DIR}" -q
  success "evalplus installed from source."
fi

# ---------------------------------------------------------------------------
# Step 2: LiveCodeBench
# ---------------------------------------------------------------------------
step "2/5" "Install LiveCodeBench"

LIVECODEBENCH_DIR="${EVALS_DIR}/LiveCodeBench"
if [ ! -d "${LIVECODEBENCH_DIR}" ]; then
  info "Cloning LiveCodeBench ..."
  git clone https://github.com/LiveCodeBench/LiveCodeBench.git "${LIVECODEBENCH_DIR}"
else
  info "LiveCodeBench repo already exists — pulling latest ..."
  git -C "${LIVECODEBENCH_DIR}" pull --ff-only || true
fi

info "Installing LiveCodeBench ..."
pip install -e "${LIVECODEBENCH_DIR}" -q || {
  # Some versions need extras
  pip install -e "${LIVECODEBENCH_DIR}[all]" -q || true
}
success "LiveCodeBench installed."

# ---------------------------------------------------------------------------
# Step 3: bigcode-evaluation-harness (MultiPL-E)
# ---------------------------------------------------------------------------
step "3/5" "Install bigcode-evaluation-harness (MultiPL-E)"

BIGCODE_DIR="${EVALS_DIR}/bigcode-evaluation-harness"
if [ ! -d "${BIGCODE_DIR}" ]; then
  info "Cloning bigcode-evaluation-harness ..."
  git clone https://github.com/bigcode-project/bigcode-evaluation-harness.git "${BIGCODE_DIR}"
else
  info "bigcode-evaluation-harness repo already exists — pulling latest ..."
  git -C "${BIGCODE_DIR}" pull --ff-only || true
fi

info "Installing bigcode-evaluation-harness ..."
pip install -e "${BIGCODE_DIR}" -q
success "bigcode-evaluation-harness installed."

# ---------------------------------------------------------------------------
# Step 4: gorilla / BFCL
# ---------------------------------------------------------------------------
step "4/5" "Install gorilla / BFCL (Berkeley Function Calling Leaderboard)"

GORILLA_DIR="${EVALS_DIR}/gorilla"
if [ ! -d "${GORILLA_DIR}" ]; then
  info "Cloning gorilla ..."
  git clone https://github.com/ShishirPatil/gorilla.git "${GORILLA_DIR}"
else
  info "gorilla repo already exists — pulling latest ..."
  git -C "${GORILLA_DIR}" pull --ff-only || true
fi

# BFCL lives inside gorilla/berkeley-function-call-leaderboard
BFCL_DIR="${GORILLA_DIR}/berkeley-function-call-leaderboard"
if [ -d "${BFCL_DIR}" ]; then
  info "Installing BFCL dependencies ..."
  if [ -f "${BFCL_DIR}/pyproject.toml" ] || [ -f "${BFCL_DIR}/setup.py" ]; then
    pip install -e "${BFCL_DIR}" -q || true
  fi
  # Also install requirements.txt if present
  if [ -f "${BFCL_DIR}/requirements.txt" ]; then
    pip install -r "${BFCL_DIR}/requirements.txt" -q || true
  fi
  success "BFCL installed."
else
  warn "BFCL directory not found at ${BFCL_DIR}."
  warn "The gorilla repo structure may have changed. Check manually."
fi

# ---------------------------------------------------------------------------
# Step 5: lm-evaluation-harness (lm_eval) for AIME
# ---------------------------------------------------------------------------
step "5/5" "Install lm-evaluation-harness (lm_eval)"

info "Installing lm-eval via pip ..."
pip install "lm-eval[openai]" -q
success "lm-eval installed."

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo ""
echo -e "${GREEN}══════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}  Setup complete!${NC}"
echo -e "${GREEN}══════════════════════════════════════════════════════${NC}"
echo ""
info "Virtual environment : ${VENV_DIR}"
info "Activate with       : source ${VENV_DIR}/bin/activate"
echo ""
info "Installed frameworks:"
echo "  1. evalplus                      $(pip show evalplus 2>/dev/null | grep Version || echo '(from source)')"
echo "  2. LiveCodeBench                 ${LIVECODEBENCH_DIR}"
echo "  3. bigcode-evaluation-harness    ${BIGCODE_DIR}"
echo "  4. gorilla / BFCL                ${GORILLA_DIR}"
echo "  5. lm-eval                       $(pip show lm-eval 2>/dev/null | grep Version || echo '(unknown)')"
echo ""
success "You can now run the individual eval scripts. Make sure the vLLM server is running first!"
