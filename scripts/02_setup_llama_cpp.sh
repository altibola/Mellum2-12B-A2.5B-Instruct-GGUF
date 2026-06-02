#!/usr/bin/env bash
###############################################################################
# 02_setup_llama_cpp.sh
#
# Clones and builds llama.cpp with Mellum2 MoE architecture support.
#
# Mellum2 support requires PR #23966. This script:
#   1. Clones llama.cpp if not already present
#   2. Checks if Mellum2 support is already merged into master
#   3. If not merged, fetches PR #23966 and checks out that branch
#   4. Builds llama.cpp with cmake (Release mode)
#   5. Installs Python requirements for conversion scripts
#   6. Verifies key binaries exist (llama-quantize, llama-cli)
#
# Usage:
#   ./scripts/02_setup_llama_cpp.sh [--help] [--clean-build]
###############################################################################
set -euo pipefail

# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

info()    { echo -e "${BLUE}[INFO]${NC}    $*"; }
success() { echo -e "${GREEN}[SUCCESS]${NC} $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}    $*"; }
error()   { echo -e "${RED}[ERROR]${NC}   $*"; }
header()  { echo -e "\n${BOLD}${CYAN}══════════════════════════════════════════════════════════════${NC}"; \
            echo -e "${BOLD}${CYAN}  $*${NC}"; \
            echo -e "${BOLD}${CYAN}══════════════════════════════════════════════════════════════${NC}\n"; }

# ---------------------------------------------------------------------------
# Help text
# ---------------------------------------------------------------------------
show_help() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Clones and builds llama.cpp with Mellum2 architecture support.

Options:
  -h, --help         Show this help message and exit
  --clean-build      Remove existing build directory and rebuild from scratch
  --gpu              Enable CUDA GPU acceleration (auto-detected by default)

Prerequisites:
  - git
  - cmake >= 3.14
  - C++ compiler (gcc/g++ or clang)
  - python3 + pip
  - (optional) CUDA toolkit for GPU support

The llama.cpp repo will be cloned to: ./llama.cpp/
EOF
    exit 0
}

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
CLEAN_BUILD=false
FORCE_GPU=""
for arg in "$@"; do
    case "$arg" in
        -h|--help)       show_help ;;
        --clean-build)   CLEAN_BUILD=true ;;
        --gpu)           FORCE_GPU="ON" ;;
        *)
            error "Unknown argument: $arg"
            echo "Use --help for usage information."
            exit 1
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Resolve project root
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

LLAMA_DIR="${PROJECT_ROOT}/llama.cpp"
BUILD_DIR="${LLAMA_DIR}/build"
PR_NUMBER="23966"
MELLUM_BRANCH="mellum2-support"

# Keyword to search in the codebase to detect if Mellum2 is already supported
MELLUM_KEYWORD="mellum2"

header "Step 2: Setup llama.cpp"

# ---------------------------------------------------------------------------
# Check prerequisites
# ---------------------------------------------------------------------------
info "Checking prerequisites..."

MISSING_DEPS=()

if ! command -v git &>/dev/null; then
    MISSING_DEPS+=("git")
fi
if ! command -v cmake &>/dev/null; then
    MISSING_DEPS+=("cmake")
fi
if ! command -v make &>/dev/null && ! command -v ninja &>/dev/null; then
    MISSING_DEPS+=("make (or ninja)")
fi
if ! command -v python3 &>/dev/null; then
    MISSING_DEPS+=("python3")
fi
if ! command -v pip &>/dev/null && ! command -v pip3 &>/dev/null; then
    MISSING_DEPS+=("pip (python3-pip)")
fi

# Check for C++ compiler
if ! command -v g++ &>/dev/null && ! command -v clang++ &>/dev/null; then
    MISSING_DEPS+=("g++ or clang++ (C++ compiler)")
fi

if [[ ${#MISSING_DEPS[@]} -gt 0 ]]; then
    error "Missing required dependencies:"
    for dep in "${MISSING_DEPS[@]}"; do
        echo -e "  ${RED}✗${NC} $dep"
    done
    echo ""
    echo "Install them with your package manager, e.g.:"
    echo "  sudo apt install git cmake build-essential python3 python3-pip"
    exit 1
fi

success "All prerequisites found."

# ---------------------------------------------------------------------------
# Check for CUDA
# ---------------------------------------------------------------------------
CUDA_AVAILABLE=false
if command -v nvcc &>/dev/null || [[ -d "/usr/local/cuda" ]]; then
    CUDA_AVAILABLE=true
    CUDA_VERSION=$(nvcc --version 2>/dev/null | grep "release" | awk '{print $6}' | sed 's/,//' || echo "unknown")
    info "CUDA detected: ${CUDA_VERSION}"
fi

# ---------------------------------------------------------------------------
# Clone llama.cpp
# ---------------------------------------------------------------------------
if [[ -d "$LLAMA_DIR" ]] && [[ -d "${LLAMA_DIR}/.git" ]]; then
    info "llama.cpp directory already exists at: ${LLAMA_DIR}"
    info "Updating repository..."
    cd "$LLAMA_DIR"
    git fetch --all --prune
    success "Repository updated."
else
    info "Cloning llama.cpp..."
    git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
    cd "$LLAMA_DIR"
    success "llama.cpp cloned to: ${LLAMA_DIR}"
fi

# ---------------------------------------------------------------------------
# Check Mellum2 support
# ---------------------------------------------------------------------------
cd "$LLAMA_DIR"
info "Checking if Mellum2 architecture support is in the codebase..."

# Search for the mellum2 keyword in the source code (case-insensitive)
if grep -r -i -l "$MELLUM_KEYWORD" src/ include/ ggml/ 2>/dev/null | head -5 | grep -q .; then
    success "Mellum2 support detected in the codebase!"
    info "Using current branch (PR #${PR_NUMBER} appears to be merged)."

    # Make sure we're on master/main for the latest code
    DEFAULT_BRANCH=$(git symbolic-ref refs/remotes/origin/HEAD 2>/dev/null | sed 's@^refs/remotes/origin/@@' || echo "master")
    info "Checking out ${DEFAULT_BRANCH}..."
    git checkout "$DEFAULT_BRANCH"
    git pull origin "$DEFAULT_BRANCH"
    success "On latest ${DEFAULT_BRANCH} with Mellum2 support."
else
    warn "Mellum2 support NOT found in master — fetching PR #${PR_NUMBER}..."
    echo ""

    # Fetch the PR branch
    info "Fetching PR #${PR_NUMBER} branch..."
    if git fetch origin "pull/${PR_NUMBER}/head:${MELLUM_BRANCH}" 2>/dev/null; then
        git checkout "$MELLUM_BRANCH"
        success "Checked out PR #${PR_NUMBER} as branch '${MELLUM_BRANCH}'."
    else
        error "Failed to fetch PR #${PR_NUMBER}."
        error "The PR may not exist yet or may have been closed."
        echo ""
        warn "Falling back to master. Mellum2 conversion may not work."
        warn "Check: https://github.com/ggml-org/llama.cpp/pull/${PR_NUMBER}"
        DEFAULT_BRANCH=$(git symbolic-ref refs/remotes/origin/HEAD 2>/dev/null | sed 's@^refs/remotes/origin/@@' || echo "master")
        git checkout "$DEFAULT_BRANCH"
    fi
fi

echo ""
info "Current branch: $(git branch --show-current)"
info "Latest commit:  $(git log -1 --oneline)"

# ---------------------------------------------------------------------------
# Build llama.cpp
# ---------------------------------------------------------------------------
header "Building llama.cpp"

# Clean build if requested
if [[ "$CLEAN_BUILD" == true ]] && [[ -d "$BUILD_DIR" ]]; then
    warn "Removing existing build directory (--clean-build)..."
    rm -rf "$BUILD_DIR"
fi

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# Determine cmake flags
CMAKE_FLAGS=(
    -DCMAKE_BUILD_TYPE=Release
)

# GPU support
if [[ "$CUDA_AVAILABLE" == true ]] || [[ "$FORCE_GPU" == "ON" ]]; then
    info "Enabling CUDA GPU support..."
    CMAKE_FLAGS+=(-DGGML_CUDA=ON)
else
    info "Building CPU-only (no CUDA detected)."
    info "To force GPU support, use: --gpu"
fi

info "Running cmake..."
cmake .. "${CMAKE_FLAGS[@]}"

echo ""
info "Building with $(nproc) parallel jobs..."

BUILD_START=$(date +%s)
cmake --build . --config Release -j "$(nproc)"
BUILD_END=$(date +%s)
BUILD_DURATION=$(( BUILD_END - BUILD_START ))

echo ""
success "Build completed in $(( BUILD_DURATION / 60 ))m $(( BUILD_DURATION % 60 ))s"

# ---------------------------------------------------------------------------
# Install Python requirements
# ---------------------------------------------------------------------------
header "Installing Python Requirements"

cd "$LLAMA_DIR"

# Determine pip command
PIP_CMD="pip3"
if ! command -v pip3 &>/dev/null; then
    PIP_CMD="pip"
fi

if [[ -f "requirements.txt" ]]; then
    info "Installing Python requirements from requirements.txt..."
    $PIP_CMD install -r requirements.txt --quiet
    success "Python requirements installed."
else
    warn "No requirements.txt found in llama.cpp root."
    info "Installing common dependencies manually..."
    $PIP_CMD install numpy sentencepiece protobuf transformers --quiet
    success "Common dependencies installed."
fi

# Also install requirements for the conversion script if available
if [[ -f "requirements/requirements-convert_hf_to_gguf.txt" ]]; then
    info "Installing conversion-specific requirements..."
    $PIP_CMD install -r "requirements/requirements-convert_hf_to_gguf.txt" --quiet
    success "Conversion requirements installed."
fi

# ---------------------------------------------------------------------------
# Verify binaries
# ---------------------------------------------------------------------------
header "Verifying Build"

BIN_DIR="${BUILD_DIR}/bin"
BINARIES_OK=true

check_binary() {
    local name="$1"
    local path="${BIN_DIR}/${name}"
    if [[ -x "$path" ]]; then
        echo -e "  ${GREEN}✓${NC} ${name}  $(ls -lh "$path" | awk '{print "(" $5 ")"}')"
    else
        echo -e "  ${RED}✗${NC} ${name}  — NOT FOUND"
        BINARIES_OK=false
    fi
}

info "Checking for required binaries in: ${BIN_DIR}/"
echo ""
check_binary "llama-quantize"
check_binary "llama-cli"
check_binary "llama-server"
check_binary "llama-gguf-split"
echo ""

if [[ "$BINARIES_OK" == true ]]; then
    success "All required binaries are present!"
    echo ""
    success "Ready for next step: ./scripts/03_convert_to_gguf.sh"
else
    error "Some binaries are missing. Check the build output above for errors."
    exit 1
fi
