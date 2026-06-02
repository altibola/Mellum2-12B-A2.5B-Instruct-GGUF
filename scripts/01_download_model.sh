#!/usr/bin/env bash
###############################################################################
# 01_download_model.sh
#
# Downloads JetBrains/Mellum2-12B-A2.5B-Instruct from Hugging Face Hub.
#
# Model details:
#   - Architecture: MoE (Mixture of Experts), based on Qwen3
#   - Total parameters: 12B (2.5B active per token)
#   - 64 experts, 8 active per token
#   - 28 layers, hidden size 2304
#   - Context window: 131,072 tokens
#   - Weights: bfloat16 safetensors
#
# Environment variables:
#   HF_TOKEN  - (optional) Hugging Face access token for gated models
#
# Usage:
#   ./scripts/01_download_model.sh [--help]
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
NC='\033[0m' # No Color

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

Downloads the JetBrains/Mellum2-12B-A2.5B-Instruct model from Hugging Face.

Options:
  -h, --help     Show this help message and exit
  -f, --force    Re-download even if model directory already exists

Environment:
  HF_TOKEN       Hugging Face access token (optional, for gated models)

The model will be saved to: ./models/Mellum2-12B-A2.5B-Instruct
Estimated download size: ~24 GB (bfloat16 safetensors)
EOF
    exit 0
}

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
FORCE_DOWNLOAD=false
for arg in "$@"; do
    case "$arg" in
        -h|--help)  show_help ;;
        -f|--force) FORCE_DOWNLOAD=true ;;
        *)
            error "Unknown argument: $arg"
            echo "Use --help for usage information."
            exit 1
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Resolve project root (parent of scripts/)
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL_REPO="JetBrains/Mellum2-12B-A2.5B-Instruct"
MODEL_DIR="${PROJECT_ROOT}/models/Mellum2-12B-A2.5B-Instruct"

header "Step 1: Download Model"
info "Model:       ${MODEL_REPO}"
info "Destination: ${MODEL_DIR}"

# ---------------------------------------------------------------------------
# Check prerequisites
# ---------------------------------------------------------------------------
if ! command -v huggingface-cli &>/dev/null; then
    error "huggingface-cli is not installed."
    echo ""
    echo "  Install it with:"
    echo ""
    echo "    pip install --upgrade huggingface_hub"
    echo ""
    echo "  Or, if you prefer conda:"
    echo ""
    echo "    conda install -c conda-forge huggingface_hub"
    echo ""
    exit 1
fi
success "huggingface-cli found: $(command -v huggingface-cli)"

# ---------------------------------------------------------------------------
# Check for HF_TOKEN
# ---------------------------------------------------------------------------
if [[ -n "${HF_TOKEN:-}" ]]; then
    info "HF_TOKEN is set — will use it for authentication."
else
    warn "HF_TOKEN is not set. If the model is gated, the download may fail."
    warn "Set it with:  export HF_TOKEN=hf_your_token_here"
fi

# ---------------------------------------------------------------------------
# Check if model already downloaded
# ---------------------------------------------------------------------------
if [[ -d "$MODEL_DIR" ]] && [[ "$FORCE_DOWNLOAD" == false ]]; then
    # Verify it looks like a valid model directory (has config.json)
    if [[ -f "${MODEL_DIR}/config.json" ]]; then
        warn "Model directory already exists and contains config.json:"
        warn "  ${MODEL_DIR}"
        echo ""
        EXISTING_SIZE=$(du -sh "$MODEL_DIR" 2>/dev/null | cut -f1)
        info "Current size: ${EXISTING_SIZE}"
        echo ""
        warn "Skipping download. Use --force to re-download."
        exit 0
    else
        warn "Model directory exists but looks incomplete (no config.json)."
        info "Proceeding with download..."
    fi
fi

# ---------------------------------------------------------------------------
# Create models directory
# ---------------------------------------------------------------------------
mkdir -p "$(dirname "$MODEL_DIR")"

# ---------------------------------------------------------------------------
# Download the model
# ---------------------------------------------------------------------------
info "Starting download of ${MODEL_REPO}..."
info "This is a ~24 GB download (bfloat16 safetensors). Please be patient."
echo ""

DOWNLOAD_START=$(date +%s)

# Build the huggingface-cli download command
HF_CMD=(
    huggingface-cli download
    "$MODEL_REPO"
    --local-dir "$MODEL_DIR"
    --local-dir-use-symlinks False
)

# Add token if available
if [[ -n "${HF_TOKEN:-}" ]]; then
    HF_CMD+=(--token "$HF_TOKEN")
fi

# Execute the download
"${HF_CMD[@]}"

DOWNLOAD_END=$(date +%s)
DOWNLOAD_DURATION=$(( DOWNLOAD_END - DOWNLOAD_START ))

# ---------------------------------------------------------------------------
# Verify download
# ---------------------------------------------------------------------------
echo ""
if [[ -f "${MODEL_DIR}/config.json" ]]; then
    success "Model downloaded successfully!"
    echo ""

    # Show download stats
    FINAL_SIZE=$(du -sh "$MODEL_DIR" 2>/dev/null | cut -f1)
    FILE_COUNT=$(find "$MODEL_DIR" -type f | wc -l)

    info "Download duration: $(( DOWNLOAD_DURATION / 60 ))m $(( DOWNLOAD_DURATION % 60 ))s"
    info "Total size:        ${FINAL_SIZE}"
    info "File count:        ${FILE_COUNT}"
    info "Location:          ${MODEL_DIR}"
    echo ""

    # List the main files
    info "Key files:"
    ls -lh "$MODEL_DIR"/*.safetensors 2>/dev/null | awk '{print "  " $NF " (" $5 ")"}' || true
    ls -lh "$MODEL_DIR"/config.json 2>/dev/null | awk '{print "  " $NF " (" $5 ")"}' || true
    ls -lh "$MODEL_DIR"/tokenizer.json 2>/dev/null | awk '{print "  " $NF " (" $5 ")"}' || true
    echo ""

    success "Ready for next step: ./scripts/02_setup_llama_cpp.sh"
else
    error "Download may have failed — config.json not found in ${MODEL_DIR}"
    error "Check the output above for errors and try again."
    exit 1
fi
