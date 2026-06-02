#!/usr/bin/env bash
# =============================================================================
# Mellum2 GGUF Quantization — Container Entrypoint
# =============================================================================
# Usage:
#   docker run ... mellum2-quant all          # Run full pipeline
#   docker run ... mellum2-quant download     # Download model only
#   docker run ... mellum2-quant convert      # Convert to GGUF F16
#   docker run ... mellum2-quant quantize     # Quantize to Q8_0 + Q4_K_M
#   docker run ... mellum2-quant verify       # Verify GGUF files
#   docker run ... mellum2-quant shell        # Drop into bash shell
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

info()    { echo -e "${BLUE}[INFO]${NC} $*"; }
success() { echo -e "${GREEN}[OK]${NC} $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC} $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*"; }
header()  { echo -e "\n${CYAN}${BOLD}════════════════════════════════════════════════════════════${NC}"; \
            echo -e "${CYAN}${BOLD}  $*${NC}"; \
            echo -e "${CYAN}${BOLD}════════════════════════════════════════════════════════════${NC}\n"; }

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_ID="JetBrains/Mellum2-12B-A2.5B-Instruct"
MODEL_DIR="/workspace/models/Mellum2-12B-A2.5B-Instruct"
GGUF_F16="/workspace/models/Mellum2-12B-A2.5B-Instruct-F16.gguf"
GGUF_Q8="/workspace/models/Mellum2-12B-A2.5B-Instruct-Q8_0.gguf"
GGUF_Q4="/workspace/models/Mellum2-12B-A2.5B-Instruct-Q4_K_M.gguf"
CONVERT_SCRIPT="/usr/local/lib/llama.cpp/convert_hf_to_gguf.py"

# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

step_download() {
    header "Step 1/4 — Downloading Model"

    if [ -d "$MODEL_DIR" ] && [ -f "$MODEL_DIR/config.json" ]; then
        success "Model already downloaded at $MODEL_DIR"
        return 0
    fi

    info "Downloading $MODEL_ID ..."
    if [ -n "${HF_TOKEN:-}" ]; then
        info "Using HF_TOKEN for authentication"
        huggingface-cli download "$MODEL_ID" \
            --local-dir "$MODEL_DIR" \
            --token "$HF_TOKEN"
    else
        huggingface-cli download "$MODEL_ID" \
            --local-dir "$MODEL_DIR"
    fi

    success "Model downloaded to $MODEL_DIR"
    du -sh "$MODEL_DIR"
}

step_convert() {
    header "Step 2/4 — Converting to GGUF (F16)"

    if [ -f "$GGUF_F16" ]; then
        success "F16 GGUF already exists: $GGUF_F16"
        ls -lh "$GGUF_F16"
        return 0
    fi

    if [ ! -d "$MODEL_DIR" ]; then
        error "Model directory not found: $MODEL_DIR"
        error "Run the 'download' step first."
        exit 1
    fi

    info "Converting to F16 GGUF (this may take 10-20 minutes)..."
    python3 "$CONVERT_SCRIPT" \
        "$MODEL_DIR" \
        --outtype f16 \
        --outfile "$GGUF_F16"

    success "F16 GGUF created!"
    ls -lh "$GGUF_F16"
}

step_quantize() {
    header "Step 3/4 — Quantizing"

    if [ ! -f "$GGUF_F16" ]; then
        error "F16 GGUF not found: $GGUF_F16"
        error "Run the 'convert' step first."
        exit 1
    fi

    # Q8_0
    if [ -f "$GGUF_Q8" ]; then
        success "Q8_0 already exists: $GGUF_Q8"
    else
        info "Quantizing to Q8_0..."
        local start_q8=$(date +%s)
        llama-quantize "$GGUF_F16" "$GGUF_Q8" Q8_0
        local end_q8=$(date +%s)
        success "Q8_0 done in $((end_q8 - start_q8))s"
    fi

    # Q4_K_M
    if [ -f "$GGUF_Q4" ]; then
        success "Q4_K_M already exists: $GGUF_Q4"
    else
        info "Quantizing to Q4_K_M..."
        local start_q4=$(date +%s)
        llama-quantize "$GGUF_F16" "$GGUF_Q4" Q4_K_M
        local end_q4=$(date +%s)
        success "Q4_K_M done in $((end_q4 - start_q4))s"
    fi

    # Summary
    echo ""
    header "Quantization Summary"
    echo -e "${BOLD}File                                              Size${NC}"
    echo "────────────────────────────────────────────────────────────"
    ls -lh "$GGUF_F16"  2>/dev/null | awk '{printf "  %-50s %s\n", $NF, $5}'
    ls -lh "$GGUF_Q8"   2>/dev/null | awk '{printf "  %-50s %s\n", $NF, $5}'
    ls -lh "$GGUF_Q4"   2>/dev/null | awk '{printf "  %-50s %s\n", $NF, $5}'
    echo ""
}

step_verify() {
    header "Step 4/4 — Verifying GGUF Files"

    local prompt="Write a Python function that calculates fibonacci numbers:"
    local ok=true

    for gguf in "$GGUF_Q8" "$GGUF_Q4"; do
        local name
        name=$(basename "$gguf")
        if [ ! -f "$gguf" ]; then
            warn "Skipping $name (file not found)"
            continue
        fi

        info "Testing $name ..."
        if llama-cli \
            -m "$gguf" \
            -p "$prompt" \
            --n-predict 100 \
            --ctx-size 2048 \
            --no-display-prompt \
            2>/dev/null; then
            success "$name — inference OK"
        else
            error "$name — inference FAILED"
            ok=false
        fi
        echo ""
    done

    if $ok; then
        success "All GGUF files verified successfully!"
    else
        error "Some verifications failed. Check output above."
        exit 1
    fi
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

show_help() {
    echo "Mellum2 GGUF Quantization Container"
    echo ""
    echo "Usage: docker run [options] mellum2-quant <command>"
    echo ""
    echo "Commands:"
    echo "  all        Run full pipeline (download → convert → quantize → verify)"
    echo "  download   Download model from HuggingFace"
    echo "  convert    Convert HF model to GGUF F16"
    echo "  quantize   Quantize F16 → Q8_0 + Q4_K_M"
    echo "  verify     Test inference on quantized models"
    echo "  shell      Drop into an interactive bash shell"
    echo "  help       Show this help message"
    echo ""
    echo "Options (via docker run):"
    echo "  -v ./models:/workspace/models   Mount models directory (REQUIRED)"
    echo "  -e HF_TOKEN=hf_xxx              HuggingFace token (optional)"
    echo ""
    echo "Examples:"
    echo "  # Full pipeline"
    echo "  docker run --rm -v ./models:/workspace/models mellum2-quant all"
    echo ""
    echo "  # Download only (with HF token)"
    echo "  docker run --rm -v ./models:/workspace/models -e HF_TOKEN=hf_xxx mellum2-quant download"
    echo ""
    echo "  # Interactive shell for debugging"
    echo "  docker run --rm -it -v ./models:/workspace/models mellum2-quant shell"
}

COMMAND="${1:-all}"

case "$COMMAND" in
    all)
        header "Mellum2 GGUF Quantization Pipeline"
        info "Model: $MODEL_ID"
        info "Output: /workspace/models/"
        info "Quantizations: Q8_0, Q4_K_M"
        echo ""
        step_download
        step_convert
        step_quantize
        step_verify
        header "✅ Pipeline Complete!"
        info "Your GGUF files are in the mounted models/ directory."
        ;;
    download)
        step_download
        ;;
    convert)
        step_convert
        ;;
    quantize)
        step_quantize
        ;;
    verify)
        step_verify
        ;;
    shell)
        info "Dropping into interactive shell..."
        exec /bin/bash
        ;;
    help|-h|--help)
        show_help
        ;;
    *)
        error "Unknown command: $COMMAND"
        echo ""
        show_help
        exit 1
        ;;
esac
