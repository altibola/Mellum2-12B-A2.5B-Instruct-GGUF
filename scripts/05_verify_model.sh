#!/usr/bin/env bash
###############################################################################
# 05_verify_model.sh
#
# Verifies quantized Mellum2 GGUF models by running inference with llama-cli.
#
# Tests both Q8_0 and Q4_K_M quantizations with a simple code generation
# prompt to confirm they load and generate text correctly.
#
# Usage:
#   ./scripts/05_verify_model.sh [--help] [--quants TYPES] [--prompt TEXT]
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
DIM='\033[2m'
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

Verifies quantized Mellum2 GGUF models by running test inference.

Options:
  -h, --help          Show this help message and exit
  --quants TYPES      Comma-separated quant types to test (default: Q8_0,Q4_K_M)
  --prompt TEXT        Custom prompt for testing (default: code generation prompt)
  --n-predict N       Number of tokens to generate (default: 100)
  --ctx-size N        Context size (default: 2048)
  --n-gpu-layers N    Number of layers to offload to GPU (default: 99)

Test prompt: "Write a Python function that calculates fibonacci numbers:"
EOF
    exit 0
}

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
QUANT_TYPES="Q8_0,Q4_K_M"
PROMPT="Write a Python function that calculates fibonacci numbers:"
N_PREDICT=100
CTX_SIZE=2048
N_GPU_LAYERS=99

ARGS=("$@")
i=0
while [[ $i -lt ${#ARGS[@]} ]]; do
    case "${ARGS[$i]}" in
        -h|--help)       show_help ;;
        --quants)        i=$(( i + 1 )); QUANT_TYPES="${ARGS[$i]}" ;;
        --prompt)        i=$(( i + 1 )); PROMPT="${ARGS[$i]}" ;;
        --n-predict)     i=$(( i + 1 )); N_PREDICT="${ARGS[$i]}" ;;
        --ctx-size)      i=$(( i + 1 )); CTX_SIZE="${ARGS[$i]}" ;;
        --n-gpu-layers)  i=$(( i + 1 )); N_GPU_LAYERS="${ARGS[$i]}" ;;
        *)
            error "Unknown argument: ${ARGS[$i]}"
            echo "Use --help for usage information."
            exit 1
            ;;
    esac
    i=$(( i + 1 ))
done

# ---------------------------------------------------------------------------
# Resolve paths
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

LLAMA_CLI="${PROJECT_ROOT}/llama.cpp/build/bin/llama-cli"
MODELS_DIR="${PROJECT_ROOT}/models"

IFS=',' read -ra QUANTS <<< "$QUANT_TYPES"

header "Step 5: Verify Models"
info "Testing ${#QUANTS[@]} quantization(s): ${QUANT_TYPES}"
info "Prompt:    \"${PROMPT}\""
info "Tokens:    ${N_PREDICT}"
info "Ctx size:  ${CTX_SIZE}"

# ---------------------------------------------------------------------------
# Check llama-cli
# ---------------------------------------------------------------------------
echo ""
if [[ ! -x "$LLAMA_CLI" ]]; then
    error "llama-cli not found: ${LLAMA_CLI}"
    echo ""
    echo "  Build llama.cpp first:"
    echo "    ./scripts/02_setup_llama_cpp.sh"
    exit 1
fi
success "llama-cli found: ${LLAMA_CLI}"

# Detect GPU availability for inference flags
GPU_FLAGS=()
if command -v nvidia-smi &>/dev/null; then
    GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1 || true)
    if [[ -n "$GPU_INFO" ]]; then
        info "GPU detected: ${GPU_INFO}"
        GPU_FLAGS=(--n-gpu-layers "$N_GPU_LAYERS")
    fi
else
    info "No GPU detected — running on CPU (will be slower)."
fi

# ---------------------------------------------------------------------------
# Test each quantization
# ---------------------------------------------------------------------------
RESULTS=()
ALL_PASSED=true

for qtype in "${QUANTS[@]}"; do
    GGUF_FILE="${MODELS_DIR}/Mellum2-12B-A2.5B-Instruct-${qtype}.gguf"

    header "Testing: ${qtype}"

    # Check if GGUF exists
    if [[ ! -f "$GGUF_FILE" ]]; then
        error "GGUF file not found: ${GGUF_FILE}"
        warn "Skipping ${qtype}. Run quantization first: ./scripts/04_quantize.sh"
        RESULTS+=("${qtype}|MISSING|—|FAIL")
        ALL_PASSED=false
        continue
    fi

    GGUF_SIZE=$(ls -lh "$GGUF_FILE" | awk '{print $5}')
    info "File: ${GGUF_FILE} (${GGUF_SIZE})"
    echo ""

    # Create a temporary file for output capture
    OUTPUT_FILE=$(mktemp "${PROJECT_ROOT}/models/.verify_${qtype}_XXXXXX.tmp")
    trap "rm -f '$OUTPUT_FILE'" EXIT

    # Run inference
    info "Running inference..."
    echo -e "${DIM}─────────────────── model output ───────────────────${NC}"

    INFER_START=$(date +%s)

    # Run llama-cli with the test prompt
    # We capture both stdout and stderr, but display stdout for the user
    set +e
    "$LLAMA_CLI" \
        --model "$GGUF_FILE" \
        --prompt "$PROMPT" \
        --n-predict "$N_PREDICT" \
        --ctx-size "$CTX_SIZE" \
        --no-display-prompt \
        "${GPU_FLAGS[@]}" \
        2>/dev/null \
        | tee "$OUTPUT_FILE"

    EXIT_CODE=${PIPESTATUS[0]}
    set -e

    INFER_END=$(date +%s)
    INFER_DURATION=$(( INFER_END - INFER_START ))

    echo -e "${DIM}────────────────────────────────────────────────────${NC}"
    echo ""

    # Evaluate results
    OUTPUT_LENGTH=$(wc -c < "$OUTPUT_FILE")
    OUTPUT_LINES=$(wc -l < "$OUTPUT_FILE")
    TOKENS_PER_SEC="N/A"

    if [[ $EXIT_CODE -eq 0 ]] && [[ $OUTPUT_LENGTH -gt 10 ]]; then
        success "${qtype}: PASSED ✓"
        info "Output length: ${OUTPUT_LENGTH} bytes, ${OUTPUT_LINES} lines"
        info "Inference time: ${INFER_DURATION}s"

        # Rough tokens/sec estimate
        if [[ $INFER_DURATION -gt 0 ]]; then
            TOKENS_PER_SEC=$(( N_PREDICT / INFER_DURATION ))
            info "Approx throughput: ~${TOKENS_PER_SEC} tokens/sec"
        fi

        RESULTS+=("${qtype}|${GGUF_SIZE}|${INFER_DURATION}s|PASS")
    elif [[ $EXIT_CODE -eq 0 ]] && [[ $OUTPUT_LENGTH -le 10 ]]; then
        warn "${qtype}: SUSPICIOUS — very short output (${OUTPUT_LENGTH} bytes)"
        warn "The model loaded but produced minimal output."
        RESULTS+=("${qtype}|${GGUF_SIZE}|${INFER_DURATION}s|WARN")
    else
        error "${qtype}: FAILED ✗ (exit code: ${EXIT_CODE})"
        error "The model failed to generate output."
        RESULTS+=("${qtype}|${GGUF_SIZE}|${INFER_DURATION}s|FAIL")
        ALL_PASSED=false
    fi

    # Clean up temp file
    rm -f "$OUTPUT_FILE"

    echo ""
done

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
header "Verification Summary"

printf "  ${BOLD}%-12s %10s %12s %10s${NC}\n" "Quant" "Size" "Infer Time" "Status"
printf "  %-12s %10s %12s %10s\n" \
    "$(printf '%0.s─' {1..12})" \
    "$(printf '%0.s─' {1..10})" \
    "$(printf '%0.s─' {1..12})" \
    "$(printf '%0.s─' {1..10})"

for result in "${RESULTS[@]}"; do
    IFS='|' read -r qtype qsize qdur qstatus <<< "$result"
    case "$qstatus" in
        PASS)    COLOR="$GREEN" ;;
        WARN)    COLOR="$YELLOW" ;;
        FAIL)    COLOR="$RED" ;;
        MISSING) COLOR="$RED" ;;
        *)       COLOR="$NC" ;;
    esac
    printf "  ${COLOR}%-12s %10s %12s %10s${NC}\n" "$qtype" "$qsize" "$qdur" "$qstatus"
done

echo ""

if [[ "$ALL_PASSED" == true ]]; then
    success "All models verified successfully! 🎉"
    echo ""
    info "Your quantized models are ready for deployment."
    info "Start a server with:"
    echo ""
    echo "  ./configs/llama_server.sh   # llama.cpp server (GGUF)"
    echo "  ./configs/vllm_server.sh    # vLLM server (HF model)"
else
    error "Some models failed verification. Check the output above."
    exit 1
fi
