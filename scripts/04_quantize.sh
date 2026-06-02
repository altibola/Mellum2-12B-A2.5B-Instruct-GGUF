#!/usr/bin/env bash
###############################################################################
# 04_quantize.sh
#
# Quantizes the Mellum2 F16 GGUF to smaller, optimized formats.
#
# Model: JetBrains/Mellum2-12B-A2.5B-Instruct (MoE)
#
# Produces:
#   - Q8_0:   ~12 GB — highest quality quantization, near-lossless
#   - Q4_K_M: ~7 GB  — excellent quality-to-size ratio, recommended
#
# Usage:
#   ./scripts/04_quantize.sh [--help] [--quants TYPES]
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

Quantizes Mellum2-12B-A2.5B-Instruct F16 GGUF to optimized formats.

Options:
  -h, --help          Show this help message and exit
  --quants TYPES      Comma-separated quantization types (default: Q8_0,Q4_K_M)
  --force             Overwrite existing quantized files

Default quantizations:
  Q8_0    — 8-bit, near-lossless quality    (~12 GB)
  Q4_K_M  — 4-bit, k-quant mixed precision  (~7 GB)

Other supported types: Q4_0, Q4_1, Q5_0, Q5_1, Q5_K_M, Q6_K, Q2_K, Q3_K_M, IQ4_NL, etc.
Run llama-quantize --help for the full list.

Input:  ./models/Mellum2-12B-A2.5B-Instruct-F16.gguf
EOF
    exit 0
}

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
QUANT_TYPES="Q8_0,Q4_K_M"
FORCE=false

# Simple argument parsing (handles --quants VALUE)
ARGS=("$@")
i=0
while [[ $i -lt ${#ARGS[@]} ]]; do
    case "${ARGS[$i]}" in
        -h|--help)    show_help ;;
        --force)      FORCE=true ;;
        --quants)
            i=$(( i + 1 ))
            if [[ $i -lt ${#ARGS[@]} ]]; then
                QUANT_TYPES="${ARGS[$i]}"
            else
                error "--quants requires a value (e.g., Q8_0,Q4_K_M)"
                exit 1
            fi
            ;;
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

INPUT_GGUF="${PROJECT_ROOT}/models/Mellum2-12B-A2.5B-Instruct-F16.gguf"
QUANTIZE_BIN="${PROJECT_ROOT}/llama.cpp/build/bin/llama-quantize"
MODELS_DIR="${PROJECT_ROOT}/models"

# Split quant types into array
IFS=',' read -ra QUANTS <<< "$QUANT_TYPES"

header "Step 4: Quantize Model"
info "Input:  ${INPUT_GGUF}"
info "Quants: ${QUANT_TYPES}"
info "Count:  ${#QUANTS[@]} quantization(s)"

# ---------------------------------------------------------------------------
# Validate prerequisites
# ---------------------------------------------------------------------------
echo ""
info "Validating prerequisites..."

# Check input GGUF exists
if [[ ! -f "$INPUT_GGUF" ]]; then
    error "Input F16 GGUF not found: ${INPUT_GGUF}"
    echo ""
    echo "  Run the conversion script first:"
    echo "    ./scripts/03_convert_to_gguf.sh"
    exit 1
fi

INPUT_SIZE=$(ls -lh "$INPUT_GGUF" | awk '{print $5}')
info "Input file size: ${INPUT_SIZE}"

# Check quantize binary
if [[ ! -x "$QUANTIZE_BIN" ]]; then
    error "llama-quantize binary not found: ${QUANTIZE_BIN}"
    echo ""
    echo "  Run the setup script first:"
    echo "    ./scripts/02_setup_llama_cpp.sh"
    exit 1
fi

success "Prerequisites validated."

# ---------------------------------------------------------------------------
# Disk space check
# ---------------------------------------------------------------------------
echo ""
info "Checking disk space..."

# Rough estimates for each quant type (12B MoE model)
estimate_size_gb() {
    case "$1" in
        Q8_0)   echo 12 ;;
        Q6_K)   echo 10 ;;
        Q5_K_M) echo 8 ;;
        Q5_0|Q5_1) echo 8 ;;
        Q4_K_M) echo 7 ;;
        Q4_0|Q4_1|Q4_K_S) echo 6 ;;
        Q3_K_M) echo 5 ;;
        Q2_K)   echo 4 ;;
        IQ4_NL|IQ4_XS) echo 6 ;;
        *)      echo 10 ;;  # conservative default
    esac
}

TOTAL_ESTIMATED_GB=0
for qtype in "${QUANTS[@]}"; do
    EST=$(estimate_size_gb "$qtype")
    TOTAL_ESTIMATED_GB=$(( TOTAL_ESTIMATED_GB + EST ))
done

AVAILABLE_GB=$(df -BG "$MODELS_DIR" | tail -1 | awk '{print $4}' | sed 's/G//')
info "Estimated total output: ~${TOTAL_ESTIMATED_GB} GB"
info "Available disk space:   ${AVAILABLE_GB} GB"

if [[ "$AVAILABLE_GB" -lt "$TOTAL_ESTIMATED_GB" ]]; then
    error "Insufficient disk space!"
    exit 1
fi

success "Disk space OK."

# ---------------------------------------------------------------------------
# Quantize each type
# ---------------------------------------------------------------------------
RESULTS=()       # Array to track results for summary
TOTAL_START=$(date +%s)

for qtype in "${QUANTS[@]}"; do
    OUTPUT_FILE="${MODELS_DIR}/Mellum2-12B-A2.5B-Instruct-${qtype}.gguf"

    header "Quantizing: ${qtype}"
    info "Output: ${OUTPUT_FILE}"

    # Check if already exists
    if [[ -f "$OUTPUT_FILE" ]] && [[ "$FORCE" == false ]]; then
        EXISTING_SIZE=$(ls -lh "$OUTPUT_FILE" | awk '{print $5}')
        warn "Output already exists: ${OUTPUT_FILE} (${EXISTING_SIZE})"
        warn "Skipping. Use --force to overwrite."
        RESULTS+=("${qtype}|${EXISTING_SIZE}|SKIPPED (exists)")
        continue
    fi

    echo ""
    QUANT_START=$(date +%s)

    # Run quantization
    # The quantize tool: llama-quantize <input> <output> <type>
    "$QUANTIZE_BIN" "$INPUT_GGUF" "$OUTPUT_FILE" "$qtype"

    QUANT_END=$(date +%s)
    QUANT_DURATION=$(( QUANT_END - QUANT_START ))

    # Verify output
    if [[ -f "$OUTPUT_FILE" ]]; then
        QUANT_SIZE=$(ls -lh "$OUTPUT_FILE" | awk '{print $5}')
        success "${qtype} quantization complete!"
        info "Size:     ${QUANT_SIZE}"
        info "Duration: $(( QUANT_DURATION / 60 ))m $(( QUANT_DURATION % 60 ))s"
        RESULTS+=("${qtype}|${QUANT_SIZE}|$(( QUANT_DURATION / 60 ))m $(( QUANT_DURATION % 60 ))s")
    else
        error "${qtype} quantization failed — output file not created."
        RESULTS+=("${qtype}|N/A|FAILED")
    fi
done

TOTAL_END=$(date +%s)
TOTAL_DURATION=$(( TOTAL_END - TOTAL_START ))

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
header "Quantization Summary"

echo -e "${BOLD}All GGUF files in ${MODELS_DIR}/:${NC}"
echo ""

# Table header
printf "  ${BOLD}%-50s %10s %15s${NC}\n" "File" "Size" "Status"
printf "  %-50s %10s %15s\n" "$(printf '%0.s─' {1..50})" "$(printf '%0.s─' {1..10})" "$(printf '%0.s─' {1..15})"

# List all GGUF files in the models directory
if ls "$MODELS_DIR"/*.gguf &>/dev/null; then
    for gguf_file in "$MODELS_DIR"/*.gguf; do
        fname=$(basename "$gguf_file")
        fsize=$(ls -lh "$gguf_file" | awk '{print $5}')

        # Color-code based on whether it's a quant result
        IS_RESULT=false
        for result in "${RESULTS[@]}"; do
            qtype="${result%%|*}"
            if [[ "$fname" == *"${qtype}"* ]]; then
                IS_RESULT=true
                break
            fi
        done

        if [[ "$IS_RESULT" == true ]]; then
            printf "  ${GREEN}%-50s %10s %15s${NC}\n" "$fname" "$fsize" "✓ Ready"
        else
            printf "  %-50s %10s %15s\n" "$fname" "$fsize" "—"
        fi
    done
else
    warn "No GGUF files found."
fi

echo ""

# Quantization results
echo -e "${BOLD}Quantization results:${NC}"
echo ""
printf "  ${BOLD}%-12s %10s %18s${NC}\n" "Type" "Size" "Time/Status"
printf "  %-12s %10s %18s\n" "$(printf '%0.s─' {1..12})" "$(printf '%0.s─' {1..10})" "$(printf '%0.s─' {1..18})"

for result in "${RESULTS[@]}"; do
    IFS='|' read -r qtype qsize qstatus <<< "$result"
    if [[ "$qstatus" == *"FAILED"* ]]; then
        printf "  ${RED}%-12s %10s %18s${NC}\n" "$qtype" "$qsize" "$qstatus"
    elif [[ "$qstatus" == *"SKIPPED"* ]]; then
        printf "  ${YELLOW}%-12s %10s %18s${NC}\n" "$qtype" "$qsize" "$qstatus"
    else
        printf "  ${GREEN}%-12s %10s %18s${NC}\n" "$qtype" "$qsize" "$qstatus"
    fi
done

echo ""
info "Total quantization time: $(( TOTAL_DURATION / 60 ))m $(( TOTAL_DURATION % 60 ))s"
echo ""
success "Ready for next step: ./scripts/05_verify_model.sh"
