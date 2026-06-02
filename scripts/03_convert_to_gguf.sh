#!/usr/bin/env bash
###############################################################################
# 03_convert_to_gguf.sh
#
# Converts the Mellum2 HF model to GGUF format (F16) using llama.cpp's
# convert_hf_to_gguf.py script.
#
# Model: JetBrains/Mellum2-12B-A2.5B-Instruct
# Architecture: MoE — 12B total, 2.5B active, 64 experts, 8 active/token
#
# Input:  ./models/Mellum2-12B-A2.5B-Instruct  (HF safetensors)
# Output: ./models/Mellum2-12B-A2.5B-Instruct-F16.gguf
#
# Usage:
#   ./scripts/03_convert_to_gguf.sh [--help] [--outtype TYPE]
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

Converts JetBrains/Mellum2-12B-A2.5B-Instruct from HF safetensors to GGUF.

Options:
  -h, --help           Show this help message and exit
  --outtype TYPE       Output type: f32, f16, bf16, q8_0, auto (default: f16)
  --force              Overwrite existing output GGUF file

Disk requirements:
  - F16 output:  ~24 GB
  - BF16 output: ~24 GB
  - F32 output:  ~48 GB

Expects:
  - Model at: ./models/Mellum2-12B-A2.5B-Instruct/
  - llama.cpp at: ./llama.cpp/ (with convert_hf_to_gguf.py)
EOF
    exit 0
}

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
OUTTYPE="f16"
FORCE=false
for arg in "$@"; do
    case "$arg" in
        -h|--help)   show_help ;;
        --force)     FORCE=true ;;
        --outtype)   shift_next=true ;;
        *)
            if [[ "${shift_next:-false}" == true ]]; then
                OUTTYPE="$arg"
                shift_next=false
            else
                error "Unknown argument: $arg"
                echo "Use --help for usage information."
                exit 1
            fi
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Resolve paths
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL_DIR="${PROJECT_ROOT}/models/Mellum2-12B-A2.5B-Instruct"
LLAMA_DIR="${PROJECT_ROOT}/llama.cpp"
CONVERT_SCRIPT="${LLAMA_DIR}/convert_hf_to_gguf.py"

# Determine output filename based on outtype
OUTTYPE_UPPER=$(echo "$OUTTYPE" | tr '[:lower:]' '[:upper:]')
OUTPUT_FILE="${PROJECT_ROOT}/models/Mellum2-12B-A2.5B-Instruct-${OUTTYPE_UPPER}.gguf"

header "Step 3: Convert to GGUF"
info "Input model: ${MODEL_DIR}"
info "Output file: ${OUTPUT_FILE}"
info "Output type: ${OUTTYPE}"

# ---------------------------------------------------------------------------
# Validate inputs
# ---------------------------------------------------------------------------
echo ""
info "Validating prerequisites..."

# Check model directory exists
if [[ ! -d "$MODEL_DIR" ]]; then
    error "Model directory not found: ${MODEL_DIR}"
    echo ""
    echo "  Run the download script first:"
    echo "    ./scripts/01_download_model.sh"
    exit 1
fi

# Check for config.json (basic model validity check)
if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
    error "config.json not found in model directory."
    error "The model download may be incomplete."
    echo ""
    echo "  Re-run the download script:"
    echo "    ./scripts/01_download_model.sh --force"
    exit 1
fi

# Check for safetensors files
SAFETENSOR_COUNT=$(find "$MODEL_DIR" -name "*.safetensors" | wc -l)
if [[ "$SAFETENSOR_COUNT" -eq 0 ]]; then
    error "No .safetensors files found in ${MODEL_DIR}"
    error "The model download may be incomplete."
    exit 1
fi
info "Found ${SAFETENSOR_COUNT} safetensors file(s)."

# Check llama.cpp conversion script
if [[ ! -f "$CONVERT_SCRIPT" ]]; then
    error "Conversion script not found: ${CONVERT_SCRIPT}"
    echo ""
    echo "  Run the setup script first:"
    echo "    ./scripts/02_setup_llama_cpp.sh"
    exit 1
fi

# Check python3
if ! command -v python3 &>/dev/null; then
    error "python3 is required but not found."
    exit 1
fi

# Check if output already exists
if [[ -f "$OUTPUT_FILE" ]] && [[ "$FORCE" == false ]]; then
    EXISTING_SIZE=$(ls -lh "$OUTPUT_FILE" | awk '{print $5}')
    warn "Output file already exists: ${OUTPUT_FILE} (${EXISTING_SIZE})"
    warn "Use --force to overwrite."
    exit 0
fi

success "All prerequisites validated."

# ---------------------------------------------------------------------------
# Disk space check
# ---------------------------------------------------------------------------
echo ""
info "Checking available disk space..."

# Estimate output size based on type
case "$OUTTYPE" in
    f32)   ESTIMATED_GB=48 ;;
    f16)   ESTIMATED_GB=24 ;;
    bf16)  ESTIMATED_GB=24 ;;
    q8_0)  ESTIMATED_GB=12 ;;
    *)     ESTIMATED_GB=24 ;;
esac

# Get available space in the output directory (in GB)
AVAILABLE_GB=$(df -BG "$(dirname "$OUTPUT_FILE")" | tail -1 | awk '{print $4}' | sed 's/G//')

info "Estimated output size: ~${ESTIMATED_GB} GB"
info "Available disk space:  ${AVAILABLE_GB} GB"

if [[ "$AVAILABLE_GB" -lt "$ESTIMATED_GB" ]]; then
    error "Insufficient disk space! Need ~${ESTIMATED_GB} GB, have ${AVAILABLE_GB} GB."
    exit 1
fi

if [[ "$AVAILABLE_GB" -lt $(( ESTIMATED_GB * 2 )) ]]; then
    warn "Disk space is tight. Conversion may need temporary space."
    warn "Consider freeing up disk space if conversion fails."
fi

success "Disk space check passed."

# ---------------------------------------------------------------------------
# Show model info
# ---------------------------------------------------------------------------
echo ""
info "Model configuration:"
if command -v python3 &>/dev/null; then
    python3 -c "
import json, sys
try:
    with open('${MODEL_DIR}/config.json') as f:
        cfg = json.load(f)
    arch = cfg.get('architectures', ['unknown'])[0]
    hidden = cfg.get('hidden_size', 'N/A')
    layers = cfg.get('num_hidden_layers', 'N/A')
    experts = cfg.get('num_experts', cfg.get('num_local_experts', 'N/A'))
    active = cfg.get('num_experts_per_tok', cfg.get('num_experts_per_token', 'N/A'))
    vocab = cfg.get('vocab_size', 'N/A')
    print(f'  Architecture:   {arch}')
    print(f'  Hidden size:    {hidden}')
    print(f'  Layers:         {layers}')
    print(f'  Total experts:  {experts}')
    print(f'  Active experts: {active}')
    print(f'  Vocab size:     {vocab}')
except Exception as e:
    print(f'  (could not parse config: {e})', file=sys.stderr)
" 2>/dev/null || warn "Could not parse model config."
fi

# ---------------------------------------------------------------------------
# Run conversion
# ---------------------------------------------------------------------------
echo ""
header "Running Conversion"
info "This may take 5-15 minutes depending on your hardware."
info "RAM usage will peak at ~24-48 GB during conversion."
echo ""

CONVERT_START=$(date +%s)

python3 "$CONVERT_SCRIPT" \
    "$MODEL_DIR" \
    --outfile "$OUTPUT_FILE" \
    --outtype "$OUTTYPE"

CONVERT_END=$(date +%s)
CONVERT_DURATION=$(( CONVERT_END - CONVERT_START ))

# ---------------------------------------------------------------------------
# Verify output
# ---------------------------------------------------------------------------
echo ""
if [[ -f "$OUTPUT_FILE" ]]; then
    OUTPUT_SIZE=$(ls -lh "$OUTPUT_FILE" | awk '{print $5}')
    OUTPUT_SIZE_BYTES=$(stat --format="%s" "$OUTPUT_FILE" 2>/dev/null || stat -f%z "$OUTPUT_FILE" 2>/dev/null || echo "0")

    # Sanity check: file should be at least 1 GB for a 12B model
    if [[ "$OUTPUT_SIZE_BYTES" -lt 1073741824 ]]; then
        warn "Output file is suspiciously small (${OUTPUT_SIZE}). Conversion may have failed."
    fi

    success "Conversion completed successfully!"
    echo ""
    info "Duration:    $(( CONVERT_DURATION / 60 ))m $(( CONVERT_DURATION % 60 ))s"
    info "Output file: ${OUTPUT_FILE}"
    info "Output size: ${OUTPUT_SIZE}"
    echo ""
    success "Ready for next step: ./scripts/04_quantize.sh"
else
    error "Output file not found: ${OUTPUT_FILE}"
    error "Conversion failed. Check the output above for errors."
    exit 1
fi
