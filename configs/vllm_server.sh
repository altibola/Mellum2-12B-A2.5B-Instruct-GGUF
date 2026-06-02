#!/usr/bin/env bash
###############################################################################
# vllm_server.sh
#
# Starts a vLLM server with JetBrains/Mellum2-12B-A2.5B-Instruct (HF model).
#
# vLLM serves the original Hugging Face model (not GGUF) and provides an
# OpenAI-compatible API with high-throughput batched inference.
#
# Model: JetBrains/Mellum2-12B-A2.5B-Instruct
# Architecture: MoE — 12B total params, 2.5B active per token
# 64 experts, 8 active per token, based on Qwen3
#
# Requirements:
#   - vLLM (pip install vllm)
#   - CUDA GPU(s) with sufficient VRAM (~12-16 GB minimum for MoE w/ 2.5B active)
#   - The model downloaded locally or accessible via HF Hub
#
# Usage:
#   ./configs/vllm_server.sh [OPTIONS]
#   ./configs/vllm_server.sh --help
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

Starts a vLLM server with JetBrains/Mellum2-12B-A2.5B-Instruct.

Options:
  -h, --help                   Show this help message and exit
  --model MODEL                Model name or path (default: JetBrains/Mellum2-12B-A2.5B-Instruct)
  --port PORT                  Server port (default: 8000)
  --host HOST                  Bind address (default: 0.0.0.0)
  --tensor-parallel-size N     Number of GPUs for tensor parallelism (default: auto-detect)
  --max-model-len N            Maximum context length (default: 4096)
  --gpu-memory-utilization F   GPU memory fraction to use (default: 0.90)
  --dtype TYPE                 Data type: auto, float16, bfloat16 (default: auto)
  --                           Pass remaining args directly to vLLM

Environment:
  HF_TOKEN                     Hugging Face token (if model is gated)
  CUDA_VISIBLE_DEVICES         Control which GPUs are visible

Examples:
  $(basename "$0")                                       # Start with defaults
  $(basename "$0") --port 9000                           # Custom port
  $(basename "$0") --tensor-parallel-size 2              # Use 2 GPUs
  $(basename "$0") --max-model-len 8192                  # Larger context
  $(basename "$0") --model ./models/Mellum2-12B-A2.5B-Instruct  # Local model

API Endpoints (OpenAI-compatible):
  POST /v1/chat/completions    Chat completions
  POST /v1/completions         Text completions
  GET  /v1/models              List loaded models
EOF
    exit 0
}

# ---------------------------------------------------------------------------
# Resolve project root
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
MODEL="JetBrains/Mellum2-12B-A2.5B-Instruct"
PORT=8000
HOST="0.0.0.0"
TP_SIZE=""              # auto-detect
MAX_MODEL_LEN=4096
GPU_MEM_UTIL=0.90
DTYPE="auto"
EXTRA_ARGS=()

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
ARGS=("$@")
i=0
PASSTHROUGH=false
while [[ $i -lt ${#ARGS[@]} ]]; do
    if [[ "$PASSTHROUGH" == true ]]; then
        EXTRA_ARGS+=("${ARGS[$i]}")
        i=$(( i + 1 ))
        continue
    fi

    case "${ARGS[$i]}" in
        -h|--help)                    show_help ;;
        --model)                      i=$(( i + 1 )); MODEL="${ARGS[$i]}" ;;
        --port)                       i=$(( i + 1 )); PORT="${ARGS[$i]}" ;;
        --host)                       i=$(( i + 1 )); HOST="${ARGS[$i]}" ;;
        --tensor-parallel-size)       i=$(( i + 1 )); TP_SIZE="${ARGS[$i]}" ;;
        --max-model-len)              i=$(( i + 1 )); MAX_MODEL_LEN="${ARGS[$i]}" ;;
        --gpu-memory-utilization)     i=$(( i + 1 )); GPU_MEM_UTIL="${ARGS[$i]}" ;;
        --dtype)                      i=$(( i + 1 )); DTYPE="${ARGS[$i]}" ;;
        --)                           PASSTHROUGH=true ;;
        *)
            error "Unknown option: ${ARGS[$i]}"
            echo "Use --help for usage information."
            echo "Use -- to pass arbitrary args directly to vLLM."
            exit 1
            ;;
    esac
    i=$(( i + 1 ))
done

# ---------------------------------------------------------------------------
# Check prerequisites
# ---------------------------------------------------------------------------
header "vLLM Server — Mellum2"

# Check vLLM is installed
if ! command -v vllm &>/dev/null && ! python3 -c "import vllm" 2>/dev/null; then
    error "vLLM is not installed."
    echo ""
    echo "  Install it with:"
    echo ""
    echo "    pip install vllm"
    echo ""
    echo "  For GPU support with specific CUDA version:"
    echo ""
    echo "    pip install vllm --extra-index-url https://download.pytorch.org/whl/cu121"
    echo ""
    echo "  See: https://docs.vllm.ai/en/latest/getting_started/installation.html"
    exit 1
fi

VLLM_VERSION=$(python3 -c "import vllm; print(vllm.__version__)" 2>/dev/null || echo "unknown")
success "vLLM found: v${VLLM_VERSION}"

# Check for CUDA GPUs
if ! command -v nvidia-smi &>/dev/null; then
    error "nvidia-smi not found. vLLM requires NVIDIA GPUs."
    exit 1
fi

GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l || echo "0")
if [[ "$GPU_COUNT" -eq 0 ]]; then
    error "No NVIDIA GPUs detected. vLLM requires GPU(s)."
    exit 1
fi

info "Detected ${GPU_COUNT} GPU(s):"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null | while read -r line; do
    echo -e "  ${GREEN}•${NC} GPU ${line}"
done
echo ""

# Auto-detect tensor parallel size
if [[ -z "$TP_SIZE" ]]; then
    TP_SIZE="$GPU_COUNT"
    info "Auto-detected tensor-parallel-size: ${TP_SIZE} (${GPU_COUNT} GPU(s))"
fi

# Check if local model directory exists (if using local path)
if [[ -d "$MODEL" ]]; then
    info "Using local model: ${MODEL}"
    MODEL_SIZE=$(du -sh "$MODEL" 2>/dev/null | cut -f1)
    info "Model size: ${MODEL_SIZE}"
elif [[ -d "${PROJECT_ROOT}/models/Mellum2-12B-A2.5B-Instruct" ]] && [[ "$MODEL" == "JetBrains/Mellum2-12B-A2.5B-Instruct" ]]; then
    # Prefer local copy if it exists
    LOCAL_MODEL="${PROJECT_ROOT}/models/Mellum2-12B-A2.5B-Instruct"
    info "Local model copy found: ${LOCAL_MODEL}"
    info "Using local copy instead of downloading from Hub."
    MODEL="$LOCAL_MODEL"
else
    info "Model will be loaded from Hugging Face Hub: ${MODEL}"
    if [[ -n "${HF_TOKEN:-}" ]]; then
        info "HF_TOKEN is set — authentication available."
    else
        warn "HF_TOKEN not set. If the model is gated, serving will fail."
    fi
fi

# Check port availability
if command -v ss &>/dev/null; then
    if ss -tlnp 2>/dev/null | grep -q ":${PORT} "; then
        error "Port ${PORT} is already in use!"
        echo "  Use --port to specify a different port."
        exit 1
    fi
elif command -v lsof &>/dev/null; then
    if lsof -i ":${PORT}" &>/dev/null; then
        error "Port ${PORT} is already in use!"
        echo "  Use --port to specify a different port."
        exit 1
    fi
fi

# ---------------------------------------------------------------------------
# Display configuration
# ---------------------------------------------------------------------------
echo ""
info "Configuration:"
info "  Model:                 ${MODEL}"
info "  Host:                  ${HOST}"
info "  Port:                  ${PORT}"
info "  Tensor parallel:       ${TP_SIZE}"
info "  Max model length:      ${MAX_MODEL_LEN} tokens"
info "  GPU memory util:       ${GPU_MEM_UTIL}"
info "  Dtype:                 ${DTYPE}"
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    info "  Extra args:            ${EXTRA_ARGS[*]}"
fi
echo ""

# ---------------------------------------------------------------------------
# Print usage examples
# ---------------------------------------------------------------------------
API_URL="http://localhost:${PORT}"

echo -e "${BOLD}API Endpoints:${NC}"
echo "  ${API_URL}/v1/chat/completions"
echo "  ${API_URL}/v1/completions"
echo "  ${API_URL}/v1/models"
echo ""

echo -e "${BOLD}Example — Chat completion:${NC}"
cat <<EOF
  curl ${API_URL}/v1/chat/completions \\
    -H "Content-Type: application/json" \\
    -d '{
      "model": "JetBrains/Mellum2-12B-A2.5B-Instruct",
      "messages": [
        {"role": "user", "content": "Write a Python function to calculate fibonacci numbers"}
      ],
      "max_tokens": 256,
      "temperature": 0.7
    }'
EOF
echo ""

echo -e "${BOLD}Example — Text completion:${NC}"
cat <<EOF
  curl ${API_URL}/v1/completions \\
    -H "Content-Type: application/json" \\
    -d '{
      "model": "JetBrains/Mellum2-12B-A2.5B-Instruct",
      "prompt": "def fibonacci(n):",
      "max_tokens": 200,
      "temperature": 0.7
    }'
EOF
echo ""

echo -e "${BOLD}Example — Python client (openai SDK):${NC}"
cat <<'PYEOF'
  from openai import OpenAI
  client = OpenAI(base_url="http://localhost:PORT/v1", api_key="dummy")
  response = client.chat.completions.create(
      model="JetBrains/Mellum2-12B-A2.5B-Instruct",
      messages=[{"role": "user", "content": "Hello!"}],
      max_tokens=100,
  )
  print(response.choices[0].message.content)
PYEOF
echo ""

# ---------------------------------------------------------------------------
# Start vLLM server
# ---------------------------------------------------------------------------
info "Starting vLLM server..."
echo -e "${DIM}Press Ctrl+C to stop the server.${NC}"
echo ""

# Build the vLLM command
VLLM_CMD=(
    python3 -m vllm.entrypoints.openai.api_server
    --model "$MODEL"
    --host "$HOST"
    --port "$PORT"
    --tensor-parallel-size "$TP_SIZE"
    --max-model-len "$MAX_MODEL_LEN"
    --gpu-memory-utilization "$GPU_MEM_UTIL"
    --dtype "$DTYPE"
    --trust-remote-code
)

# Add extra passthrough args
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    VLLM_CMD+=("${EXTRA_ARGS[@]}")
fi

# Execute — using exec to replace this shell so signals propagate correctly
exec "${VLLM_CMD[@]}"
