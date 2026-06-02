#!/usr/bin/env bash
###############################################################################
# llama_server.sh
#
# Starts llama-server with Mellum2 GGUF for OpenAI-compatible API serving.
#
# Model: JetBrains/Mellum2-12B-A2.5B-Instruct (MoE)
# Default GGUF: Q4_K_M (best quality-to-size ratio, ~7 GB)
#
# The server exposes an OpenAI-compatible API at http://localhost:8080.
# Supported endpoints:
#   - POST /v1/chat/completions
#   - POST /v1/completions
#   - GET  /v1/models
#   - POST /v1/embeddings
#
# Usage:
#   ./configs/llama_server.sh [GGUF_PATH] [OPTIONS]
#   ./configs/llama_server.sh --help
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
Usage: $(basename "$0") [GGUF_PATH] [OPTIONS]

Starts llama-server with a Mellum2 GGUF model for OpenAI-compatible API serving.

Arguments:
  GGUF_PATH              Path to GGUF file (default: ./models/Mellum2-12B-A2.5B-Instruct-Q4_K_M.gguf)

Options:
  -h, --help             Show this help message and exit
  --port PORT            Server port (default: 8080)
  --ctx-size N           Context size in tokens (default: 4096)
  --parallel N           Number of parallel request slots (default: 2)
  --n-gpu-layers N       GPU layers to offload (default: 99 if GPU detected, 0 otherwise)
  --host HOST            Bind address (default: 0.0.0.0)

Examples:
  $(basename "$0")                                    # Use Q4_K_M with defaults
  $(basename "$0") ./models/Mellum2-*-Q8_0.gguf       # Use Q8_0 quant
  $(basename "$0") --port 9090 --ctx-size 8192        # Custom port and context
  $(basename "$0") --parallel 4                       # More parallel slots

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
DEFAULT_GGUF="${PROJECT_ROOT}/models/Mellum2-12B-A2.5B-Instruct-Q4_K_M.gguf"
GGUF_PATH=""
PORT=8080
CTX_SIZE=4096
PARALLEL=2
N_GPU_LAYERS=""
HOST="0.0.0.0"
LLAMA_SERVER="${PROJECT_ROOT}/llama.cpp/build/bin/llama-server"

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
ARGS=("$@")
i=0
while [[ $i -lt ${#ARGS[@]} ]]; do
    case "${ARGS[$i]}" in
        -h|--help)        show_help ;;
        --port)           i=$(( i + 1 )); PORT="${ARGS[$i]}" ;;
        --ctx-size)       i=$(( i + 1 )); CTX_SIZE="${ARGS[$i]}" ;;
        --parallel)       i=$(( i + 1 )); PARALLEL="${ARGS[$i]}" ;;
        --n-gpu-layers)   i=$(( i + 1 )); N_GPU_LAYERS="${ARGS[$i]}" ;;
        --host)           i=$(( i + 1 )); HOST="${ARGS[$i]}" ;;
        -*)
            error "Unknown option: ${ARGS[$i]}"
            echo "Use --help for usage information."
            exit 1
            ;;
        *)
            # Positional argument = GGUF path
            if [[ -z "$GGUF_PATH" ]]; then
                GGUF_PATH="${ARGS[$i]}"
            else
                error "Unexpected argument: ${ARGS[$i]}"
                exit 1
            fi
            ;;
    esac
    i=$(( i + 1 ))
done

# Use default GGUF path if not specified
if [[ -z "$GGUF_PATH" ]]; then
    GGUF_PATH="$DEFAULT_GGUF"
fi

# ---------------------------------------------------------------------------
# Auto-detect GPU
# ---------------------------------------------------------------------------
if [[ -z "$N_GPU_LAYERS" ]]; then
    if command -v nvidia-smi &>/dev/null; then
        GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
        if [[ -n "$GPU_NAME" ]]; then
            N_GPU_LAYERS=99
            info "GPU detected: ${GPU_NAME} → offloading all layers (--n-gpu-layers 99)"
        else
            N_GPU_LAYERS=0
        fi
    else
        N_GPU_LAYERS=0
        info "No GPU detected — running on CPU only."
    fi
fi

# ---------------------------------------------------------------------------
# Validate
# ---------------------------------------------------------------------------
header "llama.cpp Server — Mellum2"

# Check server binary
if [[ ! -x "$LLAMA_SERVER" ]]; then
    error "llama-server not found: ${LLAMA_SERVER}"
    echo ""
    echo "  Build llama.cpp first:"
    echo "    ./scripts/02_setup_llama_cpp.sh"
    exit 1
fi

# Check GGUF file
if [[ ! -f "$GGUF_PATH" ]]; then
    error "GGUF file not found: ${GGUF_PATH}"
    echo ""
    echo "  Available GGUF files:"
    ls -lh "${PROJECT_ROOT}/models/"*.gguf 2>/dev/null | awk '{print "    " $NF " (" $5 ")"}' || echo "    (none found)"
    echo ""
    echo "  Run quantization first:"
    echo "    ./scripts/04_quantize.sh"
    exit 1
fi

# Check if port is already in use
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
GGUF_SIZE=$(ls -lh "$GGUF_PATH" | awk '{print $5}')
GGUF_NAME=$(basename "$GGUF_PATH")

info "Model:         ${GGUF_NAME} (${GGUF_SIZE})"
info "Host:          ${HOST}"
info "Port:          ${PORT}"
info "Context size:  ${CTX_SIZE} tokens"
info "Parallel:      ${PARALLEL} slots"
info "GPU layers:    ${N_GPU_LAYERS}"
echo ""

# ---------------------------------------------------------------------------
# Print usage examples before starting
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
      "model": "${GGUF_NAME}",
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
      "model": "${GGUF_NAME}",
      "prompt": "def fibonacci(n):",
      "max_tokens": 200,
      "temperature": 0.7
    }'
EOF
echo ""

echo -e "${BOLD}Web UI:${NC}  ${API_URL}"
echo ""

# ---------------------------------------------------------------------------
# Start server
# ---------------------------------------------------------------------------
info "Starting llama-server..."
echo -e "${DIM}Press Ctrl+C to stop the server.${NC}"
echo ""

exec "$LLAMA_SERVER" \
    --model "$GGUF_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --ctx-size "$CTX_SIZE" \
    --parallel "$PARALLEL" \
    --n-gpu-layers "$N_GPU_LAYERS"
