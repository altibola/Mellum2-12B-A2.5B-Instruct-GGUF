# =============================================================================
# Mellum2 GGUF Quantization Container
# =============================================================================
# Builds llama.cpp with Mellum2 support and provides the full quantization
# pipeline without requiring any local dependencies.
#
# Build:  docker build -t mellum2-quant .
# Run:    docker run --rm -v ./models:/workspace/models mellum2-quant
# =============================================================================

FROM python:3.11-slim AS builder

# Avoid interactive prompts during build
ENV DEBIAN_FRONTEND=noninteractive

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Clone llama.cpp and handle Mellum2 support (PR #23966)
RUN git clone --depth=1 https://github.com/ggml-org/llama.cpp.git && \
    cd llama.cpp && \
    # Check if Mellum2 is already supported in master
    if ! grep -rqi "mellum" src/ 2>/dev/null; then \
        echo ">>> Mellum2 not in master, fetching PR #23966..." && \
        git fetch --depth=1 origin pull/23966/head:mellum2-support && \
        git checkout mellum2-support; \
    else \
        echo ">>> Mellum2 support found in master."; \
    fi

# Build llama.cpp (CPU-only, sufficient for quantization)
RUN cd llama.cpp && \
    cmake -B build -DCMAKE_BUILD_TYPE=Release && \
    cmake --build build --config Release -j$(nproc)

# Install llama.cpp Python dependencies (for convert_hf_to_gguf.py)
RUN pip install --no-cache-dir -r llama.cpp/requirements.txt

# =============================================================================
# Runtime stage
# =============================================================================
FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/workspace/.cache/huggingface

# Install minimal runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Python packages
RUN pip install --no-cache-dir \
    huggingface-hub>=0.25.0 \
    torch>=2.4.0 \
    transformers>=4.50.0 \
    sentencepiece \
    protobuf \
    numpy \
    gguf

WORKDIR /workspace

# Copy llama.cpp binaries and scripts from builder
COPY --from=builder /build/llama.cpp/build/bin/llama-quantize /usr/local/bin/llama-quantize
COPY --from=builder /build/llama.cpp/build/bin/llama-cli /usr/local/bin/llama-cli
COPY --from=builder /build/llama.cpp/convert_hf_to_gguf.py /usr/local/lib/convert_hf_to_gguf.py
COPY --from=builder /build/llama.cpp/gguf-py /usr/local/lib/gguf-py

# Copy the full llama.cpp source (needed by convert script for imports)
COPY --from=builder /build/llama.cpp /usr/local/lib/llama.cpp

# Copy project scripts
COPY scripts/ /workspace/scripts/
COPY configs/ /workspace/configs/
COPY evals/ /workspace/evals/

# Create the entrypoint script
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh \
    && chmod +x /workspace/scripts/*.sh \
    && chmod +x /workspace/configs/*.sh \
    && chmod +x /workspace/evals/*.sh

# Models directory is expected to be mounted as a volume
RUN mkdir -p /workspace/models

ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["all"]
