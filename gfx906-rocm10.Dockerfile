# Base: any image with a gfx906 ROCm at /opt/rocm. Default is the Docker Hub
# image this setup started from; set GFX906_BASE_IMAGE in .env to build
# against your own TheRock-gfx906 SDK instead, e.g. rocm10-gfx906:10.2-sdk
# (see TheRock-gfx906/dockerfiles/gfx906-sdk.Dockerfile).
ARG BASE_IMAGE=zenth815/mx-llama-rocm10-gfx906:latest
FROM ${BASE_IMAGE}

# Tuning knobs, set from .env via docker-compose.yml (GFX906_AMDGPU_TARGETS,
# GFX906_HIP_FLAGS). gfx906:xnack- builds for the MI50's exact ISA (no XNACK
# replay constraints); runtime detection uses the device's own ISA name, so
# either value runs on MI50/MI60.
ARG AMDGPU_TARGETS=gfx906
ARG HIP_FLAGS="-mllvm -amdgpu-sched-strategy=max-ilp"
# ON: max-ilp per file, all but mmvq.cu (then set HIP_FLAGS to " " so it is not applied twice)
ARG HIP_MAX_ILP=OFF
# KV cache types with a compiled FlashAttention vector kernel (decode). A type
# missing here still works, but every decode step first converts the whole KV
# cache to f16 ("no FlashAttention vector kernel compiled for K/V types ...").
# Every K/V pair of f16, q8_0, q5_0 and q4_0 (so -ctk and -ctv can differ, e.g.
# q8_0 keys with q5_0 values) plus bf16/bf16. The same-type turbo pairs are always
# compiled by ggml-hip. Set GFX906_FA_QUANTS in .env to change it.
ARG FA_QUANTS="f16-f16;f16-q8_0;f16-q5_0;f16-q4_0;q8_0-f16;q8_0-q8_0;q8_0-q5_0;q8_0-q4_0;q5_0-f16;q5_0-q8_0;q5_0-q5_0;q5_0-q4_0;q4_0-f16;q4_0-q8_0;q4_0-q5_0;q4_0-q4_0;bf16-bf16"

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build git libssl-dev libgomp1 curl ca-certificates \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

RUN HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
    cmake -S . -B build -GNinja \
      -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_HIP_RCCL=ON -DGGML_RPC=ON \
      -DAMDGPU_TARGETS="${AMDGPU_TARGETS}" -DCMAKE_BUILD_TYPE=Release -DHIP_COMPILER=clang \
      -DCMAKE_CXX_FLAGS="-O3 -Wno-unused-command-line-argument" \
      -DCMAKE_HIP_FLAGS="${HIP_FLAGS}" \
      -DGGML_CUDA_FA_QUANTS="${FA_QUANTS}" \
      -DGGML_HIP_MAX_ILP="${HIP_MAX_ILP}" \
      -DLLAMA_BUILD_TESTS=OFF \
    && cmake --build build --config Release -j"$(nproc)" \
    && mkdir -p /app \
    && rm -f /app/libggml*.so* /app/libllama*.so* /app/libmtmd*.so* \
    && cp build/bin/llama-server build/bin/llama-cli build/bin/llama-bench build/bin/ggml-rpc-server /app/ \
    && cp -P build/bin/*.so* /app/ \
    && ls -l /app/llama-server /app/libggml-hip.so

# The base image ships its own (older) libggml-*.so / libllama*.so in /app,
# next to the binaries. Copying only the executables let llama-server load
# the base image's libggml-hip.so against this build's libggml-base.so, so
# GPU fixes in this tree never ran. The rm above drops every old copy first.
