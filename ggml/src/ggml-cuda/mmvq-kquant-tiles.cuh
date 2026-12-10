#pragma once

#include "common.cuh"

// Repack Q2_K..Q6_K weights into 64-row slabs so wave64 loads coalesce across rows.
bool   ggml_cuda_kquant_tiles_eligible(const ggml_tensor * tensor, int device);
// The type, shape and name part of eligible: whether the tensor would be tiled once uploaded.
bool   ggml_cuda_kquant_tiles_claims(const ggml_tensor * tensor);
void   ggml_cuda_kquant_tiles_repack(const ggml_tensor * tensor, cudaStream_t stream);
bool   ggml_cuda_kquant_tiles_unrepack(const void * ptr, int device, cudaStream_t stream);
bool   ggml_cuda_kquant_tiles_get(const ggml_tensor * tensor, void * data, size_t offset, size_t size, cudaStream_t stream);
bool   ggml_cuda_kquant_tiles_set(const ggml_tensor * tensor, const void * data, size_t offset, size_t size, cudaStream_t stream);
void   ggml_cuda_kquant_tiles_forget(const void * base, size_t size);
bool   ggml_cuda_kquant_tiles(const ggml_tensor * tensor);
bool   ggml_cuda_kquant_tiles_direct(const ggml_tensor * tensor);
size_t ggml_cuda_kquant_tiles_nbytes(const ggml_tensor * tensor);
char * ggml_cuda_kquant_tiles_unpack(const ggml_tensor * tensor, char * dst, cudaStream_t stream);

bool   ggml_cuda_kquant_tiles_can_fuse_gate(const ggml_tensor * up, const ggml_tensor * gate, int64_t ncols_dst);
bool   ggml_cuda_kquant_tiles_can_run(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);
bool   ggml_cuda_kquant_tiles_uses_mv(const ggml_tensor * src0, int64_t ncols_dst);

void   ggml_cuda_mul_mat_kquant_tiles(
    ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion = nullptr);
