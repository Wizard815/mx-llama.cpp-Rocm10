#pragma once

#include "common.cuh"

// gfx906: weights repacked in place after upload ("planes" in rayakame/llama.cpp-gfx906).
//
// An eligible weight is rearranged into its repacked layout when its last bytes have been written in the canonical
// layout. A registry of the repacked byte ranges lets get_tensor/set_tensor convert to and from the canonical
// layout, so the rest of ggml still sees canonical bytes. The epoch changes whenever memory goes into or out of a
// repacked layout: a CUDA graph captured before then would launch the wrong kernels and has to be captured again.
//
// Only MUL_MAT and MUL_MAT_ID read repacked weights directly (and only through ggml_cuda_tiles_mul_mat, or a
// canonical copy made by ggml_cuda_tiles_unpack). graph_compute restores a weight that GET_ROWS reads to the
// canonical layout once, and supports_op keeps every other op off repacked weights.
//
// The repacked layouts are the 64-row tiles (mmvq-*-tiles.cu). A weight placed in the q8_repack buffer type never
// reaches this code.

uint64_t ggml_cuda_planes_epoch();
void     ggml_cuda_planes_bump_epoch();

// Zeroed bytes behind a canonical copy of a repacked weight: MMQ reads up to MATRIX_ROW_PADDING values past a row,
// the mat-vec kernels whole rows past the last one.
static inline size_t ggml_cuda_planes_copy_pad(const ggml_tensor * tensor) {
    return std::max(ggml_row_size(tensor->type, MATRIX_ROW_PADDING), (size_t) 3*tensor->nb[1]);
}

// Whether a weight of this type, shape and name would be tiled once uploaded to a GCN device. At buffer type
// selection the q8_repack buffer type leaves such weights to the tiles (GGML_CUDA_*_TILES=0 gives them back).
bool ggml_cuda_tiles_claims(const ggml_tensor * tensor);

// Whether writing the last bytes of tensor would repack it.
bool ggml_cuda_planes_eligible(const ggml_tensor * tensor, int device);

// After all bytes of the tensor were written in the canonical layout: repacks it if it is eligible, else forgets
// any repacked range that was there.
void ggml_cuda_planes_written(const ggml_tensor * tensor, int device, cudaStream_t stream);

// Restores the repacked weight that tensor points into to the canonical layout, in place. False if there is none
// or the scratch memory could not be allocated.
bool ggml_cuda_planes_unrepack(const ggml_tensor * tensor, int device, cudaStream_t stream);

// Whether tensor points into a repacked weight.
bool ggml_cuda_tiles(const ggml_tensor * tensor);

// Forgets the repacked ranges in [base, base + size) without converting them, for freed or cleared memory.
void ggml_cuda_tiles_forget(const void * base, size_t size);

// A partial write to or read of a repacked weight in the canonical layout. False if tensor is not repacked, or for
// set if the write covers the whole (non-view) tensor: then the caller writes it and calls ggml_cuda_planes_written.
bool ggml_cuda_tiles_set(const ggml_tensor * tensor, const void * data, size_t offset, size_t size, cudaStream_t stream);
bool ggml_cuda_tiles_get(const ggml_tensor * tensor, void * data, size_t offset, size_t size, cudaStream_t stream);

// Whether up and gate can run as one tile kernel with the GLU for ncols_dst columns.
bool ggml_cuda_tiles_can_fuse_gate(const ggml_tensor * up, const ggml_tensor * gate, int64_t ncols_dst);

// The canonical layout of the whole slabs that tensor's bytes are in: their size, and where tensor's data lands in
// dst (which needs ggml_cuda_planes_copy_pad zeroed bytes behind it).
size_t ggml_cuda_tiles_nbytes(const ggml_tensor * tensor);
char * ggml_cuda_tiles_unpack(const ggml_tensor * tensor, char * dst, cudaStream_t stream);

// Runs dst = src0 * src1 (with the fused gate and GLU of fusion, if any) with the tile kernels. False, with nothing
// launched, if they cannot run it; the caller then uses a canonical copy.
bool ggml_cuda_tiles_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// A canonical copy of a repacked weight in the pool, alive as long as this object.
struct ggml_cuda_tiles_canonical {
    ggml_cuda_pool_alloc<char> buf;
    ggml_tensor                tensor;

    // Returns w itself if it is not repacked.
    const ggml_tensor * make(ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
        if (w == nullptr || !ggml_cuda_tiles(w)) {
            return w;
        }
        const size_t nbytes = ggml_cuda_tiles_nbytes(w);
        const size_t npad   = ggml_cuda_planes_copy_pad(w);
        buf.alloc(ctx.pool(), nbytes + npad);
        CUDA_CHECK(cudaMemsetAsync(buf.get() + nbytes, 0, npad, ctx.stream()));
        tensor      = *w;
        tensor.data = ggml_cuda_tiles_unpack(w, buf.get(), ctx.stream());
        return &tensor;
    }
};

// The q8_1 copy of src1 that an earlier MUL_MAT of this graph evaluation left (see ggml_cuda_q8_1_cache_acquire),
// nullptr otherwise. layout: 0 for quantize_row_q8_1, 1 + mmq_q8_1_ds_layout for quantize_mmq_q8_1. size: bytes of
// quantized data, the key of the entry.
char * ggml_cuda_q8_1_cache_find(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int layout, size_t size, size_t size_alloc);
// A buffer of size_alloc bytes for the q8_1 copy of src1 that later MUL_MATs can find, or nullptr; the caller fills it.
char * ggml_cuda_q8_1_cache_new(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int layout, size_t size, size_t size_alloc);
