#include "mmvq-iq-tiles.cuh"
#include "mmvq.cuh"
#include "weight-tiles.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>

#if defined(GGML_USE_HIP)
// Grid bytes (all in 1..127) negated where their sign bit (bits 0-3 of signs) is set, without the emulated __vcmpne4/__vsub4.
static __device__ __forceinline__ int iq_grid_signed_gcn(const int grid, const uint32_t signs) {
    // bit i of signs goes to bit 2 of byte i: selector i picks byte i of grid, selector 4+i byte i of -grid
    const uint32_t sel = (__umul24(signs, 0x00810204) & 0x04040404) | 0x03020100;
    return ggml_hip_perm(0x01010100 - grid, grid, sel);
}
#endif // defined(GGML_USE_HIP)

// 64-row K-superblock slabs align wave64 loads to 128-byte cache lines.
#define IQT_TILE_M 64
#define IQT_MAX_MV 16

#if defined(GGML_USE_HIP)

static int iq_tiles_env_int(const char * name, const int def) {
    const char * s = getenv(name);
    return s ? atoi(s) : def;
}

static int iq_tiles_mode() {
    static const int mode = iq_tiles_env_int("GGML_CUDA_IQ_TILES", 1);
    return mode;
}

[[maybe_unused]] static bool iq_tiles_gate_q8_enabled() {
    static const bool enabled = iq_tiles_env_int("GGML_CUDA_IQ_TILES_GATE_Q8", 1) != 0;
    return enabled;
}

static bool iq_tiles_splitk_enabled() {
    static const bool enabled = iq_tiles_env_int("GGML_CUDA_IQ_TILES_SPLITK", 1) != 0;
    return enabled;
}

static bool iq_tiles_lds_mv_enabled() {
    static const bool enabled = iq_tiles_env_int("GGML_CUDA_TILE_LDS_MV", 1) != 0;
    return enabled;
}

static int iq_tiles_lds_mv_min() {
    static const int v = iq_tiles_env_int("GGML_CUDA_TILE_LDS_MV_MIN", 9);
    return v;
}

static int iq_tiles_gemm128_min() {
    static const int v = iq_tiles_env_int("GGML_CUDA_IQ_TILES_GEMM128_MIN", 97);
    return v;
}

static constexpr bool iq_is_supported_type(const ggml_type t) {
    return t == GGML_TYPE_IQ1_S   || t == GGML_TYPE_IQ1_M   || t == GGML_TYPE_IQ2_XXS ||
           t == GGML_TYPE_IQ2_XS  || t == GGML_TYPE_IQ2_S   || t == GGML_TYPE_IQ3_XXS ||
           t == GGML_TYPE_IQ3_S   || t == GGML_TYPE_IQ4_XS;
}

static constexpr __host__ __device__ size_t iq_block_size(const ggml_type t) {
    switch (t) {
        case GGML_TYPE_IQ1_S:   return sizeof(block_iq1_s);
        case GGML_TYPE_IQ1_M:   return sizeof(block_iq1_m);
        case GGML_TYPE_IQ2_XXS: return sizeof(block_iq2_xxs);
        case GGML_TYPE_IQ2_XS:  return sizeof(block_iq2_xs);
        case GGML_TYPE_IQ2_S:   return sizeof(block_iq2_s);
        case GGML_TYPE_IQ3_XXS: return sizeof(block_iq3_xxs);
        case GGML_TYPE_IQ3_S:   return sizeof(block_iq3_s);
        case GGML_TYPE_IQ4_XS:  return sizeof(block_iq4_xs);
        default:                return 0;
    }
}

template <ggml_type type>
static constexpr __host__ __device__ bool iq_has_two_half_scales() {
    return type == GGML_TYPE_IQ1_M || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S;
}

template <ggml_type type>
static constexpr __host__ __device__ float iq_super_d_factor() {
    switch (type) {
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:   return 0.125f;
        case GGML_TYPE_IQ3_XXS: return 0.25f;
        default:                return 1.0f;
    }
}

struct iq_tiles_range {
    const char * lo;
    const char * hi;
    ggml_type    type;
    int64_t      ne0;
    int64_t      ne1;
};

static std::mutex                             iq_tiles_mutex;
static std::map<const char *, iq_tiles_range> iq_tiles_ranges;
static std::atomic<int>                       iq_tiles_count{0};

static bool iq_tiles_find(const void * ptr, iq_tiles_range & out) {
    if (iq_tiles_count.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(iq_tiles_mutex);
    auto it = iq_tiles_ranges.upper_bound((const char *) ptr);
    if (it == iq_tiles_ranges.begin()) {
        return false;
    }
    --it;
    if ((const char *) ptr >= it->second.hi) {
        return false;
    }
    out = it->second;
    return true;
}

static bool iq_tiles_view(const ggml_tensor * tensor, const char * & slab_base, uint32_t & row_off) {
    iq_tiles_range r;
    if (tensor == nullptr || !iq_is_supported_type(tensor->type) || !iq_tiles_find(tensor->data, r)) {
        return false;
    }
    if (tensor->type != r.type || tensor->ne[0] != r.ne0 || tensor->ne[1] < 1 ||
            tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        return false;
    }
    const size_t row_bytes  = ggml_row_size(r.type, r.ne0);
    const size_t slab_bytes = IQT_TILE_M * row_bytes;
    const size_t rel        = (const char *) tensor->data - r.lo;
    if (tensor->nb[1] != row_bytes || rel % row_bytes != 0) {
        return false;
    }
    const size_t start_row  = rel / row_bytes;
    const size_t first_slab = start_row / IQT_TILE_M;
    const size_t last_slab  = (start_row + (size_t) tensor->ne[1] + IQT_TILE_M - 1) / IQT_TILE_M;
    if (r.lo + last_slab * slab_bytes > r.hi) {
        return false;
    }
    slab_base = r.lo + first_slab * slab_bytes;
    row_off   = (uint32_t) (start_row % IQT_TILE_M);
    return true;
}

static __device__ __forceinline__ uint32_t iq_load_u32_b2(const uint8_t * p) {
    return (uint32_t) get_int_b2(p, 0);
}

static __device__ __forceinline__ void iq_store_u32_b2(uint8_t * p, const uint32_t v) {
    uint16_t * p16 = (uint16_t *) p;
    p16[0] = (uint16_t) (v & 0xFFFFu);
    p16[1] = (uint16_t) (v >> 16);
}

static __device__ __forceinline__ float iq_apply_glu(const float res, const float gv, const ggml_glu_op glu_op, const float glu_limit) {
    switch (glu_op) {
        case GGML_GLU_OP_SWIGLU:       return res * ggml_cuda_op_silu_single(gv);
        case GGML_GLU_OP_GEGLU:        return res * ggml_cuda_op_gelu_single(gv);
        case GGML_GLU_OP_SWIGLU_OAI:   return ggml_cuda_op_swiglu_oai_single(gv, res);
        case GGML_GLU_OP_SWIGLU_CLAMP: return ggml_cuda_op_swiglu_clamp_single(gv, res, glu_limit);
        default:                       return res * gv;
    }
}

template <ggml_type type, bool to_tiles>
static __global__ void iq_tiles_convert(const char * __restrict__ src, char * __restrict__ dst, const int nb, const int n_slabs) {
    constexpr size_t bs         = iq_block_size(type);
    constexpr size_t blk_bytes  = IQT_TILE_M * bs;
    const size_t     slab_bytes = (size_t) nb * blk_bytes;

    const int kb   = blockIdx.x;
    const int slab = blockIdx.y;
    const int r    = threadIdx.x;
    if (kb >= nb || slab >= n_slabs) {
        return;
    }

    if constexpr (to_tiles) {
        const char * bx = src + (size_t) slab * slab_bytes + ((size_t) r * nb + kb) * bs;
        char       * tb = dst + (size_t) slab * slab_bytes + (size_t) kb * blk_bytes;
        if constexpr (type == GGML_TYPE_IQ1_S) {
            const block_iq1_s * b = (const block_iq1_s *) bx;
            for (int i = 0; i < 2; ++i) {
                const uint8_t * qp = b->qs + i * 16;
                ((uint4 *) (tb + (size_t) i * 1024))[r] = make_uint4(
                    iq_load_u32_b2(qp + 0), iq_load_u32_b2(qp + 4),
                    iq_load_u32_b2(qp + 8), iq_load_u32_b2(qp + 12));
            }
            const uint8_t * qhp = (const uint8_t *) b->qh;
            ((uint4 *) (tb + 2048))[r] = make_uint4(
                iq_load_u32_b2(qhp + 0), iq_load_u32_b2(qhp + 4),
                iq_load_u32_b2(qhp + 8), iq_load_u32_b2(qhp + 12));
            ((uint16_t *) (tb + 3072))[r] = __half_as_ushort(b->d);
        } else if constexpr (type == GGML_TYPE_IQ1_M) {
            const block_iq1_m * b = (const block_iq1_m *) bx;
            for (int i = 0; i < 2; ++i) {
                const uint8_t * qp = b->qs + i * 16;
                ((uint4 *) (tb + (size_t) i * 1024))[r] = make_uint4(
                    iq_load_u32_b2(qp + 0), iq_load_u32_b2(qp + 4),
                    iq_load_u32_b2(qp + 8), iq_load_u32_b2(qp + 12));
            }
            ((uint4 *) (tb + 2048))[r] = make_uint4(
                iq_load_u32_b2(b->qh + 0), iq_load_u32_b2(b->qh + 4),
                iq_load_u32_b2(b->qh + 8), iq_load_u32_b2(b->qh + 12));
            ((uint2 *) (tb + 3072))[r] = make_uint2(
                iq_load_u32_b2(b->scales + 0), iq_load_u32_b2(b->scales + 4));
        } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
            const block_iq2_xxs * b = (const block_iq2_xxs *) bx;
            const uint8_t * qp = (const uint8_t *) b->qs;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ((uint4 *) (tb + (size_t) i * 1024))[r] = make_uint4(
                    iq_load_u32_b2(qp + i * 16 + 0), iq_load_u32_b2(qp + i * 16 + 4),
                    iq_load_u32_b2(qp + i * 16 + 8), iq_load_u32_b2(qp + i * 16 + 12));
            }
            ((uint16_t *) (tb + 4096))[r] = __half_as_ushort(b->d);
        } else if constexpr (type == GGML_TYPE_IQ2_XS) {
            const block_iq2_xs * b = (const block_iq2_xs *) bx;
            const uint8_t * qp = (const uint8_t *) b->qs;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ((uint4 *) (tb + (size_t) i * 1024))[r] = make_uint4(
                    iq_load_u32_b2(qp + i * 16 + 0), iq_load_u32_b2(qp + i * 16 + 4),
                    iq_load_u32_b2(qp + i * 16 + 8), iq_load_u32_b2(qp + i * 16 + 12));
            }
            ((uint2 *) (tb + 4096))[r]    = make_uint2(iq_load_u32_b2(b->scales + 0), iq_load_u32_b2(b->scales + 4));
            ((uint16_t *) (tb + 4608))[r] = __half_as_ushort(b->d);
        } else if constexpr (type == GGML_TYPE_IQ2_S) {
            const block_iq2_s * b = (const block_iq2_s *) bx;
            for (int i = 0; i < 2; ++i) {
                const uint8_t * qp = b->qs + i * 16;
                ((uint4 *) (tb + (size_t) i * 1024))[r] = make_uint4(
                    iq_load_u32_b2(qp + 0), iq_load_u32_b2(qp + 4),
                    iq_load_u32_b2(qp + 8), iq_load_u32_b2(qp + 12));
                const uint8_t * sp = b->qs + 32 + i * 16;
                ((uint4 *) (tb + 2048 + (size_t) i * 1024))[r] = make_uint4(
                    iq_load_u32_b2(sp + 0), iq_load_u32_b2(sp + 4),
                    iq_load_u32_b2(sp + 8), iq_load_u32_b2(sp + 12));
            }
            ((uint4 *) (tb + 4096))[r] = make_uint4(
                iq_load_u32_b2(b->qh + 0), iq_load_u32_b2(b->qh + 4),
                iq_load_u32_b2(b->scales + 0), iq_load_u32_b2(b->scales + 4));
            ((uint16_t *) (tb + 5120))[r] = __half_as_ushort(b->d);
        } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
            const block_iq3_xxs * b = (const block_iq3_xxs *) bx;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t * qp = b->qs + i * 16;
                ((uint4 *) (tb + (size_t) i * 1024))[r] = make_uint4(
                    iq_load_u32_b2(qp + 0), iq_load_u32_b2(qp + 4),
                    iq_load_u32_b2(qp + 8), iq_load_u32_b2(qp + 12));
            }
            for (int i = 0; i < 2; ++i) {
                const uint8_t * ap = b->qs + 64 + i * 16;
                ((uint4 *) (tb + 4096 + (size_t) i * 1024))[r] = make_uint4(
                    iq_load_u32_b2(ap + 0), iq_load_u32_b2(ap + 4),
                    iq_load_u32_b2(ap + 8), iq_load_u32_b2(ap + 12));
            }
            ((uint16_t *) (tb + 6144))[r] = __half_as_ushort(b->d);
        } else if constexpr (type == GGML_TYPE_IQ3_S) {
            const block_iq3_s * b = (const block_iq3_s *) bx;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t * qp = b->qs + i * 16;
                ((uint4 *) (tb + (size_t) i * 1024))[r] = make_uint4(
                    iq_load_u32_b2(qp + 0), iq_load_u32_b2(qp + 4),
                    iq_load_u32_b2(qp + 8), iq_load_u32_b2(qp + 12));
            }
            for (int i = 0; i < 2; ++i) {
                const uint8_t * sp = b->signs + i * 16;
                ((uint4 *) (tb + 4096 + (size_t) i * 1024))[r] = make_uint4(
                    iq_load_u32_b2(sp + 0), iq_load_u32_b2(sp + 4),
                    iq_load_u32_b2(sp + 8), iq_load_u32_b2(sp + 12));
            }
            ((uint2 *) (tb + 6144))[r]    = make_uint2(iq_load_u32_b2(b->qh + 0), iq_load_u32_b2(b->qh + 4));
            ((uint32_t *) (tb + 6656))[r] = iq_load_u32_b2(b->scales);
            ((uint16_t *) (tb + 6912))[r] = __half_as_ushort(b->d);
        } else {
            const block_iq4_xs * b = (const block_iq4_xs *) bx;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint8_t * qp = b->qs + i * 16;
                ((uint4 *) (tb + (size_t) i * 1024))[r] = make_uint4(
                    iq_load_u32_b2(qp + 0), iq_load_u32_b2(qp + 4),
                    iq_load_u32_b2(qp + 8), iq_load_u32_b2(qp + 12));
            }
            const uint32_t h0 = (uint32_t) __half_as_ushort(b->d) | ((uint32_t) b->scales_h << 16);
            const uint32_t h1 = iq_load_u32_b2(b->scales_l);
            ((uint2 *) (tb + 8192))[r] = make_uint2(h0, h1);
        }
    } else {
        const char * tb = src + (size_t) slab * slab_bytes + (size_t) kb * blk_bytes;
        char       * bx = dst + (size_t) slab * slab_bytes + ((size_t) r * nb + kb) * bs;
        if constexpr (type == GGML_TYPE_IQ1_S) {
            block_iq1_s * b = (block_iq1_s *) bx;
            b->d = __ushort_as_half(((const uint16_t *) (tb + 3072))[r]);
            for (int i = 0; i < 2; ++i) {
                const uint4 v = ((const uint4 *) (tb + (size_t) i * 1024))[r];
                uint8_t * qp = b->qs + i * 16;
                iq_store_u32_b2(qp + 0, v.x); iq_store_u32_b2(qp + 4, v.y);
                iq_store_u32_b2(qp + 8, v.z); iq_store_u32_b2(qp + 12, v.w);
            }
            const uint4 qh4 = ((const uint4 *) (tb + 2048))[r];
            uint8_t * qhp = (uint8_t *) b->qh;
            iq_store_u32_b2(qhp + 0, qh4.x); iq_store_u32_b2(qhp + 4, qh4.y);
            iq_store_u32_b2(qhp + 8, qh4.z); iq_store_u32_b2(qhp + 12, qh4.w);
        } else if constexpr (type == GGML_TYPE_IQ1_M) {
            block_iq1_m * b = (block_iq1_m *) bx;
            for (int i = 0; i < 2; ++i) {
                const uint4 v = ((const uint4 *) (tb + (size_t) i * 1024))[r];
                uint8_t * qp = b->qs + i * 16;
                iq_store_u32_b2(qp + 0, v.x); iq_store_u32_b2(qp + 4, v.y);
                iq_store_u32_b2(qp + 8, v.z); iq_store_u32_b2(qp + 12, v.w);
            }
            const uint4 qh4 = ((const uint4 *) (tb + 2048))[r];
            iq_store_u32_b2(b->qh + 0, qh4.x); iq_store_u32_b2(b->qh + 4, qh4.y);
            iq_store_u32_b2(b->qh + 8, qh4.z); iq_store_u32_b2(b->qh + 12, qh4.w);
            const uint2 sc2 = ((const uint2 *) (tb + 3072))[r];
            iq_store_u32_b2(b->scales + 0, sc2.x); iq_store_u32_b2(b->scales + 4, sc2.y);
        } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
            block_iq2_xxs * b = (block_iq2_xxs *) bx;
            b->d = __ushort_as_half(((const uint16_t *) (tb + 4096))[r]);
            uint8_t * qp = (uint8_t *) b->qs;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 v = ((const uint4 *) (tb + (size_t) i * 1024))[r];
                iq_store_u32_b2(qp + i * 16 + 0,  v.x);
                iq_store_u32_b2(qp + i * 16 + 4,  v.y);
                iq_store_u32_b2(qp + i * 16 + 8,  v.z);
                iq_store_u32_b2(qp + i * 16 + 12, v.w);
            }
        } else if constexpr (type == GGML_TYPE_IQ2_XS) {
            block_iq2_xs * b = (block_iq2_xs *) bx;
            b->d = __ushort_as_half(((const uint16_t *) (tb + 4608))[r]);
            uint8_t * qp = (uint8_t *) b->qs;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 v = ((const uint4 *) (tb + (size_t) i * 1024))[r];
                iq_store_u32_b2(qp + i * 16 + 0,  v.x);
                iq_store_u32_b2(qp + i * 16 + 4,  v.y);
                iq_store_u32_b2(qp + i * 16 + 8,  v.z);
                iq_store_u32_b2(qp + i * 16 + 12, v.w);
            }
            const uint2 sc = ((const uint2 *) (tb + 4096))[r];
            iq_store_u32_b2(b->scales + 0, sc.x);
            iq_store_u32_b2(b->scales + 4, sc.y);
        } else if constexpr (type == GGML_TYPE_IQ2_S) {
            block_iq2_s * b = (block_iq2_s *) bx;
            b->d = __ushort_as_half(((const uint16_t *) (tb + 5120))[r]);
            for (int i = 0; i < 2; ++i) {
                const uint4 v = ((const uint4 *) (tb + (size_t) i * 1024))[r];
                uint8_t * qp = b->qs + i * 16;
                iq_store_u32_b2(qp + 0, v.x); iq_store_u32_b2(qp + 4, v.y);
                iq_store_u32_b2(qp + 8, v.z); iq_store_u32_b2(qp + 12, v.w);
                const uint4 s = ((const uint4 *) (tb + 2048 + (size_t) i * 1024))[r];
                uint8_t * sp = b->qs + 32 + i * 16;
                iq_store_u32_b2(sp + 0, s.x); iq_store_u32_b2(sp + 4, s.y);
                iq_store_u32_b2(sp + 8, s.z); iq_store_u32_b2(sp + 12, s.w);
            }
            const uint4 qs4 = ((const uint4 *) (tb + 4096))[r];
            iq_store_u32_b2(b->qh + 0, qs4.x);     iq_store_u32_b2(b->qh + 4, qs4.y);
            iq_store_u32_b2(b->scales + 0, qs4.z); iq_store_u32_b2(b->scales + 4, qs4.w);
        } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
            block_iq3_xxs * b = (block_iq3_xxs *) bx;
            b->d = __ushort_as_half(((const uint16_t *) (tb + 6144))[r]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 v = ((const uint4 *) (tb + (size_t) i * 1024))[r];
                uint8_t * qp = b->qs + i * 16;
                iq_store_u32_b2(qp + 0, v.x); iq_store_u32_b2(qp + 4, v.y);
                iq_store_u32_b2(qp + 8, v.z); iq_store_u32_b2(qp + 12, v.w);
            }
            for (int i = 0; i < 2; ++i) {
                const uint4 a = ((const uint4 *) (tb + 4096 + (size_t) i * 1024))[r];
                uint8_t * ap = b->qs + 64 + i * 16;
                iq_store_u32_b2(ap + 0, a.x); iq_store_u32_b2(ap + 4, a.y);
                iq_store_u32_b2(ap + 8, a.z); iq_store_u32_b2(ap + 12, a.w);
            }
        } else if constexpr (type == GGML_TYPE_IQ3_S) {
            block_iq3_s * b = (block_iq3_s *) bx;
            b->d = __ushort_as_half(((const uint16_t *) (tb + 6912))[r]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 v = ((const uint4 *) (tb + (size_t) i * 1024))[r];
                uint8_t * qp = b->qs + i * 16;
                iq_store_u32_b2(qp + 0, v.x); iq_store_u32_b2(qp + 4, v.y);
                iq_store_u32_b2(qp + 8, v.z); iq_store_u32_b2(qp + 12, v.w);
            }
            for (int i = 0; i < 2; ++i) {
                const uint4 s = ((const uint4 *) (tb + 4096 + (size_t) i * 1024))[r];
                uint8_t * sp = b->signs + i * 16;
                iq_store_u32_b2(sp + 0, s.x); iq_store_u32_b2(sp + 4, s.y);
                iq_store_u32_b2(sp + 8, s.z); iq_store_u32_b2(sp + 12, s.w);
            }
            const uint2 qh2 = ((const uint2 *) (tb + 6144))[r];
            iq_store_u32_b2(b->qh + 0, qh2.x);
            iq_store_u32_b2(b->qh + 4, qh2.y);
            iq_store_u32_b2(b->scales, ((const uint32_t *) (tb + 6656))[r]);
        } else {
            block_iq4_xs * b = (block_iq4_xs *) bx;
            const uint2 hdr = ((const uint2 *) (tb + 8192))[r];
            b->d        = __ushort_as_half((uint16_t) (hdr.x & 0xFFFFu));
            b->scales_h = (uint16_t) (hdr.x >> 16);
            iq_store_u32_b2(b->scales_l, hdr.y);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 v = ((const uint4 *) (tb + (size_t) i * 1024))[r];
                uint8_t * qp = b->qs + i * 16;
                iq_store_u32_b2(qp + 0, v.x); iq_store_u32_b2(qp + 4, v.y);
                iq_store_u32_b2(qp + 8, v.z); iq_store_u32_b2(qp + 12, v.w);
            }
        }
    }
}

static void iq_tiles_convert_cuda(const ggml_type type, const char * src, char * dst, const int nb, const int n_slabs,
                                  const bool to_tiles, cudaStream_t stream) {
    if (n_slabs <= 0 || nb <= 0) {
        return;
    }
    const dim3 grid(nb, n_slabs, 1);
#define LAUNCH_IQ_CONV(T) \
    do { \
        if (to_tiles) iq_tiles_convert<T, true><<<grid, IQT_TILE_M, 0, stream>>>(src, dst, nb, n_slabs); \
        else          iq_tiles_convert<T, false><<<grid, IQT_TILE_M, 0, stream>>>(src, dst, nb, n_slabs); \
    } while (0)
    switch (type) {
        case GGML_TYPE_IQ1_S:   LAUNCH_IQ_CONV(GGML_TYPE_IQ1_S);   break;
        case GGML_TYPE_IQ1_M:   LAUNCH_IQ_CONV(GGML_TYPE_IQ1_M);   break;
        case GGML_TYPE_IQ2_XXS: LAUNCH_IQ_CONV(GGML_TYPE_IQ2_XXS); break;
        case GGML_TYPE_IQ2_XS:  LAUNCH_IQ_CONV(GGML_TYPE_IQ2_XS);  break;
        case GGML_TYPE_IQ2_S:   LAUNCH_IQ_CONV(GGML_TYPE_IQ2_S);   break;
        case GGML_TYPE_IQ3_XXS: LAUNCH_IQ_CONV(GGML_TYPE_IQ3_XXS); break;
        case GGML_TYPE_IQ3_S:   LAUNCH_IQ_CONV(GGML_TYPE_IQ3_S);   break;
        case GGML_TYPE_IQ4_XS:  LAUNCH_IQ_CONV(GGML_TYPE_IQ4_XS);  break;
        default: GGML_ABORT("unsupported iq tile type");
    }
#undef LAUNCH_IQ_CONV
    CUDA_CHECK(cudaGetLastError());
}

static void iq_tiles_rw(const iq_tiles_range & r, char * ptr, void * host, const size_t size, const bool write, cudaStream_t stream) {
    if (size == 0) {
        return;
    }
    const int    nb         = (int) (r.ne0 / QK_K);
    const size_t bs         = iq_block_size(r.type);
    const size_t slab_bytes = (size_t) IQT_TILE_M * nb * bs;
    const size_t off        = (size_t) (ptr - r.lo);
    const size_t s0         = off / slab_bytes;
    const size_t s1         = (off + size + slab_bytes - 1) / slab_bytes;
    const int    n_slabs    = (int) (s1 - s0);
    char       * slabs      = (char *) r.lo + s0 * slab_bytes;
    char       * tmp        = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &tmp, (size_t) n_slabs * slab_bytes));
    iq_tiles_convert_cuda(r.type, slabs, tmp, nb, n_slabs, false, stream);
    if (write) {
        CUDA_CHECK(cudaMemcpyAsync(tmp + (off - s0 * slab_bytes), host, size, cudaMemcpyHostToDevice, stream));
        iq_tiles_convert_cuda(r.type, tmp, slabs, nb, n_slabs, true, stream);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(host, tmp + (off - s0 * slab_bytes), size, cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));
}

template <ggml_type type>
static constexpr __host__ __device__ int iq_grid_u32_count() {
    switch (type) {
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:   return 2048;
        case GGML_TYPE_IQ2_XXS: return 512;
        case GGML_TYPE_IQ2_XS:  return 1024;
        case GGML_TYPE_IQ2_S:   return 2048;
        case GGML_TYPE_IQ3_XXS: return 256;
        case GGML_TYPE_IQ3_S:   return 512;
        default:                return 1;
    }
}

template <ggml_type type>
static __device__ __forceinline__ const uint32_t * iq_grid_global_ptr() {
    if constexpr (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M) {
        return iq1s_grid_gpu;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        return (const uint32_t *) iq2xxs_grid;
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        return (const uint32_t *) iq2xs_grid;
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        return (const uint32_t *) iq2s_grid;
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        return iq3xxs_grid;
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        return iq3s_grid;
    } else {
        return nullptr;
    }
}

template <ggml_type type>
static __device__ __forceinline__ void iq_grid_fill_lds(uint32_t * __restrict__ sgrid, const int tid, const int nthreads) {
    if constexpr (type == GGML_TYPE_IQ4_XS) {
        GGML_UNUSED_VARS(sgrid, tid, nthreads);
    } else {
        constexpr int n = iq_grid_u32_count<type>();
        const uint32_t * src = iq_grid_global_ptr<type>();
        for (int i = tid; i < n; i += nthreads) {
            sgrid[i] = src[i];
        }
    }
}

static __device__ __forceinline__ uint16_t iq_iq1m_extract_d(const uint2 sc2) {
    const uint32_t sc0  = sc2.x & 0xFFFFu;
    const uint32_t sc1  = sc2.x >> 16;
    const uint32_t sc2v = sc2.y & 0xFFFFu;
    const uint32_t sc3  = sc2.y >> 16;
    return (uint16_t) ((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2v >> 4) & 0x0F00u) | (sc3 & 0xF000u));
}

template <ggml_type type>
static __device__ __forceinline__ void iq_prefetch_subblock(
        const char * __restrict__ tb, const int c, const int sub_off, const int tx,
        uint4 & pw_q, uint32_t & pw_aux, uint32_t & pw_meta, uint16_t & pw_d) {
    const int s = 2 * c + sub_off;
    if constexpr (type == GGML_TYPE_IQ1_S) {
        const int h = c >> 1;
        const int p = 2 * (c & 1) + sub_off;
        pw_q.x  = *(const uint32_t *) (tb + (size_t) h * 1024 + (size_t) tx * 16 + (size_t) p * 4);
        pw_meta = ((const uint16_t *) (tb + 2048 + (size_t) tx * 16))[s];
        pw_d    = ((const uint16_t *) (tb + 3072))[tx];
    } else if constexpr (type == GGML_TYPE_IQ1_M) {
        const int h = c >> 1;
        const int p = 2 * (c & 1) + sub_off;
        pw_q.x  = *(const uint32_t *) (tb + (size_t) h * 1024 + (size_t) tx * 16 + (size_t) p * 4);
        pw_aux  = ((const uint16_t *) (tb + 2048 + (size_t) tx * 16))[s];
        const uint2 sc2 = ((const uint2 *) (tb + 3072))[tx];
        const uint32_t scw = (s < 4) ? sc2.x : sc2.y;
        const uint32_t sc16 = (s & 2) ? (scw >> 16) : (scw & 0xFFFFu);
        pw_meta = (sc16 >> (6 * (s & 1))) & 0x3Fu;
        pw_d    = iq_iq1m_extract_d(sc2);
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        const uint2 q2 = *(const uint2 *) (tb + (size_t) c * 1024 + (size_t) tx * 16 + (size_t) sub_off * 8);
        pw_q = make_uint4(q2.x, q2.y, 0, 0);
        pw_d = ((const uint16_t *) (tb + 4096))[tx];
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        const uint2 q2 = *(const uint2 *) (tb + (size_t) c * 1024 + (size_t) tx * 16 + (size_t) sub_off * 8);
        pw_q    = make_uint4(q2.x, q2.y, 0, 0);
        pw_meta = ((const uint8_t *) (tb + 4096 + (size_t) tx * 8))[s];
        pw_d    = ((const uint16_t *) (tb + 4608))[tx];
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        const int h = c >> 1;
        const int p = 2 * (c & 1) + sub_off;
        pw_q.x  = *(const uint32_t *) (tb + (size_t) h * 1024 + (size_t) tx * 16 + (size_t) p * 4);
        pw_aux  = *(const uint32_t *) (tb + 2048 + (size_t) h * 1024 + (size_t) tx * 16 + (size_t) p * 4);
        const uint8_t qhb = ((const uint8_t *) (tb + 4096 + (size_t) tx * 16))[s];
        const uint8_t scb = ((const uint8_t *) (tb + 4096 + (size_t) tx * 16 + 8))[s];
        pw_meta = (uint32_t) qhb | ((uint32_t) scb << 8);
        pw_d    = ((const uint16_t *) (tb + 5120))[tx];
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        const int h = c >> 1;
        const int p = 2 * (c & 1) + sub_off;
        const uint2 q2 = *(const uint2 *) (tb + (size_t) c * 1024 + (size_t) tx * 16 + (size_t) sub_off * 8);
        pw_q   = make_uint4(q2.x, q2.y, 0, 0);
        pw_aux = *(const uint32_t *) (tb + 4096 + (size_t) h * 1024 + (size_t) tx * 16 + (size_t) p * 4);
        pw_d   = ((const uint16_t *) (tb + 6144))[tx];
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        const int h = c >> 1;
        const int p = 2 * (c & 1) + sub_off;
        const uint2 q2 = *(const uint2 *) (tb + (size_t) c * 1024 + (size_t) tx * 16 + (size_t) sub_off * 8);
        pw_q    = make_uint4(q2.x, q2.y, 0, 0);
        pw_aux  = *(const uint32_t *) (tb + 4096 + (size_t) h * 1024 + (size_t) tx * 16 + (size_t) p * 4);
        const uint8_t qhb = ((const uint8_t *) (tb + 6144 + (size_t) tx * 8))[s];
        const uint8_t scb = (((const uint8_t *) (tb + 6656 + (size_t) tx * 4))[s >> 1] >> (4 * (s & 1))) & 0x0Fu;
        pw_meta = (uint32_t) qhb | ((uint32_t) scb << 8);
        pw_d    = ((const uint16_t *) (tb + 6912))[tx];
    } else {
        pw_q = ((const uint4 *) (tb + (size_t) s * 1024))[tx];
        const uint2 hdr = ((const uint2 *) (tb + 8192))[tx];
        pw_d    = (uint16_t) (hdr.x & 0xFFFFu);
        const uint32_t sc_h = hdr.x >> 16;
        pw_meta = ((hdr.y >> (4 * s)) & 0x0Fu) | (((sc_h >> (2 * s)) & 0x03u) << 4);
    }
}

template <ggml_type type>
static __device__ __forceinline__ void iq_unpack_subblock_from_regs(
        const uint32_t * __restrict__ sgrid, const int s,
        const uint4 q4, const uint32_t aux_or_sign, const uint32_t meta, const float super_d,
        int * __restrict__ wv, float & ws0, float & ws1) {
#if defined(GCN)
    if constexpr (type == GGML_TYPE_IQ1_S) {
        const uint32_t qs_s  = q4.x;
        const uint32_t qh    = meta & 0xFFFFu;
        const uint32_t shift = (qh & 0x8000u) ? 0x09090909u : 0x07070707u;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t idx  = ((qs_s >> (8 * g)) & 0xFFu) | (((qh >> (3 * g)) & 0x07u) << 8);
            const uint32_t grid = sgrid[idx];
            const uint32_t g0   = ((grid >> 0) & 0x0F0F0F0Fu) << 3;
            const uint32_t g1   = ((grid >> 4) & 0x0F0F0F0Fu) << 3;
            // Folding +-1/8 delta into signed int8 lets dp4a compute IQ1_S without float unpack.
            wv[2 * g + 0] = (int) (((g0 | 0x80808080u) - shift) ^ 0x80808080u);
            wv[2 * g + 1] = (int) (((g1 | 0x80808080u) - shift) ^ 0x80808080u);
        }
        ws0 = super_d * (float) (((qh >> 11) & 0x0Eu) + 1u);
        ws1 = ws0;
        GGML_UNUSED_VARS(s, aux_or_sign);
    } else if constexpr (type == GGML_TYPE_IQ1_M) {
        const uint32_t qs_s = q4.x;
        const uint32_t qh16 = aux_or_sign & 0xFFFFu;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t qhl   = (qh16 >> (4 * g)) & 0x0Fu;
            const uint32_t idx   = ((qs_s >> (8 * g)) & 0xFFu) | ((qhl & 0x07u) << 8);
            const uint32_t grid  = sgrid[idx];
            const uint32_t shift = (qhl & 0x08u) ? 0x09090909u : 0x07070707u;
            const uint32_t g0    = ((grid >> 0) & 0x0F0F0F0Fu) << 3;
            const uint32_t g1    = ((grid >> 4) & 0x0F0F0F0Fu) << 3;
            wv[2 * g + 0] = (int) (((g0 | 0x80808080u) - shift) ^ 0x80808080u);
            wv[2 * g + 1] = (int) (((g1 | 0x80808080u) - shift) ^ 0x80808080u);
        }
        ws0 = super_d * (float) (2 * (int) (meta & 0x07u) + 1);
        ws1 = super_d * (float) (2 * (int) ((meta >> 3) & 0x07u) + 1);
        GGML_UNUSED(s);
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        const uint32_t q2    = q4.x;
        const uint32_t aux32 = q4.y;
        const uint2 * g2 = (const uint2 *) sgrid;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint2 gp = g2[(q2 >> (8 * g)) & 0xFFu];
            const uint32_t ks    = (aux32 >> (7 * g)) & 0x7Fu;
            const uint32_t signs = ks | (__popc(ks) << 7);
            wv[2 * g + 0] = iq_grid_signed_gcn((int) gp.x, signs & 0x0Fu);
            wv[2 * g + 1] = iq_grid_signed_gcn((int) gp.y, (signs >> 4) & 0x0Fu);
        }
        const uint32_t ls = (aux32 >> 27) | 1u;
        ws0 = super_d * (float) ls;
        ws1 = ws0;
        GGML_UNUSED_VARS(s, aux_or_sign, meta);
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        const uint2 * g2 = (const uint2 *) sgrid;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t qw  = (g < 2) ? q4.x : q4.y;
            const uint32_t q16 = (qw >> (16 * (g & 1))) & 0xFFFFu;
            const uint2 gp     = g2[q16 & 0x1FFu];
            const uint32_t ks    = q16 >> 9;
            const uint32_t signs = ks | (__popc(ks) << 7);
            wv[2 * g + 0] = iq_grid_signed_gcn((int) gp.x, signs & 0x0Fu);
            wv[2 * g + 1] = iq_grid_signed_gcn((int) gp.y, (signs >> 4) & 0x0Fu);
        }
        const int ls0 = (int) (meta & 0x0Fu);
        const int ls1 = (int) ((meta >> 4) & 0x0Fu);
        ws0 = super_d * (float) (2 * ls0 + 1);
        ws1 = super_d * (float) (2 * ls1 + 1);
        GGML_UNUSED_VARS(s, aux_or_sign);
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        const uint32_t qs_s   = q4.x;
        const uint32_t signs  = aux_or_sign;
        const uint32_t qh     = meta & 0xFFu;
        const uint32_t sc     = (meta >> 8) & 0xFFu;
        const uint2 * g2 = (const uint2 *) sgrid;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t idx = ((qs_s >> (8 * g)) & 0xFFu) | (((qh >> (2 * g)) & 0x03u) << 8);
            const uint2 gp = g2[idx];
            wv[2 * g + 0] = iq_grid_signed_gcn((int) gp.x, (signs >> (8 * g + 0)) & 0x0Fu);
            wv[2 * g + 1] = iq_grid_signed_gcn((int) gp.y, (signs >> (8 * g + 4)) & 0x0Fu);
        }
        ws0 = super_d * (float) (2 * (int) (sc & 0x0Fu) + 1);
        ws1 = super_d * (float) (2 * (int) ((sc >> 4) & 0x0Fu) + 1);
        GGML_UNUSED(s);
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        const uint32_t aux32 = aux_or_sign;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t qw = (g < 2) ? q4.x : q4.y;
            const int sh = 16 * (g & 1);
            const uint32_t g0 = sgrid[(qw >> (sh + 0)) & 0xFFu];
            const uint32_t g1 = sgrid[(qw >> (sh + 8)) & 0xFFu];
            const uint32_t ks    = (aux32 >> (7 * g)) & 0x7Fu;
            const uint32_t signs = ks | (__popc(ks) << 7);
            wv[2 * g + 0] = iq_grid_signed_gcn((int) g0, signs & 0x0Fu);
            wv[2 * g + 1] = iq_grid_signed_gcn((int) g1, (signs >> 4) & 0x0Fu);
        }
        const uint32_t ls = aux32 >> 28;
        ws0 = super_d * (float) (2 * ls + 1);
        ws1 = ws0;
        GGML_UNUSED_VARS(s, meta);
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        const uint32_t signs = aux_or_sign;
        const uint32_t qh    = meta & 0xFFu;
        const uint32_t sc4   = (meta >> 8) & 0x0Fu;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t qw = (g < 2) ? q4.x : q4.y;
            const int sh = 16 * (g & 1);
            const uint32_t i0 = ((qw >> (sh + 0)) & 0xFFu) | (((qh >> (2 * g + 0)) & 1u) << 8);
            const uint32_t i1 = ((qw >> (sh + 8)) & 0xFFu) | (((qh >> (2 * g + 1)) & 1u) << 8);
            wv[2 * g + 0] = iq_grid_signed_gcn((int) sgrid[i0], (signs >> (8 * g + 0)) & 0x0Fu);
            wv[2 * g + 1] = iq_grid_signed_gcn((int) sgrid[i1], (signs >> (8 * g + 4)) & 0x0Fu);
        }
        ws0 = super_d * (float) (1 + 2 * (int) sc4);
        ws1 = ws0;
        GGML_UNUSED(s);
    } else {
        const uint32_t qw[4] = { q4.x, q4.y, q4.z, q4.w };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = get_int_from_table_16((int) qw[j], kvalues_iq4nl);
            wv[j + 0] = v.x;
            wv[j + 4] = v.y;
        }
        ws0 = super_d * (float) ((int) meta - 32);
        ws1 = ws0;
        GGML_UNUSED_VARS(sgrid, s, aux_or_sign);
    }
#else
    GGML_UNUSED_VARS(sgrid, s, q4, aux_or_sign, meta, super_d, wv, ws0, ws1);
    NO_DEVICE_CODE;
#endif // defined(GCN)
}

template <ggml_type type, int ncols_tmpl, int nwarps, bool has_gate>
__launch_bounds__(nwarps * 64, 2)
static __global__ void mul_mat_vec_iq_t64(
        const char * __restrict__ vx, const char * __restrict__ vgate,
        const block_q8_1 * __restrict__ vy, float * __restrict__ dst,
        block_q8_1 * __restrict__ q8_out, const uint32_t q8_stride_col,
        float * __restrict__ split_buf, uint32_t * __restrict__ split_cnt,
        const float * __restrict__ x_bias, const float * __restrict__ gate_bias,
        const ggml_glu_op glu_op, const float glu_limit,
        const int ncols_dst, const int nb_total, const int nrows_x, const int row_off,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t ne12, const uint32_t stride_channel_y, const uint32_t stride_sample_y,
        const uint32_t stride_channel_dst, const uint32_t stride_sample_dst) {
#if defined(GCN)
    constexpr size_t bs        = iq_block_size(type);
    constexpr size_t blk_bytes = IQT_TILE_M * bs;
    constexpr bool   two_sc    = iq_has_two_half_scales<type>();

    __shared__ uint32_t sgrid[iq_grid_u32_count<type>()];
    __shared__ float    s_red[nwarps > 1 ? nwarps : 1][IQT_TILE_M];
    __shared__ float    s_up[has_gate ? ncols_tmpl : 1][IQT_TILE_M];
    const int lane = threadIdx.x;
    const int w    = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int tid  = w * 64 + lane;
    if constexpr (type != GGML_TYPE_IQ4_XS) {
        iq_grid_fill_lds<type>(sgrid, tid, nwarps * 64);
        __syncthreads();
    }

    const int slab_id  = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const int split_id = __builtin_amdgcn_readfirstlane(blockIdx.y);
    const int split_k  = __builtin_amdgcn_readfirstlane(gridDim.y);
    const int batch_id = __builtin_amdgcn_readfirstlane(blockIdx.z);
    const int g_row    = slab_id * IQT_TILE_M + lane;
    const bool row_ok  = (g_row >= row_off) && (g_row < row_off + nrows_x);
    const int row      = g_row - row_off;

    const uint32_t i12 = (uint32_t) batch_id % ne12;
    const uint32_t i13 = (uint32_t) batch_id / ne12;

    const size_t slab_off = (size_t) slab_id * (size_t) nb_total * blk_bytes;
    const char * slab_x   = vx + slab_off;
    const char * slab_g   = has_gate ? vgate + slab_off : nullptr;

    const int kb_per_split = (nb_total + split_k - 1) / split_k;
    const int kb_start     = split_id * kb_per_split;
    const int kb_end       = min(nb_total, kb_start + kb_per_split);

    float a[ncols_tmpl] = {0.0f};

    const block_q8_1 * y_mv = vy + i13 * stride_sample_y + i12 * stride_channel_y;

    const auto dot_subblock = [&] __attribute__((always_inline)) (const int kb, const int s, const int * wv, const float ws0, const float ws1, float * acc) {
        const block_q8_1 * yp    = y_mv + (size_t) kb * 8 + s;
        const block_q8_1 * y_end = yp + (size_t) (ncols_dst - 1) * stride_col_y;
        const auto dot_col = [&] __attribute__((always_inline)) (const int j, const block_q8_1 * bp) {
            const block_q8_1 & b = *bp;
            const int * yq = (const int *) b.qs;
            const float d8 = __low2float(b.ds);
            if constexpr (two_sc) {
                int sumi0 = 0, sumi1 = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) sumi0 = ggml_cuda_dp4a(wv[i], yq[i], sumi0);
#pragma unroll
                for (int i = 4; i < 8; ++i) sumi1 = ggml_cuda_dp4a(wv[i], yq[i], sumi1);
                acc[j] += d8 * (ws0 * (float) sumi0 + ws1 * (float) sumi1);
            } else {
                int sumi = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) sumi = ggml_cuda_dp4a(wv[i], yq[i], sumi);
                acc[j] += ws0 * (d8 * (float) sumi);
            }
        };
#pragma unroll
        for (int j = 0; j < ncols_tmpl; ++j) {
            if constexpr (ncols_tmpl > 1) {
                __builtin_amdgcn_sched_barrier(0);
            }
            dot_col(j, yp);
            if (yp < y_end) {
                yp += stride_col_y;
            }
        }
        if constexpr (ncols_tmpl > 2) {
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    const auto process_sb = [&] __attribute__((always_inline)) (const char * tb, const int kb, float * acc) {
        if constexpr (type == GGML_TYPE_IQ1_S) {
            const float super_d = __half2float(__ushort_as_half(((const uint16_t *) (tb + 3072))[lane])) * iq_super_d_factor<type>();
            const uint4 qh4     = ((const uint4 *) (tb + 2048))[lane];
            const uint32_t qh_w[4] = { qh4.x, qh4.y, qh4.z, qh4.w };
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                const uint4 qv = ((const uint4 *) (tb + (size_t) h * 1024))[lane];
                const uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int s = 4 * h + p;
                    const uint32_t qh16 = (qh_w[s >> 1] >> (16 * (s & 1))) & 0xFFFFu;
                    int wv[8]; float ws0, ws1;
                    iq_unpack_subblock_from_regs<type>(sgrid, s, make_uint4(qw[p], 0, 0, 0), 0, qh16, super_d, wv, ws0, ws1);
                    dot_subblock(kb, s, wv, ws0, ws1, acc);
                }
            }
        } else if constexpr (type == GGML_TYPE_IQ1_M) {
            const uint2 sc2     = ((const uint2 *) (tb + 3072))[lane];
            const float super_d = __half2float(__ushort_as_half(iq_iq1m_extract_d(sc2))) * iq_super_d_factor<type>();
            const uint4 qh4     = ((const uint4 *) (tb + 2048))[lane];
            const uint32_t qh_w[4] = { qh4.x, qh4.y, qh4.z, qh4.w };
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                const uint4 qv = ((const uint4 *) (tb + (size_t) h * 1024))[lane];
                const uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };
                const uint32_t scw = h == 0 ? sc2.x : sc2.y;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int s = 4 * h + p;
                    const uint32_t qh16 = (qh_w[s >> 1] >> (16 * (s & 1))) & 0xFFFFu;
                    const uint32_t sc16 = (p & 2) ? (scw >> 16) : (scw & 0xFFFFu);
                    const uint32_t meta = (sc16 >> (6 * (p & 1))) & 0x3Fu;
                    int wv[8]; float ws0, ws1;
                    iq_unpack_subblock_from_regs<type>(sgrid, s, make_uint4(qw[p], 0, 0, 0), qh16, meta, super_d, wv, ws0, ws1);
                    dot_subblock(kb, s, wv, ws0, ws1, acc);
                }
            }
        } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
            const float super_d = __half2float(__ushort_as_half(((const uint16_t *) (tb + 4096))[lane])) * iq_super_d_factor<type>();
#pragma unroll 1
            for (int c = 0; c < 4; ++c) {
                const uint4 qv = ((const uint4 *) (tb + (size_t) c * 1024))[lane];
                int wv[8]; float ws0, ws1;
                iq_unpack_subblock_from_regs<type>(sgrid, 2 * c + 0, make_uint4(qv.x, qv.y, 0, 0), 0, 0, super_d, wv, ws0, ws1);
                dot_subblock(kb, 2 * c + 0, wv, ws0, ws1, acc);
                iq_unpack_subblock_from_regs<type>(sgrid, 2 * c + 1, make_uint4(qv.z, qv.w, 0, 0), 0, 0, super_d, wv, ws0, ws1);
                dot_subblock(kb, 2 * c + 1, wv, ws0, ws1, acc);
            }
        } else if constexpr (type == GGML_TYPE_IQ2_XS) {
            const float super_d = __half2float(__ushort_as_half(((const uint16_t *) (tb + 4608))[lane])) * iq_super_d_factor<type>();
            const uint2 sc2     = ((const uint2 *) (tb + 4096))[lane];
#pragma unroll 1
            for (int c = 0; c < 4; ++c) {
                const uint4 qv = ((const uint4 *) (tb + (size_t) c * 1024))[lane];
                const uint32_t scw = c < 2 ? sc2.x : sc2.y;
                const int sh0 = 8 * ((2 * c) & 3);
                int wv[8]; float ws0, ws1;
                iq_unpack_subblock_from_regs<type>(sgrid, 2 * c + 0, make_uint4(qv.x, qv.y, 0, 0), 0, (scw >> sh0) & 0xFFu, super_d, wv, ws0, ws1);
                dot_subblock(kb, 2 * c + 0, wv, ws0, ws1, acc);
                iq_unpack_subblock_from_regs<type>(sgrid, 2 * c + 1, make_uint4(qv.z, qv.w, 0, 0), 0, (scw >> (sh0 + 8)) & 0xFFu, super_d, wv, ws0, ws1);
                dot_subblock(kb, 2 * c + 1, wv, ws0, ws1, acc);
            }
        } else if constexpr (type == GGML_TYPE_IQ2_S) {
            const float super_d = __half2float(__ushort_as_half(((const uint16_t *) (tb + 5120))[lane])) * iq_super_d_factor<type>();
            const uint4 qhsc    = ((const uint4 *) (tb + 4096))[lane];
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                const uint4 qv = ((const uint4 *) (tb + (size_t) h * 1024))[lane];
                const uint4 sv = ((const uint4 *) (tb + 2048 + (size_t) h * 1024))[lane];
                const uint32_t qhw = h == 0 ? qhsc.x : qhsc.y;
                const uint32_t scw = h == 0 ? qhsc.z : qhsc.w;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int s = 4 * h + p;
                    const uint32_t qw = (p == 0) ? qv.x : (p == 1) ? qv.y : (p == 2) ? qv.z : qv.w;
                    const uint32_t sw = (p == 0) ? sv.x : (p == 1) ? sv.y : (p == 2) ? sv.z : sv.w;
                    const uint32_t meta = ((qhw >> (8 * p)) & 0xFFu) | (((scw >> (8 * p)) & 0xFFu) << 8);
                    int wv[8]; float ws0, ws1;
                    iq_unpack_subblock_from_regs<type>(sgrid, s, make_uint4(qw, 0, 0, 0), sw, meta, super_d, wv, ws0, ws1);
                    dot_subblock(kb, s, wv, ws0, ws1, acc);
                }
            }
        } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
            const float super_d = __half2float(__ushort_as_half(((const uint16_t *) (tb + 6144))[lane])) * iq_super_d_factor<type>();
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                const uint4 av = ((const uint4 *) (tb + 4096 + (size_t) h * 1024))[lane];
#pragma unroll 1
                for (int q = 0; q < 2; ++q) {
                    const uint4 qv = ((const uint4 *) (tb + (size_t) (2 * h + q) * 1024))[lane];
                    const uint32_t a0 = q == 0 ? av.x : av.z;
                    const uint32_t a1 = q == 0 ? av.y : av.w;
                    int wv[8]; float ws0, ws1;
                    iq_unpack_subblock_from_regs<type>(sgrid, 4 * h + 2 * q + 0, make_uint4(qv.x, qv.y, 0, 0), a0, 0, super_d, wv, ws0, ws1);
                    dot_subblock(kb, 4 * h + 2 * q + 0, wv, ws0, ws1, acc);
                    iq_unpack_subblock_from_regs<type>(sgrid, 4 * h + 2 * q + 1, make_uint4(qv.z, qv.w, 0, 0), a1, 0, super_d, wv, ws0, ws1);
                    dot_subblock(kb, 4 * h + 2 * q + 1, wv, ws0, ws1, acc);
                }
            }
        } else if constexpr (type == GGML_TYPE_IQ3_S) {
            const float super_d = __half2float(__ushort_as_half(((const uint16_t *) (tb + 6912))[lane])) * iq_super_d_factor<type>();
            const uint2 qh2     = ((const uint2 *) (tb + 6144))[lane];
            const uint32_t sc32 = ((const uint32_t *) (tb + 6656))[lane];
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                const uint4 sv = ((const uint4 *) (tb + 4096 + (size_t) h * 1024))[lane];
                const uint32_t s_arr[4] = { sv.x, sv.y, sv.z, sv.w };
                const uint32_t qhw = h == 0 ? qh2.x : qh2.y;
#pragma unroll 1
                for (int q = 0; q < 2; ++q) {
                    const uint4 qv = ((const uint4 *) (tb + (size_t) (2 * h + q) * 1024))[lane];
                    const int s0 = 4 * h + 2 * q;
                    const uint32_t m0 = ((qhw >> (8 * (2 * q + 0))) & 0xFFu) | (((sc32 >> (4 * s0)) & 0x0Fu) << 8);
                    const uint32_t m1 = ((qhw >> (8 * (2 * q + 1))) & 0xFFu) | (((sc32 >> (4 * (s0 + 1))) & 0x0Fu) << 8);
                    int wv[8]; float ws0, ws1;
                    iq_unpack_subblock_from_regs<type>(sgrid, s0 + 0, make_uint4(qv.x, qv.y, 0, 0), s_arr[2 * q + 0], m0, super_d, wv, ws0, ws1);
                    dot_subblock(kb, s0 + 0, wv, ws0, ws1, acc);
                    iq_unpack_subblock_from_regs<type>(sgrid, s0 + 1, make_uint4(qv.z, qv.w, 0, 0), s_arr[2 * q + 1], m1, super_d, wv, ws0, ws1);
                    dot_subblock(kb, s0 + 1, wv, ws0, ws1, acc);
                }
            }
        } else {
            const uint2 hdr      = ((const uint2 *) (tb + 8192))[lane];
            const float super_d  = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu)));
            const uint32_t sc_h  = hdr.x >> 16;
            const uint32_t sc_l  = hdr.y;
#pragma unroll 1
            for (int s = 0; s < 8; ++s) {
                const uint4 qv = ((const uint4 *) (tb + (size_t) s * 1024))[lane];
                const uint32_t ls = ((sc_l >> (4 * s)) & 0x0Fu) | (((sc_h >> (2 * s)) & 0x03u) << 4);
                int wv[8]; float ws0, ws1;
                iq_unpack_subblock_from_regs<type>(sgrid, s, qv, 0, ls, super_d, wv, ws0, ws1);
                dot_subblock(kb, s, wv, ws0, ws1, acc);
            }
        }
    };

    const auto reduce_warps = [&] __attribute__((always_inline)) () {
        if constexpr (nwarps > 1) {
#pragma unroll
            for (int j = 0; j < ncols_tmpl; ++j) {
                s_red[w][lane] = a[j];
                __syncthreads();
                if (w == 0) {
                    float sum = s_red[0][lane];
#pragma unroll
                    for (int ww = 1; ww < nwarps; ++ww) {
                        sum += s_red[ww][lane];
                    }
                    a[j] = sum;
                }
                if (j + 1 < ncols_tmpl) {
                    __syncthreads();
                }
            }
        }
    };

    for (int kb = kb_start + w; kb < kb_end; kb += nwarps) {
        process_sb(slab_x + (size_t) kb * blk_bytes, kb, a);
    }
    reduce_warps();

    if constexpr (has_gate) {
        if (w == 0) {
#pragma unroll
            for (int j = 0; j < ncols_tmpl; ++j) {
                s_up[j][lane] = a[j];
            }
        }
#pragma unroll
        for (int j = 0; j < ncols_tmpl; ++j) {
            a[j] = 0.0f;
        }
        __syncthreads();
        for (int kb = kb_start + w; kb < kb_end; kb += nwarps) {
            process_sb(slab_g + (size_t) kb * blk_bytes, kb, a);
        }
        reduce_warps();
    }

    if (w != 0) {
        return;
    }

    const size_t dst_off = (size_t) i13 * stride_sample_dst + (size_t) i12 * stride_channel_dst;
    float       * dst_b  = dst + dst_off;
    const float * xb     = x_bias ? x_bias + dst_off : nullptr;
    const float * gb     = (has_gate && gate_bias) ? gate_bias + dst_off : nullptr;

    if (split_k > 1) {
        // Keep lane 0 active through split_cnt even when row_off > 0 makes lane 0 out of range.
        const size_t batch_elems = (size_t) ncols_dst * nrows_x;
        const size_t nbatches    = (size_t) gridDim.z;
        const size_t slot        = (size_t) batch_id * gridDim.x + slab_id;
        float * my_out = split_buf + ((size_t) split_id * nbatches + (size_t) batch_id) * batch_elems;
        if (row_ok) {
#pragma unroll
            for (int j = 0; j < ncols_tmpl; ++j) {
                if (j < ncols_dst) {
                    __hip_atomic_store((uint32_t *) &my_out[(size_t) j * nrows_x + row], __float_as_uint(a[j]),
                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
        }
        __threadfence();
        uint32_t done = 0u;
        if (lane == 0) {
            done = __hip_atomic_fetch_add(split_cnt + slot, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        }
        done = __shfl(done, 0, 64);
        if (done != (uint32_t) split_k) {
            return;
        }
        if (lane == 0) {
            __hip_atomic_store(split_cnt + slot, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        if (!row_ok) {
            return;
        }
#pragma unroll
        for (int j = 0; j < ncols_tmpl; ++j) {
            if (j < ncols_dst) {
                float sum = 0.0f;
                for (int s = 0; s < split_k; ++s) {
                    if (s == split_id) {
                        sum += a[j];
                    } else {
                        const float * p = split_buf + ((size_t) s * nbatches + (size_t) batch_id) * batch_elems;
                        sum += __uint_as_float(__hip_atomic_load((const uint32_t *) &p[(size_t) j * nrows_x + row],
                            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
                    }
                }
                const size_t id = (size_t) j * stride_col_dst + row;
                if (xb) {
                    sum += xb[id];
                }
                dst_b[id] = sum;
            }
        }
        return;
    }

    if (!row_ok) {
        return;
    }

    const int q_sub = lane >> 5;
    const int q_idx = lane & 31;
#pragma unroll
    for (int j = 0; j < ncols_tmpl; ++j) {
        if (j < ncols_dst) {
            const size_t id = (size_t) j * stride_col_dst + row;
            float res;
            if constexpr (has_gate) {
                float uv = s_up[j][lane];
                float gv = a[j];
                if (xb) {
                    uv += xb[id];
                }
                if (gb) {
                    gv += gb[id];
                }
                res = iq_apply_glu(uv, gv, glu_op, glu_limit);
                dst_b[id] = res;
                if (q8_out != nullptr) {
                    const float  amax = warp_reduce_max<QK8_1>(fabsf(res));
                    const float  d    = amax / 127.0f;
                    const int8_t q    = amax == 0.0f ? 0 : (int8_t) roundf(res / d);
                    const int    sum  = warp_reduce_sum<QK8_1>((int) q);
                    block_q8_1 & qb   = q8_out[(size_t) j * q8_stride_col + (size_t) slab_id * 2 + q_sub];
                    qb.qs[q_idx] = q;
                    if (q_idx == 0) {
                        qb.ds = make_half2(d, d * sum);
                    }
                }
            } else {
                GGML_UNUSED_VARS(glu_op, glu_limit, q8_out, q8_stride_col, q_sub, q_idx);
                res = a[j];
                if (xb) {
                    res += xb[id];
                }
                dst_b[id] = res;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx, vgate, vy, dst, q8_out, q8_stride_col, split_buf, split_cnt, x_bias, gate_bias, glu_op, glu_limit,
        ncols_dst, nb_total, nrows_x, row_off, stride_col_y, stride_col_dst, ne12, stride_channel_y, stride_sample_y, stride_channel_dst, stride_sample_dst);
    NO_DEVICE_CODE;
#endif // defined(GCN)
}

struct __attribute__((packed, aligned(4))) iqt_u4_a4 {
    uint32_t x, y, z, w;
};

template <ggml_type type>
static __device__ __forceinline__ void iq_load_subblock(
        const char * tb, const int lane, const uint32_t * sgrid, const int s,
        int * __restrict__ wv, float & ws0, float & ws1) {
    if constexpr (type == GGML_TYPE_IQ1_S) {
        const float    super_d = __half2float(__ushort_as_half(((const uint16_t *) (tb + 3072))[lane])) * iq_super_d_factor<type>();
        const uint4    qh4     = ((const uint4 *) (tb + 2048))[lane];
        const uint32_t qh_w    = (s < 2) ? qh4.x : ((s < 4) ? qh4.y : ((s < 6) ? qh4.z : qh4.w));
        const uint32_t qh16    = (qh_w >> (16 * (s & 1))) & 0xFFFFu;
        const int      h       = s >> 2;
        const int      p       = s & 3;
        const uint4    qv      = ((const uint4 *) (tb + (size_t) h * 1024))[lane];
        const uint32_t qw      = (p == 0) ? qv.x : ((p == 1) ? qv.y : ((p == 2) ? qv.z : qv.w));
        iq_unpack_subblock_from_regs<type>(sgrid, s, make_uint4(qw, 0, 0, 0), 0, qh16, super_d, wv, ws0, ws1);
    } else if constexpr (type == GGML_TYPE_IQ1_M) {
        const uint2    sc2     = ((const uint2 *) (tb + 3072))[lane];
        const float    super_d = __half2float(__ushort_as_half(iq_iq1m_extract_d(sc2))) * iq_super_d_factor<type>();
        const uint4    qh4     = ((const uint4 *) (tb + 2048))[lane];
        const uint32_t qh_w    = (s < 2) ? qh4.x : ((s < 4) ? qh4.y : ((s < 6) ? qh4.z : qh4.w));
        const uint32_t qh16    = (qh_w >> (16 * (s & 1))) & 0xFFFFu;
        const int      h       = s >> 2;
        const int      p       = s & 3;
        const uint4    qv      = ((const uint4 *) (tb + (size_t) h * 1024))[lane];
        const uint32_t qw      = (p == 0) ? qv.x : ((p == 1) ? qv.y : ((p == 2) ? qv.z : qv.w));
        const uint32_t scw     = (h == 0) ? sc2.x : sc2.y;
        const uint32_t sc16    = (p & 2) ? (scw >> 16) : (scw & 0xFFFFu);
        const uint32_t meta    = (sc16 >> (6 * (p & 1))) & 0x3Fu;
        iq_unpack_subblock_from_regs<type>(sgrid, s, make_uint4(qw, 0, 0, 0), qh16, meta, super_d, wv, ws0, ws1);
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        const float super_d = __half2float(__ushort_as_half(((const uint16_t *) (tb + 4096))[lane])) * iq_super_d_factor<type>();
        const int   c       = s >> 1;
        const uint4 qv      = ((const uint4 *) (tb + (size_t) c * 1024))[lane];
        const uint4 qr      = (s & 1) ? make_uint4(qv.z, qv.w, 0, 0) : make_uint4(qv.x, qv.y, 0, 0);
        iq_unpack_subblock_from_regs<type>(sgrid, s, qr, 0, 0, super_d, wv, ws0, ws1);
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        const float    super_d = __half2float(__ushort_as_half(((const uint16_t *) (tb + 4608))[lane])) * iq_super_d_factor<type>();
        const uint2    sc2     = ((const uint2 *) (tb + 4096))[lane];
        const int      c       = s >> 1;
        const uint4    qv      = ((const uint4 *) (tb + (size_t) c * 1024))[lane];
        const uint4    qr      = (s & 1) ? make_uint4(qv.z, qv.w, 0, 0) : make_uint4(qv.x, qv.y, 0, 0);
        const uint32_t scw     = (s < 4) ? sc2.x : sc2.y;
        const uint32_t meta    = (scw >> (8 * (s & 3))) & 0xFFu;
        iq_unpack_subblock_from_regs<type>(sgrid, s, qr, 0, meta, super_d, wv, ws0, ws1);
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        const float    super_d = __half2float(__ushort_as_half(((const uint16_t *) (tb + 5120))[lane])) * iq_super_d_factor<type>();
        const uint4    qhsc    = ((const uint4 *) (tb + 4096))[lane];
        const int      h       = s >> 2;
        const int      p       = s & 3;
        const uint4    qv      = ((const uint4 *) (tb + (size_t) h * 1024))[lane];
        const uint4    sv      = ((const uint4 *) (tb + 2048 + (size_t) h * 1024))[lane];
        const uint32_t qw      = (p == 0) ? qv.x : ((p == 1) ? qv.y : ((p == 2) ? qv.z : qv.w));
        const uint32_t sw      = (p == 0) ? sv.x : ((p == 1) ? sv.y : ((p == 2) ? sv.z : sv.w));
        const uint32_t qhw     = (h == 0) ? qhsc.x : qhsc.y;
        const uint32_t scw     = (h == 0) ? qhsc.z : qhsc.w;
        const uint32_t meta    = ((qhw >> (8 * p)) & 0xFFu) | (((scw >> (8 * p)) & 0xFFu) << 8);
        iq_unpack_subblock_from_regs<type>(sgrid, s, make_uint4(qw, 0, 0, 0), sw, meta, super_d, wv, ws0, ws1);
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        const float    super_d = __half2float(__ushort_as_half(((const uint16_t *) (tb + 6144))[lane])) * iq_super_d_factor<type>();
        const int      h       = s >> 2;
        const int      p       = s & 3;
        const int      c       = s >> 1;
        const uint4    av      = ((const uint4 *) (tb + 4096 + (size_t) h * 1024))[lane];
        const uint4    qv      = ((const uint4 *) (tb + (size_t) c * 1024))[lane];
        const uint32_t aux     = (p == 0) ? av.x : ((p == 1) ? av.y : ((p == 2) ? av.z : av.w));
        const uint4    qr      = (s & 1) ? make_uint4(qv.z, qv.w, 0, 0) : make_uint4(qv.x, qv.y, 0, 0);
        iq_unpack_subblock_from_regs<type>(sgrid, s, qr, aux, 0, super_d, wv, ws0, ws1);
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        const float    super_d = __half2float(__ushort_as_half(((const uint16_t *) (tb + 6912))[lane])) * iq_super_d_factor<type>();
        const uint2    qh2     = ((const uint2 *) (tb + 6144))[lane];
        const uint32_t sc32    = ((const uint32_t *) (tb + 6656))[lane];
        const int      h       = s >> 2;
        const int      p       = s & 3;
        const int      c       = s >> 1;
        const uint4    sv      = ((const uint4 *) (tb + 4096 + (size_t) h * 1024))[lane];
        const uint4    qv      = ((const uint4 *) (tb + (size_t) c * 1024))[lane];
        const uint32_t sw      = (p == 0) ? sv.x : ((p == 1) ? sv.y : ((p == 2) ? sv.z : sv.w));
        const uint32_t qhw     = (h == 0) ? qh2.x : qh2.y;
        const uint32_t meta    = ((qhw >> (8 * p)) & 0xFFu) | (((sc32 >> (4 * s)) & 0x0Fu) << 8);
        const uint4    qr      = (s & 1) ? make_uint4(qv.z, qv.w, 0, 0) : make_uint4(qv.x, qv.y, 0, 0);
        iq_unpack_subblock_from_regs<type>(sgrid, s, qr, sw, meta, super_d, wv, ws0, ws1);
    } else {
        const uint2    hdr     = ((const uint2 *) (tb + 8192))[lane];
        const float    super_d = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu)));
        const uint32_t sc_h    = hdr.x >> 16;
        const uint32_t sc_l    = hdr.y;
        const uint4    qv      = ((const uint4 *) (tb + (size_t) s * 1024))[lane];
        const uint32_t ls      = ((sc_l >> (4 * s)) & 0x0Fu) | (((sc_h >> (2 * s)) & 0x03u) << 4);
        iq_unpack_subblock_from_regs<type>(sgrid, s, qv, 0, ls, super_d, wv, ws0, ws1);
    }
}

// Stage y in LDS so 9..16 columns fit the scalar cache budget.
template <ggml_type type, int ncols_tmpl, bool has_gate>
__launch_bounds__(256, 2)
static __global__ void mul_mat_iq_t64_lds_mv(
        const char * __restrict__ vx, const char * __restrict__ vgate,
        const block_q8_1 * __restrict__ vy, float * __restrict__ dst,
        block_q8_1 * __restrict__ q8_out, const uint32_t q8_stride_col,
        float * __restrict__ split_buf, uint32_t * __restrict__ split_cnt,
        const float * __restrict__ x_bias, const float * __restrict__ gate_bias,
        const ggml_glu_op glu_op, const float glu_limit,
        const uint32_t ncols_dst, const uint32_t nb_total, const uint32_t nrows_x, const uint32_t row_off,
        const uint32_t ntiles, const uint32_t stride_col_y, const uint32_t stride_col_dst) {
#if defined(GCN)
    constexpr size_t bs        = iq_block_size(type);
    constexpr size_t blk_bytes = IQT_TILE_M * bs;
    constexpr bool   two_sc    = iq_has_two_half_scales<type>();
    constexpr int    NW        = 4;
    constexpr int    NQ        = ncols_tmpl * 16;
    constexpr int    NDS       = ncols_tmpl * 8;
    static_assert(NQ <= 256 && (ncols_tmpl >= 12 || NQ + NDS <= 256), "IQ lds_mv Y staging exceeds 256 threads");

    __shared__ uint32_t sgrid[iq_grid_u32_count<type>()];
    __shared__ union {
        struct {
            uint4 q [ncols_tmpl][8][2];
            half2 ds[ncols_tmpl][8];
        } y;
        float red[NW][4][IQT_TILE_M];
    } smem;

    const int lane = threadIdx.x;
    const int w    = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int t    = lane + w * IQT_TILE_M;

    if constexpr (type != GGML_TYPE_IQ4_XS) {
        iq_grid_fill_lds<type>(sgrid, t, NW * 64);
        __syncthreads();
    }

    const uint32_t blk_m    = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t split_id = __builtin_amdgcn_readfirstlane(blockIdx.y);
    const uint32_t split_k  = __builtin_amdgcn_readfirstlane(gridDim.y);
    const uint32_t col_tile = __builtin_amdgcn_readfirstlane(blockIdx.z);
    const uint32_t tok0     = col_tile * (uint32_t) ncols_tmpl;

    const uint32_t slab0   = has_gate ? blk_m : (blk_m * 2u);
    const uint32_t slab1   = has_gate ? blk_m : min(slab0 + 1u, ntiles - 1u);
    const uint32_t g_row0  = slab0 * IQT_TILE_M + (uint32_t) lane;
    const uint32_t g_row1  = (slab0 + 1u) * IQT_TILE_M + (uint32_t) lane;
    const bool     row0_ok = (g_row0 >= row_off) && (g_row0 < row_off + nrows_x);
    const bool     row1_ok = (g_row1 >= row_off) && (g_row1 < row_off + nrows_x);
    const uint32_t row0    = g_row0 - row_off;
    const uint32_t row1    = g_row1 - row_off;

    const char * slab0_ptr = vx + (size_t) slab0 * nb_total * blk_bytes;
    const char * slab1_ptr = (has_gate ? vgate : vx) + (size_t) slab1 * nb_total * blk_bytes;

    const uint32_t kb_per_split = (nb_total + split_k - 1u) / split_k;
    const uint32_t kb_start     = split_id * kb_per_split;
    const uint32_t kb_end       = min(nb_total, kb_start + kb_per_split);

    float a0[ncols_tmpl] = {0.0f};
    float a1[ncols_tmpl] = {0.0f};

    const bool load_q  = (t < NQ);
    const bool load_ds = (ncols_tmpl >= 12) ? (t < NQ && (t & 1) == 0) : (t >= NQ && t < NQ + NDS);
    const int  u_ds    = t - NQ;
    const int  x_j     = load_q ? (t >> 4) : (u_ds >> 3);
    const int  x_sub   = load_q ? ((t >> 1) & 7) : (u_ds & 7);
    const int  x_half  = t & 1;
    const uint32_t x_col    = tok0 + (uint32_t) x_j;
    const bool     x_col_ok = x_col < ncols_dst;

    if (kb_start < kb_end) {
        uint4 px_q  = make_uint4(0, 0, 0, 0);
        half2 px_ds = make_half2(0.0f, 0.0f);

        const auto prefetch_x = [&] __attribute__((always_inline)) (const uint32_t kb) {
            if (x_col_ok) {
                if constexpr (ncols_tmpl >= 12) {
                    if (load_q) {
                        const block_q8_1 & b = vy[(size_t) x_col * stride_col_y + (size_t) (kb * 8u + (uint32_t) x_sub)];
                        const iqt_u4_a4  * q = (const iqt_u4_a4 *) (b.qs + x_half * 16);
                        px_q = make_uint4(q->x, q->y, q->z, q->w);
                        if (x_half == 0) {
                            px_ds = b.ds;
                        }
                    }
                } else {
                    if (load_q) {
                        const block_q8_1 & b = vy[(size_t) x_col * stride_col_y + (size_t) (kb * 8u + (uint32_t) x_sub)];
                        const iqt_u4_a4  * q = (const iqt_u4_a4 *) (b.qs + x_half * 16);
                        px_q = make_uint4(q->x, q->y, q->z, q->w);
                    } else if (load_ds) {
                        const block_q8_1 & b = vy[(size_t) x_col * stride_col_y + (size_t) (kb * 8u + (uint32_t) x_sub)];
                        px_ds = b.ds;
                    }
                }
            }
        };

        prefetch_x(kb_start);

        for (uint32_t kb = kb_start; kb < kb_end; ++kb) {
            if constexpr (ncols_tmpl >= 12) {
                if (load_q) {
                    ((uint4 *) smem.y.q)[t] = px_q;
                    if (x_half == 0) {
                        smem.y.ds[x_j][x_sub] = px_ds;
                    }
                }
            } else {
                if (load_q) {
                    ((uint4 *) smem.y.q)[t] = px_q;
                } else if (load_ds) {
                    ((half2 *) smem.y.ds)[u_ds] = px_ds;
                }
            }
            __syncthreads();

            if (kb + 1u < kb_end) {
                prefetch_x(kb + 1u);
            }

            const char * tb0 = slab0_ptr + (size_t) kb * blk_bytes;
            const char * tb1 = slab1_ptr + (size_t) kb * blk_bytes;

#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                const int sub = 2 * w + h;
                int wv0[8], wv1[8];
                float ws0a, ws0b, ws1a, ws1b;
                iq_load_subblock<type>(tb0, lane, sgrid, sub, wv0, ws0a, ws0b);
                iq_load_subblock<type>(tb1, lane, sgrid, sub, wv1, ws1a, ws1b);

                uint4 y_lo = smem.y.q[0][sub][0];
#pragma unroll
                for (int j = 0; j < ncols_tmpl; ++j) {
                    const uint4 y_hi = smem.y.q[j][sub][1];
                    const half2 y_ds = smem.y.ds[j][sub];
                    __builtin_amdgcn_sched_barrier(0);
                    int s0a = 0, s0b = 0, s1a = 0, s1b = 0;
                    s0a = ggml_cuda_dp4a(wv0[0], (int) y_lo.x, s0a); s1a = ggml_cuda_dp4a(wv1[0], (int) y_lo.x, s1a);
                    s0a = ggml_cuda_dp4a(wv0[1], (int) y_lo.y, s0a); s1a = ggml_cuda_dp4a(wv1[1], (int) y_lo.y, s1a);
                    s0a = ggml_cuda_dp4a(wv0[2], (int) y_lo.z, s0a); s1a = ggml_cuda_dp4a(wv1[2], (int) y_lo.z, s1a);
                    s0a = ggml_cuda_dp4a(wv0[3], (int) y_lo.w, s0a); s1a = ggml_cuda_dp4a(wv1[3], (int) y_lo.w, s1a);
                    if (j + 1 < ncols_tmpl) {
                        y_lo = smem.y.q[j + 1][sub][0];
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    if constexpr (two_sc) {
                        s0b = ggml_cuda_dp4a(wv0[4], (int) y_hi.x, s0b); s1b = ggml_cuda_dp4a(wv1[4], (int) y_hi.x, s1b);
                        s0b = ggml_cuda_dp4a(wv0[5], (int) y_hi.y, s0b); s1b = ggml_cuda_dp4a(wv1[5], (int) y_hi.y, s1b);
                        s0b = ggml_cuda_dp4a(wv0[6], (int) y_hi.z, s0b); s1b = ggml_cuda_dp4a(wv1[6], (int) y_hi.z, s1b);
                        s0b = ggml_cuda_dp4a(wv0[7], (int) y_hi.w, s0b); s1b = ggml_cuda_dp4a(wv1[7], (int) y_hi.w, s1b);
                        const float yd = __low2float(y_ds);
                        a0[j] = fmaf(yd, fmaf(ws0a, (float) s0a, ws0b * (float) s0b), a0[j]);
                        a1[j] = fmaf(yd, fmaf(ws1a, (float) s1a, ws1b * (float) s1b), a1[j]);
                    } else {
                        s0a = ggml_cuda_dp4a(wv0[4], (int) y_hi.x, s0a); s1a = ggml_cuda_dp4a(wv1[4], (int) y_hi.x, s1a);
                        s0a = ggml_cuda_dp4a(wv0[5], (int) y_hi.y, s0a); s1a = ggml_cuda_dp4a(wv1[5], (int) y_hi.y, s1a);
                        s0a = ggml_cuda_dp4a(wv0[6], (int) y_hi.z, s0a); s1a = ggml_cuda_dp4a(wv1[6], (int) y_hi.z, s1a);
                        s0a = ggml_cuda_dp4a(wv0[7], (int) y_hi.w, s0a); s1a = ggml_cuda_dp4a(wv1[7], (int) y_hi.w, s1a);
                        const float yd = __low2float(y_ds);
                        a0[j] = fmaf(ws0a * yd, (float) s0a, a0[j]);
                        a1[j] = fmaf(ws1a * yd, (float) s1a, a1[j]);
                    }
                }
            }
            __syncthreads();
        }
    }

    const auto reduce_arr = [&] __attribute__((always_inline)) (float * arr) {
#pragma unroll
        for (int j0 = 0; j0 < ncols_tmpl; j0 += 4) {
#pragma unroll
            for (int dj = 0; dj < 4; ++dj) {
                smem.red[w][dj][lane] = arr[j0 + dj];
            }
            __syncthreads();
            if (w == 0) {
#pragma unroll
                for (int dj = 0; dj < 4; ++dj) {
                    arr[j0 + dj] = smem.red[0][dj][lane] + smem.red[1][dj][lane]
                                 + smem.red[2][dj][lane] + smem.red[3][dj][lane];
                }
            }
            __syncthreads();
        }
    };
    reduce_arr(a0);
    reduce_arr(a1);

    if (w != 0) {
        return;
    }

    if constexpr (!has_gate) {
        if (split_k > 1u) {
            const size_t split_stride = (size_t) ncols_dst * (size_t) nrows_x;
            const size_t sbase        = (size_t) split_id * split_stride;
#pragma unroll
            for (int j = 0; j < ncols_tmpl; ++j) {
                const uint32_t col = tok0 + (uint32_t) j;
                if (col < ncols_dst) {
                    if (row0_ok) {
                        __hip_atomic_store((uint32_t *) &split_buf[sbase + (size_t) col * nrows_x + row0],
                            __float_as_uint(a0[j]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                    if (row1_ok) {
                        __hip_atomic_store((uint32_t *) &split_buf[sbase + (size_t) col * nrows_x + row1],
                            __float_as_uint(a1[j]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            }
            __threadfence();
            uint32_t done = 0u;
            if (lane == 0) {
                const uint32_t slot = col_tile * gridDim.x + blk_m;
                done = __hip_atomic_fetch_add(split_cnt + slot, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
                if (done == split_k) {
                    __hip_atomic_store(split_cnt + slot, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            done = __shfl(done, 0, 64);
            if (done != split_k) {
                return;
            }
#pragma unroll
            for (int j0 = 0; j0 < ncols_tmpl; j0 += 4) {
                float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t s = 0; s < split_k; ++s) {
                    if (s == split_id) {
#pragma unroll
                        for (int dj = 0; dj < 4; ++dj) {
                            s0[dj] += a0[j0 + dj];
                            s1[dj] += a1[j0 + dj];
                        }
                        continue;
                    }
                    const size_t sb = (size_t) s * split_stride;
                    float v0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float v1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int dj = 0; dj < 4; ++dj) {
                        const uint32_t col = tok0 + (uint32_t) (j0 + dj);
                        if (col < ncols_dst) {
                            if (row0_ok) {
                                v0[dj] = __uint_as_float(__hip_atomic_load(
                                    (const uint32_t *) &split_buf[sb + (size_t) col * nrows_x + row0],
                                    __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
                            }
                            if (row1_ok) {
                                v1[dj] = __uint_as_float(__hip_atomic_load(
                                    (const uint32_t *) &split_buf[sb + (size_t) col * nrows_x + row1],
                                    __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
                            }
                        }
                    }
#pragma unroll
                    for (int dj = 0; dj < 4; ++dj) {
                        s0[dj] += v0[dj];
                        s1[dj] += v1[dj];
                    }
                }
#pragma unroll
                for (int dj = 0; dj < 4; ++dj) {
                    const uint32_t col = tok0 + (uint32_t) (j0 + dj);
                    if (col < ncols_dst) {
                        if (row0_ok) {
                            const size_t id = (size_t) col * stride_col_dst + row0;
                            float sum = s0[dj];
                            if (x_bias) { sum += x_bias[id]; }
                            dst[id] = sum;
                        }
                        if (row1_ok) {
                            const size_t id = (size_t) col * stride_col_dst + row1;
                            float sum = s1[dj];
                            if (x_bias) { sum += x_bias[id]; }
                            dst[id] = sum;
                        }
                    }
                }
            }
            return;
        }
    }

    const int q_sub = lane >> 5;
    const int q_idx = lane & 31;
#pragma unroll
    for (int j = 0; j < ncols_tmpl; ++j) {
        const uint32_t col = tok0 + (uint32_t) j;
        if (col < ncols_dst) {
            if constexpr (has_gate) {
                if (row0_ok) {
                    const size_t id = (size_t) col * stride_col_dst + row0;
                    float uv = a0[j];
                    float gv = a1[j];
                    if (x_bias)    { uv += x_bias[id]; }
                    if (gate_bias) { gv += gate_bias[id]; }
                    const float res = iq_apply_glu(uv, gv, glu_op, glu_limit);
                    dst[id] = res;
                    if (q8_out != nullptr) {
                        const float  amax = warp_reduce_max<QK8_1>(fabsf(res));
                        const float  d    = amax / 127.0f;
                        const int8_t q    = amax == 0.0f ? 0 : (int8_t) roundf(res / d);
                        const int    sum  = warp_reduce_sum<QK8_1>((int) q);
                        block_q8_1 & qb   = q8_out[(size_t) col * q8_stride_col + (size_t) slab0 * 2 + q_sub];
                        qb.qs[q_idx] = q;
                        if (q_idx == 0) {
                            qb.ds = make_half2(d, d * sum);
                        }
                    }
                }
            } else {
                GGML_UNUSED_VARS(glu_op, glu_limit, gate_bias, q8_out, q8_stride_col, q_sub, q_idx);
                if (row0_ok) {
                    const size_t id = (size_t) col * stride_col_dst + row0;
                    float res = a0[j];
                    if (x_bias) { res += x_bias[id]; }
                    dst[id] = res;
                }
                if (row1_ok) {
                    const size_t id = (size_t) col * stride_col_dst + row1;
                    float res = a1[j];
                    if (x_bias) { res += x_bias[id]; }
                    dst[id] = res;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx, vgate, vy, dst, q8_out, q8_stride_col, split_buf, split_cnt, x_bias, gate_bias, glu_op, glu_limit,
        ncols_dst, nb_total, nrows_x, row_off, ntiles, stride_col_y, stride_col_dst);
    NO_DEVICE_CODE;
#endif // defined(GCN)
}

#define IQGM_BM 64
#define IQGM_BK 4

// Sized tiles (BN=24..96) with split-K keep 17..96 columns near peak occupancy.
template <ggml_type type, int CW, int TN, bool has_gate>
__launch_bounds__(256, 2)
static __global__ void mul_mat_iq_t64_gemm_mid(
        const char * __restrict__ w_up, const char * __restrict__ w_gate,
        const block_q8_1_mmq * __restrict__ xq, float * __restrict__ y,
        float * __restrict__ split_buf, uint32_t * __restrict__ split_cnt,
        const float * __restrict__ x_bias, const float * __restrict__ gate_bias,
        const ggml_glu_op glu_op, const float glu_limit,
        const uint32_t nb_sb, const uint32_t nrows_x, const uint32_t row_off, const uint32_t n_tok, const uint32_t dst_s1) {
#if defined(GCN)
    constexpr size_t bs        = iq_block_size(type);
    constexpr size_t blk_bytes = IQT_TILE_M * bs;
    constexpr bool   two_sc    = iq_has_two_half_scales<type>();
    constexpr int    BN        = CW * TN;
    constexpr int    NROW      = CW / 4;
    constexpr int    X_TOTAL   = BN * IQGM_BK;
    constexpr bool   PREF_X1   = (X_TOTAL <= 256) && !(has_gate && BN >= 64);
    constexpr bool   PREF_X2   = !has_gate && (X_TOTAL > 256) && (X_TOTAL <= 512);
    constexpr bool   use_sgrid = (type != GGML_TYPE_IQ4_XS) && (BN <= 96 || iq_grid_u32_count<type>() <= 512);

    const int tx = threadIdx.x;
    const int ty = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int t  = tx + (int) threadIdx.y * 64;

    const uint32_t slab_id     = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t split_id    = __builtin_amdgcn_readfirstlane(blockIdx.y);
    const uint32_t split_k     = __builtin_amdgcn_readfirstlane(gridDim.y);
    const uint32_t col_tile    = __builtin_amdgcn_readfirstlane(blockIdx.z);
    const uint32_t g_row0      = slab_id * IQGM_BM;
    const uint32_t tok0        = col_tile * (uint32_t) BN;
    const size_t   soff        = (size_t) slab_id * nb_sb * blk_bytes;
    const uint32_t total_steps = nb_sb * 2u;

    const uint32_t step_per_split = (total_steps + split_k - 1u) / split_k;
    const uint32_t step_start     = split_id * step_per_split;
    const uint32_t step_end       = min(total_steps, step_start + step_per_split);

    __shared__ uint32_t sgrid  [use_sgrid ? iq_grid_u32_count<type>() : 1];
    __shared__ uint4    sW_lo  [IQGM_BK][IQGM_BM];
    __shared__ uint4    sW_hi  [IQGM_BK][IQGM_BM];
    __shared__ __align__(16) float  sW_sc1[two_sc ? 1 : IQGM_BK][two_sc ? 1 : IQGM_BM];
    __shared__ __align__(16) float2 sW_sc2[two_sc ? IQGM_BK : 1][two_sc ? IQGM_BM : 1];
    __shared__ uint4    sXq_lo [IQGM_BK][BN + 2];
    __shared__ uint4    sXq_hi [IQGM_BK][BN + 2];
    __shared__ float    sX_d   [IQGM_BK][BN + 4];
    __shared__ uint32_t s_done;

    if constexpr (use_sgrid) {
        iq_grid_fill_lds<type>(sgrid, t, 256);
        __syncthreads();
    }
    const uint32_t * grid_ptr = use_sgrid ? sgrid : iq_grid_global_ptr<type>();

    const int lj     = tx & (CW - 1);
    const int rh     = tx / CW;
    const int r_base = (int) threadIdx.y * 16 + rh * NROW;

    float acc[NROW][TN] = {};
    [[maybe_unused]] float acc_up[has_gate ? NROW : 1][has_gate ? TN : 1] = {};

    uint4    pw_q    = make_uint4(0, 0, 0, 0);
    uint32_t pw_aux  = 0u;
    uint32_t pw_meta = 0u;
    uint16_t pw_d    = 0u;
    uint4    px_lo   = make_uint4(0, 0, 0, 0);
    uint4    px_hi   = make_uint4(0, 0, 0, 0);
    half2    px_ds   = make_half2(0.0f, 0.0f);
    uint4    px_lo1  = make_uint4(0, 0, 0, 0);
    uint4    px_hi1  = make_uint4(0, 0, 0, 0);
    half2    px_ds1  = make_half2(0.0f, 0.0f);

    const auto prefetch_w = [&] __attribute__((always_inline)) (const char * slab, const uint32_t step) {
        const uint32_t kb      = step >> 1;
        const int      h       = (int) (step & 1u);
        const int      c       = 2 * h + (ty >> 1);
        const int      sub_off = ty & 1;
        const char   * tb      = slab + (size_t) kb * blk_bytes;
        iq_prefetch_subblock<type>(tb, c, sub_off, tx, pw_q, pw_aux, pw_meta, pw_d);
    };

    const auto store_w = [&] __attribute__((always_inline)) (const uint32_t step) {
        const int   h       = (int) (step & 1u);
        const int   s       = 4 * h + ty;
        const float super_d = __half2float(__ushort_as_half(pw_d)) * iq_super_d_factor<type>();
        int   wv[8];
        float ws0, ws1;
        iq_unpack_subblock_from_regs<type>(grid_ptr, s, pw_q, pw_aux, pw_meta, super_d, wv, ws0, ws1);
        sW_lo[ty][tx] = make_uint4((uint32_t) wv[0], (uint32_t) wv[1], (uint32_t) wv[2], (uint32_t) wv[3]);
        sW_hi[ty][tx] = make_uint4((uint32_t) wv[4], (uint32_t) wv[5], (uint32_t) wv[6], (uint32_t) wv[7]);
        if constexpr (two_sc) {
            sW_sc2[ty][tx] = make_float2(ws0, ws1);
        } else {
            sW_sc1[ty][tx] = ws0;
        }
    };

    const auto load_x_reg = [&] __attribute__((always_inline)) (const int e, const block_q8_1_mmq * x_grp, uint4 & lo, uint4 & hi, half2 & ds) {
        const uint32_t col = tok0 + (uint32_t) (e >> 2);
        const int      lk  = e & 3;
        if (col < n_tok) {
            const block_q8_1_mmq & b = x_grp[col];
            const uint4          * q = (const uint4 *) (b.qs + lk * QK8_1);
            lo = q[0];
            hi = q[1];
            ds = b.ds4[lk];
        } else {
            lo = make_uint4(0, 0, 0, 0);
            hi = make_uint4(0, 0, 0, 0);
            ds = make_half2(0.0f, 0.0f);
        }
    };

    const auto prefetch_x = [&] __attribute__((always_inline)) (const block_q8_1_mmq * x_grp) {
        if constexpr (PREF_X1) {
            if (X_TOTAL == 256 || t < X_TOTAL) {
                load_x_reg(t, x_grp, px_lo, px_hi, px_ds);
            }
        } else if constexpr (PREF_X2) {
            load_x_reg(t, x_grp, px_lo, px_hi, px_ds);
            if (t < X_TOTAL - 256) {
                load_x_reg(t + 256, x_grp, px_lo1, px_hi1, px_ds1);
            }
        }
    };

    const auto load_x_elem = [&] __attribute__((always_inline)) (const int e, const block_q8_1_mmq * x_grp) {
        const int      col_l = e >> 2;
        const int      lk    = e & 3;
        const uint32_t col   = tok0 + (uint32_t) col_l;
        if (col < n_tok) {
            const block_q8_1_mmq & b = x_grp[col];
            const uint4          * q = (const uint4 *) (b.qs + lk * QK8_1);
            sXq_lo[lk][col_l] = q[0];
            sXq_hi[lk][col_l] = q[1];
            sX_d  [lk][col_l] = __low2float(b.ds4[lk]);
        } else {
            sXq_lo[lk][col_l] = make_uint4(0, 0, 0, 0);
            sXq_hi[lk][col_l] = make_uint4(0, 0, 0, 0);
            sX_d  [lk][col_l] = 0.0f;
        }
    };

    const auto store_x = [&] __attribute__((always_inline)) (const block_q8_1_mmq * x_grp) {
        if constexpr (PREF_X1) {
            if (X_TOTAL == 256 || t < X_TOTAL) {
                const int col_l = t >> 2;
                const int lk    = t & 3;
                sXq_lo[lk][col_l] = px_lo;
                sXq_hi[lk][col_l] = px_hi;
                sX_d  [lk][col_l] = __low2float(px_ds);
            }
        } else if constexpr (PREF_X2) {
            {
                const int col_l = t >> 2;
                const int lk    = t & 3;
                sXq_lo[lk][col_l] = px_lo;
                sXq_hi[lk][col_l] = px_hi;
                sX_d  [lk][col_l] = __low2float(px_ds);
            }
            if (t < X_TOTAL - 256) {
                const int e1    = t + 256;
                const int col_l = e1 >> 2;
                const int lk    = e1 & 3;
                sXq_lo[lk][col_l] = px_lo1;
                sXq_hi[lk][col_l] = px_hi1;
                sX_d  [lk][col_l] = __low2float(px_ds1);
            }
        } else {
            if (X_TOTAL >= 256 || t < X_TOTAL) {
                load_x_elem(t, x_grp);
            }
            if constexpr (X_TOTAL > 256) {
                if (t < X_TOTAL - 256) {
                    load_x_elem(t + 256, x_grp);
                }
            }
        }
    };

    const auto compute = [&] __attribute__((always_inline)) (auto & acc_out) {
#pragma unroll 1
        for (int kk = 0; kk < IQGM_BK; ++kk) {
            int   xq32[TN][8];
            float xd  [TN];
#pragma unroll
            for (int n = 0; n < TN; ++n) {
                const int   xc = n * CW + lj;
                const uint4 xl = sXq_lo[kk][xc];
                const uint4 xh = sXq_hi[kk][xc];
                xq32[n][0] = (int) xl.x; xq32[n][1] = (int) xl.y;
                xq32[n][2] = (int) xl.z; xq32[n][3] = (int) xl.w;
                xq32[n][4] = (int) xh.x; xq32[n][5] = (int) xh.y;
                xq32[n][6] = (int) xh.z; xq32[n][7] = (int) xh.w;
                xd[n]      = sX_d[kk][xc];
            }
            uint4 wlo = sW_lo[kk][r_base];
            uint4 whi = sW_hi[kk][r_base];
            if constexpr (two_sc) {
                const uint4 * sp = (const uint4 *) &sW_sc2[kk][r_base];
#pragma unroll
                for (int g = 0; g < NROW; g += 2) {
                    const uint4    sc2 = sp[g / 2];
                    const float2 * scp = (const float2 *) &sc2;
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int   r  = g + rr;
                        const uint4 wl = wlo;
                        const uint4 wh = whi;
                        if (r + 1 < NROW) {
                            wlo = sW_lo[kk][r_base + r + 1];
                            whi = sW_hi[kk][r_base + r + 1];
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        const float2 ws = scp[rr];
#pragma unroll
                        for (int n = 0; n < TN; ++n) {
                            int ilo = 0, ihi = 0;
                            ilo = ggml_cuda_dp4a((int) wl.x, xq32[n][0], ilo);
                            ihi = ggml_cuda_dp4a((int) wh.x, xq32[n][4], ihi);
                            ilo = ggml_cuda_dp4a((int) wl.y, xq32[n][1], ilo);
                            ihi = ggml_cuda_dp4a((int) wh.y, xq32[n][5], ihi);
                            ilo = ggml_cuda_dp4a((int) wl.z, xq32[n][2], ilo);
                            ihi = ggml_cuda_dp4a((int) wh.z, xq32[n][6], ihi);
                            ilo = ggml_cuda_dp4a((int) wl.w, xq32[n][3], ilo);
                            ihi = ggml_cuda_dp4a((int) wh.w, xq32[n][7], ihi);
                            acc_out[r][n] = fmaf(xd[n], fmaf(ws.x, (float) ilo, ws.y * (float) ihi), acc_out[r][n]);
                        }
                    }
                }
            } else if constexpr (NROW == 2) {
                const float2 sc2 = *(const float2 *) &sW_sc1[kk][r_base];
                const float  scp[2] = { sc2.x, sc2.y };
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const uint4 wl = wlo;
                    const uint4 wh = whi;
                    if (r == 0) {
                        wlo = sW_lo[kk][r_base + 1];
                        whi = sW_hi[kk][r_base + 1];
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    const float ws = scp[r];
#pragma unroll
                    for (int n = 0; n < TN; ++n) {
                        int id = 0;
                        id = ggml_cuda_dp4a((int) wl.x, xq32[n][0], id);
                        id = ggml_cuda_dp4a((int) wh.x, xq32[n][4], id);
                        id = ggml_cuda_dp4a((int) wl.y, xq32[n][1], id);
                        id = ggml_cuda_dp4a((int) wh.y, xq32[n][5], id);
                        id = ggml_cuda_dp4a((int) wl.z, xq32[n][2], id);
                        id = ggml_cuda_dp4a((int) wh.z, xq32[n][6], id);
                        id = ggml_cuda_dp4a((int) wl.w, xq32[n][3], id);
                        id = ggml_cuda_dp4a((int) wh.w, xq32[n][7], id);
                        acc_out[r][n] = fmaf(ws * xd[n], (float) id, acc_out[r][n]);
                    }
                }
            } else {
                const float4 * sp = (const float4 *) &sW_sc1[kk][r_base];
#pragma unroll
                for (int g = 0; g < NROW; g += 4) {
                    const float4  sc4 = sp[g / 4];
                    const float * scp = (const float *) &sc4;
#pragma unroll
                    for (int rr = 0; rr < 4; ++rr) {
                        const int   r  = g + rr;
                        const uint4 wl = wlo;
                        const uint4 wh = whi;
                        if (r + 1 < NROW) {
                            wlo = sW_lo[kk][r_base + r + 1];
                            whi = sW_hi[kk][r_base + r + 1];
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        const float ws = scp[rr];
#pragma unroll
                        for (int n = 0; n < TN; ++n) {
                            int id = 0;
                            id = ggml_cuda_dp4a((int) wl.x, xq32[n][0], id);
                            id = ggml_cuda_dp4a((int) wh.x, xq32[n][4], id);
                            id = ggml_cuda_dp4a((int) wl.y, xq32[n][1], id);
                            id = ggml_cuda_dp4a((int) wh.y, xq32[n][5], id);
                            id = ggml_cuda_dp4a((int) wl.z, xq32[n][2], id);
                            id = ggml_cuda_dp4a((int) wh.z, xq32[n][6], id);
                            id = ggml_cuda_dp4a((int) wl.w, xq32[n][3], id);
                            id = ggml_cuda_dp4a((int) wh.w, xq32[n][7], id);
                            acc_out[r][n] = fmaf(ws * xd[n], (float) id, acc_out[r][n]);
                        }
                    }
                }
            }
        }
    };

    if (step_start < step_end) {
        const block_q8_1_mmq * x_grp = xq + (size_t) step_start * n_tok;
        prefetch_w(w_up + soff, step_start);
        prefetch_x(x_grp);
        for (uint32_t step = step_start; step < step_end; ++step) {
            store_w(step);
            store_x(x_grp);
            __syncthreads();
            if constexpr (has_gate) {
                prefetch_w(w_gate + soff, step);
                compute(acc_up);
                __syncthreads();
                store_w(step);
                __syncthreads();
                if (step + 1u < step_end) {
                    x_grp += n_tok;
                    prefetch_w(w_up + soff, step + 1u);
                    prefetch_x(x_grp);
                }
                compute(acc);
            } else {
                if (step + 1u < step_end) {
                    x_grp += n_tok;
                    prefetch_w(w_up + soff, step + 1u);
                    prefetch_x(x_grp);
                }
                compute(acc);
            }
            __syncthreads();
        }
    }

    const uint32_t gbase = g_row0 + (uint32_t) r_base;

    if constexpr (!has_gate) {
        if (split_k > 1u) {
            const size_t     slot       = (size_t) col_tile * gridDim.x + slab_id;
            constexpr size_t tile_elems = (size_t) IQGM_BM * BN;
            float * slot_base = split_buf + slot * (size_t) split_k * tile_elems;
            float * my_out    = slot_base + (size_t) split_id * tile_elems;
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const size_t rloc = (size_t) (r_base + r) * BN;
#pragma unroll
                for (int n = 0; n < TN; ++n) {
                    const size_t loc = rloc + (size_t) (n * CW + lj);
                    __hip_atomic_store((uint32_t *) &my_out[loc], __float_as_uint(acc[r][n]),
                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            __threadfence();
            __syncthreads();
            if (t == 0) {
                const uint32_t done = __hip_atomic_fetch_add(split_cnt + slot, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
                if (done == split_k) {
                    __hip_atomic_store(split_cnt + slot, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
                s_done = done;
            }
            __syncthreads();
            if (s_done != split_k) {
                return;
            }
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const uint32_t gr = gbase + (uint32_t) r;
                if (gr >= row_off && gr < row_off + nrows_x) {
                    const uint32_t row  = gr - row_off;
                    const size_t   rloc = (size_t) (r_base + r) * BN;
#pragma unroll
                    for (int n = 0; n < TN; ++n) {
                        const uint32_t col = tok0 + (uint32_t) (n * CW + lj);
                        if (col < n_tok) {
                            const size_t loc = rloc + (size_t) (n * CW + lj);
                            float sum = 0.0f;
                            for (uint32_t s = 0; s < split_k; ++s) {
                                sum += (s == split_id) ? acc[r][n] : __uint_as_float(__hip_atomic_load(
                                    (const uint32_t *) &slot_base[(size_t) s * tile_elems + loc],
                                    __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
                            }
                            const size_t id = (size_t) col * dst_s1 + row;
                            if (x_bias) { sum += x_bias[id]; }
                            y[id] = sum;
                        }
                    }
                }
            }
            return;
        }
    }

#pragma unroll
    for (int n = 0; n < TN; ++n) {
        const uint32_t col = tok0 + (uint32_t) (n * CW + lj);
        if (col < n_tok) {
            const size_t ybase = (size_t) col * dst_s1;
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const uint32_t gr = gbase + (uint32_t) r;
                if (gr >= row_off && gr < row_off + nrows_x) {
                    const size_t id = ybase + (gr - row_off);
                    if constexpr (has_gate) {
                        float uv = acc_up[r][n];
                        float gv = acc[r][n];
                        if (x_bias)    { uv += x_bias[id]; }
                        if (gate_bias) { gv += gate_bias[id]; }
                        y[id] = iq_apply_glu(uv, gv, glu_op, glu_limit);
                    } else {
                        GGML_UNUSED_VARS(glu_op, glu_limit, gate_bias, acc_up);
                        float res = acc[r][n];
                        if (x_bias) { res += x_bias[id]; }
                        y[id] = res;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_up, w_gate, xq, y, split_buf, split_cnt, x_bias, gate_bias, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GCN)
}

#define IQG_BM  64
#define IQG_BN  128
#define IQG_BK  4
#define IQG_CW  64
#define IQG_TN  2
#define IQG_NRL 4

struct iqt_xrow {
    uint4 q[IQG_BK][2];
    uint4 pad;
};

static __device__ __forceinline__ int iqt_sx_swizzle(const int lr) {
    const int n  = lr >> 6;
    int       tx = lr & 63;
    tx ^= (tx >> 5) << 4;
    return (n << 6) | tx;
}

// Read IQ grids from L1 instead of LDS so two blocks per CU fit in 64 KB LDS.
template <ggml_type type>
__launch_bounds__(IQG_CW * IQG_NRL, 2)
static __global__ void mul_mat_iq_t64_gemm128(
        const char * __restrict__ w, const block_q8_1_mmq * __restrict__ xq, float * __restrict__ y,
        const uint32_t nb_sb, const uint32_t nrows_x, const uint32_t row_off, const uint32_t n_tok, const uint32_t dst_s1,
        const bool vec_ok) {
#if defined(GCN)
    constexpr size_t bs        = iq_block_size(type);
    constexpr size_t blk_bytes = IQT_TILE_M * bs;
    constexpr bool   two_sc    = iq_has_two_half_scales<type>();
    constexpr int    NROW      = IQG_BM / IQG_NRL;
    constexpr int    NTHREADS  = IQG_CW * IQG_NRL;
    constexpr int    X_EPT     = IQG_BN * IQG_BK / NTHREADS;

    const int tx = threadIdx.x;
    const int ty = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int t  = tx + ty * IQG_CW;

    const uint32_t slab_id     = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t row0        = slab_id * IQG_BM;
    const uint32_t tok0        = __builtin_amdgcn_readfirstlane(blockIdx.y) * IQG_BN;
    const char *   slab        = w + (size_t) slab_id * nb_sb * blk_bytes;
    const uint32_t total_steps = nb_sb * 2u;

    __shared__ uint4 sW_lo[IQG_BK][IQG_BM];
    __shared__ uint4 sW_hi[IQG_BK][IQG_BM];
    __shared__ __align__(16) float  sW_sc1[two_sc ? 1 : IQG_BK][two_sc ? 1 : IQG_BM];
    __shared__ __align__(16) float2 sW_sc2[two_sc ? IQG_BK : 1][two_sc ? IQG_BM : 1];
    __shared__ iqt_xrow sXq [IQG_BN];
    __shared__ half2    sXds[IQG_BN][IQG_BK + 1];

    float acc[NROW][IQG_TN] = {};

    uint4    pw_q    = make_uint4(0, 0, 0, 0);
    uint32_t pw_aux  = 0u;
    uint32_t pw_meta = 0u;
    uint16_t pw_d    = 0u;
    uint4    px_lo[X_EPT];
    uint4    px_hi[X_EPT];
    half2    px_ds[X_EPT];

    const auto prefetch = [&] __attribute__((always_inline)) (
            const uint32_t step, const block_q8_1_mmq * x_grp, auto checked_tag) {
        constexpr bool checked = decltype(checked_tag)::value;
        const uint32_t kb      = step >> 1;
        const int      h       = (int) (step & 1u);
        const int      c       = 2 * h + (ty >> 1);
        const int      sub_off = ty & 1;
        const char *   tb      = slab + (size_t) kb * blk_bytes;

        iq_prefetch_subblock<type>(tb, c, sub_off, tx, pw_q, pw_aux, pw_meta, pw_d);
#pragma unroll
        for (int i = 0; i < X_EPT; ++i) {
            const int      e   = t + i * NTHREADS;
            const uint32_t col = tok0 + (uint32_t) (e >> 2);
            const int      lk  = e & 3;
            if (!checked || col < n_tok) {
                const block_q8_1_mmq & b = x_grp[col];
                const uint4          * q = (const uint4 *) (b.qs + lk * QK8_1);
                px_lo[i] = q[0];
                px_hi[i] = q[1];
                px_ds[i] = b.ds4[lk];
            } else {
                px_lo[i] = make_uint4(0, 0, 0, 0);
                px_hi[i] = make_uint4(0, 0, 0, 0);
                px_ds[i] = make_half2(0.0f, 0.0f);
            }
        }
    };

    const auto store = [&] __attribute__((always_inline)) (const uint32_t step) {
        const int   h       = (int) (step & 1u);
        const int   s       = 4 * h + ty;
        const float super_d = __half2float(__ushort_as_half(pw_d)) * iq_super_d_factor<type>();
        int   wv[8];
        float ws0, ws1;
        iq_unpack_subblock_from_regs<type>(iq_grid_global_ptr<type>(), s, pw_q, pw_aux, pw_meta, super_d, wv, ws0, ws1);
        sW_lo[ty][tx] = make_uint4((uint32_t) wv[0], (uint32_t) wv[1], (uint32_t) wv[2], (uint32_t) wv[3]);
        sW_hi[ty][tx] = make_uint4((uint32_t) wv[4], (uint32_t) wv[5], (uint32_t) wv[6], (uint32_t) wv[7]);
        if constexpr (two_sc) {
            sW_sc2[ty][tx] = make_float2(ws0, ws1);
        } else {
            sW_sc1[ty][tx] = ws0;
        }
#pragma unroll
        for (int i = 0; i < X_EPT; ++i) {
            const int e   = t + i * NTHREADS;
            const int swz = iqt_sx_swizzle(e >> 2);
            const int lk  = e & 3;
            sXq [swz].q[lk][0] = px_lo[i];
            sXq [swz].q[lk][1] = px_hi[i];
            sXds[swz][lk]      = px_ds[i];
        }
    };

    const int sxc0 = iqt_sx_swizzle(tx);

    const auto compute = [&] __attribute__((always_inline)) () {
        const int r0 = ty * NROW;
#pragma unroll 1
        for (int kk = 0; kk < IQG_BK; ++kk) {
            int   xq32[IQG_TN][8];
            float xd  [IQG_TN];
#pragma unroll
            for (int n = 0; n < IQG_TN; ++n) {
                const int   xc = sxc0 + n * IQG_CW;
                const uint4 xl = sXq[xc].q[kk][0];
                const uint4 xh = sXq[xc].q[kk][1];
                xq32[n][0] = (int) xl.x; xq32[n][1] = (int) xl.y;
                xq32[n][2] = (int) xl.z; xq32[n][3] = (int) xl.w;
                xq32[n][4] = (int) xh.x; xq32[n][5] = (int) xh.y;
                xq32[n][6] = (int) xh.z; xq32[n][7] = (int) xh.w;
                xd[n]      = __low2float(sXds[xc][kk]);
            }
            uint4 wlo = sW_lo[kk][r0];
            uint4 whi = sW_hi[kk][r0];
            if constexpr (two_sc) {
                const uint4 * sp = (const uint4 *) &sW_sc2[kk][r0];
#pragma unroll
                for (int g = 0; g < NROW; g += 2) {
                    const uint4    sc2 = sp[g / 2];
                    const float2 * scp = (const float2 *) &sc2;
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int    r  = g + rr;
                        const uint4  wl = wlo;
                        const uint4  wh = whi;
                        if (r + 1 < NROW) {
                            wlo = sW_lo[kk][r0 + r + 1];
                            whi = sW_hi[kk][r0 + r + 1];
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        const float2 ws = scp[rr];
#pragma unroll
                        for (int n = 0; n < IQG_TN; ++n) {
                            int ilo = 0, ihi = 0;
                            ilo = ggml_cuda_dp4a((int) wl.x, xq32[n][0], ilo);
                            ihi = ggml_cuda_dp4a((int) wh.x, xq32[n][4], ihi);
                            ilo = ggml_cuda_dp4a((int) wl.y, xq32[n][1], ilo);
                            ihi = ggml_cuda_dp4a((int) wh.y, xq32[n][5], ihi);
                            ilo = ggml_cuda_dp4a((int) wl.z, xq32[n][2], ilo);
                            ihi = ggml_cuda_dp4a((int) wh.z, xq32[n][6], ihi);
                            ilo = ggml_cuda_dp4a((int) wl.w, xq32[n][3], ilo);
                            ihi = ggml_cuda_dp4a((int) wh.w, xq32[n][7], ihi);
                            acc[r][n] = fmaf(xd[n], fmaf(ws.x, (float) ilo, ws.y * (float) ihi), acc[r][n]);
                        }
                    }
                }
            } else {
                const float4 * sp = (const float4 *) &sW_sc1[kk][r0];
#pragma unroll
                for (int g = 0; g < NROW; g += 4) {
                    const float4  sc4 = sp[g / 4];
                    const float * scp = (const float *) &sc4;
#pragma unroll
                    for (int rr = 0; rr < 4; ++rr) {
                        const int   r  = g + rr;
                        const uint4 wl = wlo;
                        const uint4 wh = whi;
                        if (r + 1 < NROW) {
                            wlo = sW_lo[kk][r0 + r + 1];
                            whi = sW_hi[kk][r0 + r + 1];
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        const float ws = scp[rr];
#pragma unroll
                        for (int n = 0; n < IQG_TN; ++n) {
                            int idot = 0;
                            idot = ggml_cuda_dp4a((int) wl.x, xq32[n][0], idot);
                            idot = ggml_cuda_dp4a((int) wh.x, xq32[n][4], idot);
                            idot = ggml_cuda_dp4a((int) wl.y, xq32[n][1], idot);
                            idot = ggml_cuda_dp4a((int) wh.y, xq32[n][5], idot);
                            idot = ggml_cuda_dp4a((int) wl.z, xq32[n][2], idot);
                            idot = ggml_cuda_dp4a((int) wh.z, xq32[n][6], idot);
                            idot = ggml_cuda_dp4a((int) wl.w, xq32[n][3], idot);
                            idot = ggml_cuda_dp4a((int) wh.w, xq32[n][7], idot);
                            acc[r][n] = fmaf(ws * xd[n], (float) idot, acc[r][n]);
                        }
                    }
                }
            }
        }
    };

    const auto kloop = [&] __attribute__((always_inline)) (auto checked_tag) {
        const block_q8_1_mmq * x_grp = xq;
        prefetch(0, x_grp, checked_tag);
        for (uint32_t step = 0; step < total_steps; ++step) {
            store(step);
            __syncthreads();
            if (step + 1 < total_steps) {
                x_grp += n_tok;
                prefetch(step + 1, x_grp, checked_tag);
            }
            compute();
            __syncthreads();
        }
    };

    if (tok0 + IQG_BN <= n_tok) {
        kloop(std::false_type{});
    } else {
        kloop(std::true_type{});
    }

    using f32x4 = float __attribute__((ext_vector_type(4)));
    const uint32_t gbase   = row0 + (uint32_t) ty * NROW;
    const bool     full_16 = (gbase >= row_off) && (gbase + NROW <= row_off + nrows_x);
    if (full_16 && vec_ok) {
#pragma unroll
        for (int n = 0; n < IQG_TN; ++n) {
            const uint32_t tok = tok0 + (uint32_t) tx + (uint32_t) n * IQG_CW;
            if (tok < n_tok) {
                float * dst = y + (size_t) tok * dst_s1 + (gbase - row_off);
#pragma unroll
                for (int g = 0; g < NROW; g += 4) {
                    *(f32x4 *) (dst + g) = f32x4{acc[g + 0][n], acc[g + 1][n], acc[g + 2][n], acc[g + 3][n]};
                }
            }
        }
    } else {
#pragma unroll
        for (int n = 0; n < IQG_TN; ++n) {
            const uint32_t tok = tok0 + (uint32_t) tx + (uint32_t) n * IQG_CW;
            if (tok < n_tok) {
                float * dst_col = y + (size_t) tok * dst_s1;
#pragma unroll
                for (int g = 0; g < NROW; ++g) {
                    const uint32_t gr = gbase + (uint32_t) g;
                    if (gr >= row_off && gr < row_off + nrows_x) {
                        dst_col[gr - row_off] = acc[g][n];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, xq, y, nb_sb, nrows_x, row_off, n_tok, dst_s1, vec_ok);
    NO_DEVICE_CODE;
#endif // defined(GCN)
}

template <ggml_type type>
static void launch_mv_iq_type(
        const bool has_gate, const int ncols_dst, const int nwarps, const int split_k,
        const char * vx, const char * vgate, const block_q8_1 * vy, float * dst,
        block_q8_1 * q8_out, const uint32_t q8_stride_col,
        float * split_buf, uint32_t * split_cnt,
        const float * x_bias, const float * gate_bias, const ggml_glu_op glu_op, const float glu_limit,
        const int nb_total, const int nrows_x, const int row_off,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t ne12, const uint32_t nbatches,
        const uint32_t stride_channel_y, const uint32_t stride_sample_y,
        const uint32_t stride_channel_dst, const uint32_t stride_sample_dst, cudaStream_t stream) {
    const dim3 grid((row_off + nrows_x + IQT_TILE_M - 1) / IQT_TILE_M, split_k, nbatches);
#define LAUNCH_MV(NC, NW, G) \
    mul_mat_vec_iq_t64<type, NC, NW, G><<<grid, dim3(64, NW, 1), 0, stream>>>( \
        vx, G ? vgate : nullptr, vy, dst, G ? q8_out : nullptr, G ? q8_stride_col : 0u, \
        split_buf, split_cnt, x_bias, G ? gate_bias : nullptr, glu_op, glu_limit, \
        ncols_dst, nb_total, nrows_x, row_off, stride_col_y, stride_col_dst, ne12, \
        stride_channel_y, stride_sample_y, stride_channel_dst, stride_sample_dst)
#define LAUNCH_MV_W(NC, G) \
    do { \
        if (nwarps >= 8)      { LAUNCH_MV(NC, 8, G); } \
        else if (nwarps >= 4) { LAUNCH_MV(NC, 4, G); } \
        else                  { LAUNCH_MV(NC, 2, G); } \
    } while (0)
    if (has_gate) {
        if      (ncols_dst == 1) { LAUNCH_MV_W(1, true); }
        else if (ncols_dst == 2) { LAUNCH_MV_W(2, true); }
        else if (ncols_dst == 3) { LAUNCH_MV_W(3, true); }
        else if (ncols_dst == 4) { LAUNCH_MV_W(4, true); }
        else if (ncols_dst <= 6) { LAUNCH_MV_W(6, true); }
        else if (ncols_dst <= 8) { LAUNCH_MV_W(8, true); }
        else                     { LAUNCH_MV_W(16, true); }
    } else {
        if      (ncols_dst == 1) { LAUNCH_MV_W(1, false); }
        else if (ncols_dst == 2) { LAUNCH_MV_W(2, false); }
        else if (ncols_dst == 3) { LAUNCH_MV_W(3, false); }
        else if (ncols_dst == 4) { LAUNCH_MV_W(4, false); }
        else if (ncols_dst <= 6) { LAUNCH_MV_W(6, false); }
        else if (ncols_dst <= 8) { LAUNCH_MV_W(8, false); }
        else                     { LAUNCH_MV_W(16, false); }
    }
#undef LAUNCH_MV_W
#undef LAUNCH_MV
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type type>
static void launch_gemm_iq_type(
        ggml_backend_cuda_context & ctx,
        const bool use_mid, const bool has_gate,
        const char * vx, const char * vgate, const block_q8_1_mmq * xq, float * yd,
        const float * xb, const float * gb, const ggml_glu_op glu_op, const float glu_limit,
        const uint32_t nb_sb, const uint32_t nrows_x, const uint32_t row_off, const uint32_t ntiles,
        const uint32_t n_tok, const uint32_t dst_s1, cudaStream_t stream) {
    if (use_mid) {
        const uint32_t bn     = (n_tok <= 24u) ? 24u : ((n_tok <= 32u) ? 32u : ((n_tok <= 40u) ? 40u : ((n_tok <= 48u) ? 48u : ((n_tok <= 64u) ? 64u : 96u))));
        const uint32_t gm     = ntiles;
        const uint32_t gn     = (n_tok + bn - 1u) / bn;
        const uint32_t nsteps = nb_sb * 2u;
        uint32_t split_k = 1u;
        if (iq_tiles_splitk_enabled() && !has_gate && gm * gn > 0u && gm * gn <= 512u && nsteps >= 8u) {
            constexpr uint32_t R = 120u;
            const uint32_t tiles  = gm * gn;
            const uint32_t max_sk = (tiles <= 32u) ? 7u : ((tiles <= 192u) ? 3u : 2u);
            const uint32_t sk_cap = std::min(max_sk, nsteps / 4u);
            auto eff = [](const uint32_t b) -> float {
                const uint32_t waves = (b + R - 1u) / R;
                return (float) b / (float) (waves * R);
            };
            const float base_eff = eff(tiles);
            if (sk_cap >= 2u && base_eff < 0.88f) {
                float best_eff = base_eff * 1.12f;
                for (uint32_t sk = 2u; sk <= sk_cap; ++sk) {
                    const float e = eff(tiles * sk);
                    if (e > best_eff + 0.02f) {
                        best_eff = e;
                        split_k  = sk;
                    }
                }
            }
        }
        ggml_cuda_pool_alloc<float> split_tmp(ctx.pool());
        float    * split_buf = nullptr;
        uint32_t * split_cnt = nullptr;
        if (split_k > 1u) {
            split_cnt = ctx.tile_splitk_counters();
            if (split_cnt == nullptr) {
                split_k = 1u;
            } else {
                split_buf = split_tmp.alloc((size_t) gm * gn * split_k * IQGM_BM * bn);
            }
        }
        const dim3 grid(gm, split_k, gn);
        const dim3 block(64, 4, 1);
        if (bn == 24u) {
            if (has_gate) {
                mul_mat_iq_t64_gemm_mid<type, 8, 3, true><<<grid, block, 0, stream>>>(
                    vx, vgate, xq, yd, nullptr, nullptr, xb, gb, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            } else {
                mul_mat_iq_t64_gemm_mid<type, 8, 3, false><<<grid, block, 0, stream>>>(
                    vx, nullptr, xq, yd, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            }
        } else if (bn == 32u) {
            if (has_gate) {
                mul_mat_iq_t64_gemm_mid<type, 16, 2, true><<<grid, block, 0, stream>>>(
                    vx, vgate, xq, yd, nullptr, nullptr, xb, gb, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            } else {
                mul_mat_iq_t64_gemm_mid<type, 16, 2, false><<<grid, block, 0, stream>>>(
                    vx, nullptr, xq, yd, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            }
        } else if (bn == 40u) {
            if (has_gate) {
                mul_mat_iq_t64_gemm_mid<type, 8, 5, true><<<grid, block, 0, stream>>>(
                    vx, vgate, xq, yd, nullptr, nullptr, xb, gb, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            } else {
                mul_mat_iq_t64_gemm_mid<type, 8, 5, false><<<grid, block, 0, stream>>>(
                    vx, nullptr, xq, yd, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            }
        } else if (bn == 48u) {
            if (has_gate) {
                mul_mat_iq_t64_gemm_mid<type, 16, 3, true><<<grid, block, 0, stream>>>(
                    vx, vgate, xq, yd, nullptr, nullptr, xb, gb, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            } else {
                mul_mat_iq_t64_gemm_mid<type, 16, 3, false><<<grid, block, 0, stream>>>(
                    vx, nullptr, xq, yd, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            }
        } else if (bn == 64u) {
            if (has_gate) {
                mul_mat_iq_t64_gemm_mid<type, 16, 4, true><<<grid, block, 0, stream>>>(
                    vx, vgate, xq, yd, nullptr, nullptr, xb, gb, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            } else {
                mul_mat_iq_t64_gemm_mid<type, 16, 4, false><<<grid, block, 0, stream>>>(
                    vx, nullptr, xq, yd, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            }
        } else {
            mul_mat_iq_t64_gemm_mid<type, 32, 3, false><<<grid, block, 0, stream>>>(
                vx, nullptr, xq, yd, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
        }
    } else {
        const bool     vec_ok = (row_off % 4 == 0) && (dst_s1 % 4 == 0) && (((uintptr_t) yd & 15) == 0);
        const uint32_t gm     = ntiles;
        const uint32_t gn     = (n_tok + IQG_BN - 1) / IQG_BN;
        const dim3     grid(gm, gn, 1);
        const dim3     block(IQG_CW, IQG_NRL, 1);
        mul_mat_iq_t64_gemm128<type><<<grid, block, 0, stream>>>(vx, xq, yd, nb_sb, nrows_x, row_off, n_tok, dst_s1, vec_ok);
    }
    CUDA_CHECK(cudaGetLastError());
}

#endif // defined(GGML_USE_HIP)

bool ggml_cuda_iq_tiles_eligible(const ggml_tensor * tensor, const int device) {
#if defined(GGML_USE_HIP)
    const int mode = iq_tiles_mode();
    if (mode == 0 || !iq_is_supported_type(tensor->type) ||
            tensor->view_src != nullptr || !ggml_is_contiguous(tensor) ||
            tensor->ne[0] % QK_K != 0 || tensor->ne[1] % IQT_TILE_M != 0 || tensor->ne[1] < IQT_TILE_M ||
            tensor->ne[2] != 1 || tensor->ne[3] != 1 || (uintptr_t) tensor->data % 16 != 0 ||
            tensor->buffer == nullptr || !GGML_CUDA_CC_IS_GCN(ggml_cuda_info().devices[device].cc)) {
        return false;
    }
    const ggml_backend_buffer_usage usage = ggml_backend_buffer_get_usage(tensor->buffer);
    if (mode == 2) {
        return usage != GGML_BACKEND_BUFFER_USAGE_COMPUTE && strncmp(tensor->name, "cache_", 6) != 0;
    }
    const size_t nlen = strlen(tensor->name);
    return usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && nlen > 7 && strcmp(tensor->name + nlen - 7, ".weight") == 0;
#else
    GGML_UNUSED_VARS(tensor, device);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_iq_tiles_claims(const ggml_tensor * tensor) {
#if defined(GGML_USE_HIP)
    const int mode = iq_tiles_mode();
    if (mode == 0 || !iq_is_supported_type(tensor->type) ||
            tensor->view_src != nullptr || !ggml_is_contiguous(tensor) ||
            tensor->ne[0] % QK_K != 0 || tensor->ne[1] % IQT_TILE_M != 0 || tensor->ne[1] < IQT_TILE_M ||
            tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        return false;
    }
    if (mode == 2) {
        return strncmp(tensor->name, "cache_", 6) != 0;
    }
    const size_t nlen = strlen(tensor->name);
    return nlen > 7 && strcmp(tensor->name + nlen - 7, ".weight") == 0;
#else
    GGML_UNUSED(tensor);
    return false;
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_iq_tiles_repack(const ggml_tensor * tensor, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    const int    nb         = (int) (tensor->ne[0] / QK_K);
    const int    n_slabs    = (int) (tensor->ne[1] / IQT_TILE_M);
    const size_t bs         = iq_block_size(tensor->type);
    const size_t slab_bytes = (size_t) IQT_TILE_M * nb * bs;
    const int    chunk      = std::max(1, std::min(n_slabs, (int) ((16u << 20) / slab_bytes)));
    char       * tmp        = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &tmp, (size_t) chunk * slab_bytes));
    char       * base       = (char *) tensor->data;
    for (int s0 = 0; s0 < n_slabs; s0 += chunk) {
        const int ns = std::min(chunk, n_slabs - s0);
        char * p = base + (size_t) s0 * slab_bytes;
        iq_tiles_convert_cuda(tensor->type, p, tmp, nb, ns, true, stream);
        CUDA_CHECK(cudaMemcpyAsync(p, tmp, (size_t) ns * slab_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));

    std::lock_guard<std::mutex> lock(iq_tiles_mutex);
    const char * lo = (const char *) tensor->data;
    iq_tiles_ranges[lo] = { lo, lo + ggml_nbytes(tensor), tensor->type, tensor->ne[0], tensor->ne[1] };
    iq_tiles_count = (int) iq_tiles_ranges.size();
    ggml_cuda_planes_bump_epoch();
#else
    GGML_UNUSED_VARS(tensor, stream);
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_iq_tiles_unrepack(const void * ptr, const int device, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    if (iq_tiles_count.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(iq_tiles_mutex);
    auto it = iq_tiles_ranges.upper_bound((const char *) ptr);
    if (it == iq_tiles_ranges.begin()) {
        return false;
    }
    --it;
    if ((const char *) ptr >= it->second.hi) {
        return false;
    }
    const iq_tiles_range r = it->second;
    const int    nb         = (int) (r.ne0 / QK_K);
    const int    n_slabs    = (int) (r.ne1 / IQT_TILE_M);
    const size_t bs         = iq_block_size(r.type);
    const size_t slab_bytes = (size_t) IQT_TILE_M * nb * bs;
    int          chunk      = std::max(1, std::min(n_slabs, (int) ((16u << 20) / slab_bytes)));
    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaDeviceSynchronize());
    char * tmp = nullptr;
    cudaError_t err = cudaMalloc((void **) &tmp, (size_t) chunk * slab_bytes);
    if (err != cudaSuccess && chunk > 1) {
        (void) cudaGetLastError();
        chunk = 1;
        err = cudaMalloc((void **) &tmp, slab_bytes);
    }
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    char * base = (char *) r.lo;
    for (int s0 = 0; s0 < n_slabs; s0 += chunk) {
        const int ns = std::min(chunk, n_slabs - s0);
        char * p = base + (size_t) s0 * slab_bytes;
        iq_tiles_convert_cuda(r.type, p, tmp, nb, ns, false, stream);
        CUDA_CHECK(cudaMemcpyAsync(p, tmp, (size_t) ns * slab_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));
    iq_tiles_ranges.erase(it);
    iq_tiles_count = (int) iq_tiles_ranges.size();
    ggml_cuda_planes_bump_epoch();
    return true;
#else
    GGML_UNUSED_VARS(ptr, device, stream);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_iq_tiles_get(const ggml_tensor * tensor, void * data, const size_t offset, const size_t size, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    iq_tiles_range r;
    if (!iq_tiles_find(tensor->data, r)) {
        return false;
    }
    iq_tiles_rw(r, (char *) tensor->data + offset, data, size, false, stream);
    return true;
#else
    GGML_UNUSED_VARS(tensor, data, offset, size, stream);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_iq_tiles_set(const ggml_tensor * tensor, const void * data, const size_t offset, const size_t size, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    iq_tiles_range r;
    if (!iq_tiles_find(tensor->data, r) || (tensor->view_src == nullptr && offset == 0 && size == ggml_nbytes(tensor))) {
        return false;
    }
    iq_tiles_rw(r, (char *) tensor->data + offset, const_cast<void *>(data), size, true, stream);
    return true;
#else
    GGML_UNUSED_VARS(tensor, data, offset, size, stream);
    return false;
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_iq_tiles_forget(const void * base, const size_t size) {
#if defined(GGML_USE_HIP)
    if (iq_tiles_count.load(std::memory_order_relaxed) == 0 || size == 0) {
        return;
    }
    const char * lo = (const char *) base;
    const char * hi = lo + size;
    bool removed = false;
    {
        std::lock_guard<std::mutex> lock(iq_tiles_mutex);
        auto it = iq_tiles_ranges.lower_bound(lo);
        if (it != iq_tiles_ranges.begin()) {
            --it;
        }
        while (it != iq_tiles_ranges.end() && it->second.lo < hi) {
            if (it->second.hi > lo) {
                it = iq_tiles_ranges.erase(it);
                removed = true;
            } else {
                ++it;
            }
        }
        iq_tiles_count = (int) iq_tiles_ranges.size();
    }
    if (removed) {
        ggml_cuda_planes_bump_epoch();
    }
#else
    GGML_UNUSED_VARS(base, size);
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_iq_tiles(const ggml_tensor * tensor) {
#if defined(GGML_USE_HIP)
    iq_tiles_range r;
    return tensor != nullptr && iq_is_supported_type(tensor->type) && iq_tiles_find(tensor->data, r);
#else
    GGML_UNUSED(tensor);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_iq_tiles_direct(const ggml_tensor * tensor) {
#if defined(GGML_USE_HIP)
    const char * slab_base = nullptr;
    uint32_t     row_off   = 0;
    return iq_tiles_view(tensor, slab_base, row_off);
#else
    GGML_UNUSED(tensor);
    return false;
#endif // defined(GGML_USE_HIP)
}

size_t ggml_cuda_iq_tiles_nbytes(const ggml_tensor * tensor) {
#if defined(GGML_USE_HIP)
    iq_tiles_range r;
    if (!iq_tiles_find(tensor->data, r)) {
        return ggml_nbytes(tensor);
    }
    const size_t bs         = iq_block_size(r.type);
    const size_t slab_bytes = (size_t) IQT_TILE_M * (size_t) (r.ne0 / QK_K) * bs;
    const size_t off        = (size_t) ((const char *) tensor->data - r.lo);
    const size_t s0         = off / slab_bytes;
    const size_t s1         = (off + ggml_nbytes(tensor) + slab_bytes - 1) / slab_bytes;
    return (s1 - s0) * slab_bytes;
#else
    return ggml_nbytes(tensor);
#endif // defined(GGML_USE_HIP)
}

char * ggml_cuda_iq_tiles_unpack(const ggml_tensor * tensor, char * dst, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    iq_tiles_range r;
    GGML_ASSERT(iq_tiles_find(tensor->data, r));
    const int    nb         = (int) (r.ne0 / QK_K);
    const size_t bs         = iq_block_size(r.type);
    const size_t slab_bytes = (size_t) IQT_TILE_M * nb * bs;
    const size_t off        = (size_t) ((const char *) tensor->data - r.lo);
    const size_t s0         = off / slab_bytes;
    const size_t s1         = (off + ggml_nbytes(tensor) + slab_bytes - 1) / slab_bytes;
    iq_tiles_convert_cuda(r.type, r.lo + s0 * slab_bytes, dst, nb, (int) (s1 - s0), false, stream);
    return dst + (off - s0 * slab_bytes);
#else
    GGML_UNUSED_VARS(tensor, dst, stream);
    return nullptr;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_iq_tiles_can_fuse_gate(const ggml_tensor * up, const ggml_tensor * gate, const int64_t ncols_dst) {
#if defined(GGML_USE_HIP)
    const char * up_base = nullptr;
    const char * gt_base = nullptr;
    uint32_t     up_off  = 0;
    uint32_t     gt_off  = 0;
    if (!up || !gate || up->type != gate->type || !ggml_are_same_shape(up, gate) || !ggml_are_same_stride(up, gate) ||
            up->ne[1] % IQT_TILE_M != 0 ||
            !iq_tiles_view(up, up_base, up_off) || !iq_tiles_view(gate, gt_base, gt_off) ||
            up_off != 0 || gt_off != 0 || ncols_dst < 1) {
        return false;
    }
    if (ncols_dst <= IQT_MAX_MV) {
        return true;
    }
    return ncols_dst <= 64 && ncols_dst < iq_tiles_gemm128_min();
#else
    GGML_UNUSED_VARS(up, gate, ncols_dst);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_iq_tiles_uses_mv(const ggml_tensor * src0, const int64_t ncols_dst) {
#if defined(GGML_USE_HIP)
    return src0 && ggml_cuda_iq_tiles_direct(src0) && ncols_dst >= 1 && ncols_dst <= IQT_MAX_MV;
#else
    GGML_UNUSED_VARS(src0, ncols_dst);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_iq_tiles_can_run(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_cuda_mm_fusion_args_host * fusion) {
#if defined(GGML_USE_HIP)
    const char * slab_base = nullptr;
    uint32_t     row_off   = 0;
    if (!src0 || !src1 || src1->type != GGML_TYPE_F32 || !iq_tiles_view(src0, slab_base, row_off) || src1->ne[1] < 1) {
        return false;
    }
    if (fusion && (fusion->x_scale || fusion->gate_scale || fusion->shared_up || fusion->shared_gate)) {
        return false;
    }
    const bool has_gate = fusion && fusion->gate != nullptr;
    if (has_gate) {
        const char * gt_base = nullptr;
        uint32_t     gt_off  = 0;
        if (src0->ne[1] % IQT_TILE_M != 0 || row_off != 0 || fusion->gate->type != src0->type ||
                !iq_tiles_view(fusion->gate, gt_base, gt_off) || gt_off != 0) {
            return false;
        }
    }
    if (src1->ne[1] <= IQT_MAX_MV) {
        return true;
    }
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || !ggml_is_contiguous(src1)) {
        return false;
    }
    if (src1->ne[1] < iq_tiles_gemm128_min()) {
        return !has_gate || src1->ne[1] <= 64;
    }
    if (has_gate) {
        return false;
    }
    return !fusion || (!fusion->x_bias && !fusion->gate_bias);
#else
    GGML_UNUSED_VARS(src0, src1, fusion);
    return false;
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_mul_mat_iq_tiles(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
#if defined(GGML_USE_HIP)
    GGML_TENSOR_BINARY_OP_LOCALS;
    cudaStream_t stream = ctx.stream();

    const bool has_gate = fusion && fusion->gate != nullptr;
    const bool use_mv   = ne11 <= IQT_MAX_MV;
    const bool use_mid  = !use_mv && ne11 < iq_tiles_gemm128_min();

    const char * vx      = nullptr;
    uint32_t     row_off = 0;
    const char * vgate   = nullptr;
    uint32_t     gt_off  = 0;

    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(iq_tiles_view(src0, vx, row_off));
    GGML_ASSERT(!has_gate || (iq_tiles_view(fusion->gate, vgate, gt_off) && row_off == 0 && gt_off == 0));

    const size_t  ts_src1 = ggml_type_size(src1->type);
    const size_t  ts_dst  = ggml_type_size(dst->type);
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s1  = dst->nb[1] / ts_dst;
    const int64_t s2  = dst->nb[2] / ts_dst;
    const int64_t s3  = dst->nb[3] / ts_dst;
    const int     nb  = (int) (ne00 / QK_K);
    const int     ntiles = (int) (((int64_t) row_off + ne01 + IQT_TILE_M - 1) / IQT_TILE_M);

    const float * xb    = (fusion && fusion->x_bias) ? (const float *) fusion->x_bias->data : nullptr;
    const float * gb    = (has_gate && fusion->gate_bias) ? (const float *) fusion->gate_bias->data : nullptr;
    const ggml_glu_op glu_op    = fusion ? fusion->glu_op : GGML_GLU_OP_SWIGLU;
    const float       glu_limit = fusion ? fusion->glu_limit : 0.0f;

    if (use_mv) {
        const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
        const int64_t nbatches    = ne12 * ne13;
        const size_t  nbytes_y    = (size_t) ne13 * ne12 * ne11 * (ne10_padded / QK8_1) * sizeof(block_q8_1);

        ggml_cuda_pool_alloc<char> y_tmp(ctx.pool());
        char * y_q8 = ggml_cuda_q8_1_cache_find(ctx, src1, 0, nbytes_y, nbytes_y);
        if (y_q8 == nullptr) {
            y_q8 = ggml_cuda_q8_1_cache_new(ctx, src1, 0, nbytes_y, nbytes_y);
            if (y_q8 == nullptr) {
                y_q8 = y_tmp.alloc(nbytes_y);
            }
            quantize_row_q8_1_cuda(src1->data, GGML_TYPE_F32, y_q8, ne10, s11, s12, s13,
                ne10_padded, ne11, ne12, ne13, stream);
        }
        const uint32_t stride_col_y = (uint32_t) (ne10_padded / QK8_1);
        const uint32_t stride_ch_y  = (uint32_t) (ne11 * stride_col_y);
        const uint32_t stride_sp_y  = (uint32_t) (ne12 * stride_ch_y);

        const int lds_min = iq_tiles_lds_mv_min();
        const int lds_nc  = (ne11 <= 8) ? 8 : ((ne11 <= 12) ? 12 : 16);
        const bool use_lds_mv = iq_tiles_lds_mv_enabled() && nbatches == 1 && ne11 >= lds_min && ne11 <= IQT_MAX_MV &&
            (has_gate || ntiles >= 2);
        if (use_lds_mv) {
            const uint32_t gm = has_gate ? (uint32_t) ntiles : (uint32_t) ((ntiles + 1) / 2);
            const uint32_t gn = (uint32_t) ((ne11 + lds_nc - 1) / lds_nc);
            uint32_t split_k = 1u;
            if (iq_tiles_splitk_enabled() && !has_gate && gm * gn <= (uint32_t) ggml_backend_cuda_context::TILE_SPLITK_MAX_SLOTS && nb >= 4) {
                if (gm * gn <= 16u) {
                    split_k = min((uint32_t) nb, 8u);
                } else if (gm * gn <= 80u) {
                    split_k = min((uint32_t) nb, 3u);
                } else if (gm * gn <= 96u) {
                    split_k = min((uint32_t) nb, 2u);
                }
            }
            ggml_cuda_pool_alloc<float> split_tmp(ctx.pool());
            float    * split_buf = nullptr;
            uint32_t * split_cnt = nullptr;
            if (split_k > 1u) {
                split_cnt = ctx.tile_splitk_counters();
                if (split_cnt == nullptr) {
                    split_k = 1u;
                } else {
                    split_buf = split_tmp.alloc((size_t) split_k * (size_t) ne11 * (size_t) ne01);
                }
            }
            block_q8_1 * q8_out = nullptr;
            uint32_t     q8_stride_col = 0;
                // q8_1 emission of the GLU output is not ported (GGML_CUDA_*_TILES_GATE_Q8 has no effect)
            const dim3 grid(gm, split_k, gn);
            const dim3 block(64, 4, 1);
            auto launch_iq_lds = [&](auto type_tag) {
                constexpr ggml_type T = decltype(type_tag)::value;
                if (lds_nc == 8) {
                    if (has_gate) {
                        mul_mat_iq_t64_lds_mv<T, 8, true><<<grid, block, 0, stream>>>(
                            vx, vgate, (const block_q8_1 *) y_q8, (float *) dst->data,
                            q8_out, q8_stride_col, split_buf, split_cnt, xb, gb, glu_op, glu_limit,
                            (uint32_t) ne11, (uint32_t) nb, (uint32_t) ne01, row_off, (uint32_t) ntiles, stride_col_y, (uint32_t) s1);
                    } else {
                        mul_mat_iq_t64_lds_mv<T, 8, false><<<grid, block, 0, stream>>>(
                            vx, nullptr, (const block_q8_1 *) y_q8, (float *) dst->data,
                            nullptr, 0, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit,
                            (uint32_t) ne11, (uint32_t) nb, (uint32_t) ne01, row_off, (uint32_t) ntiles, stride_col_y, (uint32_t) s1);
                    }
                } else if (lds_nc == 12) {
                    if (has_gate) {
                        mul_mat_iq_t64_lds_mv<T, 12, true><<<grid, block, 0, stream>>>(
                            vx, vgate, (const block_q8_1 *) y_q8, (float *) dst->data,
                            q8_out, q8_stride_col, split_buf, split_cnt, xb, gb, glu_op, glu_limit,
                            (uint32_t) ne11, (uint32_t) nb, (uint32_t) ne01, row_off, (uint32_t) ntiles, stride_col_y, (uint32_t) s1);
                    } else {
                        mul_mat_iq_t64_lds_mv<T, 12, false><<<grid, block, 0, stream>>>(
                            vx, nullptr, (const block_q8_1 *) y_q8, (float *) dst->data,
                            nullptr, 0, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit,
                            (uint32_t) ne11, (uint32_t) nb, (uint32_t) ne01, row_off, (uint32_t) ntiles, stride_col_y, (uint32_t) s1);
                    }
                } else {
                    if (has_gate) {
                        mul_mat_iq_t64_lds_mv<T, 16, true><<<grid, block, 0, stream>>>(
                            vx, vgate, (const block_q8_1 *) y_q8, (float *) dst->data,
                            q8_out, q8_stride_col, split_buf, split_cnt, xb, gb, glu_op, glu_limit,
                            (uint32_t) ne11, (uint32_t) nb, (uint32_t) ne01, row_off, (uint32_t) ntiles, stride_col_y, (uint32_t) s1);
                    } else {
                        mul_mat_iq_t64_lds_mv<T, 16, false><<<grid, block, 0, stream>>>(
                            vx, nullptr, (const block_q8_1 *) y_q8, (float *) dst->data,
                            nullptr, 0, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit,
                            (uint32_t) ne11, (uint32_t) nb, (uint32_t) ne01, row_off, (uint32_t) ntiles, stride_col_y, (uint32_t) s1);
                    }
                }
            };
            switch (src0->type) {
                case GGML_TYPE_IQ1_S:   launch_iq_lds(std::integral_constant<ggml_type, GGML_TYPE_IQ1_S>{});   break;
                case GGML_TYPE_IQ1_M:   launch_iq_lds(std::integral_constant<ggml_type, GGML_TYPE_IQ1_M>{});   break;
                case GGML_TYPE_IQ2_XXS: launch_iq_lds(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); break;
                case GGML_TYPE_IQ2_XS:  launch_iq_lds(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});  break;
                case GGML_TYPE_IQ2_S:   launch_iq_lds(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});   break;
                case GGML_TYPE_IQ3_XXS: launch_iq_lds(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); break;
                case GGML_TYPE_IQ3_S:   launch_iq_lds(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   break;
                case GGML_TYPE_IQ4_XS:  launch_iq_lds(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});  break;
                default: GGML_ABORT("unsupported IQ tile type");
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        int split_k = 1;
        if (iq_tiles_splitk_enabled() && !has_gate && nbatches == 1 && ntiles <= ggml_backend_cuda_context::TILE_SPLITK_MAX_SLOTS) {
            if (ntiles <= 32 && nb >= 16) {
                split_k = 4;
            } else if (ntiles <= 96 && nb >= 16) {
                split_k = (ntiles == 80) ? 3 : 2;
            }
        }
        int nwarps = 4;
        const int kb_per_split = (nb + split_k - 1) / split_k;
        if (ntiles * split_k * nbatches <= 120 && kb_per_split >= 16) {
            nwarps = 8;
        }
        if (kb_per_split < nwarps && nwarps > 2) {
            nwarps = 2;
        }

        ggml_cuda_pool_alloc<float> split_tmp(ctx.pool());
        float    * split_buf = nullptr;
        uint32_t * split_cnt = nullptr;
        if (split_k > 1) {
            split_cnt = ctx.tile_splitk_counters();
            if (split_cnt == nullptr) {
                split_k = 1;
            } else {
                split_buf = split_tmp.alloc((size_t) split_k * nbatches * ne11 * ne01);
            }
        }

        block_q8_1 * q8_out = nullptr;
        uint32_t     q8_stride_col = 0;
        // q8_1 emission of the GLU output is not ported (GGML_CUDA_*_TILES_GATE_Q8 has no effect)

#define DISPATCH_MV(T) \
        launch_mv_iq_type<T>(has_gate, (int) ne11, nwarps, split_k, vx, vgate, (const block_q8_1 *) y_q8, \
            (float *) dst->data, q8_out, q8_stride_col, split_buf, split_cnt, xb, gb, glu_op, glu_limit, nb, (int) ne01, (int) row_off, \
            stride_col_y, (uint32_t) s1, (uint32_t) ne12, (uint32_t) nbatches, stride_ch_y, stride_sp_y, (uint32_t) s2, (uint32_t) s3, stream)
        switch (src0->type) {
            case GGML_TYPE_IQ1_S:   DISPATCH_MV(GGML_TYPE_IQ1_S);   break;
            case GGML_TYPE_IQ1_M:   DISPATCH_MV(GGML_TYPE_IQ1_M);   break;
            case GGML_TYPE_IQ2_XXS: DISPATCH_MV(GGML_TYPE_IQ2_XXS); break;
            case GGML_TYPE_IQ2_XS:  DISPATCH_MV(GGML_TYPE_IQ2_XS);  break;
            case GGML_TYPE_IQ2_S:   DISPATCH_MV(GGML_TYPE_IQ2_S);   break;
            case GGML_TYPE_IQ3_XXS: DISPATCH_MV(GGML_TYPE_IQ3_XXS); break;
            case GGML_TYPE_IQ3_S:   DISPATCH_MV(GGML_TYPE_IQ3_S);   break;
            default:                DISPATCH_MV(GGML_TYPE_IQ4_XS);  break;
        }
#undef DISPATCH_MV
        return;
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  nbytes_data = (size_t) ne11 * (ne10_padded / QK8_1_MMQ) * sizeof(block_q8_1_mmq);
    const size_t  padding_max = GGML_PAD(128 * sizeof(block_q8_1_mmq), 1024 * sizeof(int));
    const int     layout      = 1 + mmq_get_q8_1_ds_layout(GGML_TYPE_Q4_K);

    ggml_cuda_pool_alloc<char> y_tmp(ctx.pool());
    char * y_q8 = ggml_cuda_q8_1_cache_find(ctx, src1, layout, nbytes_data, nbytes_data);
    if (y_q8 == nullptr) {
        y_q8 = ggml_cuda_q8_1_cache_new(ctx, src1, layout, nbytes_data, nbytes_data + padding_max);
        if (y_q8 == nullptr) {
            y_q8 = y_tmp.alloc(nbytes_data);
        }
        // Use DS4 layout so all IQ types share one cached activation buffer across tile families.
        quantize_mmq_q8_1_cuda(src1->data, GGML_TYPE_F32, nullptr, y_q8, GGML_TYPE_Q4_K, ne10, s11, s12, s13,
            ne10_padded, ne11, 1, 1, stream);
    }

#define DISPATCH_GEMM(T) \
    launch_gemm_iq_type<T>(ctx, use_mid, has_gate, vx, vgate, (const block_q8_1_mmq *) y_q8, \
        (float *) dst->data, xb, gb, glu_op, glu_limit, (uint32_t) nb, (uint32_t) ne01, row_off, (uint32_t) ntiles, (uint32_t) ne11, (uint32_t) s1, stream)
    switch (src0->type) {
        case GGML_TYPE_IQ1_S:   DISPATCH_GEMM(GGML_TYPE_IQ1_S);   break;
        case GGML_TYPE_IQ1_M:   DISPATCH_GEMM(GGML_TYPE_IQ1_M);   break;
        case GGML_TYPE_IQ2_XXS: DISPATCH_GEMM(GGML_TYPE_IQ2_XXS); break;
        case GGML_TYPE_IQ2_XS:  DISPATCH_GEMM(GGML_TYPE_IQ2_XS);  break;
        case GGML_TYPE_IQ2_S:   DISPATCH_GEMM(GGML_TYPE_IQ2_S);   break;
        case GGML_TYPE_IQ3_XXS: DISPATCH_GEMM(GGML_TYPE_IQ3_XXS); break;
        case GGML_TYPE_IQ3_S:   DISPATCH_GEMM(GGML_TYPE_IQ3_S);   break;
        default:                DISPATCH_GEMM(GGML_TYPE_IQ4_XS);  break;
    }
#undef DISPATCH_GEMM
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst, fusion);
    GGML_ABORT("IQ tiles need HIP");
#endif // defined(GGML_USE_HIP)
}
