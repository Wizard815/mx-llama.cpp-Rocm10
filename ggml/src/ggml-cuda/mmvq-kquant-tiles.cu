#include "mmvq-kquant-tiles.cuh"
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
#include <type_traits>

#if defined(GGML_USE_HIP)
// sc and m of sub-blocks 2j, 2j+1 as 4 bytes from the 16-byte block header (dm, scales), see get_scale_min_k4.
static __device__ __forceinline__ uint32_t vec_dot_q4_K_q5_K_hdr_scales(const int4 & hdr, const int j) {
    const uint32_t sel = 0x05040100 + 0x02020202*(j & 1);
    const bool     hi  = j >= 2;
    const uint32_t m6  = hi ? 0x30303030 : 0x3F3F3F3F;
    const uint32_t q6  = ggml_hip_perm(hdr.z, hdr.y, sel) >> (hi ? 2 : 0);
    const uint32_t q4  = ggml_hip_perm((uint32_t) hdr.w >> 4, hdr.w, sel) & 0x0F0F0F0F;
    return (q6 & m6) | (q4 & ~m6);
}
#endif // defined(GGML_USE_HIP)

// 64-row K-superblock slabs align wave64 loads to 128-byte cache lines.
#define KT_TILE_M 64
#define KT_MAX_MV 16

#if defined(GGML_USE_HIP)

static int kq_tiles_env_int(const char * name, const int def) {
    const char * s = getenv(name);
    return s ? atoi(s) : def;
}

static int kq_tiles_mode() {
    static const int mode = kq_tiles_env_int("GGML_CUDA_KQUANT_TILES", 1);
    return mode;
}

[[maybe_unused]] static bool kq_tiles_gate_q8_enabled() {
    static const bool enabled = kq_tiles_env_int("GGML_CUDA_KQUANT_TILES_GATE_Q8", 1) != 0;
    return enabled;
}

static bool kq_tiles_splitk_enabled() {
    static const bool enabled = kq_tiles_env_int("GGML_CUDA_KQUANT_TILES_SPLITK", 1) != 0;
    return enabled;
}

static bool kq_tiles_lds_mv_enabled() {
    static const bool enabled = kq_tiles_env_int("GGML_CUDA_TILE_LDS_MV", 1) != 0;
    return enabled;
}

static int kq_tiles_lds_mv_min() {
    static const int v = kq_tiles_env_int("GGML_CUDA_TILE_LDS_MV_MIN", 9);
    return v;
}

static bool kq_tiles_single_pass_enabled() {
    static const bool enabled = kq_tiles_env_int("GGML_CUDA_TILE_SINGLE_PASS", 1) != 0;
    return enabled;
}

static int kq_tiles_gemm128_min() {
    static const int v = kq_tiles_env_int("GGML_CUDA_KQUANT_TILES_GEMM128_MIN", 97);
    return v;
}

static bool kq_is_supported_type(const ggml_type t) {
    return t == GGML_TYPE_Q2_K || t == GGML_TYPE_Q3_K || t == GGML_TYPE_Q4_K ||
           t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K;
}

static size_t kq_block_size(const ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q2_K: return sizeof(block_q2_K);
        case GGML_TYPE_Q3_K: return sizeof(block_q3_K);
        case GGML_TYPE_Q4_K: return sizeof(block_q4_K);
        case GGML_TYPE_Q5_K: return sizeof(block_q5_K);
        case GGML_TYPE_Q6_K: return sizeof(block_q6_K);
        default: GGML_ABORT("unsupported kquant tile type");
    }
}

struct kq_tiles_range {
    const char * lo;
    const char * hi;
    ggml_type    type;
    int64_t      ne0;
    int64_t      ne1;
};

static std::mutex                             kq_tiles_mutex;
static std::map<const char *, kq_tiles_range> kq_tiles_ranges;
static std::atomic<int>                       kq_tiles_count{0};

static bool kq_tiles_find(const void * ptr, kq_tiles_range & out) {
    if (kq_tiles_count.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(kq_tiles_mutex);
    auto it = kq_tiles_ranges.upper_bound((const char *) ptr);
    if (it == kq_tiles_ranges.begin()) {
        return false;
    }
    --it;
    if ((const char *) ptr >= it->second.hi) {
        return false;
    }
    out = it->second;
    return true;
}

static bool kq_tiles_view(const ggml_tensor * tensor, const char * & slab_base, uint32_t & row_off) {
    kq_tiles_range r;
    if (!kq_is_supported_type(tensor->type) || !kq_tiles_find(tensor->data, r)) {
        return false;
    }
    if (tensor->type != r.type || tensor->ne[0] != r.ne0 || tensor->ne[1] < 1 ||
            tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        return false;
    }
    const size_t row_bytes  = ggml_row_size(r.type, r.ne0);
    const size_t slab_bytes = KT_TILE_M * row_bytes;
    const size_t rel        = (const char *) tensor->data - r.lo;
    if (tensor->nb[1] != row_bytes || rel % row_bytes != 0) {
        return false;
    }
    const size_t start_row  = rel / row_bytes;
    const size_t first_slab = start_row / KT_TILE_M;
    const size_t last_slab  = (start_row + (size_t) tensor->ne[1] + KT_TILE_M - 1) / KT_TILE_M;
    if (r.lo + last_slab * slab_bytes > r.hi) {
        return false;
    }
    slab_base = r.lo + first_slab * slab_bytes;
    row_off   = (uint32_t) (start_row % KT_TILE_M);
    return true;
}

static __device__ __forceinline__ uint32_t kq_load_u32_unaligned(const uint8_t * p) {
    return (uint32_t) get_int_b2(p, 0);
}

static __device__ __forceinline__ void kq_store_u32_b2(uint8_t * p, const uint32_t v) {
    uint16_t * p16 = (uint16_t *) p;
    p16[0] = (uint16_t) (v & 0xFFFFu);
    p16[1] = (uint16_t) (v >> 16);
}

static __device__ __forceinline__ uint32_t kq_q6_sign_extend(const uint32_t q6) {
    // Branchless sign-extension avoids cross-byte borrow across packed int8 lanes.
    const uint32_t t = q6 ^ 0x20202020u;
    return t | ((t & 0x20202020u) * 6u);
}

static __device__ __forceinline__ uint32_t kq_q3_sign_extend(const uint32_t q3) {
    const uint32_t t = q3 ^ 0x04040404u;
    return t | ((t & 0x04040404u) * 62u);
}

static __device__ __forceinline__ int4 kq_q3_unpack_scales(const uint32_t s0, const uint32_t s1, const uint32_t s2) {
    constexpr uint32_t km1 = 0x03030303u;
    constexpr uint32_t km2 = 0x0F0F0F0Fu;
    const uint32_t u0 = (s0 & km2) | (((s2 >> 0) & km1) << 4);
    const uint32_t u1 = (s1 & km2) | (((s2 >> 2) & km1) << 4);
    const uint32_t u2 = ((s0 >> 4) & km2) | (((s2 >> 4) & km1) << 4);
    const uint32_t u3 = ((s1 >> 4) & km2) | (((s2 >> 6) & km1) << 4);
    return make_int4(
        (int) kq_q6_sign_extend(u0), (int) kq_q6_sign_extend(u1),
        (int) kq_q6_sign_extend(u2), (int) kq_q6_sign_extend(u3));
}

static __device__ __forceinline__ float kq_apply_glu(const float u, const float g, const ggml_glu_op glu_op, const float glu_limit) {
    switch (glu_op) {
        case GGML_GLU_OP_SWIGLU:       return u * ggml_cuda_op_silu_single(g);
        case GGML_GLU_OP_GEGLU:        return u * ggml_cuda_op_gelu_single(g);
        case GGML_GLU_OP_SWIGLU_OAI:   return ggml_cuda_op_swiglu_oai_single(g, u);
        case GGML_GLU_OP_SWIGLU_CLAMP: return ggml_cuda_op_swiglu_clamp_single(g, u, glu_limit);
        default:                       return u * g;
    }
}

template <ggml_type type>
static constexpr size_t kq_bs_const() {
    if constexpr (type == GGML_TYPE_Q2_K) { return sizeof(block_q2_K); }
    if constexpr (type == GGML_TYPE_Q3_K) { return sizeof(block_q3_K); }
    if constexpr (type == GGML_TYPE_Q4_K) { return sizeof(block_q4_K); }
    if constexpr (type == GGML_TYPE_Q5_K) { return sizeof(block_q5_K); }
    return sizeof(block_q6_K);
}

template <ggml_type type, bool to_tiles>
static __global__ void kq_tiles_convert(const char * __restrict__ src, char * __restrict__ dst, const int nb, const int n_slabs) {
    constexpr size_t bs         = kq_bs_const<type>();
    constexpr size_t blk_bytes  = KT_TILE_M * bs;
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
        if constexpr (type == GGML_TYPE_Q2_K) {
            const block_q2_K * b = (const block_q2_K *) bx;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t * qp = b->qs + i * 16;
                ((uint4 *) (tb + (size_t) i * 1024))[r] = make_uint4(
                    kq_load_u32_unaligned(qp + 0), kq_load_u32_unaligned(qp + 4),
                    kq_load_u32_unaligned(qp + 8), kq_load_u32_unaligned(qp + 12));
            }
            ((uint4 *) (tb + 4096))[r] = make_uint4(
                kq_load_u32_unaligned(b->scales + 0), kq_load_u32_unaligned(b->scales + 4),
                kq_load_u32_unaligned(b->scales + 8), kq_load_u32_unaligned(b->scales + 12));
            uint32_t dm_bits;
            memcpy(&dm_bits, &b->dm, sizeof(dm_bits));
            ((uint32_t *) (tb + 5120))[r] = dm_bits;
        } else if constexpr (type == GGML_TYPE_Q3_K) {
            const block_q3_K * b = (const block_q3_K *) bx;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t * qp = b->qs + i * 16;
                ((uint4 *) (tb + (size_t) i * 1024))[r] = make_uint4(
                    kq_load_u32_unaligned(qp + 0), kq_load_u32_unaligned(qp + 4),
                    kq_load_u32_unaligned(qp + 8), kq_load_u32_unaligned(qp + 12));
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint8_t * hp = b->hmask + i * 16;
                ((uint4 *) (tb + 4096 + (size_t) i * 1024))[r] = make_uint4(
                    kq_load_u32_unaligned(hp + 0), kq_load_u32_unaligned(hp + 4),
                    kq_load_u32_unaligned(hp + 8), kq_load_u32_unaligned(hp + 12));
            }
            ((uint2 *)    (tb + 6144))[r] = make_uint2(kq_load_u32_unaligned(b->scales + 0), kq_load_u32_unaligned(b->scales + 4));
            ((uint32_t *) (tb + 6656))[r] = kq_load_u32_unaligned(b->scales + 8);
            ((uint16_t *) (tb + 6912))[r] = __half_as_ushort(b->d);
        } else if constexpr (type == GGML_TYPE_Q4_K) {
            const block_q4_K * b = (const block_q4_K *) bx;
            const uint4 * qp = (const uint4 *) b->qs;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ((uint4 *) (tb + (size_t) i * 1024))[r] = qp[i];
            }
            ((uint4 *) (tb + 8192))[r] = *(const uint4 *) b;
        } else if constexpr (type == GGML_TYPE_Q5_K) {
            const block_q5_K * b = (const block_q5_K *) bx;
            const uint4 * qp  = (const uint4 *) b->qs;
            const uint4 * qhp = (const uint4 *) b->qh;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ((uint4 *) (tb + (size_t) i * 1024))[r] = qp[i];
            }
            ((uint4 *) (tb + 8192))[r]  = qhp[0];
            ((uint4 *) (tb + 9216))[r]  = qhp[1];
            ((uint4 *) (tb + 10240))[r] = *(const uint4 *) b;
        } else {
            const block_q6_K * b = (const block_q6_K *) bx;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t * ql_h = b->ql + h * 64;
                uint32_t t0[8], t1[8];
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const uint32_t a = kq_load_u32_unaligned(ql_h + w * 4);
                    const uint32_t c = kq_load_u32_unaligned(ql_h + 32 + w * 4);
                    t0[w] = (a & 0x0F0F0F0Fu) | ((c & 0x0F0F0F0Fu) << 4);
                    t1[w] = ((a >> 4) & 0x0F0F0F0Fu) | (c & 0xF0F0F0F0u);
                }
                ((uint4 *) (tb + (size_t) (4 * h + 0) * 1024))[r] = make_uint4(t0[0], t0[1], t0[2], t0[3]);
                ((uint4 *) (tb + (size_t) (4 * h + 1) * 1024))[r] = make_uint4(t0[4], t0[5], t0[6], t0[7]);
                ((uint4 *) (tb + (size_t) (4 * h + 2) * 1024))[r] = make_uint4(t1[0], t1[1], t1[2], t1[3]);
                ((uint4 *) (tb + (size_t) (4 * h + 3) * 1024))[r] = make_uint4(t1[4], t1[5], t1[6], t1[7]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t * qhp = b->qh + i * 16;
                ((uint4 *) (tb + 8192 + (size_t) i * 1024))[r] = make_uint4(
                    kq_load_u32_unaligned(qhp + 0),  kq_load_u32_unaligned(qhp + 4),
                    kq_load_u32_unaligned(qhp + 8),  kq_load_u32_unaligned(qhp + 12));
            }
            const uint8_t * sp = (const uint8_t *) b->scales;
            ((uint4 *) (tb + 12288))[r] = make_uint4(
                kq_load_u32_unaligned(sp + 0), kq_load_u32_unaligned(sp + 4),
                kq_load_u32_unaligned(sp + 8), kq_load_u32_unaligned(sp + 12));
            ((uint16_t *) (tb + 13312))[r] = __half_as_ushort(b->d);
        }
    } else {
        const char * tb = src + (size_t) slab * slab_bytes + (size_t) kb * blk_bytes;
        char       * bx = dst + (size_t) slab * slab_bytes + ((size_t) r * nb + kb) * bs;
        if constexpr (type == GGML_TYPE_Q2_K) {
            block_q2_K * b = (block_q2_K *) bx;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 q4 = ((const uint4 *) (tb + (size_t) i * 1024))[r];
                uint8_t * qp = b->qs + i * 16;
                kq_store_u32_b2(qp + 0, q4.x); kq_store_u32_b2(qp + 4, q4.y);
                kq_store_u32_b2(qp + 8, q4.z); kq_store_u32_b2(qp + 12, q4.w);
            }
            const uint4 sc4 = ((const uint4 *) (tb + 4096))[r];
            kq_store_u32_b2(b->scales + 0, sc4.x); kq_store_u32_b2(b->scales + 4, sc4.y);
            kq_store_u32_b2(b->scales + 8, sc4.z); kq_store_u32_b2(b->scales + 12, sc4.w);
            const uint32_t dm_bits = ((const uint32_t *) (tb + 5120))[r];
            memcpy(&b->dm, &dm_bits, sizeof(dm_bits));
        } else if constexpr (type == GGML_TYPE_Q3_K) {
            block_q3_K * b = (block_q3_K *) bx;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 q4 = ((const uint4 *) (tb + (size_t) i * 1024))[r];
                uint8_t * qp = b->qs + i * 16;
                kq_store_u32_b2(qp + 0, q4.x); kq_store_u32_b2(qp + 4, q4.y);
                kq_store_u32_b2(qp + 8, q4.z); kq_store_u32_b2(qp + 12, q4.w);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4 h4 = ((const uint4 *) (tb + 4096 + (size_t) i * 1024))[r];
                uint8_t * hp = b->hmask + i * 16;
                kq_store_u32_b2(hp + 0, h4.x); kq_store_u32_b2(hp + 4, h4.y);
                kq_store_u32_b2(hp + 8, h4.z); kq_store_u32_b2(hp + 12, h4.w);
            }
            const uint2    slo = ((const uint2 *)    (tb + 6144))[r];
            const uint32_t shi = ((const uint32_t *) (tb + 6656))[r];
            kq_store_u32_b2(b->scales + 0, slo.x);
            kq_store_u32_b2(b->scales + 4, slo.y);
            kq_store_u32_b2(b->scales + 8, shi);
            b->d = __ushort_as_half(((const uint16_t *) (tb + 6912))[r]);
        } else if constexpr (type == GGML_TYPE_Q4_K) {
            block_q4_K * b = (block_q4_K *) bx;
            *(uint4 *) b = ((const uint4 *) (tb + 8192))[r];
            uint4 * qp = (uint4 *) b->qs;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qp[i] = ((const uint4 *) (tb + (size_t) i * 1024))[r];
            }
        } else if constexpr (type == GGML_TYPE_Q5_K) {
            block_q5_K * b = (block_q5_K *) bx;
            *(uint4 *) b = ((const uint4 *) (tb + 10240))[r];
            uint4 * qhp = (uint4 *) b->qh;
            qhp[0] = ((const uint4 *) (tb + 8192))[r];
            qhp[1] = ((const uint4 *) (tb + 9216))[r];
            uint4 * qp = (uint4 *) b->qs;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qp[i] = ((const uint4 *) (tb + (size_t) i * 1024))[r];
            }
        } else {
            block_q6_K * b = (block_q6_K *) bx;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4 u0 = ((const uint4 *) (tb + (size_t) (4 * h + 0) * 1024))[r];
                const uint4 u1 = ((const uint4 *) (tb + (size_t) (4 * h + 1) * 1024))[r];
                const uint4 u2 = ((const uint4 *) (tb + (size_t) (4 * h + 2) * 1024))[r];
                const uint4 u3 = ((const uint4 *) (tb + (size_t) (4 * h + 3) * 1024))[r];
                const uint32_t t0[8] = { u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w };
                const uint32_t t1[8] = { u2.x, u2.y, u2.z, u2.w, u3.x, u3.y, u3.z, u3.w };
                uint8_t * ql_h = b->ql + h * 64;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const uint32_t a = (t0[w] & 0x0F0F0F0Fu) | ((t1[w] & 0x0F0F0F0Fu) << 4);
                    const uint32_t c = ((t0[w] >> 4) & 0x0F0F0F0Fu) | (t1[w] & 0xF0F0F0F0u);
                    kq_store_u32_b2(ql_h + w * 4, a);
                    kq_store_u32_b2(ql_h + 32 + w * 4, c);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 qh4 = ((const uint4 *) (tb + 8192 + (size_t) i * 1024))[r];
                uint8_t * qhp = b->qh + i * 16;
                kq_store_u32_b2(qhp + 0,  qh4.x);
                kq_store_u32_b2(qhp + 4,  qh4.y);
                kq_store_u32_b2(qhp + 8,  qh4.z);
                kq_store_u32_b2(qhp + 12, qh4.w);
            }
            const uint4 sc4 = ((const uint4 *) (tb + 12288))[r];
            uint8_t * sp = (uint8_t *) b->scales;
            kq_store_u32_b2(sp + 0,  sc4.x);
            kq_store_u32_b2(sp + 4,  sc4.y);
            kq_store_u32_b2(sp + 8,  sc4.z);
            kq_store_u32_b2(sp + 12, sc4.w);
            b->d = __ushort_as_half(((const uint16_t *) (tb + 13312))[r]);
        }
    }
}

static void kq_tiles_convert_cuda(const ggml_type type, const char * src, char * dst, const int nb, const int n_slabs,
                                  const bool to_tiles, cudaStream_t stream) {
    if (n_slabs <= 0 || nb <= 0) {
        return;
    }
    const dim3 grid(nb, n_slabs, 1);
    switch (type) {
        case GGML_TYPE_Q2_K:
            if (to_tiles) { kq_tiles_convert<GGML_TYPE_Q2_K, true><<<grid, KT_TILE_M, 0, stream>>>(src, dst, nb, n_slabs); }
            else          { kq_tiles_convert<GGML_TYPE_Q2_K, false><<<grid, KT_TILE_M, 0, stream>>>(src, dst, nb, n_slabs); }
            break;
        case GGML_TYPE_Q3_K:
            if (to_tiles) { kq_tiles_convert<GGML_TYPE_Q3_K, true><<<grid, KT_TILE_M, 0, stream>>>(src, dst, nb, n_slabs); }
            else          { kq_tiles_convert<GGML_TYPE_Q3_K, false><<<grid, KT_TILE_M, 0, stream>>>(src, dst, nb, n_slabs); }
            break;
        case GGML_TYPE_Q4_K:
            if (to_tiles) { kq_tiles_convert<GGML_TYPE_Q4_K, true><<<grid, KT_TILE_M, 0, stream>>>(src, dst, nb, n_slabs); }
            else          { kq_tiles_convert<GGML_TYPE_Q4_K, false><<<grid, KT_TILE_M, 0, stream>>>(src, dst, nb, n_slabs); }
            break;
        case GGML_TYPE_Q5_K:
            if (to_tiles) { kq_tiles_convert<GGML_TYPE_Q5_K, true><<<grid, KT_TILE_M, 0, stream>>>(src, dst, nb, n_slabs); }
            else          { kq_tiles_convert<GGML_TYPE_Q5_K, false><<<grid, KT_TILE_M, 0, stream>>>(src, dst, nb, n_slabs); }
            break;
        default:
            if (to_tiles) { kq_tiles_convert<GGML_TYPE_Q6_K, true><<<grid, KT_TILE_M, 0, stream>>>(src, dst, nb, n_slabs); }
            else          { kq_tiles_convert<GGML_TYPE_Q6_K, false><<<grid, KT_TILE_M, 0, stream>>>(src, dst, nb, n_slabs); }
            break;
    }
    CUDA_CHECK(cudaGetLastError());
}

static void kq_tiles_rw(const kq_tiles_range & r, char * ptr, void * host, const size_t size, const bool write, cudaStream_t stream) {
    if (size == 0) {
        return;
    }
    const int    nb         = (int) (r.ne0 / QK_K);
    const size_t bs         = kq_block_size(r.type);
    const size_t slab_bytes = (size_t) KT_TILE_M * nb * bs;
    const size_t off        = (size_t) (ptr - r.lo);
    const size_t s0         = off / slab_bytes;
    const size_t s1         = (off + size + slab_bytes - 1) / slab_bytes;
    const int    n_slabs    = (int) (s1 - s0);
    char       * slabs      = (char *) r.lo + s0 * slab_bytes;
    char       * tmp        = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &tmp, (size_t) n_slabs * slab_bytes));
    kq_tiles_convert_cuda(r.type, slabs, tmp, nb, n_slabs, false, stream);
    if (write) {
        CUDA_CHECK(cudaMemcpyAsync(tmp + (off - s0 * slab_bytes), host, size, cudaMemcpyHostToDevice, stream));
        kq_tiles_convert_cuda(r.type, tmp, slabs, nb, n_slabs, true, stream);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(host, tmp + (off - s0 * slab_bytes), size, cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));
}

template <ggml_type type>
static __device__ __forceinline__ void kq_unpack_lane_pair(
        const uint4 & pw_q, const uint4 & pw_qh, const int c, uint4 & u0, uint4 & u1) {
    if constexpr (type == GGML_TYPE_Q2_K) {
        const int qsh0 = (c & 1) ? 4 : 0;
        const int qsh1 = (c & 1) ? 6 : 2;
        u0 = make_uint4(
            (pw_q.x >> qsh0) & 0x03030303u, (pw_q.y >> qsh0) & 0x03030303u,
            (pw_q.z >> qsh0) & 0x03030303u, (pw_q.w >> qsh0) & 0x03030303u);
        u1 = make_uint4(
            (pw_q.x >> qsh1) & 0x03030303u, (pw_q.y >> qsh1) & 0x03030303u,
            (pw_q.z >> qsh1) & 0x03030303u, (pw_q.w >> qsh1) & 0x03030303u);
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        const int qsh0 = (c & 1) ? 4 : 0;
        const int qsh1 = (c & 1) ? 6 : 2;
        const int hsh0 = 2 * c;
        const int hsh1 = 2 * c + 1;
        const auto mk3 = [](const uint32_t qw, const int qsh, const uint32_t hmw, const int hsh) -> uint32_t {
            const uint32_t q2 = (qw >> qsh) & 0x03030303u;
            const uint32_t hb = ((hmw >> hsh) << 2) & 0x04040404u;
            return kq_q3_sign_extend(q2 | hb);
        };
        u0 = make_uint4(
            mk3(pw_q.x, qsh0, pw_qh.x, hsh0), mk3(pw_q.y, qsh0, pw_qh.y, hsh0),
            mk3(pw_q.z, qsh0, pw_qh.z, hsh0), mk3(pw_q.w, qsh0, pw_qh.w, hsh0));
        u1 = make_uint4(
            mk3(pw_q.x, qsh1, pw_qh.x, hsh1), mk3(pw_q.y, qsh1, pw_qh.y, hsh1),
            mk3(pw_q.z, qsh1, pw_qh.z, hsh1), mk3(pw_q.w, qsh1, pw_qh.w, hsh1));
    } else if constexpr (type == GGML_TYPE_Q4_K) {
        u0 = make_uint4(pw_q.x & 0x0F0F0F0Fu, pw_q.y & 0x0F0F0F0Fu, pw_q.z & 0x0F0F0F0Fu, pw_q.w & 0x0F0F0F0Fu);
        u1 = make_uint4((pw_q.x >> 4) & 0x0F0F0F0Fu, (pw_q.y >> 4) & 0x0F0F0F0Fu, (pw_q.z >> 4) & 0x0F0F0F0Fu, (pw_q.w >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (type == GGML_TYPE_Q5_K) {
        const int sh0 = 2 * c;
        const int sh1 = 2 * c + 1;
        const auto hb = [](const uint32_t qhw, const int sh) -> uint32_t {
            return ((qhw >> sh) << 4) & 0x10101010u;
        };
        u0 = make_uint4(
            (pw_q.x & 0x0F0F0F0Fu) | hb(pw_qh.x, sh0), (pw_q.y & 0x0F0F0F0Fu) | hb(pw_qh.y, sh0),
            (pw_q.z & 0x0F0F0F0Fu) | hb(pw_qh.z, sh0), (pw_q.w & 0x0F0F0F0Fu) | hb(pw_qh.w, sh0));
        u1 = make_uint4(
            ((pw_q.x >> 4) & 0x0F0F0F0Fu) | hb(pw_qh.x, sh1), ((pw_q.y >> 4) & 0x0F0F0F0Fu) | hb(pw_qh.y, sh1),
            ((pw_q.z >> 4) & 0x0F0F0F0Fu) | hb(pw_qh.z, sh1), ((pw_q.w >> 4) & 0x0F0F0F0Fu) | hb(pw_qh.w, sh1));
    } else {
        const int sh0 = (c & 1) ? 4 : 0;
        const int sh1 = (c & 1) ? 6 : 2;
        const auto mk6 = [](const uint32_t ql4, const uint32_t qhw, const int sh) -> uint32_t {
            return kq_q6_sign_extend(ql4 | (((qhw >> sh) << 4) & 0x30303030u));
        };
        u0 = make_uint4(
            mk6(pw_q.x & 0x0F0F0F0Fu, pw_qh.x, sh0), mk6(pw_q.y & 0x0F0F0F0Fu, pw_qh.y, sh0),
            mk6(pw_q.z & 0x0F0F0F0Fu, pw_qh.z, sh0), mk6(pw_q.w & 0x0F0F0F0Fu, pw_qh.w, sh0));
        u1 = make_uint4(
            mk6((pw_q.x >> 4) & 0x0F0F0F0Fu, pw_qh.x, sh1), mk6((pw_q.y >> 4) & 0x0F0F0F0Fu, pw_qh.y, sh1),
            mk6((pw_q.z >> 4) & 0x0F0F0F0Fu, pw_qh.z, sh1), mk6((pw_q.w >> 4) & 0x0F0F0F0Fu, pw_qh.w, sh1));
    }
}

template <ggml_type type, int ncols_tmpl, int nwarps, bool has_gate, bool single_pass = false>
__launch_bounds__(nwarps * 64, 2)
static __global__ void mul_mat_vec_kq_t64(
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
    constexpr bool   is_q2k    = type == GGML_TYPE_Q2_K;
    constexpr bool   is_q3k    = type == GGML_TYPE_Q3_K;
    constexpr bool   is_q4k    = type == GGML_TYPE_Q4_K;
    constexpr bool   is_q5k    = type == GGML_TYPE_Q5_K;
    constexpr bool   is_q6k    = type == GGML_TYPE_Q6_K;
    constexpr bool   is_d4     = is_q2k || is_q3k || is_q6k;
    constexpr size_t blk_bytes = KT_TILE_M * kq_bs_const<type>();

    const int lane     = threadIdx.x;
    const int w        = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int slab_id  = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const int split_id = __builtin_amdgcn_readfirstlane(blockIdx.y);
    const int split_k  = __builtin_amdgcn_readfirstlane(gridDim.y);
    const int batch_id = __builtin_amdgcn_readfirstlane(blockIdx.z);
    const int g_row    = slab_id * KT_TILE_M + lane;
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

    const block_q8_1 * y_mv = vy + (size_t) i13 * stride_sample_y + (size_t) i12 * stride_channel_y;

    constexpr int RED_CH = (ncols_tmpl <= 4) ? ncols_tmpl : 4;
    float a[ncols_tmpl] = {0.0f};
    [[maybe_unused]] float ag[single_pass ? ncols_tmpl : 1] = {0.0f};
    __shared__ float s_red[nwarps > 1 ? nwarps : 1][RED_CH][KT_TILE_M];
    __shared__ float s_up[(has_gate && !single_pass) ? ncols_tmpl : 1][KT_TILE_M];

    const auto run_k_loop = [&] __attribute__((always_inline)) (const char * slab, float * acc) {
        for (int kb = kb_start + w; kb < kb_end; kb += nwarps) {
            const char * tb = slab + (size_t) kb * blk_bytes;

            int4  hdr = make_int4(0, 0, 0, 0);
            float d6  = 0.0f;
            float m2  = 0.0f;
            uint4 qh0 = make_uint4(0, 0, 0, 0);
            uint4 qh1 = make_uint4(0, 0, 0, 0);

            if constexpr (is_q2k) {
                hdr = ((const int4 *) (tb + 4096))[lane];
                const uint32_t dm_bits = ((const uint32_t *) (tb + 5120))[lane];
                half2 dmh;
                memcpy(&dmh, &dm_bits, sizeof(dmh));
                const float2 dmf = __half22float2(dmh);
                d6 = dmf.x;
                m2 = -dmf.y;
            } else if constexpr (is_q3k) {
                const uint2    slo = ((const uint2 *)    (tb + 6144))[lane];
                const uint32_t shi = ((const uint32_t *) (tb + 6656))[lane];
                hdr = kq_q3_unpack_scales(slo.x, slo.y, shi);
                d6  = __half2float(__ushort_as_half(((const uint16_t *) (tb + 6912))[lane]));
                qh0 = ((const uint4 *) (tb + 4096))[lane];
                qh1 = ((const uint4 *) (tb + 5120))[lane];
            } else if constexpr (is_q4k) {
                hdr = ((const int4 *) (tb + 8192))[lane];
            } else if constexpr (is_q5k) {
                hdr = ((const int4 *) (tb + 10240))[lane];
                qh0 = ((const uint4 *) (tb + 8192))[lane];
                qh1 = ((const uint4 *) (tb + 9216))[lane];
            } else {
                hdr = ((const int4 *) (tb + 12288))[lane];
                d6  = __half2float(__ushort_as_half(((const uint16_t *) (tb + 13312))[lane]));
            }

            uint4 q3_0 = make_uint4(0, 0, 0, 0);
            uint4 q3_1 = make_uint4(0, 0, 0, 0);

#pragma unroll 1
            for (int c = 0; c < 4; ++c) {
                uint4 q0, q1;
                if constexpr (is_q2k || is_q3k) {
                    if ((c & 1) == 0) {
                        const int h = c >> 1;
                        q3_0 = ((const uint4 *) (tb + (size_t) (2 * h + 0) * 1024))[lane];
                        q3_1 = ((const uint4 *) (tb + (size_t) (2 * h + 1) * 1024))[lane];
                    }
                    q0 = q3_0;
                    q1 = q3_1;
                } else {
                    q0 = ((const uint4 *) (tb + (size_t) (2 * c + 0) * 1024))[lane];
                    q1 = ((const uint4 *) (tb + (size_t) (2 * c + 1) * 1024))[lane];
                    if constexpr (is_q6k) {
                        if ((c & 1) == 0) {
                            const int h = c >> 1;
                            qh0 = ((const uint4 *) (tb + 8192 + (size_t) (2 * h + 0) * 1024))[lane];
                            qh1 = ((const uint4 *) (tb + 8192 + (size_t) (2 * h + 1) * 1024))[lane];
                        }
                    }
                }

                uint4 u0_lo, u1_lo, u0_hi, u1_hi;
                kq_unpack_lane_pair<type>(q0, qh0, c, u0_lo, u1_lo);
                kq_unpack_lane_pair<type>(q1, qh1, c, u0_hi, u1_hi);

                float2  dm0 = make_float2(0.0f, 0.0f), dm1 = make_float2(0.0f, 0.0f);
                int32_t sc_pack = 0;
                if constexpr (is_d4) {
                    sc_pack = (c == 0) ? hdr.x : ((c == 1) ? hdr.y : ((c == 2) ? hdr.z : hdr.w));
                } else {
                    const uint32_t scm = vec_dot_q4_K_q5_K_hdr_scales(hdr, c);
                    half2 dmh;
                    memcpy(&dmh, &hdr.x, sizeof(dmh));
                    const float2 dmf = __half22float2(dmh);
                    dm0 = make_float2(dmf.x * (float) (scm & 0xFFu),        -dmf.y * (float) ((scm >> 16) & 0xFFu));
                    dm1 = make_float2(dmf.x * (float) ((scm >> 8) & 0xFFu), -dmf.y * (float) ((scm >> 24) & 0xFFu));
                }

                const block_q8_1 * yp    = y_mv + (size_t) (kb * 8 + c * 2);
                const block_q8_1 * y_end = yp + (size_t) (ncols_dst - 1) * stride_col_y;
                const auto dot_half = [&] __attribute__((always_inline)) (
                        const int j, const int half, const block_q8_1 & b) {
                    const uint4 ulo = (half == 0) ? u0_lo : u1_lo;
                    const uint4 uhi = (half == 0) ? u0_hi : u1_hi;
                    const int * yq  = (const int *) b.qs;
                    if constexpr (is_q2k) {
                        const uint32_t sp = ((uint32_t) sc_pack) >> (half * 16);
                        int sa = 0, sb = 0, ma = 0, mb = 0;
                        sa = ggml_cuda_dp4a((int) ulo.x, yq[0], sa); ma = ggml_cuda_dp4a(0x01010101, yq[0], ma);
                        sa = ggml_cuda_dp4a((int) ulo.y, yq[1], sa); ma = ggml_cuda_dp4a(0x01010101, yq[1], ma);
                        sa = ggml_cuda_dp4a((int) ulo.z, yq[2], sa); ma = ggml_cuda_dp4a(0x01010101, yq[2], ma);
                        sa = ggml_cuda_dp4a((int) ulo.w, yq[3], sa); ma = ggml_cuda_dp4a(0x01010101, yq[3], ma);
                        sb = ggml_cuda_dp4a((int) uhi.x, yq[4], sb); mb = ggml_cuda_dp4a(0x01010101, yq[4], mb);
                        sb = ggml_cuda_dp4a((int) uhi.y, yq[5], sb); mb = ggml_cuda_dp4a(0x01010101, yq[5], mb);
                        sb = ggml_cuda_dp4a((int) uhi.z, yq[6], sb); mb = ggml_cuda_dp4a(0x01010101, yq[6], mb);
                        sb = ggml_cuda_dp4a((int) uhi.w, yq[7], sb); mb = ggml_cuda_dp4a(0x01010101, yq[7], mb);
                        const int id = __mul24((int) (sp & 0xFu),        sa) + __mul24((int) ((sp >> 8)  & 0xFu), sb);
                        const int im = __mul24((int) ((sp >> 4) & 0xFu), ma) + __mul24((int) ((sp >> 12) & 0xFu), mb);
                        acc[j] = fmaf(__low2float(b.ds), fmaf(d6, (float) id, m2 * (float) im), acc[j]);
                    } else if constexpr (is_d4) {
                        const uint32_t sp = ((uint32_t) sc_pack) >> (half * 16);
                        int sa = 0, sb = 0;
                        sa = ggml_cuda_dp4a((int) ulo.x, yq[0], sa);
                        sa = ggml_cuda_dp4a((int) ulo.y, yq[1], sa);
                        sa = ggml_cuda_dp4a((int) ulo.z, yq[2], sa);
                        sa = ggml_cuda_dp4a((int) ulo.w, yq[3], sa);
                        sb = ggml_cuda_dp4a((int) uhi.x, yq[4], sb);
                        sb = ggml_cuda_dp4a((int) uhi.y, yq[5], sb);
                        sb = ggml_cuda_dp4a((int) uhi.z, yq[6], sb);
                        sb = ggml_cuda_dp4a((int) uhi.w, yq[7], sb);
                        const int sca = (int) (int8_t) (sp & 0xFFu);
                        const int scb = (int) (int8_t) ((sp >> 8) & 0xFFu);
                        const int id  = __mul24(sca, sa) + __mul24(scb, sb);
                        acc[j] = fmaf(d6 * __low2float(b.ds), (float) id, acc[j]);
                    } else {
                        const float2 dm = (half == 0) ? dm0 : dm1;
                        int s0 = 0;
                        s0 = ggml_cuda_dp4a((int) ulo.x, yq[0], s0);
                        s0 = ggml_cuda_dp4a((int) ulo.y, yq[1], s0);
                        s0 = ggml_cuda_dp4a((int) ulo.z, yq[2], s0);
                        s0 = ggml_cuda_dp4a((int) ulo.w, yq[3], s0);
                        s0 = ggml_cuda_dp4a((int) uhi.x, yq[4], s0);
                        s0 = ggml_cuda_dp4a((int) uhi.y, yq[5], s0);
                        s0 = ggml_cuda_dp4a((int) uhi.z, yq[6], s0);
                        s0 = ggml_cuda_dp4a((int) uhi.w, yq[7], s0);
                        const float2 ds = __half22float2(b.ds);
                        acc[j] = fmaf(dm.x * ds.x, (float) s0, fmaf(dm.y, ds.y, acc[j]));
                    }
                };
                if constexpr (ncols_tmpl >= 16) {
                    // Software-pipeline scalar-cache y loads to hide load latency at 16 columns.
                    block_q8_1 b_cur = yp[0];
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (int j = 0; j < ncols_tmpl; ++j) {
                        const block_q8_1 cur0 = b_cur;
                        b_cur = yp[1];
                        if (yp < y_end) {
                            yp += stride_col_y;
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        dot_half(j, 0, cur0);

                        const block_q8_1 cur1 = b_cur;
                        if (j + 1 < ncols_tmpl) {
                            b_cur = yp[0];
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        dot_half(j, 1, cur1);
                    }
                } else {
                    // Load both halves per column to keep live SGPRs within the wave budget.
#pragma unroll
                    for (int j = 0; j < ncols_tmpl; ++j) {
                        if constexpr (ncols_tmpl > 1) {
                            __builtin_amdgcn_sched_barrier(0);
                        }
                        const block_q8_1 b0 = yp[0];
                        const block_q8_1 b1 = yp[1];
                        if (yp < y_end) {
                            yp += stride_col_y;
                        }
                        dot_half(j, 0, b0);
                        dot_half(j, 1, b1);
                    }
                    if constexpr (ncols_tmpl > 4) {
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        }
    };

    const auto reduce_arr = [&] __attribute__((always_inline)) (float * arr) {
        if constexpr (nwarps > 1) {
#pragma unroll
            for (int j0 = 0; j0 < ncols_tmpl; j0 += RED_CH) {
#pragma unroll
                for (int dj = 0; dj < RED_CH; ++dj) {
                    if (j0 + dj < ncols_tmpl) {
                        s_red[w][dj][lane] = arr[j0 + dj];
                    }
                }
                __syncthreads();
                if (w == 0) {
#pragma unroll
                    for (int dj = 0; dj < RED_CH; ++dj) {
                        if (j0 + dj < ncols_tmpl) {
                            float sum = s_red[0][dj][lane];
#pragma unroll
                            for (int ww = 1; ww < nwarps; ++ww) {
                                sum += s_red[ww][dj][lane];
                            }
                            arr[j0 + dj] = sum;
                        }
                    }
                }
                if (j0 + RED_CH < ncols_tmpl) {
                    __syncthreads();
                }
            }
        }
    };

    if constexpr (single_pass) {
        for (int kb = kb_start + w; kb < kb_end; kb += nwarps) {
            const char * tbx = slab_x + (size_t) kb * blk_bytes;
            const char * tbg = slab_g + (size_t) kb * blk_bytes;

            int4  hdr_x = make_int4(0, 0, 0, 0), hdr_g = make_int4(0, 0, 0, 0);
            float d6_x  = 0.0f, d6_g = 0.0f;
            uint4 qhx0  = make_uint4(0, 0, 0, 0), qhx1 = make_uint4(0, 0, 0, 0);
            uint4 qhg0  = make_uint4(0, 0, 0, 0), qhg1 = make_uint4(0, 0, 0, 0);
            if constexpr (is_q4k) {
                hdr_x = ((const int4 *) (tbx + 8192))[lane];
                hdr_g = ((const int4 *) (tbg + 8192))[lane];
            } else {
                hdr_x = ((const int4 *) (tbx + 12288))[lane];
                d6_x  = __half2float(__ushort_as_half(((const uint16_t *) (tbx + 13312))[lane]));
                hdr_g = ((const int4 *) (tbg + 12288))[lane];
                d6_g  = __half2float(__ushort_as_half(((const uint16_t *) (tbg + 13312))[lane]));
            }

#pragma unroll 1
            for (int c = 0; c < 4; ++c) {
                const uint4 qx0 = ((const uint4 *) (tbx + (size_t) (2 * c + 0) * 1024))[lane];
                const uint4 qx1 = ((const uint4 *) (tbx + (size_t) (2 * c + 1) * 1024))[lane];
                const uint4 qg0 = ((const uint4 *) (tbg + (size_t) (2 * c + 0) * 1024))[lane];
                const uint4 qg1 = ((const uint4 *) (tbg + (size_t) (2 * c + 1) * 1024))[lane];
                if constexpr (is_q6k) {
                    if ((c & 1) == 0) {
                        const int h = c >> 1;
                        qhx0 = ((const uint4 *) (tbx + 8192 + (size_t) (2 * h + 0) * 1024))[lane];
                        qhx1 = ((const uint4 *) (tbx + 8192 + (size_t) (2 * h + 1) * 1024))[lane];
                        qhg0 = ((const uint4 *) (tbg + 8192 + (size_t) (2 * h + 0) * 1024))[lane];
                        qhg1 = ((const uint4 *) (tbg + 8192 + (size_t) (2 * h + 1) * 1024))[lane];
                    }
                }
                uint4 ux0_lo, ux1_lo, ux0_hi, ux1_hi;
                uint4 ug0_lo, ug1_lo, ug0_hi, ug1_hi;
                kq_unpack_lane_pair<type>(qx0, qhx0, c, ux0_lo, ux1_lo);
                kq_unpack_lane_pair<type>(qx1, qhx1, c, ux0_hi, ux1_hi);
                kq_unpack_lane_pair<type>(qg0, qhg0, c, ug0_lo, ug1_lo);
                kq_unpack_lane_pair<type>(qg1, qhg1, c, ug0_hi, ug1_hi);

                float2  dmx0 = make_float2(0.0f, 0.0f), dmx1 = make_float2(0.0f, 0.0f);
                float2  dmg0 = make_float2(0.0f, 0.0f), dmg1 = make_float2(0.0f, 0.0f);
                int32_t scx = 0, scg = 0;
                if constexpr (is_q6k) {
                    scx = (c == 0) ? hdr_x.x : ((c == 1) ? hdr_x.y : ((c == 2) ? hdr_x.z : hdr_x.w));
                    scg = (c == 0) ? hdr_g.x : ((c == 1) ? hdr_g.y : ((c == 2) ? hdr_g.z : hdr_g.w));
                } else {
                    const uint32_t scmx = vec_dot_q4_K_q5_K_hdr_scales(hdr_x, c);
                    const uint32_t scmg = vec_dot_q4_K_q5_K_hdr_scales(hdr_g, c);
                    half2 hx, hg;
                    memcpy(&hx, &hdr_x.x, sizeof(hx));
                    memcpy(&hg, &hdr_g.x, sizeof(hg));
                    const float2 fx = __half22float2(hx);
                    const float2 fg = __half22float2(hg);
                    dmx0 = make_float2(fx.x * (float) (scmx & 0xFFu),        -fx.y * (float) ((scmx >> 16) & 0xFFu));
                    dmx1 = make_float2(fx.x * (float) ((scmx >> 8) & 0xFFu), -fx.y * (float) ((scmx >> 24) & 0xFFu));
                    dmg0 = make_float2(fg.x * (float) (scmg & 0xFFu),        -fg.y * (float) ((scmg >> 16) & 0xFFu));
                    dmg1 = make_float2(fg.x * (float) ((scmg >> 8) & 0xFFu), -fg.y * (float) ((scmg >> 24) & 0xFFu));
                }

                const auto dot_dual_half = [&] __attribute__((always_inline)) (
                        const int j, const int half, const block_q8_1 & b) {
                    const uint4 uxl = (half == 0) ? ux0_lo : ux1_lo;
                    const uint4 uxh = (half == 0) ? ux0_hi : ux1_hi;
                    const uint4 ugl = (half == 0) ? ug0_lo : ug1_lo;
                    const uint4 ugh = (half == 0) ? ug0_hi : ug1_hi;
                    const int * yq  = (const int *) b.qs;
                    if constexpr (is_q6k) {
                        const uint32_t spx = ((uint32_t) scx) >> (half * 16);
                        const uint32_t spg = ((uint32_t) scg) >> (half * 16);
                        int sxa = 0, sxb = 0, sga = 0, sgb = 0;
                        sxa = ggml_cuda_dp4a((int) uxl.x, yq[0], sxa); sga = ggml_cuda_dp4a((int) ugl.x, yq[0], sga);
                        sxa = ggml_cuda_dp4a((int) uxl.y, yq[1], sxa); sga = ggml_cuda_dp4a((int) ugl.y, yq[1], sga);
                        sxa = ggml_cuda_dp4a((int) uxl.z, yq[2], sxa); sga = ggml_cuda_dp4a((int) ugl.z, yq[2], sga);
                        sxa = ggml_cuda_dp4a((int) uxl.w, yq[3], sxa); sga = ggml_cuda_dp4a((int) ugl.w, yq[3], sga);
                        sxb = ggml_cuda_dp4a((int) uxh.x, yq[4], sxb); sgb = ggml_cuda_dp4a((int) ugh.x, yq[4], sgb);
                        sxb = ggml_cuda_dp4a((int) uxh.y, yq[5], sxb); sgb = ggml_cuda_dp4a((int) ugh.y, yq[5], sgb);
                        sxb = ggml_cuda_dp4a((int) uxh.z, yq[6], sxb); sgb = ggml_cuda_dp4a((int) ugh.z, yq[6], sgb);
                        sxb = ggml_cuda_dp4a((int) uxh.w, yq[7], sxb); sgb = ggml_cuda_dp4a((int) ugh.w, yq[7], sgb);
                        const int idx = __mul24((int) (int8_t) (spx & 0xFFu), sxa) + __mul24((int) (int8_t) ((spx >> 8) & 0xFFu), sxb);
                        const int idg = __mul24((int) (int8_t) (spg & 0xFFu), sga) + __mul24((int) (int8_t) ((spg >> 8) & 0xFFu), sgb);
                        const float yd = __low2float(b.ds);
                        a[j]  = fmaf(d6_x * yd, (float) idx, a[j]);
                        ag[j] = fmaf(d6_g * yd, (float) idg, ag[j]);
                    } else {
                        const float2 dmx = (half == 0) ? dmx0 : dmx1;
                        const float2 dmg = (half == 0) ? dmg0 : dmg1;
                        int sx = 0, sg = 0;
                        sx = ggml_cuda_dp4a((int) uxl.x, yq[0], sx); sg = ggml_cuda_dp4a((int) ugl.x, yq[0], sg);
                        sx = ggml_cuda_dp4a((int) uxl.y, yq[1], sx); sg = ggml_cuda_dp4a((int) ugl.y, yq[1], sg);
                        sx = ggml_cuda_dp4a((int) uxl.z, yq[2], sx); sg = ggml_cuda_dp4a((int) ugl.z, yq[2], sg);
                        sx = ggml_cuda_dp4a((int) uxl.w, yq[3], sx); sg = ggml_cuda_dp4a((int) ugl.w, yq[3], sg);
                        sx = ggml_cuda_dp4a((int) uxh.x, yq[4], sx); sg = ggml_cuda_dp4a((int) ugh.x, yq[4], sg);
                        sx = ggml_cuda_dp4a((int) uxh.y, yq[5], sx); sg = ggml_cuda_dp4a((int) ugh.y, yq[5], sg);
                        sx = ggml_cuda_dp4a((int) uxh.z, yq[6], sx); sg = ggml_cuda_dp4a((int) ugh.z, yq[6], sg);
                        sx = ggml_cuda_dp4a((int) uxh.w, yq[7], sx); sg = ggml_cuda_dp4a((int) ugh.w, yq[7], sg);
                        const float2 ds = __half22float2(b.ds);
                        a[j]  = fmaf(dmx.x * ds.x, (float) sx, fmaf(dmx.y, ds.y, a[j]));
                        ag[j] = fmaf(dmg.x * ds.x, (float) sg, fmaf(dmg.y, ds.y, ag[j]));
                    }
                };

                const block_q8_1 * yp    = y_mv + (size_t) (kb * 8 + c * 2);
                const block_q8_1 * y_end = yp + (size_t) (ncols_dst - 1) * stride_col_y;
                block_q8_1 b_cur = yp[0];
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int j = 0; j < ncols_tmpl; ++j) {
                    const block_q8_1 cur0 = b_cur;
                    b_cur = yp[1];
                    if (yp < y_end) {
                        yp += stride_col_y;
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    dot_dual_half(j, 0, cur0);

                    const block_q8_1 cur1 = b_cur;
                    if (j + 1 < ncols_tmpl) {
                        b_cur = yp[0];
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    dot_dual_half(j, 1, cur1);
                }
            }
        }
        reduce_arr(a);
        if constexpr (nwarps > 1) { __syncthreads(); }
        reduce_arr(ag);
    } else {
        run_k_loop(slab_x, a);
        reduce_arr(a);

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
            run_k_loop(slab_g, a);
            reduce_arr(a);
        }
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
                float uv = single_pass ? a[j]  : s_up[j][lane];
                float gv = single_pass ? ag[j] : a[j];
                if (xb) {
                    uv += xb[id];
                }
                if (gb) {
                    gv += gb[id];
                }
                res = kq_apply_glu(uv, gv, glu_op, glu_limit);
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

struct __attribute__((packed, aligned(4))) kqt_u4_a4 {
    uint32_t x, y, z, w;
};

template <ggml_type type>
static __device__ __forceinline__ void kq_load_chunk_meta(
        const char * tb, const int lane, const int c,
        int32_t & sc_pack, float2 & dm_h0, float2 & dm_h1, float & d6, float & m2) {
    constexpr bool is_q2k = type == GGML_TYPE_Q2_K;
    constexpr bool is_q3k = type == GGML_TYPE_Q3_K;
    constexpr bool is_q4k = type == GGML_TYPE_Q4_K;
    constexpr bool is_q5k = type == GGML_TYPE_Q5_K;
    constexpr bool is_d4  = is_q2k || is_q3k || type == GGML_TYPE_Q6_K;

    int4 hdr;
    if constexpr (is_q2k) {
        hdr = ((const int4 *) (tb + 4096))[lane];
        const uint32_t dm_bits = ((const uint32_t *) (tb + 5120))[lane];
        half2 dmh;
        memcpy(&dmh, &dm_bits, sizeof(dmh));
        const float2 dmf = __half22float2(dmh);
        d6 = dmf.x;
        m2 = -dmf.y;
    } else if constexpr (is_q3k) {
        const uint2    slo = ((const uint2 *)    (tb + 6144))[lane];
        const uint32_t shi = ((const uint32_t *) (tb + 6656))[lane];
        hdr = kq_q3_unpack_scales(slo.x, slo.y, shi);
        d6  = __half2float(__ushort_as_half(((const uint16_t *) (tb + 6912))[lane]));
        m2  = 0.0f;
    } else if constexpr (is_q4k) {
        hdr = ((const int4 *) (tb + 8192))[lane];
        d6  = 0.0f;
        m2  = 0.0f;
    } else if constexpr (is_q5k) {
        hdr = ((const int4 *) (tb + 10240))[lane];
        d6  = 0.0f;
        m2  = 0.0f;
    } else {
        hdr = ((const int4 *) (tb + 12288))[lane];
        d6  = __half2float(__ushort_as_half(((const uint16_t *) (tb + 13312))[lane]));
        m2  = 0.0f;
    }

    if constexpr (is_d4) {
        sc_pack = (c == 0) ? hdr.x : ((c == 1) ? hdr.y : ((c == 2) ? hdr.z : hdr.w));
        dm_h0   = make_float2(0.0f, 0.0f);
        dm_h1   = make_float2(0.0f, 0.0f);
    } else {
        const uint32_t scm = vec_dot_q4_K_q5_K_hdr_scales(hdr, c);
        half2 dmh;
        memcpy(&dmh, &hdr.x, sizeof(dmh));
        const float2 dmf = __half22float2(dmh);
        dm_h0   = make_float2(dmf.x * (float) (scm & 0xFFu),        -dmf.y * (float) ((scm >> 16) & 0xFFu));
        dm_h1   = make_float2(dmf.x * (float) ((scm >> 8) & 0xFFu), -dmf.y * (float) ((scm >> 24) & 0xFFu));
        sc_pack = 0;
    }
}

template <ggml_type type>
static __device__ __forceinline__ void kq_load_chunk_qs_half(
        const char * tb, const int lane, const int c, const int half,
        uint4 & ulo, uint4 & uhi) {
    constexpr bool is_q2k = type == GGML_TYPE_Q2_K;
    constexpr bool is_q3k = type == GGML_TYPE_Q3_K;
    constexpr bool is_q4k = type == GGML_TYPE_Q4_K;
    constexpr bool is_q5k = type == GGML_TYPE_Q5_K;

    uint4 qh0 = make_uint4(0, 0, 0, 0);
    uint4 qh1 = make_uint4(0, 0, 0, 0);
    uint4 q0, q1;

    if constexpr (is_q2k) {
        const int h2 = c >> 1;
        q0 = ((const uint4 *) (tb + (size_t) (2 * h2 + 0) * 1024))[lane];
        q1 = ((const uint4 *) (tb + (size_t) (2 * h2 + 1) * 1024))[lane];
    } else if constexpr (is_q3k) {
        qh0 = ((const uint4 *) (tb + 4096))[lane];
        qh1 = ((const uint4 *) (tb + 5120))[lane];
        const int h2 = c >> 1;
        q0 = ((const uint4 *) (tb + (size_t) (2 * h2 + 0) * 1024))[lane];
        q1 = ((const uint4 *) (tb + (size_t) (2 * h2 + 1) * 1024))[lane];
    } else if constexpr (is_q4k) {
        q0 = ((const uint4 *) (tb + (size_t) (2 * c + 0) * 1024))[lane];
        q1 = ((const uint4 *) (tb + (size_t) (2 * c + 1) * 1024))[lane];
    } else if constexpr (is_q5k) {
        qh0 = ((const uint4 *) (tb + 8192))[lane];
        qh1 = ((const uint4 *) (tb + 9216))[lane];
        q0  = ((const uint4 *) (tb + (size_t) (2 * c + 0) * 1024))[lane];
        q1  = ((const uint4 *) (tb + (size_t) (2 * c + 1) * 1024))[lane];
    } else {
        const int h2 = c >> 1;
        qh0 = ((const uint4 *) (tb + 8192 + (size_t) (2 * h2 + 0) * 1024))[lane];
        qh1 = ((const uint4 *) (tb + 8192 + (size_t) (2 * h2 + 1) * 1024))[lane];
        q0  = ((const uint4 *) (tb + (size_t) (2 * c + 0) * 1024))[lane];
        q1  = ((const uint4 *) (tb + (size_t) (2 * c + 1) * 1024))[lane];
    }

    uint4 u0_lo, u1_lo, u0_hi, u1_hi;
    kq_unpack_lane_pair<type>(q0, qh0, c, u0_lo, u1_lo);
    kq_unpack_lane_pair<type>(q1, qh1, c, u0_hi, u1_hi);
    ulo = (half == 0) ? u0_lo : u1_lo;
    uhi = (half == 0) ? u0_hi : u1_hi;
}

// Stage y in LDS so 9..16 columns fit the scalar cache budget.
template <ggml_type type, int ncols_tmpl, bool has_gate>
__launch_bounds__(256, 2)
static __global__ void mul_mat_kq_t64_lds_mv(
        const char * __restrict__ vx, const char * __restrict__ vgate,
        const block_q8_1 * __restrict__ vy, float * __restrict__ dst,
        block_q8_1 * __restrict__ q8_out, const uint32_t q8_stride_col,
        float * __restrict__ split_buf, uint32_t * __restrict__ split_cnt,
        const float * __restrict__ x_bias, const float * __restrict__ gate_bias,
        const ggml_glu_op glu_op, const float glu_limit,
        const uint32_t ncols_dst, const uint32_t nb_total, const uint32_t nrows_x, const uint32_t row_off,
        const uint32_t ntiles, const uint32_t stride_col_y, const uint32_t stride_col_dst) {
#if defined(GCN)
    constexpr bool   is_q2k    = type == GGML_TYPE_Q2_K;
    constexpr bool   is_q3k    = type == GGML_TYPE_Q3_K;
    constexpr bool   is_d4     = is_q2k || is_q3k || type == GGML_TYPE_Q6_K;
    constexpr size_t blk_bytes = KT_TILE_M * kq_bs_const<type>();
    constexpr int    NW        = 4;
    constexpr int    NQ        = ncols_tmpl * 16;
    constexpr int    NDS       = ncols_tmpl * 8;
    static_assert(NQ <= 256 && (ncols_tmpl >= 12 || NQ + NDS <= 256), "KQ lds_mv Y staging exceeds 256 threads");

    const int      lane     = threadIdx.x;
    const int      w        = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int      t        = lane + w * KT_TILE_M;
    const uint32_t blk_m    = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t split_id = __builtin_amdgcn_readfirstlane(blockIdx.y);
    const uint32_t split_k  = __builtin_amdgcn_readfirstlane(gridDim.y);
    const uint32_t col_tile = __builtin_amdgcn_readfirstlane(blockIdx.z);
    const uint32_t tok0     = col_tile * (uint32_t) ncols_tmpl;

    const uint32_t slab0   = has_gate ? blk_m : (blk_m * 2u);
    const uint32_t slab1   = has_gate ? blk_m : min(slab0 + 1u, ntiles - 1u);
    const uint32_t g_row0  = slab0 * KT_TILE_M + (uint32_t) lane;
    const uint32_t g_row1  = (slab0 + 1u) * KT_TILE_M + (uint32_t) lane;
    const bool     row0_ok = (g_row0 >= row_off) && (g_row0 < row_off + nrows_x);
    const bool     row1_ok = (g_row1 >= row_off) && (g_row1 < row_off + nrows_x);
    const uint32_t row0    = g_row0 - row_off;
    const uint32_t row1    = g_row1 - row_off;

    const char * slab0_ptr = vx + (size_t) slab0 * nb_total * blk_bytes;
    const char * slab1_ptr = (has_gate ? vgate : vx) + (size_t) slab1 * nb_total * blk_bytes;

    const uint32_t kb_per_split = (nb_total + split_k - 1u) / split_k;
    const uint32_t kb_start     = split_id * kb_per_split;
    const uint32_t kb_end       = min(nb_total, kb_start + kb_per_split);

    __shared__ union {
        struct {
            uint4 q [ncols_tmpl][8][2];
            half2 ds[ncols_tmpl][8];
        } y;
        float red[NW][4][KT_TILE_M];
    } smem;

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
                        const kqt_u4_a4  * q = (const kqt_u4_a4 *) (b.qs + x_half * 16);
                        px_q = make_uint4(q->x, q->y, q->z, q->w);
                        if (x_half == 0) {
                            px_ds = b.ds;
                        }
                    }
                } else {
                    if (load_q) {
                        const block_q8_1 & b = vy[(size_t) x_col * stride_col_y + (size_t) (kb * 8u + (uint32_t) x_sub)];
                        const kqt_u4_a4  * q = (const kqt_u4_a4 *) (b.qs + x_half * 16);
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

            int32_t sc0, sc1;
            float2  dm0_h0, dm0_h1, dm1_h0, dm1_h1;
            float   d60, d61, m20, m21;
            kq_load_chunk_meta<type>(tb0, lane, w, sc0, dm0_h0, dm0_h1, d60, m20);
            kq_load_chunk_meta<type>(tb1, lane, w, sc1, dm1_h0, dm1_h1, d61, m21);

#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                uint4 u0l, u0h, u1l, u1h;
                kq_load_chunk_qs_half<type>(tb0, lane, w, half, u0l, u0h);
                kq_load_chunk_qs_half<type>(tb1, lane, w, half, u1l, u1h);

                const int      sub = 2 * w + half;
                const uint32_t sp0 = ((uint32_t) sc0) >> (half * 16);
                const uint32_t sp1 = ((uint32_t) sc1) >> (half * 16);
                const float2   dm0 = (half == 0) ? dm0_h0 : dm0_h1;
                const float2   dm1 = (half == 0) ? dm1_h0 : dm1_h1;

                uint4 y_lo = smem.y.q[0][sub][0];
#pragma unroll
                for (int j = 0; j < ncols_tmpl; ++j) {
                    const uint4 y_hi = smem.y.q[j][sub][1];
                    const half2 y_ds = smem.y.ds[j][sub];
                    __builtin_amdgcn_sched_barrier(0);
                    int sa0 = 0, sb0 = 0, sa1 = 0, sb1 = 0;
                    int ma = 0, mb = 0;
                    sa0 = ggml_cuda_dp4a((int) u0l.x, (int) y_lo.x, sa0); sa1 = ggml_cuda_dp4a((int) u1l.x, (int) y_lo.x, sa1);
                    sa0 = ggml_cuda_dp4a((int) u0l.y, (int) y_lo.y, sa0); sa1 = ggml_cuda_dp4a((int) u1l.y, (int) y_lo.y, sa1);
                    sa0 = ggml_cuda_dp4a((int) u0l.z, (int) y_lo.z, sa0); sa1 = ggml_cuda_dp4a((int) u1l.z, (int) y_lo.z, sa1);
                    sa0 = ggml_cuda_dp4a((int) u0l.w, (int) y_lo.w, sa0); sa1 = ggml_cuda_dp4a((int) u1l.w, (int) y_lo.w, sa1);
                    if constexpr (is_q2k) {
                        ma = ggml_cuda_dp4a(0x01010101, (int) y_lo.x, ma);
                        ma = ggml_cuda_dp4a(0x01010101, (int) y_lo.y, ma);
                        ma = ggml_cuda_dp4a(0x01010101, (int) y_lo.z, ma);
                        ma = ggml_cuda_dp4a(0x01010101, (int) y_lo.w, ma);
                    }
                    if (j + 1 < ncols_tmpl) {
                        y_lo = smem.y.q[j + 1][sub][0];
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    if constexpr (is_d4) {
                        sb0 = ggml_cuda_dp4a((int) u0h.x, (int) y_hi.x, sb0); sb1 = ggml_cuda_dp4a((int) u1h.x, (int) y_hi.x, sb1);
                        sb0 = ggml_cuda_dp4a((int) u0h.y, (int) y_hi.y, sb0); sb1 = ggml_cuda_dp4a((int) u1h.y, (int) y_hi.y, sb1);
                        sb0 = ggml_cuda_dp4a((int) u0h.z, (int) y_hi.z, sb0); sb1 = ggml_cuda_dp4a((int) u1h.z, (int) y_hi.z, sb1);
                        sb0 = ggml_cuda_dp4a((int) u0h.w, (int) y_hi.w, sb0); sb1 = ggml_cuda_dp4a((int) u1h.w, (int) y_hi.w, sb1);
                        const float yd = __low2float(y_ds);
                        if constexpr (is_q2k) {
                            mb = ggml_cuda_dp4a(0x01010101, (int) y_hi.x, mb);
                            mb = ggml_cuda_dp4a(0x01010101, (int) y_hi.y, mb);
                            mb = ggml_cuda_dp4a(0x01010101, (int) y_hi.z, mb);
                            mb = ggml_cuda_dp4a(0x01010101, (int) y_hi.w, mb);
                            const int id0 = __mul24((int) (sp0 & 0xFu),        sa0) + __mul24((int) ((sp0 >> 8)  & 0xFu), sb0);
                            const int im0 = __mul24((int) ((sp0 >> 4) & 0xFu), ma)  + __mul24((int) ((sp0 >> 12) & 0xFu), mb);
                            const int id1 = __mul24((int) (sp1 & 0xFu),        sa1) + __mul24((int) ((sp1 >> 8)  & 0xFu), sb1);
                            const int im1 = __mul24((int) ((sp1 >> 4) & 0xFu), ma)  + __mul24((int) ((sp1 >> 12) & 0xFu), mb);
                            a0[j] = fmaf(yd, fmaf(d60, (float) id0, m20 * (float) im0), a0[j]);
                            a1[j] = fmaf(yd, fmaf(d61, (float) id1, m21 * (float) im1), a1[j]);
                        } else {
                            const int id0 = __mul24((int) (int8_t) (sp0 & 0xFFu), sa0) + __mul24((int) (int8_t) ((sp0 >> 8) & 0xFFu), sb0);
                            const int id1 = __mul24((int) (int8_t) (sp1 & 0xFFu), sa1) + __mul24((int) (int8_t) ((sp1 >> 8) & 0xFFu), sb1);
                            a0[j] = fmaf(d60 * yd, (float) id0, a0[j]);
                            a1[j] = fmaf(d61 * yd, (float) id1, a1[j]);
                        }
                    } else {
                        sa0 = ggml_cuda_dp4a((int) u0h.x, (int) y_hi.x, sa0); sa1 = ggml_cuda_dp4a((int) u1h.x, (int) y_hi.x, sa1);
                        sa0 = ggml_cuda_dp4a((int) u0h.y, (int) y_hi.y, sa0); sa1 = ggml_cuda_dp4a((int) u1h.y, (int) y_hi.y, sa1);
                        sa0 = ggml_cuda_dp4a((int) u0h.z, (int) y_hi.z, sa0); sa1 = ggml_cuda_dp4a((int) u1h.z, (int) y_hi.z, sa1);
                        sa0 = ggml_cuda_dp4a((int) u0h.w, (int) y_hi.w, sa0); sa1 = ggml_cuda_dp4a((int) u1h.w, (int) y_hi.w, sa1);
                        const float2 ds = __half22float2(y_ds);
                        a0[j] = fmaf(dm0.x * ds.x, (float) sa0, fmaf(dm0.y, ds.y, a0[j]));
                        a1[j] = fmaf(dm1.x * ds.x, (float) sa1, fmaf(dm1.y, ds.y, a1[j]));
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
                    const float res = kq_apply_glu(uv, gv, glu_op, glu_limit);
                    dst[id] = res;
                    if (q8_out != nullptr) {
                        float amax = warp_reduce_max<QK8_1>(fabsf(res));
                        const float  d   = amax / 127.0f;
                        const int8_t q   = amax == 0.0f ? 0 : (int8_t) roundf(res / d);
                        const int    sum = warp_reduce_sum<QK8_1>((int) q);
                        block_q8_1 & qb  = q8_out[(size_t) col * q8_stride_col + (size_t) slab0 * 2 + q_sub];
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

template <ggml_type type>
static __device__ __forceinline__ void kq_prefetch_hdr(
        const char * tb, const int tx, uint4 & pw_hdr, uint32_t & pw_d6) {
    if constexpr (type == GGML_TYPE_Q2_K) {
        pw_hdr = ((const uint4 *)    (tb + 4096))[tx];
        pw_d6  = ((const uint32_t *) (tb + 5120))[tx];
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        const uint2    slo = ((const uint2 *)    (tb + 6144))[tx];
        const uint32_t shi = ((const uint32_t *) (tb + 6656))[tx];
        pw_hdr = make_uint4(slo.x, slo.y, shi, 0u);
        pw_d6  = ((const uint16_t *) (tb + 6912))[tx];
    } else if constexpr (type == GGML_TYPE_Q4_K) {
        pw_hdr = ((const uint4 *) (tb + 8192))[tx];
    } else if constexpr (type == GGML_TYPE_Q5_K) {
        pw_hdr = ((const uint4 *) (tb + 10240))[tx];
    } else {
        pw_hdr = ((const uint4 *) (tb + 12288))[tx];
        pw_d6  = ((const uint16_t *) (tb + 13312))[tx];
    }
}

template <ggml_type type, typename DmArr, typename ScArr>
static __device__ __forceinline__ void kq_store_hdr(
        const uint4 & pw_hdr, const uint32_t pw_d6, const int c, const int tx,
        DmArr & sW_dm, ScArr & sW_sc6, float * sW_d6, float * sW_m2) {
    if constexpr (type == GGML_TYPE_Q2_K) {
        const uint32_t scp = (c == 0) ? pw_hdr.x : ((c == 1) ? pw_hdr.y : ((c == 2) ? pw_hdr.z : pw_hdr.w));
        sW_sc6[0][tx] = (uint16_t) (scp & 0xFFFFu);
        sW_sc6[1][tx] = (uint16_t) (scp >> 16);
        half2 dmh;
        memcpy(&dmh, &pw_d6, sizeof(dmh));
        const float2 dmf = __half22float2(dmh);
        sW_d6[tx] = dmf.x;
        sW_m2[tx] = -dmf.y;
    } else if constexpr (type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K) {
        uint32_t scp;
        if constexpr (type == GGML_TYPE_Q3_K) {
            const int4 sc4 = kq_q3_unpack_scales(pw_hdr.x, pw_hdr.y, pw_hdr.z);
            scp = (uint32_t) ((c == 0) ? sc4.x : ((c == 1) ? sc4.y : ((c == 2) ? sc4.z : sc4.w)));
        } else {
            scp = (c == 0) ? pw_hdr.x : ((c == 1) ? pw_hdr.y : ((c == 2) ? pw_hdr.z : pw_hdr.w));
        }
        sW_sc6[0][tx] = (uint16_t) (scp & 0xFFFFu);
        sW_sc6[1][tx] = (uint16_t) (scp >> 16);
        sW_d6[tx]     = __half2float(__ushort_as_half((uint16_t) pw_d6));
        GGML_UNUSED(sW_m2);
    } else {
        const uint32_t sel = 0x05040100u + 0x02020202u * (uint32_t) (c & 1);
        const bool     hi  = c >= 2;
        const uint32_t m6  = hi ? 0x30303030u : 0x3F3F3F3Fu;
        const uint32_t q6  = ggml_hip_perm(pw_hdr.z, pw_hdr.y, sel) >> (hi ? 2 : 0);
        const uint32_t q4  = ggml_hip_perm(pw_hdr.w >> 4, pw_hdr.w, sel) & 0x0F0F0F0Fu;
        const uint32_t scm = (q6 & m6) | (q4 & ~m6);
        const float dx     = __half2float(__ushort_as_half((uint16_t) (pw_hdr.x & 0xFFFFu)));
        const float dy     = __half2float(__ushort_as_half((uint16_t) (pw_hdr.x >> 16)));
        sW_dm[0][tx] = make_float2(dx * (float) (scm & 0xFFu),        -dy * (float) ((scm >> 16) & 0xFFu));
        sW_dm[1][tx] = make_float2(dx * (float) ((scm >> 8) & 0xFFu), -dy * (float) ((scm >> 24) & 0xFFu));
        GGML_UNUSED(sW_m2);
    }
}

template <ggml_type type>
static __device__ __forceinline__ void kq_prefetch_half_q(
        const char * tb, const int c, const int half_idx, const int tx, uint4 & pw_q, uint4 & pw_qh) {
    if constexpr (type == GGML_TYPE_Q2_K) {
        const int h = c >> 1;
        pw_q = ((const uint4 *) (tb + (size_t) (2 * h + half_idx) * 1024))[tx];
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        const int h = c >> 1;
        pw_q  = ((const uint4 *) (tb + (size_t) (2 * h + half_idx) * 1024))[tx];
        pw_qh = ((const uint4 *) (tb + 4096 + (size_t) half_idx * 1024))[tx];
    } else if constexpr (type == GGML_TYPE_Q4_K) {
        pw_q = ((const uint4 *) (tb + (size_t) (2 * c + half_idx) * 1024))[tx];
    } else if constexpr (type == GGML_TYPE_Q5_K) {
        pw_q  = ((const uint4 *) (tb + (size_t) (2 * c + half_idx) * 1024))[tx];
        pw_qh = ((const uint4 *) (tb + 8192 + (size_t) half_idx * 1024))[tx];
    } else {
        const int h = c >> 1;
        pw_q  = ((const uint4 *) (tb + (size_t) (2 * c + half_idx) * 1024))[tx];
        pw_qh = ((const uint4 *) (tb + 8192 + (size_t) (2 * h + half_idx) * 1024))[tx];
    }
}

#define KQGM_BM 64
#define KQGM_BK 4

// Sized tiles (BN=24..96) with split-K keep 17..96 columns near peak occupancy.
template <ggml_type type, int CW, int TN, bool has_gate>
__launch_bounds__(256, 2)
static __global__ void mul_mat_kq_t64_gemm_mid(
        const char * __restrict__ w_up, const char * __restrict__ w_gate,
        const block_q8_1_mmq * __restrict__ xq, float * __restrict__ y,
        float * __restrict__ split_buf, uint32_t * __restrict__ split_cnt,
        const float * __restrict__ x_bias, const float * __restrict__ gate_bias,
        const ggml_glu_op glu_op, const float glu_limit,
        const uint32_t nb_sb, const uint32_t nrows_x, const uint32_t row_off, const uint32_t n_tok, const uint32_t dst_s1) {
#if defined(GCN)
    constexpr bool   is_q2k    = type == GGML_TYPE_Q2_K;
    constexpr bool   is_d4     = (is_q2k || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K);
    constexpr size_t blk_bytes = KT_TILE_M * kq_bs_const<type>();
    constexpr int    BN        = CW * TN;
    constexpr int    NROW      = CW / 4;
    constexpr int    X_TOTAL   = BN * KQGM_BK;
    constexpr bool   PREF_X1   = (X_TOTAL <= 256) && !(has_gate && BN >= 40);
    constexpr bool   PREF_X2   = !has_gate && (X_TOTAL > 256) && (X_TOTAL <= 512);

    const int tx = threadIdx.x;
    const int ty = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int t  = tx + (int) threadIdx.y * 64;

    const uint32_t slab_id     = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t split_id    = __builtin_amdgcn_readfirstlane(blockIdx.y);
    const uint32_t split_k     = __builtin_amdgcn_readfirstlane(gridDim.y);
    const uint32_t col_tile    = __builtin_amdgcn_readfirstlane(blockIdx.z);
    const uint32_t g_row0      = slab_id * KQGM_BM;
    const uint32_t tok0        = col_tile * (uint32_t) BN;
    const size_t   soff        = (size_t) slab_id * nb_sb * blk_bytes;
    const uint32_t total_steps = nb_sb * 2u;

    const uint32_t step_per_split = (total_steps + split_k - 1u) / split_k;
    const uint32_t step_start     = split_id * step_per_split;
    const uint32_t step_end       = min(total_steps, step_start + step_per_split);

    __shared__ uint4 sW_lo[KQGM_BK][KQGM_BM];
    __shared__ uint4 sW_hi[KQGM_BK][KQGM_BM];
    __shared__ __align__(16) float2   sW_dm [is_d4 ? 1 : KQGM_BK][(!is_d4 || is_q2k) ? KQGM_BM : 1];
    __shared__ __align__(8)  uint16_t sW_sc6[is_d4 ? KQGM_BK : 1][is_d4 ? KQGM_BM : 1];
    __shared__ __align__(16) float    sW_d6 [(is_d4 && !is_q2k) ? KQGM_BM : 1];
    __shared__ uint4    sXq_lo[KQGM_BK][BN + 2];
    __shared__ uint4    sXq_hi[KQGM_BK][BN + 2];
    __shared__ half2    sXds  [KQGM_BK][BN + 4];
    __shared__ uint32_t sXsum [is_q2k ? KQGM_BK : 1][is_q2k ? (BN + 4) : 1];
    __shared__ uint32_t s_done;

    const int lj     = tx & (CW - 1);
    const int rh     = tx / CW;
    const int r_base = (int) threadIdx.y * 16 + rh * NROW;

    float acc[NROW][TN] = {};
    [[maybe_unused]] float acc_up[has_gate ? NROW : 1][has_gate ? TN : 1] = {};

    uint4    pw_q   = make_uint4(0, 0, 0, 0);
    uint4    pw_qh  = make_uint4(0, 0, 0, 0);
    uint4    pw_hdr = make_uint4(0, 0, 0, 0);
    uint32_t pw_d6  = 0u;
    uint4    px_lo  = make_uint4(0, 0, 0, 0);
    uint4    px_hi  = make_uint4(0, 0, 0, 0);
    half2    px_ds  = make_half2(0.0f, 0.0f);
    uint4    px_lo1 = make_uint4(0, 0, 0, 0);
    uint4    px_hi1 = make_uint4(0, 0, 0, 0);
    half2    px_ds1 = make_half2(0.0f, 0.0f);

    const auto prefetch_w = [&] __attribute__((always_inline)) (const char * slab, const uint32_t step) {
        const uint32_t kb       = step >> 1;
        const int      h        = (int) (step & 1u);
        const int      c        = 2 * h + (ty >> 1);
        const int      half_idx = ty & 1;
        const char   * tb       = slab + (size_t) kb * blk_bytes;
        kq_prefetch_half_q<type>(tb, c, half_idx, tx, pw_q, pw_qh);
        if (ty == 0) {
            kq_prefetch_hdr<type>(tb, tx, pw_hdr, pw_d6);
        }
    };

    const auto store_w = [&] __attribute__((always_inline)) (const uint32_t step) {
        const int h   = (int) (step & 1u);
        const int c   = 2 * h + (ty >> 1);
        const int kk0 = (ty >> 1) * 2;
        {
            uint4 u0, u1;
            kq_unpack_lane_pair<type>(pw_q, pw_qh, c, u0, u1);
            if ((ty & 1) == 0) {
                sW_lo[kk0 + 0][tx] = u0;
                sW_lo[kk0 + 1][tx] = u1;
            } else {
                sW_hi[kk0 + 0][tx] = u0;
                sW_hi[kk0 + 1][tx] = u1;
            }
        }
        if (ty == 0) {
            if constexpr (is_q2k) {
                const uint32_t scp0 = (h == 0) ? pw_hdr.x : pw_hdr.z;
                const uint32_t scp1 = (h == 0) ? pw_hdr.y : pw_hdr.w;
                sW_sc6[0][tx] = (uint16_t) (scp0 & 0xFFFFu);
                sW_sc6[1][tx] = (uint16_t) (scp0 >> 16);
                sW_sc6[2][tx] = (uint16_t) (scp1 & 0xFFFFu);
                sW_sc6[3][tx] = (uint16_t) (scp1 >> 16);
                half2 dmh;
                memcpy(&dmh, &pw_d6, sizeof(dmh));
                const float2 dmf = __half22float2(dmh);
                sW_dm[0][tx] = make_float2(dmf.x, -dmf.y);
            } else if constexpr (is_d4) {
                uint32_t scp0, scp1;
                if constexpr (type == GGML_TYPE_Q3_K) {
                    const int4 sc4 = kq_q3_unpack_scales(pw_hdr.x, pw_hdr.y, pw_hdr.z);
                    scp0 = (uint32_t) (h == 0 ? sc4.x : sc4.z);
                    scp1 = (uint32_t) (h == 0 ? sc4.y : sc4.w);
                } else {
                    scp0 = (h == 0) ? pw_hdr.x : pw_hdr.z;
                    scp1 = (h == 0) ? pw_hdr.y : pw_hdr.w;
                }
                sW_sc6[0][tx] = (uint16_t) (scp0 & 0xFFFFu);
                sW_sc6[1][tx] = (uint16_t) (scp0 >> 16);
                sW_sc6[2][tx] = (uint16_t) (scp1 & 0xFFFFu);
                sW_sc6[3][tx] = (uint16_t) (scp1 >> 16);
                sW_d6[tx]     = __half2float(__ushort_as_half((uint16_t) pw_d6));
            } else {
                const bool     hi = (h != 0);
                const uint32_t m6 = hi ? 0x30303030u : 0x3F3F3F3Fu;
                const float    dx = __half2float(__ushort_as_half((uint16_t) (pw_hdr.x & 0xFFFFu)));
                const float    dy = __half2float(__ushort_as_half((uint16_t) (pw_hdr.x >> 16)));
                const uint32_t q6_0 = ggml_hip_perm(pw_hdr.z, pw_hdr.y, 0x05040100u) >> (hi ? 2 : 0);
                const uint32_t q4_0 = ggml_hip_perm(pw_hdr.w >> 4, pw_hdr.w, 0x05040100u) & 0x0F0F0F0Fu;
                const uint32_t scm0 = (q6_0 & m6) | (q4_0 & ~m6);
                sW_dm[0][tx] = make_float2(dx * (float) (scm0 & 0xFFu),        -dy * (float) ((scm0 >> 16) & 0xFFu));
                sW_dm[1][tx] = make_float2(dx * (float) ((scm0 >> 8) & 0xFFu), -dy * (float) ((scm0 >> 24) & 0xFFu));
                const uint32_t q6_1 = ggml_hip_perm(pw_hdr.z, pw_hdr.y, 0x07060302u) >> (hi ? 2 : 0);
                const uint32_t q4_1 = ggml_hip_perm(pw_hdr.w >> 4, pw_hdr.w, 0x07060302u) & 0x0F0F0F0Fu;
                const uint32_t scm1 = (q6_1 & m6) | (q4_1 & ~m6);
                sW_dm[2][tx] = make_float2(dx * (float) (scm1 & 0xFFu),        -dy * (float) ((scm1 >> 16) & 0xFFu));
                sW_dm[3][tx] = make_float2(dx * (float) ((scm1 >> 8) & 0xFFu), -dy * (float) ((scm1 >> 24) & 0xFFu));
            }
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

    const auto write_x_slot = [&] __attribute__((always_inline)) (const int lk, const int col_l, const uint4 q0, const uint4 q1, const half2 ds) {
        sXq_lo[lk][col_l] = q0;
        sXq_hi[lk][col_l] = q1;
        sXds  [lk][col_l] = ds;
        if constexpr (is_q2k) {
            int sl = 0, sh = 0;
            sl = ggml_cuda_dp4a(0x01010101, (int) q0.x, sl);
            sl = ggml_cuda_dp4a(0x01010101, (int) q0.y, sl);
            sl = ggml_cuda_dp4a(0x01010101, (int) q0.z, sl);
            sl = ggml_cuda_dp4a(0x01010101, (int) q0.w, sl);
            sh = ggml_cuda_dp4a(0x01010101, (int) q1.x, sh);
            sh = ggml_cuda_dp4a(0x01010101, (int) q1.y, sh);
            sh = ggml_cuda_dp4a(0x01010101, (int) q1.z, sh);
            sh = ggml_cuda_dp4a(0x01010101, (int) q1.w, sh);
            sXsum[lk][col_l] = ((uint32_t) (uint16_t) (int16_t) sl) | (((uint32_t) (uint16_t) (int16_t) sh) << 16);
        }
    };

    const auto load_x_elem = [&] __attribute__((always_inline)) (const int e, const block_q8_1_mmq * x_grp) {
        const int      col_l = e >> 2;
        const int      lk    = e & 3;
        const uint32_t col   = tok0 + (uint32_t) col_l;
        if (col < n_tok) {
            const block_q8_1_mmq & b = x_grp[col];
            const uint4          * q = (const uint4 *) (b.qs + lk * QK8_1);
            write_x_slot(lk, col_l, q[0], q[1], b.ds4[lk]);
        } else {
            sXq_lo[lk][col_l] = make_uint4(0, 0, 0, 0);
            sXq_hi[lk][col_l] = make_uint4(0, 0, 0, 0);
            sXds  [lk][col_l] = make_half2(0.0f, 0.0f);
            if constexpr (is_q2k) {
                sXsum[lk][col_l] = 0u;
            }
        }
    };

    const auto store_x = [&] __attribute__((always_inline)) (const block_q8_1_mmq * x_grp) {
        if constexpr (PREF_X1) {
            if (X_TOTAL == 256 || t < X_TOTAL) {
                write_x_slot(t & 3, t >> 2, px_lo, px_hi, px_ds);
            }
        } else if constexpr (PREF_X2) {
            write_x_slot(t & 3, t >> 2, px_lo, px_hi, px_ds);
            if (t < X_TOTAL - 256) {
                const int e1 = t + 256;
                write_x_slot(e1 & 3, e1 >> 2, px_lo1, px_hi1, px_ds1);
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
        for (int kk = 0; kk < KQGM_BK; ++kk) {
            int    xq32[TN][8];
            float2 xds [TN];
            int    xsl [is_q2k ? TN : 1];
            int    xsh [is_q2k ? TN : 1];
#pragma unroll
            for (int n = 0; n < TN; ++n) {
                const int   xc = n * CW + lj;
                const uint4 xl = sXq_lo[kk][xc];
                const uint4 xh = sXq_hi[kk][xc];
                xq32[n][0] = (int) xl.x; xq32[n][1] = (int) xl.y;
                xq32[n][2] = (int) xl.z; xq32[n][3] = (int) xl.w;
                xq32[n][4] = (int) xh.x; xq32[n][5] = (int) xh.y;
                xq32[n][6] = (int) xh.z; xq32[n][7] = (int) xh.w;
                if constexpr (is_d4) {
                    xds[n] = make_float2(__low2float(sXds[kk][xc]), 0.0f);
                } else {
                    xds[n] = __half22float2(sXds[kk][xc]);
                }
                if constexpr (is_q2k) {
                    const uint32_t xs = sXsum[kk][xc];
                    xsl[n] = (int) (int16_t) (xs & 0xFFFFu);
                    xsh[n] = (int) (int16_t) (xs >> 16);
                }
            }
            uint4 wlo = sW_lo[kk][r_base];
            uint4 whi = sW_hi[kk][r_base];
            if constexpr (is_q2k) {
                if constexpr (NROW == 2) {
                    const uint32_t   sc2 = *(const uint32_t *) &sW_sc6[kk][r_base];
                    const uint16_t   scp[2] = { (uint16_t) (sc2 & 0xFFFFu), (uint16_t) (sc2 >> 16) };
                    const uint4      dm0 = *(const uint4 *) &sW_dm[0][r_base];
                    const float2     dmf[2] = { ((const float2 *) &dm0)[0], ((const float2 *) &dm0)[1] };
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const uint4 wl = wlo;
                        const uint4 wh = whi;
                        if (r == 0) {
                            wlo = sW_lo[kk][r_base + 1];
                            whi = sW_hi[kk][r_base + 1];
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        const uint16_t sc  = scp[r];
                        const int      sc0 = (int) (sc & 0xFu);
                        const int      m0  = (int) ((sc >> 4) & 0xFu);
                        const int      sc1 = (int) ((sc >> 8) & 0xFu);
                        const int      m1  = (int) ((sc >> 12) & 0xFu);
                        const float2   dm  = dmf[r];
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
                            const int id = __mul24(sc0, ilo) + __mul24(sc1, ihi);
                            const int im = __mul24(m0, xsl[n]) + __mul24(m1, xsh[n]);
                            acc_out[r][n] = fmaf(xds[n].x, fmaf(dm.x, (float) id, dm.y * (float) im), acc_out[r][n]);
                        }
                    }
                } else {
                    const uint2 * sp  = (const uint2 *) &sW_sc6[kk][r_base];
                    const uint4 * dmp = (const uint4 *) &sW_dm[0][r_base];
#pragma unroll
                    for (int g = 0; g < NROW; g += 4) {
                        const uint2      sc4 = sp[g / 4];
                        const uint16_t * scp = (const uint16_t *) &sc4;
                        const uint4      dm0 = dmp[g / 2 + 0];
                        const uint4      dm1 = dmp[g / 2 + 1];
                        const float2     dmf[4] = {
                            ((const float2 *) &dm0)[0], ((const float2 *) &dm0)[1],
                            ((const float2 *) &dm1)[0], ((const float2 *) &dm1)[1]
                        };
#pragma unroll
                        for (int rr = 0; rr < 4; ++rr) {
                            const int      r   = g + rr;
                            const uint4    wl  = wlo;
                            const uint4    wh  = whi;
                            if (r + 1 < NROW) {
                                wlo = sW_lo[kk][r_base + r + 1];
                                whi = sW_hi[kk][r_base + r + 1];
                            }
                            __builtin_amdgcn_sched_barrier(0);
                            const uint16_t sc  = scp[rr];
                            const int      sc0 = (int) (sc & 0xFu);
                            const int      m0  = (int) ((sc >> 4) & 0xFu);
                            const int      sc1 = (int) ((sc >> 8) & 0xFu);
                            const int      m1  = (int) ((sc >> 12) & 0xFu);
                            const float2   dm  = dmf[rr];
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
                                const int id = __mul24(sc0, ilo) + __mul24(sc1, ihi);
                                const int im = __mul24(m0, xsl[n]) + __mul24(m1, xsh[n]);
                                acc_out[r][n] = fmaf(xds[n].x, fmaf(dm.x, (float) id, dm.y * (float) im), acc_out[r][n]);
                            }
                        }
                    }
                }
            } else if constexpr (is_d4) {
                if constexpr (NROW == 2) {
                    const uint32_t sc2 = *(const uint32_t *) &sW_sc6[kk][r_base];
                    const uint16_t scp[2] = { (uint16_t) (sc2 & 0xFFFFu), (uint16_t) (sc2 >> 16) };
                    const float2   d2  = *(const float2 *) &sW_d6[r_base];
                    const float    df[2] = { d2.x, d2.y };
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const uint4 wl = wlo;
                        const uint4 wh = whi;
                        if (r == 0) {
                            wlo = sW_lo[kk][r_base + 1];
                            whi = sW_hi[kk][r_base + 1];
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        const uint16_t sc  = scp[r];
                        const int      sc0 = (int) (int8_t) (sc & 0xFFu);
                        const int      sc1 = (int) (int8_t) (sc >> 8);
                        const float    wd  = df[r];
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
                            const int id = __mul24(sc0, ilo) + __mul24(sc1, ihi);
                            acc_out[r][n] = fmaf(wd * xds[n].x, (float) id, acc_out[r][n]);
                        }
                    }
                } else {
                    const uint2  * sp = (const uint2 *)  &sW_sc6[kk][r_base];
                    const float4 * dp = (const float4 *) &sW_d6[r_base];
#pragma unroll
                    for (int g = 0; g < NROW; g += 4) {
                        const uint2      sc4 = sp[g / 4];
                        const uint16_t * scp = (const uint16_t *) &sc4;
                        const float4     d4  = dp[g / 4];
                        const float    * df  = (const float *) &d4;
#pragma unroll
                        for (int rr = 0; rr < 4; ++rr) {
                            const int      r   = g + rr;
                            const uint4    wl  = wlo;
                            const uint4    wh  = whi;
                            if (r + 1 < NROW) {
                                wlo = sW_lo[kk][r_base + r + 1];
                                whi = sW_hi[kk][r_base + r + 1];
                            }
                            __builtin_amdgcn_sched_barrier(0);
                            const uint16_t sc  = scp[rr];
                            const int      sc0 = (int) (int8_t) (sc & 0xFFu);
                            const int      sc1 = (int) (int8_t) (sc >> 8);
                            const float    wd  = df[rr];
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
                                const int id = __mul24(sc0, ilo) + __mul24(sc1, ihi);
                                acc_out[r][n] = fmaf(wd * xds[n].x, (float) id, acc_out[r][n]);
                            }
                        }
                    }
                }
            } else {
                const uint4 * dmp = (const uint4 *) &sW_dm[kk][r_base];
#pragma unroll
                for (int g = 0; g < NROW; g += 2) {
                    const uint4    dm2 = dmp[g / 2];
                    const float2 * dmf = (const float2 *) &dm2;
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
                        const float2 dm = dmf[rr];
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
                            acc_out[r][n] = fmaf(dm.x * xds[n].x, (float) id, fmaf(dm.y, xds[n].y, acc_out[r][n]));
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
            constexpr size_t tile_elems = (size_t) KQGM_BM * BN;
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
                        y[id] = kq_apply_glu(uv, gv, glu_op, glu_limit);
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

#define KQG_BM  64
#define KQG_BN  128
#define KQG_BK  4
#define KQG_CW  64
#define KQG_TN  2
#define KQG_NRL 4

struct kqt_xrow {
    uint4 q[KQG_BK][2];
    uint4 pad; // Pad to 144 B for bank-conflict-free LDS reads; Q2_K reuses pad for x sums.
};

static __device__ __forceinline__ int kqt_sx_swizzle(const int lr) {
    const int n  = lr >> 6;
    int       tx = lr & 63;
    tx ^= (tx >> 5) << 4;
    return (n << 6) | tx;
}

template <ggml_type type>
__launch_bounds__(KQG_CW * KQG_NRL, 2)
static __global__ void mul_mat_kq_t64_gemm128(
        const char * __restrict__ w, const block_q8_1_mmq * __restrict__ xq, float * __restrict__ y,
        const uint32_t nb_sb, const uint32_t nrows_x, const uint32_t row_off, const uint32_t n_tok, const uint32_t dst_s1,
        const bool vec_ok) {
#if defined(GCN)
    constexpr bool   is_q2k    = type == GGML_TYPE_Q2_K;
    constexpr bool   is_d4     = (is_q2k || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K);
    constexpr size_t blk_bytes = KT_TILE_M * kq_bs_const<type>();
    constexpr int    NROW      = KQG_BM / KQG_NRL;
    constexpr int    NTHREADS  = KQG_CW * KQG_NRL;
    constexpr int    X_EPT     = KQG_BN * KQG_BK / NTHREADS;

    const int tx = threadIdx.x;
    const int ty = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int t  = tx + ty * KQG_CW;

    const uint32_t slab_id     = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t row0        = slab_id * KQG_BM;
    const uint32_t tok0        = __builtin_amdgcn_readfirstlane(blockIdx.y) * KQG_BN;
    const char *   slab        = w + (size_t) slab_id * nb_sb * blk_bytes;
    const uint32_t total_steps = nb_sb * 2u;

    __shared__ uint4 sW_lo[KQG_BK][KQG_BM];
    __shared__ uint4 sW_hi[KQG_BK][KQG_BM];
    __shared__ __align__(16) float2   sW_dm [is_d4 ? 1 : KQG_BK][(!is_d4 || is_q2k) ? KQG_BM : 1];
    __shared__ __align__(16) uint16_t sW_sc6[is_d4 ? KQG_BK : 1][is_d4 ? KQG_BM : 1];
    __shared__ __align__(16) float    sW_d6 [(is_d4 && !is_q2k) ? KQG_BM : 1];
    __shared__ kqt_xrow sXq [KQG_BN];
    __shared__ half2    sXds[KQG_BN][KQG_BK + 1];

    float acc[NROW][KQG_TN] = {};

    uint4    pw_q  = make_uint4(0, 0, 0, 0);
    uint4    pw_qh = make_uint4(0, 0, 0, 0);
    uint4    pw_hdr = make_uint4(0, 0, 0, 0);
    uint32_t pw_d6  = 0u;
    uint4    px_lo[X_EPT];
    uint4    px_hi[X_EPT];
    half2    px_ds[X_EPT];

    const auto prefetch = [&] __attribute__((always_inline)) (
            const uint32_t step, const block_q8_1_mmq * x_grp, auto checked_tag) {
        constexpr bool checked = decltype(checked_tag)::value;
        const uint32_t kb       = step >> 1;
        const int      h        = (int) (step & 1u);
        const int      c        = 2 * h + (ty >> 1);
        const int      half_idx = ty & 1;
        const char *   tb       = slab + (size_t) kb * blk_bytes;

        kq_prefetch_half_q<type>(tb, c, half_idx, tx, pw_q, pw_qh);
        if constexpr (type == GGML_TYPE_Q4_K) {
            if (ty == 0) {
                kq_prefetch_hdr<type>(tb, tx, pw_hdr, pw_d6);
            }
        }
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
        const uint32_t kb  = step >> 1;
        const int      h   = (int) (step & 1u);
        const int      c   = 2 * h + (ty >> 1);
        const int      kk0 = (ty >> 1) * 2;
        uint4 u0, u1;
        kq_unpack_lane_pair<type>(pw_q, pw_qh, c, u0, u1);
        if ((ty & 1) == 0) {
            sW_lo[kk0 + 0][tx] = u0;
            sW_lo[kk0 + 1][tx] = u1;
        } else {
            sW_hi[kk0 + 0][tx] = u0;
            sW_hi[kk0 + 1][tx] = u1;
        }
        if (ty == 0) {
            uint4    hdr = pw_hdr;
            uint32_t d6  = pw_d6;
            if constexpr (type != GGML_TYPE_Q4_K) {
                const char * tb = slab + (size_t) kb * blk_bytes;
                kq_prefetch_hdr<type>(tb, tx, hdr, d6);
            }
            if constexpr (is_q2k) {
                const uint32_t scp0 = (h == 0) ? hdr.x : hdr.z;
                const uint32_t scp1 = (h == 0) ? hdr.y : hdr.w;
                sW_sc6[0][tx] = (uint16_t) (scp0 & 0xFFFFu);
                sW_sc6[1][tx] = (uint16_t) (scp0 >> 16);
                sW_sc6[2][tx] = (uint16_t) (scp1 & 0xFFFFu);
                sW_sc6[3][tx] = (uint16_t) (scp1 >> 16);
                half2 dmh;
                memcpy(&dmh, &d6, sizeof(dmh));
                const float2 dmf = __half22float2(dmh);
                sW_dm[0][tx] = make_float2(dmf.x, -dmf.y);
            } else if constexpr (is_d4) {
                uint32_t scp0, scp1;
                if constexpr (type == GGML_TYPE_Q3_K) {
                    const int4 sc4 = kq_q3_unpack_scales(hdr.x, hdr.y, hdr.z);
                    scp0 = (uint32_t) (h == 0 ? sc4.x : sc4.z);
                    scp1 = (uint32_t) (h == 0 ? sc4.y : sc4.w);
                } else {
                    scp0 = (h == 0) ? hdr.x : hdr.z;
                    scp1 = (h == 0) ? hdr.y : hdr.w;
                }
                sW_sc6[0][tx] = (uint16_t) (scp0 & 0xFFFFu);
                sW_sc6[1][tx] = (uint16_t) (scp0 >> 16);
                sW_sc6[2][tx] = (uint16_t) (scp1 & 0xFFFFu);
                sW_sc6[3][tx] = (uint16_t) (scp1 >> 16);
                sW_d6[tx]     = __half2float(__ushort_as_half((uint16_t) d6));
            } else {
                const bool     hi = (h != 0);
                const uint32_t m6 = hi ? 0x30303030u : 0x3F3F3F3Fu;
                const float    dx = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu)));
                const float    dy = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
                const uint32_t q6_0 = ggml_hip_perm(hdr.z, hdr.y, 0x05040100u) >> (hi ? 2 : 0);
                const uint32_t q4_0 = ggml_hip_perm(hdr.w >> 4, hdr.w, 0x05040100u) & 0x0F0F0F0Fu;
                const uint32_t scm0 = (q6_0 & m6) | (q4_0 & ~m6);
                sW_dm[0][tx] = make_float2(dx * (float) (scm0 & 0xFFu),        -dy * (float) ((scm0 >> 16) & 0xFFu));
                sW_dm[1][tx] = make_float2(dx * (float) ((scm0 >> 8) & 0xFFu), -dy * (float) ((scm0 >> 24) & 0xFFu));
                const uint32_t q6_1 = ggml_hip_perm(hdr.z, hdr.y, 0x07060302u) >> (hi ? 2 : 0);
                const uint32_t q4_1 = ggml_hip_perm(hdr.w >> 4, hdr.w, 0x07060302u) & 0x0F0F0F0Fu;
                const uint32_t scm1 = (q6_1 & m6) | (q4_1 & ~m6);
                sW_dm[2][tx] = make_float2(dx * (float) (scm1 & 0xFFu),        -dy * (float) ((scm1 >> 16) & 0xFFu));
                sW_dm[3][tx] = make_float2(dx * (float) ((scm1 >> 8) & 0xFFu), -dy * (float) ((scm1 >> 24) & 0xFFu));
            }
        }
#pragma unroll
        for (int i = 0; i < X_EPT; ++i) {
            const int e   = t + i * NTHREADS;
            const int swz = kqt_sx_swizzle(e >> 2);
            const int lk  = e & 3;
            sXq [swz].q[lk][0] = px_lo[i];
            sXq [swz].q[lk][1] = px_hi[i];
            sXds[swz][lk]      = px_ds[i];
            if constexpr (is_q2k) {
                int sl = 0, sh = 0;
                sl = ggml_cuda_dp4a(0x01010101, (int) px_lo[i].x, sl);
                sl = ggml_cuda_dp4a(0x01010101, (int) px_lo[i].y, sl);
                sl = ggml_cuda_dp4a(0x01010101, (int) px_lo[i].z, sl);
                sl = ggml_cuda_dp4a(0x01010101, (int) px_lo[i].w, sl);
                sh = ggml_cuda_dp4a(0x01010101, (int) px_hi[i].x, sh);
                sh = ggml_cuda_dp4a(0x01010101, (int) px_hi[i].y, sh);
                sh = ggml_cuda_dp4a(0x01010101, (int) px_hi[i].z, sh);
                sh = ggml_cuda_dp4a(0x01010101, (int) px_hi[i].w, sh);
                ((uint32_t *) &sXq[swz].pad)[lk] =
                    ((uint32_t) (uint16_t) (int16_t) sl) | (((uint32_t) (uint16_t) (int16_t) sh) << 16);
            }
        }
    };

    const int sxc0 = kqt_sx_swizzle(tx);

    const auto compute = [&] __attribute__((always_inline)) () {
        const int r0 = ty * NROW;
#pragma unroll 1
        for (int kk = 0; kk < KQG_BK; ++kk) {
            int      xq32[KQG_TN][8];
            float2   xds [KQG_TN];
            uint32_t xsum[KQG_TN];
#pragma unroll
            for (int n = 0; n < KQG_TN; ++n) {
                const int   xc = sxc0 + n * KQG_CW;
                const uint4 xl = sXq[xc].q[kk][0];
                const uint4 xh = sXq[xc].q[kk][1];
                xq32[n][0] = (int) xl.x; xq32[n][1] = (int) xl.y;
                xq32[n][2] = (int) xl.z; xq32[n][3] = (int) xl.w;
                xq32[n][4] = (int) xh.x; xq32[n][5] = (int) xh.y;
                xq32[n][6] = (int) xh.z; xq32[n][7] = (int) xh.w;
                const half2 h2 = sXds[xc][kk];
                if constexpr (is_d4) {
                    xds[n] = make_float2(__low2float(h2), 0.0f);
                    if constexpr (is_q2k) {
                        xsum[n] = ((const uint32_t *) &sXq[xc].pad)[kk];
                    } else {
                        xsum[n] = 0u;
                    }
                } else {
                    xds[n]  = __half22float2(h2);
                    xsum[n] = 0u;
                }
            }
            uint4 wlo = sW_lo[kk][r0];
            uint4 whi = sW_hi[kk][r0];
            if constexpr (is_q2k) {
                const uint2 * sp = (const uint2 *) &sW_sc6[kk][r0];
#pragma unroll
                for (int g = 0; g < NROW; g += 4) {
                    const uint2      sc4 = sp[g / 4];
                    const uint16_t * sc  = (const uint16_t *) &sc4;
#pragma unroll
                    for (int rr = 0; rr < 4; ++rr) {
                        const int    r   = g + rr;
                        const uint4  wl  = wlo;
                        const uint4  wh  = whi;
                        if (r + 1 < NROW) {
                            wlo = sW_lo[kk][r0 + r + 1];
                            whi = sW_hi[kk][r0 + r + 1];
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        const uint16_t scp = sc[rr];
                        const float2   wdm = sW_dm[0][r0 + r];
                        const int sc0 = (int) (scp & 0xFu);
                        const int sc1 = (int) ((scp >> 8) & 0xFu);
                        const int m0  = (int) ((scp >> 4) & 0xFu);
                        const int m1  = (int) ((scp >> 12) & 0xFu);
#pragma unroll
                        for (int n = 0; n < KQG_TN; ++n) {
                            int ilo = 0, ihi = 0;
                            ilo = ggml_cuda_dp4a((int) wl.x, xq32[n][0], ilo);
                            ihi = ggml_cuda_dp4a((int) wh.x, xq32[n][4], ihi);
                            ilo = ggml_cuda_dp4a((int) wl.y, xq32[n][1], ilo);
                            ihi = ggml_cuda_dp4a((int) wh.y, xq32[n][5], ihi);
                            ilo = ggml_cuda_dp4a((int) wl.z, xq32[n][2], ilo);
                            ihi = ggml_cuda_dp4a((int) wh.z, xq32[n][6], ihi);
                            ilo = ggml_cuda_dp4a((int) wl.w, xq32[n][3], ilo);
                            ihi = ggml_cuda_dp4a((int) wh.w, xq32[n][7], ihi);
                            const int id = __mul24(sc0, ilo) + __mul24(sc1, ihi);
                            const int im = __mul24(m0, (int) (int16_t) (xsum[n] & 0xFFFFu))
                                         + __mul24(m1, (int) (int16_t) (xsum[n] >> 16));
                            acc[r][n] = fmaf(xds[n].x, fmaf(wdm.x, (float) id, wdm.y * (float) im), acc[r][n]);
                        }
                    }
                }
            } else if constexpr (is_d4) {
                const uint2  * sp = (const uint2 *)  &sW_sc6[kk][r0];
                const float2 * dp = (const float2 *) &sW_d6[r0];
#pragma unroll
                for (int g = 0; g < NROW; g += 4) {
                    const uint2      sc4 = sp[g / 4];
                    const uint16_t * sc  = (const uint16_t *) &sc4;
#pragma unroll
                    for (int h2 = 0; h2 < 2; ++h2) {
                        const float2  df2 = dp[g / 2 + h2];
                        const float * df  = (const float *) &df2;
#pragma unroll
                        for (int rr = 0; rr < 2; ++rr) {
                            const int   r  = g + h2 * 2 + rr;
                            const uint4 wl = wlo;
                            const uint4 wh = whi;
                            if (r + 1 < NROW) {
                                wlo = sW_lo[kk][r0 + r + 1];
                                whi = sW_hi[kk][r0 + r + 1];
                            }
                            __builtin_amdgcn_sched_barrier(0);
                            const uint16_t scp = sc[h2 * 2 + rr];
                            const int      sc0 = (int) (int8_t) (scp & 0xFFu);
                            const int      sc1 = (int) (int8_t) (scp >> 8);
                            const float    wd  = df[rr];
#pragma unroll
                            for (int n = 0; n < KQG_TN; ++n) {
                                int ilo = 0, ihi = 0;
                                ilo = ggml_cuda_dp4a((int) wl.x, xq32[n][0], ilo);
                                ihi = ggml_cuda_dp4a((int) wh.x, xq32[n][4], ihi);
                                ilo = ggml_cuda_dp4a((int) wl.y, xq32[n][1], ilo);
                                ihi = ggml_cuda_dp4a((int) wh.y, xq32[n][5], ihi);
                                ilo = ggml_cuda_dp4a((int) wl.z, xq32[n][2], ilo);
                                ihi = ggml_cuda_dp4a((int) wh.z, xq32[n][6], ihi);
                                ilo = ggml_cuda_dp4a((int) wl.w, xq32[n][3], ilo);
                                ihi = ggml_cuda_dp4a((int) wh.w, xq32[n][7], ihi);
                                const int id = __mul24(sc0, ilo) + __mul24(sc1, ihi);
                                acc[r][n] = fmaf(wd * xds[n].x, (float) id, acc[r][n]);
                            }
                        }
                    }
                }
            } else {
                const uint4 * dp = (const uint4 *) &sW_dm[kk][r0];
#pragma unroll
                for (int g = 0; g < NROW; g += 2) {
                    const uint4    dm2 = dp[g / 2];
                    const float2 * dmp = (const float2 *) &dm2;
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int    r   = g + rr;
                        const uint4  wl  = wlo;
                        const uint4  wh  = whi;
                        if (r + 1 < NROW) {
                            wlo = sW_lo[kk][r0 + r + 1];
                            whi = sW_hi[kk][r0 + r + 1];
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        const float2 wdm = dmp[rr];
#pragma unroll
                        for (int n = 0; n < KQG_TN; ++n) {
                            int idot = 0;
                            idot = ggml_cuda_dp4a((int) wl.x, xq32[n][0], idot);
                            idot = ggml_cuda_dp4a((int) wh.x, xq32[n][4], idot);
                            idot = ggml_cuda_dp4a((int) wl.y, xq32[n][1], idot);
                            idot = ggml_cuda_dp4a((int) wh.y, xq32[n][5], idot);
                            idot = ggml_cuda_dp4a((int) wl.z, xq32[n][2], idot);
                            idot = ggml_cuda_dp4a((int) wh.z, xq32[n][6], idot);
                            idot = ggml_cuda_dp4a((int) wl.w, xq32[n][3], idot);
                            idot = ggml_cuda_dp4a((int) wh.w, xq32[n][7], idot);
                            acc[r][n] = fmaf(wdm.x * xds[n].x, (float) idot, fmaf(wdm.y, xds[n].y, acc[r][n]));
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

    if (tok0 + KQG_BN <= n_tok) {
        kloop(std::false_type{});
    } else {
        kloop(std::true_type{});
    }

    using f32x4 = float __attribute__((ext_vector_type(4)));
    const uint32_t gbase   = row0 + (uint32_t) ty * NROW;
    const bool     full_16 = (gbase >= row_off) && (gbase + NROW <= row_off + nrows_x);
    if (full_16 && vec_ok) {
#pragma unroll
        for (int n = 0; n < KQG_TN; ++n) {
            const uint32_t tok = tok0 + (uint32_t) tx + (uint32_t) n * KQG_CW;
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
        for (int n = 0; n < KQG_TN; ++n) {
            const uint32_t tok = tok0 + (uint32_t) tx + (uint32_t) n * KQG_CW;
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

template <ggml_type type, int ncols_tmpl, int nwarps, bool has_gate, bool single_pass>
static void launch_mv_kq_nwarps(
        const int split_k,
        const char * vx, const char * vgate, const block_q8_1 * vy, float * dst,
        block_q8_1 * q8_out, const uint32_t q8_stride_col,
        float * split_buf, uint32_t * split_cnt,
        const float * x_bias, const float * gate_bias, const ggml_glu_op glu_op, const float glu_limit,
        const int ncols_dst, const int nb_total, const int nrows_x, const int row_off,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t ne12, const uint32_t nbatches,
        const uint32_t stride_channel_y, const uint32_t stride_sample_y,
        const uint32_t stride_channel_dst, const uint32_t stride_sample_dst,
        cudaStream_t stream) {
    const dim3 grid((row_off + nrows_x + KT_TILE_M - 1) / KT_TILE_M, split_k, nbatches);
    mul_mat_vec_kq_t64<type, ncols_tmpl, nwarps, has_gate, single_pass><<<grid, dim3(64, nwarps, 1), 0, stream>>>(
        vx, vgate, vy, dst, q8_out, q8_stride_col, split_buf, split_cnt, x_bias, gate_bias, glu_op, glu_limit,
        ncols_dst, nb_total, nrows_x, row_off, stride_col_y, stride_col_dst, ne12, stride_channel_y, stride_sample_y,
        stride_channel_dst, stride_sample_dst);
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type type, int ncols_tmpl, bool has_gate, bool single_pass>
static void launch_mv_kq_nw(
        const int nwarps, const int split_k,
        const char * vx, const char * vgate, const block_q8_1 * vy, float * dst,
        block_q8_1 * q8_out, const uint32_t q8_stride_col,
        float * split_buf, uint32_t * split_cnt,
        const float * x_bias, const float * gate_bias, const ggml_glu_op glu_op, const float glu_limit,
        const int ncols_dst, const int nb_total, const int nrows_x, const int row_off,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t ne12, const uint32_t nbatches,
        const uint32_t stride_channel_y, const uint32_t stride_sample_y,
        const uint32_t stride_channel_dst, const uint32_t stride_sample_dst,
        cudaStream_t stream) {
    if (nwarps == 8) {
        launch_mv_kq_nwarps<type, ncols_tmpl, 8, has_gate, single_pass>(split_k, vx, vgate, vy, dst, q8_out, q8_stride_col,
            split_buf, split_cnt, x_bias, gate_bias, glu_op, glu_limit, ncols_dst, nb_total, nrows_x, row_off,
            stride_col_y, stride_col_dst, ne12, nbatches, stride_channel_y, stride_sample_y, stride_channel_dst, stride_sample_dst, stream);
    } else if (nwarps == 4) {
        launch_mv_kq_nwarps<type, ncols_tmpl, 4, has_gate, single_pass>(split_k, vx, vgate, vy, dst, q8_out, q8_stride_col,
            split_buf, split_cnt, x_bias, gate_bias, glu_op, glu_limit, ncols_dst, nb_total, nrows_x, row_off,
            stride_col_y, stride_col_dst, ne12, nbatches, stride_channel_y, stride_sample_y, stride_channel_dst, stride_sample_dst, stream);
    } else {
        launch_mv_kq_nwarps<type, ncols_tmpl, 2, has_gate, single_pass>(split_k, vx, vgate, vy, dst, q8_out, q8_stride_col,
            split_buf, split_cnt, x_bias, gate_bias, glu_op, glu_limit, ncols_dst, nb_total, nrows_x, row_off,
            stride_col_y, stride_col_dst, ne12, nbatches, stride_channel_y, stride_sample_y, stride_channel_dst, stride_sample_dst, stream);
    }
}

template <ggml_type type, bool has_gate>
static void launch_mv_kq_ncols(
        const int ncols_dst, const int nwarps, const int split_k,
        const char * vx, const char * vgate, const block_q8_1 * vy, float * dst,
        block_q8_1 * q8_out, const uint32_t q8_stride_col,
        float * split_buf, uint32_t * split_cnt,
        const float * x_bias, const float * gate_bias, const ggml_glu_op glu_op, const float glu_limit,
        const int nb_total, const int nrows_x, const int row_off,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t ne12, const uint32_t nbatches,
        const uint32_t stride_channel_y, const uint32_t stride_sample_y,
        const uint32_t stride_channel_dst, const uint32_t stride_sample_dst,
        cudaStream_t stream) {
    constexpr bool can_single = has_gate && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K);
#define DISPATCH_KQ_NCOLS(NC, DP) \
    launch_mv_kq_nw<type, NC, has_gate, DP>(nwarps, split_k, vx, vgate, vy, dst, q8_out, q8_stride_col, split_buf, split_cnt, \
        x_bias, gate_bias, glu_op, glu_limit, ncols_dst, nb_total, nrows_x, row_off, stride_col_y, stride_col_dst, \
        ne12, nbatches, stride_channel_y, stride_sample_y, stride_channel_dst, stride_sample_dst, stream)
    switch (ncols_dst) {
        case 1: DISPATCH_KQ_NCOLS(1, false); break;
        case 2: DISPATCH_KQ_NCOLS(2, false); break;
        case 3: DISPATCH_KQ_NCOLS(3, false); break;
        case 4: DISPATCH_KQ_NCOLS(4, false); break;
        case 5: DISPATCH_KQ_NCOLS(5, false); break;
        case 6: DISPATCH_KQ_NCOLS(6, false); break;
        case 7: DISPATCH_KQ_NCOLS(7, false); break;
        case 8:
            if constexpr (can_single) {
                if (kq_tiles_single_pass_enabled()) { DISPATCH_KQ_NCOLS(8, true);  break; }
            }
            DISPATCH_KQ_NCOLS(8, false);
            break;
        default:
            if constexpr (can_single) {
                if (kq_tiles_single_pass_enabled()) { DISPATCH_KQ_NCOLS(16, true); break; }
            }
            DISPATCH_KQ_NCOLS(16, false);
            break;
    }
#undef DISPATCH_KQ_NCOLS
}

template <ggml_type type>
static void launch_mv_kq_type(
        const bool has_gate, const int ncols_dst, const int nwarps, const int split_k,
        const char * vx, const char * vgate, const block_q8_1 * vy, float * dst,
        block_q8_1 * q8_out, const uint32_t q8_stride_col,
        float * split_buf, uint32_t * split_cnt,
        const float * x_bias, const float * gate_bias, const ggml_glu_op glu_op, const float glu_limit,
        const int nb_total, const int nrows_x, const int row_off,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t ne12, const uint32_t nbatches,
        const uint32_t stride_channel_y, const uint32_t stride_sample_y,
        const uint32_t stride_channel_dst, const uint32_t stride_sample_dst,
        cudaStream_t stream) {
    if (has_gate) {
        launch_mv_kq_ncols<type, true>(ncols_dst, nwarps, split_k, vx, vgate, vy, dst, q8_out, q8_stride_col,
            split_buf, split_cnt, x_bias, gate_bias, glu_op, glu_limit, nb_total, nrows_x, row_off, stride_col_y, stride_col_dst,
            ne12, nbatches, stride_channel_y, stride_sample_y, stride_channel_dst, stride_sample_dst, stream);
    } else {
        launch_mv_kq_ncols<type, false>(ncols_dst, nwarps, split_k, vx, nullptr, vy, dst, nullptr, 0,
            split_buf, split_cnt, x_bias, nullptr, glu_op, glu_limit, nb_total, nrows_x, row_off, stride_col_y, stride_col_dst,
            ne12, nbatches, stride_channel_y, stride_sample_y, stride_channel_dst, stride_sample_dst, stream);
    }
}

template <ggml_type type>
static void launch_gemm_kq_type(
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
        if (kq_tiles_splitk_enabled() && !has_gate && gm * gn > 0u && gm * gn <= 512u && nsteps >= 8u) {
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
                split_buf = split_tmp.alloc((size_t) gm * gn * split_k * KQGM_BM * bn);
            }
        }
        const dim3 grid(gm, split_k, gn);
        const dim3 block(64, 4, 1);
        if (bn == 24u) {
            if (has_gate) {
                mul_mat_kq_t64_gemm_mid<type, 8, 3, true><<<grid, block, 0, stream>>>(
                    vx, vgate, xq, yd, nullptr, nullptr, xb, gb, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            } else {
                mul_mat_kq_t64_gemm_mid<type, 8, 3, false><<<grid, block, 0, stream>>>(
                    vx, nullptr, xq, yd, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            }
        } else if (bn == 32u) {
            if (has_gate) {
                mul_mat_kq_t64_gemm_mid<type, 16, 2, true><<<grid, block, 0, stream>>>(
                    vx, vgate, xq, yd, nullptr, nullptr, xb, gb, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            } else {
                mul_mat_kq_t64_gemm_mid<type, 16, 2, false><<<grid, block, 0, stream>>>(
                    vx, nullptr, xq, yd, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            }
        } else if (bn == 40u) {
            if (has_gate) {
                mul_mat_kq_t64_gemm_mid<type, 8, 5, true><<<grid, block, 0, stream>>>(
                    vx, vgate, xq, yd, nullptr, nullptr, xb, gb, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            } else {
                mul_mat_kq_t64_gemm_mid<type, 8, 5, false><<<grid, block, 0, stream>>>(
                    vx, nullptr, xq, yd, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            }
        } else if (bn == 48u) {
            if (has_gate) {
                mul_mat_kq_t64_gemm_mid<type, 16, 3, true><<<grid, block, 0, stream>>>(
                    vx, vgate, xq, yd, nullptr, nullptr, xb, gb, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            } else {
                mul_mat_kq_t64_gemm_mid<type, 16, 3, false><<<grid, block, 0, stream>>>(
                    vx, nullptr, xq, yd, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            }
        } else if (bn == 64u) {
            if (has_gate) {
                mul_mat_kq_t64_gemm_mid<type, 16, 4, true><<<grid, block, 0, stream>>>(
                    vx, vgate, xq, yd, nullptr, nullptr, xb, gb, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            } else {
                mul_mat_kq_t64_gemm_mid<type, 16, 4, false><<<grid, block, 0, stream>>>(
                    vx, nullptr, xq, yd, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
            }
        } else {
            mul_mat_kq_t64_gemm_mid<type, 32, 3, false><<<grid, block, 0, stream>>>(
                vx, nullptr, xq, yd, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, nb_sb, nrows_x, row_off, n_tok, dst_s1);
        }
    } else {
        const bool     vec_ok = (row_off % 4 == 0) && (dst_s1 % 4 == 0) && (((uintptr_t) yd & 15) == 0);
        const uint32_t gm     = ntiles;
        const uint32_t gn     = (n_tok + KQG_BN - 1) / KQG_BN;
        const dim3     grid(gm, gn, 1);
        const dim3     block(KQG_CW, KQG_NRL, 1);
        mul_mat_kq_t64_gemm128<type><<<grid, block, 0, stream>>>(vx, xq, yd, nb_sb, nrows_x, row_off, n_tok, dst_s1, vec_ok);
    }
    CUDA_CHECK(cudaGetLastError());
}

#endif // defined(GGML_USE_HIP)

bool ggml_cuda_kquant_tiles_eligible(const ggml_tensor * tensor, const int device) {
#if defined(GGML_USE_HIP)
    const int mode = kq_tiles_mode();
    if (mode == 0 || !kq_is_supported_type(tensor->type) ||
            tensor->view_src != nullptr || !ggml_is_contiguous(tensor) ||
            tensor->ne[0] % QK_K != 0 || tensor->ne[1] % KT_TILE_M != 0 || tensor->ne[1] < KT_TILE_M ||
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

bool ggml_cuda_kquant_tiles_claims(const ggml_tensor * tensor) {
#if defined(GGML_USE_HIP)
    const int mode = kq_tiles_mode();
    if (mode == 0 || !kq_is_supported_type(tensor->type) ||
            tensor->view_src != nullptr || !ggml_is_contiguous(tensor) ||
            tensor->ne[0] % QK_K != 0 || tensor->ne[1] % KT_TILE_M != 0 || tensor->ne[1] < KT_TILE_M ||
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

void ggml_cuda_kquant_tiles_repack(const ggml_tensor * tensor, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    const int    nb         = (int) (tensor->ne[0] / QK_K);
    const int    n_slabs    = (int) (tensor->ne[1] / KT_TILE_M);
    const size_t bs         = kq_block_size(tensor->type);
    const size_t slab_bytes = (size_t) KT_TILE_M * nb * bs;
    const int    chunk      = std::max(1, std::min(n_slabs, (int) ((16u << 20) / slab_bytes)));
    char       * tmp        = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &tmp, (size_t) chunk * slab_bytes));
    char       * base       = (char *) tensor->data;
    for (int s0 = 0; s0 < n_slabs; s0 += chunk) {
        const int ns = std::min(chunk, n_slabs - s0);
        char * p = base + (size_t) s0 * slab_bytes;
        kq_tiles_convert_cuda(tensor->type, p, tmp, nb, ns, true, stream);
        CUDA_CHECK(cudaMemcpyAsync(p, tmp, (size_t) ns * slab_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));

    std::lock_guard<std::mutex> lock(kq_tiles_mutex);
    const char * lo = (const char *) tensor->data;
    kq_tiles_ranges[lo] = { lo, lo + ggml_nbytes(tensor), tensor->type, tensor->ne[0], tensor->ne[1] };
    kq_tiles_count = (int) kq_tiles_ranges.size();
    ggml_cuda_planes_bump_epoch();
#else
    GGML_UNUSED_VARS(tensor, stream);
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_kquant_tiles_unrepack(const void * ptr, const int device, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    if (kq_tiles_count.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(kq_tiles_mutex);
    auto it = kq_tiles_ranges.upper_bound((const char *) ptr);
    if (it == kq_tiles_ranges.begin()) {
        return false;
    }
    --it;
    if ((const char *) ptr >= it->second.hi) {
        return false;
    }
    const kq_tiles_range r = it->second;
    const int    nb         = (int) (r.ne0 / QK_K);
    const int    n_slabs    = (int) (r.ne1 / KT_TILE_M);
    const size_t bs         = kq_block_size(r.type);
    const size_t slab_bytes = (size_t) KT_TILE_M * nb * bs;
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
        kq_tiles_convert_cuda(r.type, p, tmp, nb, ns, false, stream);
        CUDA_CHECK(cudaMemcpyAsync(p, tmp, (size_t) ns * slab_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));
    kq_tiles_ranges.erase(it);
    kq_tiles_count = (int) kq_tiles_ranges.size();
    ggml_cuda_planes_bump_epoch();
    return true;
#else
    GGML_UNUSED_VARS(ptr, device, stream);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_kquant_tiles_get(const ggml_tensor * tensor, void * data, const size_t offset, const size_t size, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    kq_tiles_range r;
    if (!kq_tiles_find(tensor->data, r)) {
        return false;
    }
    kq_tiles_rw(r, (char *) tensor->data + offset, data, size, false, stream);
    return true;
#else
    GGML_UNUSED_VARS(tensor, data, offset, size, stream);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_kquant_tiles_set(const ggml_tensor * tensor, const void * data, const size_t offset, const size_t size, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    kq_tiles_range r;
    if (!kq_tiles_find(tensor->data, r) || (tensor->view_src == nullptr && offset == 0 && size == ggml_nbytes(tensor))) {
        return false;
    }
    kq_tiles_rw(r, (char *) tensor->data + offset, const_cast<void *>(data), size, true, stream);
    return true;
#else
    GGML_UNUSED_VARS(tensor, data, offset, size, stream);
    return false;
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_kquant_tiles_forget(const void * base, const size_t size) {
#if defined(GGML_USE_HIP)
    if (size == 0 || kq_tiles_count.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(kq_tiles_mutex);
    const char * lo = (const char *) base;
    auto first = kq_tiles_ranges.lower_bound(lo);
    if (first != kq_tiles_ranges.begin() && std::prev(first)->second.hi > lo) {
        --first;
    }
    const auto last = kq_tiles_ranges.lower_bound(lo + size);
    if (first != last) {
        kq_tiles_ranges.erase(first, last);
        kq_tiles_count = (int) kq_tiles_ranges.size();
        ggml_cuda_planes_bump_epoch();
    }
#else
    GGML_UNUSED_VARS(base, size);
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_kquant_tiles(const ggml_tensor * tensor) {
#if defined(GGML_USE_HIP)
    kq_tiles_range r;
    return kq_is_supported_type(tensor->type) && kq_tiles_find(tensor->data, r);
#else
    GGML_UNUSED(tensor);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_kquant_tiles_direct(const ggml_tensor * tensor) {
#if defined(GGML_USE_HIP)
    const char * slab_base = nullptr;
    uint32_t     row_off   = 0;
    return kq_tiles_view(tensor, slab_base, row_off);
#else
    GGML_UNUSED(tensor);
    return false;
#endif // defined(GGML_USE_HIP)
}

size_t ggml_cuda_kquant_tiles_nbytes(const ggml_tensor * tensor) {
#if defined(GGML_USE_HIP)
    kq_tiles_range r;
    GGML_ASSERT(kq_tiles_find(tensor->data, r));
    const size_t row_bytes  = ggml_row_size(r.type, r.ne0);
    const size_t slab_bytes = KT_TILE_M * row_bytes;
    const size_t rel        = (const char *) tensor->data - r.lo;
    const size_t first_slab = rel / slab_bytes;
    const size_t last_slab  = (rel + ggml_nbytes(tensor) + slab_bytes - 1) / slab_bytes;
    return (last_slab - first_slab) * slab_bytes;
#else
    GGML_UNUSED(tensor);
    return 0;
#endif // defined(GGML_USE_HIP)
}

char * ggml_cuda_kquant_tiles_unpack(const ggml_tensor * tensor, char * dst, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    kq_tiles_range r;
    GGML_ASSERT(kq_tiles_find(tensor->data, r));
    const size_t row_bytes  = ggml_row_size(r.type, r.ne0);
    const size_t slab_bytes = KT_TILE_M * row_bytes;
    const size_t rel        = (const char *) tensor->data - r.lo;
    const size_t first_slab = rel / slab_bytes;
    const size_t last_slab  = (rel + ggml_nbytes(tensor) + slab_bytes - 1) / slab_bytes;
    const int nb      = (int) (r.ne0 / QK_K);
    const int n_slabs = (int) (last_slab - first_slab);
    kq_tiles_convert_cuda(r.type, r.lo + first_slab * slab_bytes, dst, nb, n_slabs, false, stream);
    return dst + (rel - first_slab * slab_bytes);
#else
    GGML_UNUSED_VARS(tensor, dst, stream);
    GGML_ABORT("K-quant tiles need HIP");
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_kquant_tiles_can_fuse_gate(const ggml_tensor * up, const ggml_tensor * gate, const int64_t ncols_dst) {
#if defined(GGML_USE_HIP)
    const char * up_base = nullptr;
    const char * gt_base = nullptr;
    uint32_t     up_off  = 0;
    uint32_t     gt_off  = 0;
    if (!up || !gate || up->type != gate->type || !ggml_are_same_shape(up, gate) || !ggml_are_same_stride(up, gate) ||
            up->ne[1] % KT_TILE_M != 0 ||
            !kq_tiles_view(up, up_base, up_off) || !kq_tiles_view(gate, gt_base, gt_off) ||
            up_off != 0 || gt_off != 0 || ncols_dst < 1) {
        return false;
    }
    if (ncols_dst <= KT_MAX_MV) {
        return true;
    }
    return ncols_dst <= 64 && ncols_dst < kq_tiles_gemm128_min();
#else
    GGML_UNUSED_VARS(up, gate, ncols_dst);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_kquant_tiles_uses_mv(const ggml_tensor * src0, const int64_t ncols_dst) {
#if defined(GGML_USE_HIP)
    return src0 && ggml_cuda_kquant_tiles_direct(src0) && ncols_dst >= 1 && ncols_dst <= KT_MAX_MV;
#else
    GGML_UNUSED_VARS(src0, ncols_dst);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_kquant_tiles_can_run(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_cuda_mm_fusion_args_host * fusion) {
#if defined(GGML_USE_HIP)
    const char * slab_base = nullptr;
    uint32_t     row_off   = 0;
    if (!src0 || !src1 || src1->type != GGML_TYPE_F32 || !kq_tiles_view(src0, slab_base, row_off) || src1->ne[1] < 1) {
        return false;
    }
    if (fusion && (fusion->x_scale || fusion->gate_scale || fusion->shared_up)) {
        return false;
    }
    const bool has_gate = fusion && fusion->gate != nullptr;
    if (has_gate) {
        const char * gt_base = nullptr;
        uint32_t     gt_off  = 0;
        if (src0->ne[1] % KT_TILE_M != 0 || row_off != 0 || fusion->gate->type != src0->type ||
                !kq_tiles_view(fusion->gate, gt_base, gt_off) || gt_off != 0) {
            return false;
        }
    }
    if (src1->ne[1] <= KT_MAX_MV) {
        return true;
    }
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || !ggml_is_contiguous(src1)) {
        return false;
    }
    if (src1->ne[1] < kq_tiles_gemm128_min()) {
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

void ggml_cuda_mul_mat_kquant_tiles(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
#if defined(GGML_USE_HIP)
    GGML_TENSOR_BINARY_OP_LOCALS;
    cudaStream_t stream = ctx.stream();

    const bool has_gate = fusion && fusion->gate != nullptr;
    const bool use_mv   = ne11 <= KT_MAX_MV;
    const bool use_mid  = !use_mv && ne11 < kq_tiles_gemm128_min();

    const char * vx      = nullptr;
    uint32_t     row_off = 0;
    const char * vgate   = nullptr;
    uint32_t     gt_off  = 0;

    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(kq_tiles_view(src0, vx, row_off));
    GGML_ASSERT(!has_gate || (kq_tiles_view(fusion->gate, vgate, gt_off) && row_off == 0 && gt_off == 0));

    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s1  = dst->nb[1] / ts_dst;
    const int64_t s2  = dst->nb[2] / ts_dst;
    const int64_t s3  = dst->nb[3] / ts_dst;
    const int nb_total = (int) (ne00 / QK_K);
    const int ntiles   = (int) (((int64_t) row_off + ne01 + KT_TILE_M - 1) / KT_TILE_M);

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

        const int lds_min = kq_tiles_lds_mv_min();
        const int lds_nc  = (ne11 <= 8) ? 8 : ((ne11 <= 12) ? 12 : 16);
        const bool use_lds_mv = kq_tiles_lds_mv_enabled() && nbatches == 1 && ne11 >= lds_min && ne11 <= KT_MAX_MV &&
            (has_gate || ntiles >= 2);
        if (use_lds_mv) {
            const uint32_t gm = has_gate ? (uint32_t) ntiles : (uint32_t) ((ntiles + 1) / 2);
            const uint32_t gn = (uint32_t) ((ne11 + lds_nc - 1) / lds_nc);
            uint32_t split_k = 1u;
            if (kq_tiles_splitk_enabled() && !has_gate && gm * gn <= (uint32_t) ggml_backend_cuda_context::TILE_SPLITK_MAX_SLOTS && nb_total >= 4) {
                if (gm * gn <= 16u) {
                    split_k = min((uint32_t) nb_total, 8u);
                } else if (gm * gn <= 80u) {
                    split_k = min((uint32_t) nb_total, 3u);
                } else if (gm * gn <= 96u) {
                    split_k = min((uint32_t) nb_total, 2u);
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
            auto launch_kq_lds = [&](auto type_tag) {
                constexpr ggml_type T = decltype(type_tag)::value;
                if (lds_nc == 8) {
                    if (has_gate) {
                        mul_mat_kq_t64_lds_mv<T, 8, true><<<grid, block, 0, stream>>>(
                            vx, vgate, (const block_q8_1 *) y_q8, (float *) dst->data,
                            q8_out, q8_stride_col, split_buf, split_cnt, xb, gb, glu_op, glu_limit,
                            (uint32_t) ne11, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ntiles, stride_col_y, (uint32_t) s1);
                    } else {
                        mul_mat_kq_t64_lds_mv<T, 8, false><<<grid, block, 0, stream>>>(
                            vx, nullptr, (const block_q8_1 *) y_q8, (float *) dst->data,
                            nullptr, 0, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit,
                            (uint32_t) ne11, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ntiles, stride_col_y, (uint32_t) s1);
                    }
                } else if (lds_nc == 12) {
                    if (has_gate) {
                        mul_mat_kq_t64_lds_mv<T, 12, true><<<grid, block, 0, stream>>>(
                            vx, vgate, (const block_q8_1 *) y_q8, (float *) dst->data,
                            q8_out, q8_stride_col, split_buf, split_cnt, xb, gb, glu_op, glu_limit,
                            (uint32_t) ne11, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ntiles, stride_col_y, (uint32_t) s1);
                    } else {
                        mul_mat_kq_t64_lds_mv<T, 12, false><<<grid, block, 0, stream>>>(
                            vx, nullptr, (const block_q8_1 *) y_q8, (float *) dst->data,
                            nullptr, 0, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit,
                            (uint32_t) ne11, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ntiles, stride_col_y, (uint32_t) s1);
                    }
                } else {
                    if (has_gate) {
                        mul_mat_kq_t64_lds_mv<T, 16, true><<<grid, block, 0, stream>>>(
                            vx, vgate, (const block_q8_1 *) y_q8, (float *) dst->data,
                            q8_out, q8_stride_col, split_buf, split_cnt, xb, gb, glu_op, glu_limit,
                            (uint32_t) ne11, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ntiles, stride_col_y, (uint32_t) s1);
                    } else {
                        mul_mat_kq_t64_lds_mv<T, 16, false><<<grid, block, 0, stream>>>(
                            vx, nullptr, (const block_q8_1 *) y_q8, (float *) dst->data,
                            nullptr, 0, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit,
                            (uint32_t) ne11, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ntiles, stride_col_y, (uint32_t) s1);
                    }
                }
            };
            switch (src0->type) {
                case GGML_TYPE_Q2_K: launch_kq_lds(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{}); break;
                case GGML_TYPE_Q3_K: launch_kq_lds(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{}); break;
                case GGML_TYPE_Q4_K: launch_kq_lds(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{}); break;
                case GGML_TYPE_Q5_K: launch_kq_lds(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{}); break;
                case GGML_TYPE_Q6_K: launch_kq_lds(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{}); break;
                default: GGML_ABORT("unsupported kquant tile type");
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        int split_k = 1;
        if (kq_tiles_splitk_enabled() && !has_gate && nbatches == 1 && ntiles <= ggml_backend_cuda_context::TILE_SPLITK_MAX_SLOTS) {
            if (ntiles <= 32 && nb_total >= 16) {
                split_k = 4;
            } else if (ntiles <= 96 && nb_total >= 16) {
                split_k = (ntiles == 80) ? 3 : 2;
            }
        }
        int nwarps = 4;
        const int kb_per_split = (nb_total + split_k - 1) / split_k;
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

        switch (src0->type) {
            case GGML_TYPE_Q2_K:
                launch_mv_kq_type<GGML_TYPE_Q2_K>(has_gate, ne11, nwarps, split_k, vx, vgate, (const block_q8_1 *) y_q8,
                    (float *) dst->data, q8_out, q8_stride_col, split_buf, split_cnt, xb, gb, glu_op, glu_limit, nb_total, ne01, (int) row_off,
                    stride_col_y, s1, ne12, nbatches, stride_ch_y, stride_sp_y, s2, s3, stream);
                break;
            case GGML_TYPE_Q3_K:
                launch_mv_kq_type<GGML_TYPE_Q3_K>(has_gate, ne11, nwarps, split_k, vx, vgate, (const block_q8_1 *) y_q8,
                    (float *) dst->data, q8_out, q8_stride_col, split_buf, split_cnt, xb, gb, glu_op, glu_limit, nb_total, ne01, (int) row_off,
                    stride_col_y, s1, ne12, nbatches, stride_ch_y, stride_sp_y, s2, s3, stream);
                break;
            case GGML_TYPE_Q4_K:
                launch_mv_kq_type<GGML_TYPE_Q4_K>(has_gate, ne11, nwarps, split_k, vx, vgate, (const block_q8_1 *) y_q8,
                    (float *) dst->data, q8_out, q8_stride_col, split_buf, split_cnt, xb, gb, glu_op, glu_limit, nb_total, ne01, (int) row_off,
                    stride_col_y, s1, ne12, nbatches, stride_ch_y, stride_sp_y, s2, s3, stream);
                break;
            case GGML_TYPE_Q5_K:
                launch_mv_kq_type<GGML_TYPE_Q5_K>(has_gate, ne11, nwarps, split_k, vx, vgate, (const block_q8_1 *) y_q8,
                    (float *) dst->data, q8_out, q8_stride_col, split_buf, split_cnt, xb, gb, glu_op, glu_limit, nb_total, ne01, (int) row_off,
                    stride_col_y, s1, ne12, nbatches, stride_ch_y, stride_sp_y, s2, s3, stream);
                break;
            default:
                launch_mv_kq_type<GGML_TYPE_Q6_K>(has_gate, ne11, nwarps, split_k, vx, vgate, (const block_q8_1 *) y_q8,
                    (float *) dst->data, q8_out, q8_stride_col, split_buf, split_cnt, xb, gb, glu_op, glu_limit, nb_total, ne01, (int) row_off,
                    stride_col_y, s1, ne12, nbatches, stride_ch_y, stride_sp_y, s2, s3, stream);
                break;
        }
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
        // Use DS4 layout so all K-quant types share one cached activation buffer.
        quantize_mmq_q8_1_cuda(src1->data, GGML_TYPE_F32, nullptr, y_q8, GGML_TYPE_Q4_K, ne10, s11, s12, s13,
            ne10_padded, ne11, 1, 1, stream);
    }

    switch (src0->type) {
        case GGML_TYPE_Q2_K:
            launch_gemm_kq_type<GGML_TYPE_Q2_K>(ctx, use_mid, has_gate, vx, vgate,
                (const block_q8_1_mmq *) y_q8, (float *) dst->data, xb, gb, glu_op, glu_limit,
                (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ntiles, (uint32_t) ne11, (uint32_t) s1, stream);
            break;
        case GGML_TYPE_Q3_K:
            launch_gemm_kq_type<GGML_TYPE_Q3_K>(ctx, use_mid, has_gate, vx, vgate,
                (const block_q8_1_mmq *) y_q8, (float *) dst->data, xb, gb, glu_op, glu_limit,
                (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ntiles, (uint32_t) ne11, (uint32_t) s1, stream);
            break;
        case GGML_TYPE_Q4_K:
            launch_gemm_kq_type<GGML_TYPE_Q4_K>(ctx, use_mid, has_gate, vx, vgate,
                (const block_q8_1_mmq *) y_q8, (float *) dst->data, xb, gb, glu_op, glu_limit,
                (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ntiles, (uint32_t) ne11, (uint32_t) s1, stream);
            break;
        case GGML_TYPE_Q5_K:
            launch_gemm_kq_type<GGML_TYPE_Q5_K>(ctx, use_mid, has_gate, vx, vgate,
                (const block_q8_1_mmq *) y_q8, (float *) dst->data, xb, gb, glu_op, glu_limit,
                (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ntiles, (uint32_t) ne11, (uint32_t) s1, stream);
            break;
        default:
            launch_gemm_kq_type<GGML_TYPE_Q6_K>(ctx, use_mid, has_gate, vx, vgate,
                (const block_q8_1_mmq *) y_q8, (float *) dst->data, xb, gb, glu_op, glu_limit,
                (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ntiles, (uint32_t) ne11, (uint32_t) s1, stream);
            break;
    }
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst, fusion);
    GGML_ABORT("K-quant tiles need HIP");
#endif // defined(GGML_USE_HIP)
}
