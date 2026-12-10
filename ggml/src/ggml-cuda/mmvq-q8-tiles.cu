#include "mmvq-q8-tiles.cuh"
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

// 64-row K-block slabs align wave64 loads to 128-byte cache lines.
#define Q8T_TILE_M 64
#define Q8T_MAX_MV 16

#if defined(GGML_USE_HIP)

static int q8_tiles_env_int(const char * name, const int def) {
    const char * s = getenv(name);
    return s ? atoi(s) : def;
}

static int q8_tiles_mode() {
    static const int mode = q8_tiles_env_int("GGML_CUDA_Q8_TILES", 1);
    return mode;
}

[[maybe_unused]] static bool q8_tiles_gate_q8_enabled() {
    static const bool enabled = q8_tiles_env_int("GGML_CUDA_Q8_TILES_GATE_Q8", 1) != 0;
    return enabled;
}

static bool q8_tiles_splitk_enabled() {
    static const bool enabled = q8_tiles_env_int("GGML_CUDA_Q8_TILES_SPLITK", 1) != 0;
    return enabled;
}

static bool q8_tiles_lds_mv_enabled() {
    static const bool enabled = q8_tiles_env_int("GGML_CUDA_TILE_LDS_MV", 1) != 0;
    return enabled;
}

static int q8_tiles_lds_mv_min() {
    static const int v = q8_tiles_env_int("GGML_CUDA_TILE_LDS_MV_MIN", 9);
    return v;
}

static bool q8_tiles_single_pass_enabled() {
    static const bool enabled = q8_tiles_env_int("GGML_CUDA_TILE_SINGLE_PASS", 1) != 0;
    return enabled;
}

static int q8_tiles_gemm128_min() {
    static const int v = q8_tiles_env_int("GGML_CUDA_Q8_TILES_GEMM128_MIN", 113);
    return v;
}

struct q8_tiles_range {
    const char * lo;
    const char * hi;
    int64_t      ne0;
    int64_t      ne1;
};

static std::mutex                             q8_tiles_mutex;
static std::map<const char *, q8_tiles_range> q8_tiles_ranges;
static std::atomic<int>                       q8_tiles_count{0};

static bool q8_tiles_find(const void * ptr, q8_tiles_range & out) {
    if (q8_tiles_count.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(q8_tiles_mutex);
    auto it = q8_tiles_ranges.upper_bound((const char *) ptr);
    if (it == q8_tiles_ranges.begin()) {
        return false;
    }
    --it;
    if ((const char *) ptr >= it->second.hi) {
        return false;
    }
    out = it->second;
    return true;
}

static bool q8_tiles_view(const ggml_tensor * tensor, const char * & slab_base, uint32_t & row_off) {
    q8_tiles_range r;
    if (tensor->type != GGML_TYPE_Q8_0 || !q8_tiles_find(tensor->data, r)) {
        return false;
    }
    if (tensor->ne[0] != r.ne0 || tensor->ne[1] < 1 || tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        return false;
    }
    const size_t row_bytes  = ggml_row_size(GGML_TYPE_Q8_0, r.ne0);
    const size_t slab_bytes = Q8T_TILE_M * row_bytes;
    const size_t rel        = (const char *) tensor->data - r.lo;
    if (tensor->nb[1] != row_bytes || rel % row_bytes != 0) {
        return false;
    }
    const size_t start_row  = rel / row_bytes;
    const size_t first_slab = start_row / Q8T_TILE_M;
    const size_t last_slab  = (start_row + (size_t) tensor->ne[1] + Q8T_TILE_M - 1) / Q8T_TILE_M;
    if (r.lo + last_slab * slab_bytes > r.hi) {
        return false;
    }
    slab_base = r.lo + first_slab * slab_bytes;
    row_off   = (uint32_t) (start_row % Q8T_TILE_M);
    return true;
}

template <bool to_tiles>
static __global__ void q8_tiles_convert(const char * __restrict__ src, char * __restrict__ dst, const int nb, const int n_slabs) {
    constexpr size_t bs         = sizeof(block_q8_0);
    constexpr size_t blk_bytes  = Q8T_TILE_M * bs;
    const size_t     slab_bytes = (size_t) nb * blk_bytes;

    const int slab = blockIdx.y;
    const int kb0  = blockIdx.x * 4;
    if (slab >= n_slabs || kb0 >= nb) {
        return;
    }
    const int nkb = min(4, nb - kb0);

    __shared__ uint4    s_lo[4][Q8T_TILE_M];
    __shared__ uint4    s_hi[4][Q8T_TILE_M];
    __shared__ uint16_t s_d [4][Q8T_TILE_M];

    const int tid = threadIdx.x;
    const int r_c = tid >> 2;
    const int k_c = tid & 3;
    const int r_t = tid & 63;
    const int k_t = tid >> 6;

    if constexpr (to_tiles) {
        if (k_c < nkb) {
            const block_q8_0 * b = (const block_q8_0 *) (src + (size_t) slab * slab_bytes + ((size_t) r_c * nb + kb0 + k_c) * bs);
            s_lo[k_c][r_c] = make_uint4(
                (uint32_t) get_int_b2(b->qs, 0), (uint32_t) get_int_b2(b->qs, 1),
                (uint32_t) get_int_b2(b->qs, 2), (uint32_t) get_int_b2(b->qs, 3));
            s_hi[k_c][r_c] = make_uint4(
                (uint32_t) get_int_b2(b->qs, 4), (uint32_t) get_int_b2(b->qs, 5),
                (uint32_t) get_int_b2(b->qs, 6), (uint32_t) get_int_b2(b->qs, 7));
            s_d[k_c][r_c]  = __half_as_ushort(b->d);
        }
        __syncthreads();
        if (k_t < nkb) {
            char * tb = dst + (size_t) slab * slab_bytes + (size_t) (kb0 + k_t) * blk_bytes;
            ((uint4 *)    tb)[r_t]          = s_lo[k_t][r_t];
            ((uint4 *)    (tb + 1024))[r_t] = s_hi[k_t][r_t];
            ((uint16_t *) (tb + 2048))[r_t] = s_d[k_t][r_t];
        }
    } else {
        if (k_t < nkb) {
            const char * tb = src + (size_t) slab * slab_bytes + (size_t) (kb0 + k_t) * blk_bytes;
            s_lo[k_t][r_t] = ((const uint4 *)    tb)[r_t];
            s_hi[k_t][r_t] = ((const uint4 *)    (tb + 1024))[r_t];
            s_d [k_t][r_t] = ((const uint16_t *) (tb + 2048))[r_t];
        }
        __syncthreads();
        if (k_c < nkb) {
            block_q8_0 * b = (block_q8_0 *) (dst + (size_t) slab * slab_bytes + ((size_t) r_c * nb + kb0 + k_c) * bs);
            b->d = __ushort_as_half(s_d[k_c][r_c]);
            const uint4 lo = s_lo[k_c][r_c];
            const uint4 hi = s_hi[k_c][r_c];
            uint16_t * qp = (uint16_t *) b->qs;
            qp[0]  = (uint16_t) (lo.x & 0xFFFFu); qp[1]  = (uint16_t) (lo.x >> 16);
            qp[2]  = (uint16_t) (lo.y & 0xFFFFu); qp[3]  = (uint16_t) (lo.y >> 16);
            qp[4]  = (uint16_t) (lo.z & 0xFFFFu); qp[5]  = (uint16_t) (lo.z >> 16);
            qp[6]  = (uint16_t) (lo.w & 0xFFFFu); qp[7]  = (uint16_t) (lo.w >> 16);
            qp[8]  = (uint16_t) (hi.x & 0xFFFFu); qp[9]  = (uint16_t) (hi.x >> 16);
            qp[10] = (uint16_t) (hi.y & 0xFFFFu); qp[11] = (uint16_t) (hi.y >> 16);
            qp[12] = (uint16_t) (hi.z & 0xFFFFu); qp[13] = (uint16_t) (hi.z >> 16);
            qp[14] = (uint16_t) (hi.w & 0xFFFFu); qp[15] = (uint16_t) (hi.w >> 16);
        }
    }
}

static void q8_tiles_convert_cuda(const char * src, char * dst, const int nb, const int n_slabs, const bool to_tiles, cudaStream_t stream) {
    if (n_slabs <= 0 || nb <= 0) {
        return;
    }
    const dim3 grid((nb + 3) / 4, n_slabs, 1);
    if (to_tiles) {
        q8_tiles_convert<true><<<grid, 256, 0, stream>>>(src, dst, nb, n_slabs);
    } else {
        q8_tiles_convert<false><<<grid, 256, 0, stream>>>(src, dst, nb, n_slabs);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void q8_tiles_rw(const q8_tiles_range & r, char * ptr, void * host, const size_t size, const bool write, cudaStream_t stream) {
    if (size == 0) {
        return;
    }
    const int    nb         = (int) (r.ne0 / QK8_0);
    const size_t slab_bytes = (size_t) Q8T_TILE_M * nb * sizeof(block_q8_0);
    const size_t off        = (size_t) (ptr - r.lo);
    const size_t s0         = off / slab_bytes;
    const size_t s1         = (off + size + slab_bytes - 1) / slab_bytes;
    const int    n_slabs    = (int) (s1 - s0);
    char       * slabs      = (char *) r.lo + s0 * slab_bytes;
    char       * tmp        = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &tmp, (size_t) n_slabs * slab_bytes));
    q8_tiles_convert_cuda(slabs, tmp, nb, n_slabs, false, stream);
    if (write) {
        CUDA_CHECK(cudaMemcpyAsync(tmp + (off - s0 * slab_bytes), host, size, cudaMemcpyHostToDevice, stream));
        q8_tiles_convert_cuda(tmp, slabs, nb, n_slabs, true, stream);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(host, tmp + (off - s0 * slab_bytes), size, cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));
}

static __device__ __forceinline__ float q8_apply_glu(const float u, const float g, const ggml_glu_op glu_op, const float glu_limit) {
    switch (glu_op) {
        case GGML_GLU_OP_SWIGLU:       return u * ggml_cuda_op_silu_single(g);
        case GGML_GLU_OP_GEGLU:        return u * ggml_cuda_op_gelu_single(g);
        case GGML_GLU_OP_SWIGLU_OAI:   return ggml_cuda_op_swiglu_oai_single(g, u);
        case GGML_GLU_OP_SWIGLU_CLAMP: return ggml_cuda_op_swiglu_clamp_single(g, u, glu_limit);
        default:                       return u * g;
    }
}

template <int ncols_tmpl, int nwarps, bool has_gate, bool single_pass = false>
__launch_bounds__(nwarps * 64, 2)
static __global__ void mul_mat_vec_q8_t64(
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
    constexpr size_t blk_bytes = Q8T_TILE_M * sizeof(block_q8_0);

    const int lane     = threadIdx.x;
    const int w        = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int slab_id  = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const int split_id = __builtin_amdgcn_readfirstlane(blockIdx.y);
    const int split_k  = __builtin_amdgcn_readfirstlane(gridDim.y);
    const int batch_id = __builtin_amdgcn_readfirstlane(blockIdx.z);
    const int g_row    = slab_id * Q8T_TILE_M + lane;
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
    __shared__ float s_red[nwarps > 1 ? nwarps : 1][RED_CH][Q8T_TILE_M];
    __shared__ float s_up[(has_gate && !single_pass) ? ncols_tmpl : 1][Q8T_TILE_M];

    const auto run_k_loop = [&] __attribute__((always_inline)) (const char * slab, float * acc) {
        const int kb0 = kb_start + w;
        if (kb0 >= kb_end) {
            return;
        }
        const char * tb0 = slab + (size_t) kb0 * blk_bytes;
        uint4    lo_cur = ((const uint4 *)    tb0)[lane];
        uint4    hi_cur = ((const uint4 *)    (tb0 + 1024))[lane];
        uint16_t d_cur  = ((const uint16_t *) (tb0 + 2048))[lane];

        for (int kb = kb0; kb < kb_end; kb += nwarps) {
            const int kb_next = kb + nwarps;
            uint4    lo_nxt, hi_nxt;
            uint16_t d_nxt = 0;
            if (kb_next < kb_end) {
                const char * tbn = slab + (size_t) kb_next * blk_bytes;
                lo_nxt = ((const uint4 *)    tbn)[lane];
                hi_nxt = ((const uint4 *)    (tbn + 1024))[lane];
                d_nxt  = ((const uint16_t *) (tbn + 2048))[lane];
            }

            const float wd = __half2float(__ushort_as_half(d_cur));

            const auto dot_col = [&] __attribute__((always_inline)) (const int j, const block_q8_1 & b) {
                const int * yq = (const int *) b.qs;
                int sumi = 0;
                sumi = ggml_cuda_dp4a((int) lo_cur.x, yq[0], sumi);
                sumi = ggml_cuda_dp4a((int) lo_cur.y, yq[1], sumi);
                sumi = ggml_cuda_dp4a((int) lo_cur.z, yq[2], sumi);
                sumi = ggml_cuda_dp4a((int) lo_cur.w, yq[3], sumi);
                sumi = ggml_cuda_dp4a((int) hi_cur.x, yq[4], sumi);
                sumi = ggml_cuda_dp4a((int) hi_cur.y, yq[5], sumi);
                sumi = ggml_cuda_dp4a((int) hi_cur.z, yq[6], sumi);
                sumi = ggml_cuda_dp4a((int) hi_cur.w, yq[7], sumi);
                acc[j] = fmaf(wd * __low2float(b.ds), (float) sumi, acc[j]);
            };
            if constexpr (ncols_tmpl <= 4) {
#pragma unroll
                for (int j = 0; j < ncols_tmpl; ++j) {
                    const int jj = j < ncols_dst ? j : ncols_dst - 1;
                    dot_col(j, y_mv[(size_t) jj * stride_col_y + kb]);
                }
            } else {
                const block_q8_1 * yp    = y_mv + kb;
                const block_q8_1 * y_end = yp + (size_t) (ncols_dst - 1) * stride_col_y;
                block_q8_1 b_cur = *yp;
                if (yp < y_end) { yp += stride_col_y; }
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int j = 0; j < ncols_tmpl; ++j) {
                    const block_q8_1 cur = b_cur;
                    if (j + 1 < ncols_tmpl) {
                        b_cur = *yp;
                        if (yp < y_end) { yp += stride_col_y; }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    dot_col(j, cur);
                }
            }

            lo_cur = lo_nxt;
            hi_cur = hi_nxt;
            d_cur  = d_nxt;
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
        const int kb0 = kb_start + w;
        if (kb0 < kb_end) {
            const char * tbx0 = slab_x + (size_t) kb0 * blk_bytes;
            const char * tbg0 = slab_g + (size_t) kb0 * blk_bytes;
            uint4    lox = ((const uint4 *)    tbx0)[lane];
            uint4    hix = ((const uint4 *)    (tbx0 + 1024))[lane];
            uint16_t dx  = ((const uint16_t *) (tbx0 + 2048))[lane];
            uint4    log = ((const uint4 *)    tbg0)[lane];
            uint4    hig = ((const uint4 *)    (tbg0 + 1024))[lane];
            uint16_t dg  = ((const uint16_t *) (tbg0 + 2048))[lane];

            for (int kb = kb0; kb < kb_end; kb += nwarps) {
                const int kb_next = kb + nwarps;
                uint4    lox_n, hix_n, log_n, hig_n;
                uint16_t dx_n = 0, dg_n = 0;
                if (kb_next < kb_end) {
                    const char * tbx = slab_x + (size_t) kb_next * blk_bytes;
                    const char * tbg = slab_g + (size_t) kb_next * blk_bytes;
                    lox_n = ((const uint4 *)    tbx)[lane];
                    hix_n = ((const uint4 *)    (tbx + 1024))[lane];
                    dx_n  = ((const uint16_t *) (tbx + 2048))[lane];
                    log_n = ((const uint4 *)    tbg)[lane];
                    hig_n = ((const uint4 *)    (tbg + 1024))[lane];
                    dg_n  = ((const uint16_t *) (tbg + 2048))[lane];
                }
                const float wdx = __half2float(__ushort_as_half(dx));
                const float wdg = __half2float(__ushort_as_half(dg));
                const block_q8_1 * yp    = y_mv + kb;
                const block_q8_1 * y_end = yp + (size_t) (ncols_dst - 1) * stride_col_y;
                block_q8_1 b_cur = *yp;
                if (yp < y_end) { yp += stride_col_y; }
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int j = 0; j < ncols_tmpl; ++j) {
                    const block_q8_1 cur = b_cur;
                    if (j + 1 < ncols_tmpl) {
                        b_cur = *yp;
                        if (yp < y_end) { yp += stride_col_y; }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    const int * yq = (const int *) cur.qs;
                    int sx = 0, sg = 0;
                    sx = ggml_cuda_dp4a((int) lox.x, yq[0], sx); sg = ggml_cuda_dp4a((int) log.x, yq[0], sg);
                    sx = ggml_cuda_dp4a((int) lox.y, yq[1], sx); sg = ggml_cuda_dp4a((int) log.y, yq[1], sg);
                    sx = ggml_cuda_dp4a((int) lox.z, yq[2], sx); sg = ggml_cuda_dp4a((int) log.z, yq[2], sg);
                    sx = ggml_cuda_dp4a((int) lox.w, yq[3], sx); sg = ggml_cuda_dp4a((int) log.w, yq[3], sg);
                    sx = ggml_cuda_dp4a((int) hix.x, yq[4], sx); sg = ggml_cuda_dp4a((int) hig.x, yq[4], sg);
                    sx = ggml_cuda_dp4a((int) hix.y, yq[5], sx); sg = ggml_cuda_dp4a((int) hig.y, yq[5], sg);
                    sx = ggml_cuda_dp4a((int) hix.z, yq[6], sx); sg = ggml_cuda_dp4a((int) hig.z, yq[6], sg);
                    sx = ggml_cuda_dp4a((int) hix.w, yq[7], sx); sg = ggml_cuda_dp4a((int) hig.w, yq[7], sg);
                    const float yd = __low2float(cur.ds);
                    a[j]  = fmaf(wdx * yd, (float) sx, a[j]);
                    ag[j] = fmaf(wdg * yd, (float) sg, ag[j]);
                }
                lox = lox_n; hix = hix_n; dx = dx_n;
                log = log_n; hig = hig_n; dg = dg_n;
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
                if (xb) { uv += xb[id]; }
                if (gb) { gv += gb[id]; }
                res = q8_apply_glu(uv, gv, glu_op, glu_limit);
                dst_b[id] = res;
                if (q8_out != nullptr) {
                    float amax = warp_reduce_max<QK8_1>(fabsf(res));
                    const float  d   = amax / 127.0f;
                    const int8_t q   = amax == 0.0f ? 0 : (int8_t) roundf(res / d);
                    const int    sum = warp_reduce_sum<QK8_1>((int) q);
                    block_q8_1 & qb  = q8_out[(size_t) j * q8_stride_col + (size_t) slab_id * 2 + q_sub];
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

struct __attribute__((packed, aligned(4))) q8t_u4_a4 {
    uint32_t x, y, z, w;
};

// Stage y in LDS so 9..16 columns fit the scalar cache budget.
template <int ncols_tmpl, bool has_gate>
__launch_bounds__(256, 2)
static __global__ void mul_mat_q8_t64_lds_mv(
        const char * __restrict__ vx, const char * __restrict__ vgate,
        const block_q8_1 * __restrict__ vy, float * __restrict__ dst,
        block_q8_1 * __restrict__ q8_out, const uint32_t q8_stride_col,
        float * __restrict__ split_buf, uint32_t * __restrict__ split_cnt,
        const float * __restrict__ x_bias, const float * __restrict__ gate_bias,
        const ggml_glu_op glu_op, const float glu_limit,
        const uint32_t ncols_dst, const uint32_t nb_total, const uint32_t nrows_x, const uint32_t row_off,
        const uint32_t ntiles, const uint32_t stride_col_y, const uint32_t stride_col_dst) {
#if defined(GCN)
    constexpr size_t blk_bytes = Q8T_TILE_M * sizeof(block_q8_0);
    constexpr int    NW        = 4;
    constexpr int    NQ        = ncols_tmpl * NW * 2;
    constexpr int    NDS       = ncols_tmpl * NW;
    static_assert(NQ + NDS <= 256, "Q8 lds_mv Y staging exceeds 256 threads");

    const int      lane     = threadIdx.x;
    const int      w        = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int      t        = lane + w * Q8T_TILE_M;
    const uint32_t blk_m    = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t split_id = __builtin_amdgcn_readfirstlane(blockIdx.y);
    const uint32_t split_k  = __builtin_amdgcn_readfirstlane(gridDim.y);
    const uint32_t col_tile = __builtin_amdgcn_readfirstlane(blockIdx.z);
    const uint32_t tok0     = col_tile * (uint32_t) ncols_tmpl;

    const uint32_t slab0   = has_gate ? blk_m : (blk_m * 2u);
    const uint32_t slab1   = has_gate ? blk_m : min(slab0 + 1u, ntiles - 1u);
    const uint32_t g_row0  = slab0 * Q8T_TILE_M + (uint32_t) lane;
    const uint32_t g_row1  = (slab0 + 1u) * Q8T_TILE_M + (uint32_t) lane;
    const bool     row0_ok = (g_row0 >= row_off) && (g_row0 < row_off + nrows_x);
    const bool     row1_ok = (g_row1 >= row_off) && (g_row1 < row_off + nrows_x);
    const uint32_t row0    = g_row0 - row_off;
    const uint32_t row1    = g_row1 - row_off;

    const char * slab0_ptr = vx + (size_t) slab0 * nb_total * blk_bytes;
    const char * slab1_ptr = (has_gate ? vgate : vx) + (size_t) slab1 * nb_total * blk_bytes;

    const uint32_t nsteps         = nb_total / (uint32_t) NW;
    const uint32_t step_per_split = (nsteps + split_k - 1u) / split_k;
    const uint32_t step_start     = split_id * step_per_split;
    const uint32_t step_end       = min(nsteps, step_start + step_per_split);

    __shared__ union {
        struct {
            uint4 q [ncols_tmpl][NW][2];
            half2 ds[ncols_tmpl][NW];
        } y;
        float red[NW][4][Q8T_TILE_M];
    } smem;

    float a0[ncols_tmpl] = {0.0f};
    float a1[ncols_tmpl] = {0.0f};

    const bool     load_q   = (t < NQ);
    const bool     load_ds  = (t >= NQ) && (t < NQ + NDS);
    const int      u_ds     = t - NQ;
    const int      x_j      = load_q ? (t >> 3) : (u_ds >> 2);
    const int      x_kk     = load_q ? ((t >> 1) & 3) : (u_ds & 3);
    const int      x_half   = t & 1;
    const uint32_t x_col    = tok0 + (uint32_t) x_j;
    const bool     x_col_ok = x_col < ncols_dst;

    if (step_start < step_end) {
        uint4    pw0_lo, pw0_hi, pw1_lo, pw1_hi;
        uint16_t pw0_d, pw1_d;
        uint4    px_q  = make_uint4(0, 0, 0, 0);
        half2    px_ds = make_half2(0.0f, 0.0f);

        const auto prefetch_w = [&] __attribute__((always_inline)) (const uint32_t step) {
            const uint32_t kb = step * (uint32_t) NW + (uint32_t) w;
            const char * tb0 = slab0_ptr + (size_t) kb * blk_bytes;
            const char * tb1 = slab1_ptr + (size_t) kb * blk_bytes;
            pw0_lo = ((const uint4 *)    tb0)[lane];
            pw0_hi = ((const uint4 *)    (tb0 + 1024))[lane];
            pw0_d  = ((const uint16_t *) (tb0 + 2048))[lane];
            pw1_lo = ((const uint4 *)    tb1)[lane];
            pw1_hi = ((const uint4 *)    (tb1 + 1024))[lane];
            pw1_d  = ((const uint16_t *) (tb1 + 2048))[lane];
        };

        const auto prefetch_x = [&] __attribute__((always_inline)) (const uint32_t step) {
            if (x_col_ok) {
                if (load_q) {
                    const block_q8_1 & b = vy[(size_t) x_col * stride_col_y + (size_t) (step * (uint32_t) NW + (uint32_t) x_kk)];
                    const q8t_u4_a4  * q = (const q8t_u4_a4 *) (b.qs + x_half * 16);
                    px_q = make_uint4(q->x, q->y, q->z, q->w);
                } else if (load_ds) {
                    const block_q8_1 & b = vy[(size_t) x_col * stride_col_y + (size_t) (step * (uint32_t) NW + (uint32_t) x_kk)];
                    px_ds = b.ds;
                }
            }
        };

        prefetch_w(step_start);
        prefetch_x(step_start);

        for (uint32_t step = step_start; step < step_end; ++step) {
            if (load_q) {
                ((uint4 *) smem.y.q)[t] = px_q;
            } else if (load_ds) {
                ((half2 *) smem.y.ds)[u_ds] = px_ds;
            }
            const uint4    w0_lo = pw0_lo;
            const uint4    w0_hi = pw0_hi;
            const uint4    w1_lo = pw1_lo;
            const uint4    w1_hi = pw1_hi;
            const float    d0    = __half2float(__ushort_as_half(pw0_d));
            const float    d1    = __half2float(__ushort_as_half(pw1_d));
            __syncthreads();

            if (step + 1u < step_end) {
                prefetch_x(step + 1u);
                prefetch_w(step + 1u);
            }

            uint4 y_lo = smem.y.q[0][w][0];
#pragma unroll
            for (int j = 0; j < ncols_tmpl; ++j) {
                const uint4 y_hi = smem.y.q[j][w][1];
                const half2 y_ds = smem.y.ds[j][w];
                __builtin_amdgcn_sched_barrier(0);
                int s0 = 0, s1 = 0;
                s0 = ggml_cuda_dp4a((int) w0_lo.x, (int) y_lo.x, s0); s1 = ggml_cuda_dp4a((int) w1_lo.x, (int) y_lo.x, s1);
                s0 = ggml_cuda_dp4a((int) w0_lo.y, (int) y_lo.y, s0); s1 = ggml_cuda_dp4a((int) w1_lo.y, (int) y_lo.y, s1);
                s0 = ggml_cuda_dp4a((int) w0_lo.z, (int) y_lo.z, s0); s1 = ggml_cuda_dp4a((int) w1_lo.z, (int) y_lo.z, s1);
                s0 = ggml_cuda_dp4a((int) w0_lo.w, (int) y_lo.w, s0); s1 = ggml_cuda_dp4a((int) w1_lo.w, (int) y_lo.w, s1);
                if (j + 1 < ncols_tmpl) {
                    y_lo = smem.y.q[j + 1][w][0];
                }
                __builtin_amdgcn_sched_barrier(0);
                s0 = ggml_cuda_dp4a((int) w0_hi.x, (int) y_hi.x, s0); s1 = ggml_cuda_dp4a((int) w1_hi.x, (int) y_hi.x, s1);
                s0 = ggml_cuda_dp4a((int) w0_hi.y, (int) y_hi.y, s0); s1 = ggml_cuda_dp4a((int) w1_hi.y, (int) y_hi.y, s1);
                s0 = ggml_cuda_dp4a((int) w0_hi.z, (int) y_hi.z, s0); s1 = ggml_cuda_dp4a((int) w1_hi.z, (int) y_hi.z, s1);
                s0 = ggml_cuda_dp4a((int) w0_hi.w, (int) y_hi.w, s0); s1 = ggml_cuda_dp4a((int) w1_hi.w, (int) y_hi.w, s1);
                const float yd = __low2float(y_ds);
                a0[j] = fmaf(d0 * yd, (float) s0, a0[j]);
                a1[j] = fmaf(d1 * yd, (float) s1, a1[j]);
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
                    const float res = q8_apply_glu(uv, gv, glu_op, glu_limit);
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

#define Q8GM_BM 64
#define Q8GM_BK 4

// Sized tiles (BN=24..112) with split-K keep 17..112 columns near peak occupancy.
template <int CW, int TN, bool has_gate>
__launch_bounds__(256, 2)
static __global__ void mul_mat_q8_t64_gemm_mid(
        const char * __restrict__ w_up, const char * __restrict__ w_gate,
        const block_q8_1_mmq * __restrict__ xq, float * __restrict__ y,
        float * __restrict__ split_buf, uint32_t * __restrict__ split_cnt,
        const float * __restrict__ x_bias, const float * __restrict__ gate_bias,
        const ggml_glu_op glu_op, const float glu_limit,
        const uint32_t nb_total, const uint32_t nrows_x, const uint32_t row_off, const uint32_t n_tok, const uint32_t dst_s1) {
#if defined(GCN)
    constexpr size_t blk_bytes = Q8T_TILE_M * sizeof(block_q8_0);
    constexpr int    BN        = CW * TN;
    constexpr int    NROW      = CW / 4;
    constexpr int    X_TOTAL   = BN * Q8GM_BK;
    constexpr bool   PREF_X1   = (X_TOTAL <= 256) && !(has_gate && BN >= 64);
    constexpr bool   PREF_X2   = !has_gate && (TN <= 5) && (X_TOTAL > 256) && (X_TOTAL <= 512);

    const int tx = threadIdx.x;
    const int ty = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int t  = tx + (int) threadIdx.y * 64;

    const uint32_t slab_id  = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t split_id = __builtin_amdgcn_readfirstlane(blockIdx.y);
    const uint32_t split_k  = __builtin_amdgcn_readfirstlane(gridDim.y);
    const uint32_t col_tile = __builtin_amdgcn_readfirstlane(blockIdx.z);
    const uint32_t g_row0   = slab_id * Q8GM_BM;
    const uint32_t tok0     = col_tile * (uint32_t) BN;
    const size_t   soff     = (size_t) slab_id * nb_total * blk_bytes;

    const uint32_t nsteps         = nb_total / Q8GM_BK;
    const uint32_t step_per_split = (nsteps + split_k - 1u) / split_k;
    const uint32_t step_start     = split_id * step_per_split;
    const uint32_t step_end       = min(nsteps, step_start + step_per_split);

    __shared__ uint4 sW_lo[Q8GM_BK][Q8GM_BM];
    __shared__ uint4 sW_hi[Q8GM_BK][Q8GM_BM];
    __shared__ __align__(16) float sW_d[Q8GM_BK][Q8GM_BM];
    __shared__ uint4 sXq_lo[Q8GM_BK][BN + 2];
    __shared__ uint4 sXq_hi[Q8GM_BK][BN + 2];
    __shared__ float sX_d  [Q8GM_BK][BN + 4];
    __shared__ uint32_t s_done;

    const int lj     = tx & (CW - 1);
    const int rh     = tx / CW;
    const int r_base = (int) threadIdx.y * 16 + rh * NROW;

    float acc[NROW][TN] = {};
    [[maybe_unused]] float acc_up[has_gate ? NROW : 1][has_gate ? TN : 1] = {};

    uint4    pw_lo  = make_uint4(0, 0, 0, 0);
    uint4    pw_hi  = make_uint4(0, 0, 0, 0);
    uint16_t pw_d   = 0u;
    uint4    px_lo  = make_uint4(0, 0, 0, 0);
    uint4    px_hi  = make_uint4(0, 0, 0, 0);
    half2    px_ds  = make_half2(0.0f, 0.0f);
    uint4    px_lo1 = make_uint4(0, 0, 0, 0);
    uint4    px_hi1 = make_uint4(0, 0, 0, 0);
    half2    px_ds1 = make_half2(0.0f, 0.0f);

    const auto prefetch_w = [&] __attribute__((always_inline)) (const char * slab, const uint32_t step) {
        const char * tb = slab + (size_t) (step * Q8GM_BK + (uint32_t) ty) * blk_bytes;
        pw_lo = ((const uint4 *)    tb)[tx];
        pw_hi = ((const uint4 *)    (tb + 1024))[tx];
        pw_d  = ((const uint16_t *) (tb + 2048))[tx];
    };

    const auto store_w = [&] __attribute__((always_inline)) () {
        sW_lo[ty][tx] = pw_lo;
        sW_hi[ty][tx] = pw_hi;
        sW_d [ty][tx] = __half2float(__ushort_as_half(pw_d));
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
        for (int kk = 0; kk < Q8GM_BK; ++kk) {
            if constexpr (TN > 5) {
                const float4 d4 = *(const float4 *) &sW_d[kk][r_base];
                const float  wd[4] = { d4.x, d4.y, d4.z, d4.w };
                uint4 wlo[NROW], whi[NROW];
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    wlo[r] = sW_lo[kk][r_base + r];
                    whi[r] = sW_hi[kk][r_base + r];
                }
                uint4 xlo = sXq_lo[kk][lj];
                uint4 xhi = sXq_hi[kk][lj];
                float xd  = sX_d  [kk][lj];
#pragma unroll
                for (int n = 0; n < TN; ++n) {
                    const uint4 xl = xlo;
                    const uint4 xh = xhi;
                    const float xf = xd;
                    if (n + 1 < TN) {
                        const int xc = (n + 1) * CW + lj;
                        xlo = sXq_lo[kk][xc];
                        xhi = sXq_hi[kk][xc];
                        xd  = sX_d  [kk][xc];
                    }
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (int r = 0; r < NROW; ++r) {
                        int id = 0;
                        id = ggml_cuda_dp4a((int) wlo[r].x, (int) xl.x, id);
                        id = ggml_cuda_dp4a((int) whi[r].x, (int) xh.x, id);
                        id = ggml_cuda_dp4a((int) wlo[r].y, (int) xl.y, id);
                        id = ggml_cuda_dp4a((int) whi[r].y, (int) xh.y, id);
                        id = ggml_cuda_dp4a((int) wlo[r].z, (int) xl.z, id);
                        id = ggml_cuda_dp4a((int) whi[r].z, (int) xh.z, id);
                        id = ggml_cuda_dp4a((int) wlo[r].w, (int) xl.w, id);
                        id = ggml_cuda_dp4a((int) whi[r].w, (int) xh.w, id);
                        acc_out[r][n] = fmaf(wd[r] * xf, (float) id, acc_out[r][n]);
                    }
                }
            } else {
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
                if constexpr (NROW == 2) {
                    const float2 d2 = *(const float2 *) &sW_d[kk][r_base];
                    const float  df[2] = { d2.x, d2.y };
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const uint4 wl = wlo;
                        const uint4 wh = whi;
                        if (r == 0) {
                            wlo = sW_lo[kk][r_base + 1];
                            whi = sW_hi[kk][r_base + 1];
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        const float wd = df[r];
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
                            acc_out[r][n] = fmaf(wd * xd[n], (float) id, acc_out[r][n]);
                        }
                    }
                } else {
                    const float4 * dp = (const float4 *) &sW_d[kk][r_base];
#pragma unroll
                    for (int g = 0; g < NROW; g += 4) {
                        const float4  d4 = dp[g / 4];
                        const float * df = (const float *) &d4;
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
                            const float wd = df[rr];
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
                                acc_out[r][n] = fmaf(wd * xd[n], (float) id, acc_out[r][n]);
                            }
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
            store_w();
            store_x(x_grp);
            __syncthreads();
            if constexpr (has_gate) {
                prefetch_w(w_gate + soff, step);
                compute(acc_up);
                __syncthreads();
                store_w();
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
            constexpr size_t tile_elems = (size_t) Q8GM_BM * BN;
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
                        y[id] = q8_apply_glu(uv, gv, glu_op, glu_limit);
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
    GGML_UNUSED_VARS(w_up, w_gate, xq, y, split_buf, split_cnt, x_bias, gate_bias, glu_op, glu_limit, nb_total, nrows_x, row_off, n_tok, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GCN)
}

#define Q8G_BM  64
#define Q8G_BN  128
#define Q8G_BK  4
#define Q8G_CW  64
#define Q8G_TN  2
#define Q8G_NRL 4

struct q8t_xrow {
    uint4 q[Q8G_BK][2];
    uint4 pad;
};

static __device__ __forceinline__ int q8t_sx_swizzle(const int lr) {
    const int n  = lr >> 6;
    int       tx = lr & 63;
    tx ^= (tx >> 5) << 4;
    return (n << 6) | tx;
}

static __device__ __forceinline__ size_t q8t_uniform_size(const size_t v) {
    const uint64_t u  = (uint64_t) v;
    const uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t) u);
    const uint32_t hi = __builtin_amdgcn_readfirstlane((uint32_t) (u >> 32));
    return (size_t) (((uint64_t) hi << 32) | (uint64_t) lo);
}

template <bool use_splitk>
__launch_bounds__(Q8G_CW * Q8G_NRL, 2)
static __global__ void mul_mat_q8_t64_gemm128(
        const char * __restrict__ w, const block_q8_1_mmq * __restrict__ xq, float * __restrict__ y,
        float * __restrict__ split_buf, uint32_t * __restrict__ split_cnt,
        const uint32_t nb_total, const uint32_t nrows_x, const uint32_t row_off, const uint32_t n_tok, const uint32_t dst_s1,
        const bool vec_ok) {
#if defined(GCN)
    constexpr size_t blk_bytes = Q8T_TILE_M * sizeof(block_q8_0);
    constexpr int    NROW      = Q8G_BM / Q8G_NRL;
    constexpr int    NTHREADS  = Q8G_CW * Q8G_NRL;
    constexpr int    X_EPT     = Q8G_BN * Q8G_BK / NTHREADS;

    const int tx = threadIdx.x;
    const int ty = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int t  = tx + (int) threadIdx.y * Q8G_CW;

    const uint32_t slab_id  = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t col_tile = __builtin_amdgcn_readfirstlane(blockIdx.y);
    const uint32_t split_id = use_splitk ? __builtin_amdgcn_readfirstlane(blockIdx.z) : 0u;
    const uint32_t split_k  = use_splitk ? __builtin_amdgcn_readfirstlane(gridDim.z)  : 1u;
    const uint32_t tok0     = col_tile * Q8G_BN;
    const size_t   slab_off = q8t_uniform_size((size_t) slab_id * nb_total * blk_bytes);

    const uint32_t nsteps         = nb_total / Q8G_BK;
    const uint32_t step_per_split = use_splitk ? ((nsteps + split_k - 1u) / split_k) : nsteps;
    const uint32_t step_start     = use_splitk ? (split_id * step_per_split) : 0u;
    const uint32_t step_end       = use_splitk ? min(nsteps, step_start + step_per_split) : nsteps;

    __shared__ uint4 sW_lo[Q8G_BK][Q8G_BM];
    __shared__ uint4 sW_hi[Q8G_BK][Q8G_BM];
    __shared__ __align__(16) uint16_t sWd[Q8G_BK][Q8G_BM];
    __shared__ q8t_xrow sXq[Q8G_BN];
    __shared__ float    sXd[Q8G_BN][Q8G_BK + 1];
    __shared__ uint32_t s_done;

    float acc[NROW][Q8G_TN] = {};

    uint4    pw_lo, pw_hi;
    uint16_t pw_d;
    uint4    px_lo[X_EPT];
    uint4    px_hi[X_EPT];
    half2    px_ds[X_EPT];

    const uint32_t ux = (uint32_t) tx;

    const auto prefetch = [&] __attribute__((always_inline)) (const size_t tb_off, const block_q8_1_mmq * x_grp, auto checked_tag) {
        constexpr bool checked = decltype(checked_tag)::value;
        const char * tb = w + q8t_uniform_size(tb_off);
        pw_lo = *(const uint4 *)    (tb + (ux << 4));
        pw_hi = *(const uint4 *)    (tb + 1024u + (ux << 4));
        pw_d  = *(const uint16_t *) (tb + 2048u + (ux << 1));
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

    const auto store = [&] __attribute__((always_inline)) () {
        sW_lo[ty][tx] = pw_lo;
        sW_hi[ty][tx] = pw_hi;
        sWd  [ty][tx] = pw_d;
#pragma unroll
        for (int i = 0; i < X_EPT; ++i) {
            const int e  = t + i * NTHREADS;
            const int lr = q8t_sx_swizzle(e >> 2);
            const int lk = e & 3;
            sXq[lr].q[lk][0] = px_lo[i];
            sXq[lr].q[lk][1] = px_hi[i];
            sXd[lr][lk]      = __low2float(px_ds[i]);
        }
    };

    const int sxc0 = q8t_sx_swizzle(tx);

    const auto compute = [&] __attribute__((always_inline)) () {
        for (int kk = 0; kk < Q8G_BK; ++kk) {
            float dx[Q8G_TN];
            int   xq32[Q8G_TN][8];
#pragma unroll
            for (int n = 0; n < Q8G_TN; ++n) {
                const int   xc = sxc0 + n * Q8G_CW;
                const uint4 q0 = sXq[xc].q[kk][0];
                const uint4 q1 = sXq[xc].q[kk][1];
                dx[n] = sXd[xc][kk];
                xq32[n][0] = q0.x; xq32[n][1] = q0.y; xq32[n][2] = q0.z; xq32[n][3] = q0.w;
                xq32[n][4] = q1.x; xq32[n][5] = q1.y; xq32[n][6] = q1.z; xq32[n][7] = q1.w;
            }
            const int     r0  = ty * NROW;
            uint4         wlo = sW_lo[kk][r0];
            uint4         whi = sW_hi[kk][r0];
            const uint4 * dp  = (const uint4 *) &sWd[kk][r0];
#pragma unroll
            for (int g = 0; g < NROW; g += 8) {
                const uint4      dh4 = dp[g / 8];
                const uint16_t * dh  = (const uint16_t *) &dh4;
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int   r   = g + rr;
                    const uint4 wl  = wlo;
                    const uint4 wh  = whi;
                    if (r + 1 < NROW) {
                        wlo = sW_lo[kk][r0 + r + 1];
                        whi = sW_hi[kk][r0 + r + 1];
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    const float d = __half2float(*(const half *) &dh[rr]);
#pragma unroll
                    for (int n = 0; n < Q8G_TN; ++n) {
                        int idot = 0;
                        idot = ggml_cuda_dp4a((int) wl.x, xq32[n][0], idot);
                        idot = ggml_cuda_dp4a((int) wh.x, xq32[n][4], idot);
                        idot = ggml_cuda_dp4a((int) wl.y, xq32[n][1], idot);
                        idot = ggml_cuda_dp4a((int) wh.y, xq32[n][5], idot);
                        idot = ggml_cuda_dp4a((int) wl.z, xq32[n][2], idot);
                        idot = ggml_cuda_dp4a((int) wh.z, xq32[n][6], idot);
                        idot = ggml_cuda_dp4a((int) wl.w, xq32[n][3], idot);
                        idot = ggml_cuda_dp4a((int) wh.w, xq32[n][7], idot);
                        acc[r][n] += d * dx[n] * (float) idot;
                    }
                }
            }
        }
    };

    const auto kloop = [&] __attribute__((always_inline)) (auto checked_tag) {
        if (step_start >= step_end) {
            return;
        }
        size_t                 tb_off = q8t_uniform_size(slab_off + (size_t) (step_start * Q8G_BK + (uint32_t) ty) * blk_bytes);
        const block_q8_1_mmq * x_grp  = xq + (size_t) step_start * n_tok;
        prefetch(tb_off, x_grp, checked_tag);
        for (uint32_t step = step_start; step < step_end; ++step) {
            store();
            __syncthreads();
            if (step + 1u < step_end) {
                tb_off = q8t_uniform_size(tb_off + (size_t) Q8G_BK * blk_bytes);
                x_grp += n_tok;
                prefetch(tb_off, x_grp, checked_tag);
            }
            compute();
            __syncthreads();
        }
    };

    if (tok0 + Q8G_BN <= n_tok) {
        kloop(std::false_type{});
    } else {
        kloop(std::true_type{});
    }

    using f32x4 = float __attribute__((ext_vector_type(4)));
    const uint32_t gbase   = slab_id * Q8G_BM + (uint32_t) ty * NROW;
    const bool     full_16 = (gbase >= row_off) && (gbase + NROW <= row_off + nrows_x);

    if constexpr (use_splitk) {
        const size_t     slot       = (size_t) col_tile * gridDim.x + slab_id;
        constexpr size_t tile_elems = (size_t) Q8G_BM * Q8G_BN;
        float * slot_base = split_buf + slot * (size_t) split_k * tile_elems;
        float * my_out    = slot_base + (size_t) split_id * tile_elems;
#pragma unroll
        for (int g = 0; g < NROW; ++g) {
            const size_t rloc = (size_t) (ty * NROW + g) * Q8G_BN;
#pragma unroll
            for (int n = 0; n < Q8G_TN; ++n) {
                const size_t loc = rloc + (size_t) (n * Q8G_CW + tx);
                __hip_atomic_store((uint32_t *) &my_out[loc], __float_as_uint(acc[g][n]),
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
        for (int g = 0; g < NROW; ++g) {
            const uint32_t gr = gbase + (uint32_t) g;
            if (gr >= row_off && gr < row_off + nrows_x) {
                const uint32_t row  = gr - row_off;
                const size_t   rloc = (size_t) (ty * NROW + g) * Q8G_BN;
#pragma unroll
                for (int n = 0; n < Q8G_TN; ++n) {
                    const uint32_t tok = tok0 + (uint32_t) tx + (uint32_t) n * Q8G_CW;
                    if (tok < n_tok) {
                        const size_t loc = rloc + (size_t) (n * Q8G_CW + tx);
                        float sum = 0.0f;
                        for (uint32_t s = 0; s < split_k; ++s) {
                            sum += (s == split_id) ? acc[g][n] : __uint_as_float(__hip_atomic_load(
                                (const uint32_t *) &slot_base[(size_t) s * tile_elems + loc],
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
                        }
                        y[(size_t) tok * dst_s1 + row] = sum;
                    }
                }
            }
        }
        return;
    }
    GGML_UNUSED_VARS(split_buf, split_cnt, s_done);

    if (full_16 && vec_ok) {
#pragma unroll
        for (int n = 0; n < Q8G_TN; ++n) {
            const uint32_t tok = tok0 + (uint32_t) tx + (uint32_t) n * Q8G_CW;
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
        for (int n = 0; n < Q8G_TN; ++n) {
            const uint32_t tok = tok0 + (uint32_t) tx + (uint32_t) n * Q8G_CW;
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
    GGML_UNUSED_VARS(w, xq, y, split_buf, split_cnt, nb_total, nrows_x, row_off, n_tok, dst_s1, vec_ok);
    NO_DEVICE_CODE;
#endif // defined(GCN)
}

template <int ncols_tmpl, bool has_gate, bool single_pass>
static void launch_mv_q8_nwarps(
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
    const dim3 grid((row_off + nrows_x + Q8T_TILE_M - 1) / Q8T_TILE_M, split_k, nbatches);
    if (nwarps == 8) {
        mul_mat_vec_q8_t64<ncols_tmpl, 8, has_gate, single_pass><<<grid, dim3(64, 8, 1), 0, stream>>>(
            vx, vgate, vy, dst, q8_out, q8_stride_col, split_buf, split_cnt, x_bias, gate_bias, glu_op, glu_limit, ncols_dst, nb_total, nrows_x, row_off,
            stride_col_y, stride_col_dst, ne12, stride_channel_y, stride_sample_y, stride_channel_dst, stride_sample_dst);
    } else if (nwarps == 4) {
        mul_mat_vec_q8_t64<ncols_tmpl, 4, has_gate, single_pass><<<grid, dim3(64, 4, 1), 0, stream>>>(
            vx, vgate, vy, dst, q8_out, q8_stride_col, split_buf, split_cnt, x_bias, gate_bias, glu_op, glu_limit, ncols_dst, nb_total, nrows_x, row_off,
            stride_col_y, stride_col_dst, ne12, stride_channel_y, stride_sample_y, stride_channel_dst, stride_sample_dst);
    } else {
        mul_mat_vec_q8_t64<ncols_tmpl, 2, has_gate, single_pass><<<grid, dim3(64, 2, 1), 0, stream>>>(
            vx, vgate, vy, dst, q8_out, q8_stride_col, split_buf, split_cnt, x_bias, gate_bias, glu_op, glu_limit, ncols_dst, nb_total, nrows_x, row_off,
            stride_col_y, stride_col_dst, ne12, stride_channel_y, stride_sample_y, stride_channel_dst, stride_sample_dst);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool has_gate>
static void launch_mv_q8_ncols(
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
#define DISPATCH_Q8_NCOLS(NC, DP) \
    launch_mv_q8_nwarps<NC, has_gate, DP>(nwarps, split_k, vx, vgate, vy, dst, q8_out, q8_stride_col, split_buf, split_cnt, \
        x_bias, gate_bias, glu_op, glu_limit, ncols_dst, nb_total, nrows_x, row_off, stride_col_y, stride_col_dst, \
        ne12, nbatches, stride_channel_y, stride_sample_y, stride_channel_dst, stride_sample_dst, stream)
    switch (ncols_dst) {
        case 1: DISPATCH_Q8_NCOLS(1, false); break;
        case 2: DISPATCH_Q8_NCOLS(2, false); break;
        case 3: DISPATCH_Q8_NCOLS(3, false); break;
        case 4: DISPATCH_Q8_NCOLS(4, false); break;
        case 5: DISPATCH_Q8_NCOLS(5, false); break;
        case 6: DISPATCH_Q8_NCOLS(6, false); break;
        case 7: DISPATCH_Q8_NCOLS(7, false); break;
        case 8:
            if (has_gate && q8_tiles_single_pass_enabled()) { DISPATCH_Q8_NCOLS(8, true); }
            else                                          { DISPATCH_Q8_NCOLS(8, false); }
            break;
        default:
            if (has_gate && q8_tiles_single_pass_enabled()) { DISPATCH_Q8_NCOLS(16, true); }
            else                                          { DISPATCH_Q8_NCOLS(16, false); }
            break;
    }
#undef DISPATCH_Q8_NCOLS
}

#endif // defined(GGML_USE_HIP)

bool ggml_cuda_q8_tiles_eligible(const ggml_tensor * tensor, const int device) {
#if defined(GGML_USE_HIP)
    const int mode = q8_tiles_mode();
    if (mode == 0 || tensor->type != GGML_TYPE_Q8_0 || tensor->view_src != nullptr || !ggml_is_contiguous(tensor) ||
            tensor->ne[0] % (4 * QK8_0) != 0 || tensor->ne[1] % Q8T_TILE_M != 0 || tensor->ne[1] < Q8T_TILE_M ||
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

bool ggml_cuda_q8_tiles_claims(const ggml_tensor * tensor) {
#if defined(GGML_USE_HIP)
    const int mode = q8_tiles_mode();
    if (mode == 0 || tensor->type != GGML_TYPE_Q8_0 || tensor->view_src != nullptr || !ggml_is_contiguous(tensor) ||
            tensor->ne[0] % (4 * QK8_0) != 0 || tensor->ne[1] % Q8T_TILE_M != 0 || tensor->ne[1] < Q8T_TILE_M ||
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

void ggml_cuda_q8_tiles_repack(const ggml_tensor * tensor, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    const int    nb         = (int) (tensor->ne[0] / QK8_0);
    const int    n_slabs    = (int) (tensor->ne[1] / Q8T_TILE_M);
    const size_t slab_bytes = (size_t) Q8T_TILE_M * nb * sizeof(block_q8_0);
    const int    chunk      = std::max(1, std::min(n_slabs, (int) ((16u << 20) / slab_bytes)));
    char       * tmp        = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &tmp, (size_t) chunk * slab_bytes));
    char       * base       = (char *) tensor->data;
    for (int s0 = 0; s0 < n_slabs; s0 += chunk) {
        const int ns = std::min(chunk, n_slabs - s0);
        char * p = base + (size_t) s0 * slab_bytes;
        q8_tiles_convert_cuda(p, tmp, nb, ns, true, stream);
        CUDA_CHECK(cudaMemcpyAsync(p, tmp, (size_t) ns * slab_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));

    std::lock_guard<std::mutex> lock(q8_tiles_mutex);
    const char * lo = (const char *) tensor->data;
    q8_tiles_ranges[lo] = { lo, lo + ggml_nbytes(tensor), tensor->ne[0], tensor->ne[1] };
    q8_tiles_count = (int) q8_tiles_ranges.size();
    ggml_cuda_planes_bump_epoch();
#else
    GGML_UNUSED_VARS(tensor, stream);
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_q8_tiles_unrepack(const void * ptr, const int device, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    if (q8_tiles_count.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(q8_tiles_mutex);
    auto it = q8_tiles_ranges.upper_bound((const char *) ptr);
    if (it == q8_tiles_ranges.begin()) {
        return false;
    }
    --it;
    if ((const char *) ptr >= it->second.hi) {
        return false;
    }
    const q8_tiles_range r = it->second;
    const int    nb         = (int) (r.ne0 / QK8_0);
    const int    n_slabs    = (int) (r.ne1 / Q8T_TILE_M);
    const size_t slab_bytes = (size_t) Q8T_TILE_M * nb * sizeof(block_q8_0);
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
        q8_tiles_convert_cuda(p, tmp, nb, ns, false, stream);
        CUDA_CHECK(cudaMemcpyAsync(p, tmp, (size_t) ns * slab_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));
    q8_tiles_ranges.erase(it);
    q8_tiles_count = (int) q8_tiles_ranges.size();
    ggml_cuda_planes_bump_epoch();
    return true;
#else
    GGML_UNUSED_VARS(ptr, device, stream);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_q8_tiles_get(const ggml_tensor * tensor, void * data, const size_t offset, const size_t size, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    q8_tiles_range r;
    if (!q8_tiles_find(tensor->data, r)) {
        return false;
    }
    q8_tiles_rw(r, (char *) tensor->data + offset, data, size, false, stream);
    return true;
#else
    GGML_UNUSED_VARS(tensor, data, offset, size, stream);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_q8_tiles_set(const ggml_tensor * tensor, const void * data, const size_t offset, const size_t size, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    q8_tiles_range r;
    if (!q8_tiles_find(tensor->data, r) || (tensor->view_src == nullptr && offset == 0 && size == ggml_nbytes(tensor))) {
        return false;
    }
    q8_tiles_rw(r, (char *) tensor->data + offset, const_cast<void *>(data), size, true, stream);
    return true;
#else
    GGML_UNUSED_VARS(tensor, data, offset, size, stream);
    return false;
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_q8_tiles_forget(const void * base, const size_t size) {
#if defined(GGML_USE_HIP)
    if (size == 0 || q8_tiles_count.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(q8_tiles_mutex);
    const char * lo = (const char *) base;
    auto first = q8_tiles_ranges.lower_bound(lo);
    if (first != q8_tiles_ranges.begin() && std::prev(first)->second.hi > lo) {
        --first;
    }
    const auto last = q8_tiles_ranges.lower_bound(lo + size);
    if (first != last) {
        q8_tiles_ranges.erase(first, last);
        q8_tiles_count = (int) q8_tiles_ranges.size();
        ggml_cuda_planes_bump_epoch();
    }
#else
    GGML_UNUSED_VARS(base, size);
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_q8_tiles(const ggml_tensor * tensor) {
#if defined(GGML_USE_HIP)
    q8_tiles_range r;
    return tensor->type == GGML_TYPE_Q8_0 && q8_tiles_find(tensor->data, r);
#else
    GGML_UNUSED(tensor);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_q8_tiles_direct(const ggml_tensor * tensor) {
#if defined(GGML_USE_HIP)
    const char * slab_base = nullptr;
    uint32_t     row_off   = 0;
    return q8_tiles_view(tensor, slab_base, row_off);
#else
    GGML_UNUSED(tensor);
    return false;
#endif // defined(GGML_USE_HIP)
}

size_t ggml_cuda_q8_tiles_nbytes(const ggml_tensor * tensor) {
#if defined(GGML_USE_HIP)
    q8_tiles_range r;
    GGML_ASSERT(q8_tiles_find(tensor->data, r));
    const size_t row_bytes  = ggml_row_size(GGML_TYPE_Q8_0, r.ne0);
    const size_t slab_bytes = Q8T_TILE_M * row_bytes;
    const size_t rel        = (const char *) tensor->data - r.lo;
    const size_t first_slab = rel / slab_bytes;
    const size_t last_slab  = (rel + ggml_nbytes(tensor) + slab_bytes - 1) / slab_bytes;
    return (last_slab - first_slab) * slab_bytes;
#else
    GGML_UNUSED(tensor);
    return 0;
#endif // defined(GGML_USE_HIP)
}

char * ggml_cuda_q8_tiles_unpack(const ggml_tensor * tensor, char * dst, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    q8_tiles_range r;
    GGML_ASSERT(q8_tiles_find(tensor->data, r));
    const size_t row_bytes  = ggml_row_size(GGML_TYPE_Q8_0, r.ne0);
    const size_t slab_bytes = Q8T_TILE_M * row_bytes;
    const size_t rel        = (const char *) tensor->data - r.lo;
    const size_t first_slab = rel / slab_bytes;
    const size_t last_slab  = (rel + ggml_nbytes(tensor) + slab_bytes - 1) / slab_bytes;
    const int nb      = (int) (r.ne0 / QK8_0);
    const int n_slabs = (int) (last_slab - first_slab);
    q8_tiles_convert_cuda(r.lo + first_slab * slab_bytes, dst, nb, n_slabs, false, stream);
    return dst + (rel - first_slab * slab_bytes);
#else
    GGML_UNUSED_VARS(tensor, dst, stream);
    GGML_ABORT("Q8 tiles need HIP");
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_q8_tiles_can_fuse_gate(const ggml_tensor * up, const ggml_tensor * gate, const int64_t ncols_dst) {
#if defined(GGML_USE_HIP)
    const char * up_base = nullptr;
    const char * gt_base = nullptr;
    uint32_t     up_off  = 0;
    uint32_t     gt_off  = 0;
    if (!up || !gate || up->type != GGML_TYPE_Q8_0 || gate->type != GGML_TYPE_Q8_0 ||
            !ggml_are_same_shape(up, gate) || !ggml_are_same_stride(up, gate) ||
            up->ne[1] % Q8T_TILE_M != 0 ||
            !q8_tiles_view(up, up_base, up_off) || !q8_tiles_view(gate, gt_base, gt_off) ||
            up_off != 0 || gt_off != 0 || ncols_dst < 1) {
        return false;
    }
    if (ncols_dst <= Q8T_MAX_MV) {
        return true;
    }
    return ncols_dst <= 64 && ncols_dst < q8_tiles_gemm128_min();
#else
    GGML_UNUSED_VARS(up, gate, ncols_dst);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_q8_tiles_can_run(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_cuda_mm_fusion_args_host * fusion) {
#if defined(GGML_USE_HIP)
    const char * slab_base = nullptr;
    uint32_t     row_off   = 0;
    if (!src0 || !src1 || src1->type != GGML_TYPE_F32 || !q8_tiles_view(src0, slab_base, row_off) || src1->ne[1] < 1) {
        return false;
    }
    if (fusion && (fusion->x_scale || fusion->gate_scale || fusion->shared_up)) {
        return false;
    }
    const bool has_gate = fusion && fusion->gate != nullptr;
    if (has_gate) {
        const char * gt_base = nullptr;
        uint32_t     gt_off  = 0;
        if (src0->ne[1] % Q8T_TILE_M != 0 || row_off != 0 ||
                !q8_tiles_view(fusion->gate, gt_base, gt_off) || gt_off != 0) {
            return false;
        }
    }
    if (src1->ne[1] <= Q8T_MAX_MV) {
        return true;
    }
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || !ggml_is_contiguous(src1)) {
        return false;
    }
    if (src1->ne[1] < q8_tiles_gemm128_min()) {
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

bool ggml_cuda_q8_tiles_uses_mv(const ggml_tensor * src0, const int64_t ncols_dst) {
#if defined(GGML_USE_HIP)
    return src0 && ncols_dst >= 1 && ncols_dst <= Q8T_MAX_MV && ggml_cuda_q8_tiles_direct(src0);
#else
    GGML_UNUSED_VARS(src0, ncols_dst);
    return false;
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_mul_mat_q8_tiles(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
#if defined(GGML_USE_HIP)
    GGML_TENSOR_BINARY_OP_LOCALS;
    cudaStream_t stream = ctx.stream();

    const bool has_gate = fusion && fusion->gate != nullptr;
    const bool use_mv   = ne11 <= Q8T_MAX_MV;
    const bool use_mid  = !use_mv && ne11 < q8_tiles_gemm128_min();

    const char * vx      = nullptr;
    uint32_t     row_off = 0;
    const char * vgate   = nullptr;
    uint32_t     gt_off  = 0;

    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(q8_tiles_view(src0, vx, row_off));
    GGML_ASSERT(!has_gate || (q8_tiles_view(fusion->gate, vgate, gt_off) && row_off == 0 && gt_off == 0));

    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s1  = dst->nb[1] / ts_dst;
    const int64_t s2  = dst->nb[2] / ts_dst;
    const int64_t s3  = dst->nb[3] / ts_dst;
    const int nb_total = (int) (ne00 / QK8_0);
    const int ntiles   = (int) (((int64_t) row_off + ne01 + Q8T_TILE_M - 1) / Q8T_TILE_M);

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

        const int lds_min = q8_tiles_lds_mv_min();
        const int lds_nc  = (ne11 <= 8) ? 8 : ((ne11 <= 12) ? 12 : 16);
        const bool use_lds_mv = q8_tiles_lds_mv_enabled() && nbatches == 1 && ne11 >= lds_min && ne11 <= Q8T_MAX_MV &&
            (nb_total % 4 == 0) && (has_gate || ntiles >= 2);
        if (use_lds_mv) {
            const uint32_t gm = has_gate ? (uint32_t) ntiles : (uint32_t) ((ntiles + 1) / 2);
            const uint32_t gn = (uint32_t) ((ne11 + lds_nc - 1) / lds_nc);
            uint32_t split_k = 1u;
            if (q8_tiles_splitk_enabled() && !has_gate && gm * gn <= (uint32_t) ggml_backend_cuda_context::TILE_SPLITK_MAX_SLOTS && nb_total >= 32) {
                if (gm * gn <= 16u) {
                    split_k = 8u;
                } else if (gm * gn <= 80u) {
                    split_k = 3u;
                } else if (gm * gn <= 96u) {
                    split_k = 2u;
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
            auto launch_lds = [&](auto nc_tag, auto gate_tag) {
                mul_mat_q8_t64_lds_mv<decltype(nc_tag)::value, decltype(gate_tag)::value><<<grid, block, 0, stream>>>(
                    vx, vgate, (const block_q8_1 *) y_q8, (float *) dst->data,
                    q8_out, q8_stride_col, split_buf, split_cnt, xb, gb, glu_op, glu_limit,
                    (uint32_t) ne11, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ntiles, stride_col_y, (uint32_t) s1);
            };
            if (lds_nc == 8) {
                if (has_gate) { launch_lds(std::integral_constant<int, 8>{},  std::true_type{}); }
                else          { launch_lds(std::integral_constant<int, 8>{},  std::false_type{}); }
            } else if (lds_nc == 12) {
                if (has_gate) { launch_lds(std::integral_constant<int, 12>{}, std::true_type{}); }
                else          { launch_lds(std::integral_constant<int, 12>{}, std::false_type{}); }
            } else {
                if (has_gate) { launch_lds(std::integral_constant<int, 16>{}, std::true_type{}); }
                else          { launch_lds(std::integral_constant<int, 16>{}, std::false_type{}); }
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        int split_k = 1;
        if (q8_tiles_splitk_enabled() && !has_gate && nbatches == 1 && ntiles <= ggml_backend_cuda_context::TILE_SPLITK_MAX_SLOTS) {
            if (ntiles <= 32 && nb_total >= 128) {
                split_k = 4;
            } else if (ntiles <= 96 && nb_total >= 128) {
                split_k = (ntiles <= 48 || ntiles == 80) ? 3 : 2;
            }
        }
        int nwarps = 4;
        const int kb_per_split = (nb_total + split_k - 1) / split_k;
        if (ntiles * split_k * nbatches <= 120 && kb_per_split >= 32) {
            nwarps = 8;
        }
        if (kb_per_split < 2 * nwarps && nwarps > 2) {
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

        if (has_gate) {
            launch_mv_q8_ncols<true>(ne11, nwarps, split_k, vx, vgate, (const block_q8_1 *) y_q8,
                (float *) dst->data, q8_out, q8_stride_col, split_buf, split_cnt, xb, gb, glu_op, glu_limit, nb_total, ne01, (int) row_off,
                stride_col_y, s1, ne12, nbatches, stride_ch_y, stride_sp_y, s2, s3, stream);
        } else {
            launch_mv_q8_ncols<false>(ne11, nwarps, split_k, vx, nullptr, (const block_q8_1 *) y_q8,
                (float *) dst->data, nullptr, 0, split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, nb_total, ne01, (int) row_off,
                stride_col_y, s1, ne12, nbatches, stride_ch_y, stride_sp_y, s2, s3, stream);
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
        // Use DS4 layout so mixed-quant models share one cached activation buffer across tile families.
        quantize_mmq_q8_1_cuda(src1->data, GGML_TYPE_F32, nullptr, y_q8, GGML_TYPE_Q4_K, ne10, s11, s12, s13,
            ne10_padded, ne11, 1, 1, stream);
    }

    auto choose_splitk = [&](const uint32_t tiles, const uint32_t nsteps) -> uint32_t {
        constexpr uint32_t R = 120u;
        if (!q8_tiles_splitk_enabled() || tiles == 0u || tiles > 512u || nsteps < 8u) {
            return 1u;
        }
        const uint32_t max_sk = (tiles <= 32u) ? 7u : ((tiles <= 192u) ? 3u : 2u);
        const uint32_t sk_cap = std::min(max_sk, nsteps / 4u);
        if (sk_cap < 2u) {
            return 1u;
        }
        auto eff = [](const uint32_t b) -> float {
            const uint32_t waves = (b + R - 1u) / R;
            return (float) b / (float) (waves * R);
        };
        const float base_eff = eff(tiles);
        if (base_eff >= 0.88f) {
            return 1u;
        }
        uint32_t best_sk  = 1u;
        float    best_eff = base_eff * 1.12f;
        for (uint32_t sk = 2u; sk <= sk_cap; ++sk) {
            const float e = eff(tiles * sk);
            if (e > best_eff + 0.02f) {
                best_eff = e;
                best_sk  = sk;
            }
        }
        return best_sk;
    };

    if (use_mid) {
        const uint32_t bn     = (ne11 <= 24) ? 24u : ((ne11 <= 32) ? 32u : ((ne11 <= 40) ? 40u : ((ne11 <= 48) ? 48u : ((ne11 <= 64) ? 64u : ((ne11 <= 96) ? 96u : 112u)))));
        const uint32_t gm     = (uint32_t) ntiles;
        const uint32_t gn     = (uint32_t) ((ne11 + bn - 1) / bn);
        const uint32_t nsteps = (uint32_t) nb_total / Q8GM_BK;
        uint32_t split_k = has_gate ? 1u : choose_splitk(gm * gn, nsteps);
        ggml_cuda_pool_alloc<float> split_tmp(ctx.pool());
        float    * split_buf = nullptr;
        uint32_t * split_cnt = nullptr;
        if (split_k > 1u) {
            split_cnt = ctx.tile_splitk_counters();
            if (split_cnt == nullptr) {
                split_k = 1u;
            } else {
                split_buf = split_tmp.alloc((size_t) gm * gn * split_k * Q8GM_BM * bn);
            }
        }
        const dim3 grid(gm, split_k, gn);
        const dim3 block(64, 4, 1);
        if (bn == 24u) {
            if (has_gate) {
                mul_mat_q8_t64_gemm_mid<8, 3, true><<<grid, block, 0, stream>>>(
                    vx, vgate, (const block_q8_1_mmq *) y_q8, (float *) dst->data,
                    nullptr, nullptr, xb, gb, glu_op, glu_limit, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ne11, (uint32_t) s1);
            } else {
                mul_mat_q8_t64_gemm_mid<8, 3, false><<<grid, block, 0, stream>>>(
                    vx, nullptr, (const block_q8_1_mmq *) y_q8, (float *) dst->data,
                    split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ne11, (uint32_t) s1);
            }
        } else if (bn == 32u) {
            if (has_gate) {
                mul_mat_q8_t64_gemm_mid<16, 2, true><<<grid, block, 0, stream>>>(
                    vx, vgate, (const block_q8_1_mmq *) y_q8, (float *) dst->data,
                    nullptr, nullptr, xb, gb, glu_op, glu_limit, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ne11, (uint32_t) s1);
            } else {
                mul_mat_q8_t64_gemm_mid<16, 2, false><<<grid, block, 0, stream>>>(
                    vx, nullptr, (const block_q8_1_mmq *) y_q8, (float *) dst->data,
                    split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ne11, (uint32_t) s1);
            }
        } else if (bn == 40u) {
            if (has_gate) {
                mul_mat_q8_t64_gemm_mid<8, 5, true><<<grid, block, 0, stream>>>(
                    vx, vgate, (const block_q8_1_mmq *) y_q8, (float *) dst->data,
                    nullptr, nullptr, xb, gb, glu_op, glu_limit, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ne11, (uint32_t) s1);
            } else {
                mul_mat_q8_t64_gemm_mid<8, 5, false><<<grid, block, 0, stream>>>(
                    vx, nullptr, (const block_q8_1_mmq *) y_q8, (float *) dst->data,
                    split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ne11, (uint32_t) s1);
            }
        } else if (bn == 48u) {
            if (has_gate) {
                mul_mat_q8_t64_gemm_mid<16, 3, true><<<grid, block, 0, stream>>>(
                    vx, vgate, (const block_q8_1_mmq *) y_q8, (float *) dst->data,
                    nullptr, nullptr, xb, gb, glu_op, glu_limit, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ne11, (uint32_t) s1);
            } else {
                mul_mat_q8_t64_gemm_mid<16, 3, false><<<grid, block, 0, stream>>>(
                    vx, nullptr, (const block_q8_1_mmq *) y_q8, (float *) dst->data,
                    split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ne11, (uint32_t) s1);
            }
        } else if (bn == 64u) {
            if (has_gate) {
                mul_mat_q8_t64_gemm_mid<16, 4, true><<<grid, block, 0, stream>>>(
                    vx, vgate, (const block_q8_1_mmq *) y_q8, (float *) dst->data,
                    nullptr, nullptr, xb, gb, glu_op, glu_limit, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ne11, (uint32_t) s1);
            } else {
                mul_mat_q8_t64_gemm_mid<16, 4, false><<<grid, block, 0, stream>>>(
                    vx, nullptr, (const block_q8_1_mmq *) y_q8, (float *) dst->data,
                    split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ne11, (uint32_t) s1);
            }
        } else if (bn == 96u) {
            mul_mat_q8_t64_gemm_mid<32, 3, false><<<grid, block, 0, stream>>>(
                vx, nullptr, (const block_q8_1_mmq *) y_q8, (float *) dst->data,
                split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ne11, (uint32_t) s1);
        } else {
            mul_mat_q8_t64_gemm_mid<16, 7, false><<<grid, block, 0, stream>>>(
                vx, nullptr, (const block_q8_1_mmq *) y_q8, (float *) dst->data,
                split_buf, split_cnt, xb, nullptr, glu_op, glu_limit, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ne11, (uint32_t) s1);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const bool     vec_ok  = (row_off % 4 == 0) && (s1 % 4 == 0) && (((uintptr_t) dst->data & 15) == 0);
    const uint32_t gm      = (uint32_t) ntiles;
    const uint32_t gn      = (uint32_t) ((ne11 + Q8G_BN - 1) / Q8G_BN);
    const uint32_t nsteps  = (uint32_t) nb_total / Q8G_BK;
    const uint32_t split_k = (gn == 1u) ? choose_splitk(gm, nsteps) : 1u;
    const dim3 block(Q8G_CW, Q8G_NRL, 1);
    if (split_k > 1u) {
        uint32_t * split_cnt = ctx.tile_splitk_counters();
        if (split_cnt != nullptr) {
            ggml_cuda_pool_alloc<float> split_tmp(ctx.pool());
            float * split_buf = split_tmp.alloc((size_t) gm * gn * split_k * Q8G_BM * Q8G_BN);
            const dim3 grid(gm, gn, split_k);
            mul_mat_q8_t64_gemm128<true><<<grid, block, 0, stream>>>(
                vx, (const block_q8_1_mmq *) y_q8, (float *) dst->data,
                split_buf, split_cnt, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ne11, (uint32_t) s1, vec_ok);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    const dim3 grid(gm, gn, 1);
    mul_mat_q8_t64_gemm128<false><<<grid, block, 0, stream>>>(
        vx, (const block_q8_1_mmq *) y_q8, (float *) dst->data,
        nullptr, nullptr, (uint32_t) nb_total, (uint32_t) ne01, row_off, (uint32_t) ne11, (uint32_t) s1, vec_ok);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst, fusion);
    GGML_ABORT("Q8 tiles need HIP");
#endif // defined(GGML_USE_HIP)
}
