// Dense (non-MoE) entry point for repacked Q8_0 weights: quantize src1, then dispatch
// the mat-vec (single token) or tiled GEMM (multi-token) path per 2D slice.
#include "repack.cuh"
#include "repack-common.cuh"
#include "repack-kernels.cuh"
#include "repack-gcn-tune.h"
#include "../quantize.cuh"
#include "../mmq.cuh"

static void ggml_cuda_mul_mat_repacked_slice(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const uint8_t * w, const block_q8_1 * xq,
        float * dst_d, int64_t ne00, int64_t ne01, int64_t ne11,
        cudaStream_t stream);
template <ggml_type WT>
static void ggml_cuda_mul_mat_repacked_nc_t(
        const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne11,
        const uint32_t xs, const uint32_t ys, cudaStream_t stream);

void ggml_cuda_mul_mat_repacked(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[1]  == (size_t) dst->ne[0] * sizeof(float));

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    GGML_ASSERT(ne10 == ne00);

    cudaStream_t stream = ctx.stream();

    // Views are re-packed into a persistent cache buffer (pool allocs are invalid
    // inside CUDA graph capture).
    const uint8_t * w;
    if (src0->view_src != nullptr && ggml_cuda_repack_tensor_supported(src0->view_src)) {
        w = repack_view_get_cached(src0, src0->view_src, stream);
    } else {
        w = (const uint8_t *) src0->data;
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const int64_t x_stride    = ne10_padded / QK8_1;

    // 9..16 tokens (multi-slot MTP verify) run the narrow mat-vec in two even passes instead of a mostly idle
    // 32-wide tile (llama-of-vega ce504ae7: fixed a 4-slot MTP verify cliff). GGML_CUDA_RP_NC_SPLIT=0 restores the cap.
    static const int64_t nc_max_tokens = []() {
        const char * e = getenv("GGML_CUDA_RP_NC_SPLIT");
        return (int64_t) (!e || atoi(e) != 0 ? 2 * MMQ_RP_Q8_MMV_MAX_TOKENS : MMQ_RP_Q8_MMV_MAX_TOKENS);
    }();
    if (ne11 >= 1 && ne11 <= nc_max_tokens) {
        // One token, or a narrow batch: plain Q8_1 rows, one weight pass. The
        // tiled path below computes a full 32-wide tile whatever the batch is.
        ggml_cuda_pool_alloc<block_q8_1> src1_q8_1_own;
        block_q8_1 * src1_q8_1_d;
        {
            const int64_t s11 = src1->nb[1] / sizeof(float);
            const int64_t s12 = src1->nb[2] / sizeof(float);
            const int64_t s13 = src1->nb[3] / sizeof(float);
            src1_q8_1_d = repack_quantize_src1_q8_1(ctx, src0, src1, ne10, ne10_padded,
                s11, s12, s13, ne11, ne12, ne13,
                (size_t) (ne13 * ne12 * ne11 * x_stride), src1_q8_1_own, stream);
        }
        const uint32_t dst_s1 = dst->nb[1] / sizeof(float);
        for (int64_t i3 = 0; i3 < ne13; i3++) {
        for (int64_t i2 = 0; i2 < ne12; i2++) {
            const block_q8_1 * xq = src1_q8_1_d
                              + (i3 * ne12 + i2) * ne11 * x_stride;
            float * dst_d = (float *)((char *) dst->data + i3 * dst->nb[3] + i2 * dst->nb[2]);
            if (ne11 == 1) {
                ggml_cuda_mul_mat_repacked_slice(ctx, src0, w, xq, dst_d,
                    ne00, ne01, ne11, stream);
            } else {
                // at most MMQ_RP_Q8_MMV_MAX_TOKENS columns per pass, split evenly
                const int64_t n_chunks = (ne11 + MMQ_RP_Q8_MMV_MAX_TOKENS - 1) / MMQ_RP_Q8_MMV_MAX_TOKENS;
                for (int64_t c = 0; c < n_chunks; c++) {
                    const int64_t c0 = ne11 * c / n_chunks;
                    const int64_t nc = ne11 * (c + 1) / n_chunks - c0;
                    const block_q8_1 * xq_c  = xq + c0 * x_stride;
                    float *            dst_c = dst_d + c0 * dst_s1;
                    switch (src0->type) {
                        case GGML_TYPE_Q8_0:
                            ggml_cuda_mul_mat_repacked_nc_t<GGML_TYPE_Q8_0>(w, xq_c, dst_c,
                                ne00, ne01, nc, (uint32_t) x_stride, dst_s1, stream);
                            break;
                        case GGML_TYPE_MXFP4:
                            ggml_cuda_mul_mat_repacked_nc_t<GGML_TYPE_MXFP4>(w, xq_c, dst_c,
                                ne00, ne01, nc, (uint32_t) x_stride, dst_s1, stream);
                            break;
                        case GGML_TYPE_IQ4_NL:
                            ggml_cuda_mul_mat_repacked_nc_t<GGML_TYPE_IQ4_NL>(w, xq_c, dst_c,
                                ne00, ne01, nc, (uint32_t) x_stride, dst_s1, stream);
                            break;
                        case GGML_TYPE_Q5_1:
                            ggml_cuda_mul_mat_repacked_nc_t<GGML_TYPE_Q5_1>(w, xq_c, dst_c,
                                ne00, ne01, nc, (uint32_t) x_stride, dst_s1, stream);
                            break;
                        case GGML_TYPE_Q5_K:
                            ggml_cuda_mul_mat_repacked_nc_t<GGML_TYPE_Q5_K>(w, xq_c, dst_c,
                                ne00, ne01, nc, (uint32_t) x_stride, dst_s1, stream);
                            break;
                        case GGML_TYPE_Q4_K:
                            ggml_cuda_mul_mat_repacked_nc_t<GGML_TYPE_Q4_K>(w, xq_c, dst_c,
                                ne00, ne01, nc, (uint32_t) x_stride, dst_s1, stream);
                            break;
                        case GGML_TYPE_Q6_K:
                            ggml_cuda_mul_mat_repacked_nc_t<GGML_TYPE_Q6_K>(w, xq_c, dst_c,
                                ne00, ne01, nc, (uint32_t) x_stride, dst_s1, stream);
                            break;
                        default: GGML_ABORT("unsupported repack type");
                    }
                }
            }
        }
        }
        return;
    }

    // Multi-token: grouped MMQ Q8_1 layout for the tiled GEMM.
    const uint64_t n_groups   = (uint64_t) ne10_padded / (4 * QK8_1);

    const int64_t s11 = src1->nb[1] / sizeof(float);
    const int64_t s12 = src1->nb[2] / sizeof(float);
    const int64_t s13 = src1->nb[3] / sizeof(float);

    int64_t chunk_ne11 = ctx.repack_workspace_cols_cap > 0 ?
        std::min(ne11, ctx.repack_workspace_cols_cap) : ne11;
    ggml_cuda_pool_alloc<block_q8_1_mmq_h> src1_q8_1(ctx.pool());
    auto try_workspace = [&]() {
        return src1_q8_1.try_alloc(ne13 * ne12 * chunk_ne11 * n_groups) != nullptr;
    };

    // q/k/v and gate/up read one activation back to back: share its grouped Q8_1 copy, as stock MMQ does.
    // The variant holds the ds layout, a canonical MMQ entry never has the same size (it is padded).
    block_q8_1_mmq_h * src1_q8_1_cached = nullptr;
    bool               src1_q8_1_hit    = false;
    if (repack_q8_1_cache_gemm() && chunk_ne11 == ne11) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        src1_q8_1_cached = (block_q8_1_mmq_h *) ggml_cuda_q8_1_cache_acquire(ctx, src1,
            1 + (int) mmq_get_q8_1_ds_layout(src0->type, cc), ne10_padded, s11, s12, s13,
            (size_t) (ne13 * ne12 * ne11 * n_groups) * sizeof(block_q8_1_mmq_h), src1_q8_1_hit);
    }

    if (src1_q8_1_cached == nullptr && !try_workspace()) {
        // Cached activation conversions are optional. Their consumers precede
        // this operation on the same stream, so they can be released before a
        // required repack conversion is split.
        if (!ctx.q8_1_cache.empty()) {
            ctx.q8_1_cache.clear();
            if (!ctx.q8_1_cache_pressure_logged) {
                GGML_LOG_WARN("CUDA q8_1 cache[%d]: repack workspace did not fit; releasing cached activations\n",
                              ctx.device);
                ctx.q8_1_cache_pressure_logged = true;
            }
        }

        while (!try_workspace()) {
            if (chunk_ne11 == 1) {
                GGML_ABORT("CUDA repack: failed to allocate the minimum quantization workspace");
            }
            chunk_ne11 = (chunk_ne11 + 1) / 2;
        }
    }

    if (chunk_ne11 != ne11) {
        if (ctx.repack_workspace_cols_cap == 0 || chunk_ne11 < ctx.repack_workspace_cols_cap) {
            ctx.repack_workspace_cols_cap = chunk_ne11;
        }
        if (!ctx.repack_workspace_cols_cap_logged) {
            GGML_LOG_WARN("CUDA repack: device %d workspace pressure, splitting %lld columns into chunks of %lld\n",
                          ctx.device, (long long) ne11, (long long) chunk_ne11);
            ctx.repack_workspace_cols_cap_logged = true;
        }
    }

    block_q8_1_mmq_h * src1_q8_1_d = src1_q8_1_cached != nullptr ? src1_q8_1_cached : src1_q8_1.get();
    const uint32_t dst_s1 = dst->nb[1] / sizeof(float);
    for (int64_t col = 0; col < ne11; col += chunk_ne11) {
        const int64_t iter_ne11 = std::min(chunk_ne11, ne11 - col);
        if (!src1_q8_1_hit) {
            quantize_mmq_q8_1_cuda((const float *) src1->data + col*s11, GGML_TYPE_F32, nullptr, src1_q8_1_d,
                src0->type, ne10, s11, s12, s13, ne10_padded, iter_ne11, ne12, ne13, stream);
        }

        for (int64_t i3 = 0; i3 < ne13; i3++) {
        for (int64_t i2 = 0; i2 < ne12; i2++) {
            const block_q8_1_mmq_h * slice_base = src1_q8_1_d
                                  + (i3 * ne12 + i2) * iter_ne11 * n_groups;
            const block_q8_1 * xq = reinterpret_cast<const block_q8_1 *>(slice_base);
            float * dst_d = (float *)((char *) dst->data + i3 * dst->nb[3] + i2 * dst->nb[2])
                           + col*dst_s1;
            ggml_cuda_mul_mat_repacked_slice(ctx, src0, w, xq, dst_d,
                ne00, ne01, iter_ne11, stream);
        }
        }
    }
}

// Narrow batch (2..8 tokens): one multi-column mat-vec pass per slice.
template <ggml_type WT>
static void ggml_cuda_mul_mat_repacked_nc_t(
        const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne11,
        const uint32_t xs, const uint32_t ys, cudaStream_t stream) {
    // Geometry per width, measured on Qwen3.8-27B (pp512 at that ubatch, 4x
    // MI50 -sm tensor). The row count per lane is small once the tensor is
    // split, so scheduling granularity beats per-group reuse and 64-thread
    // workgroups spread over the CUs win. Two rows per lane reuse the
    // activation block across rows and pay from 3 tokens up; at 2 there is
    // too little to amortize, and 4 rows spills.
    // Lane width per row, chosen from the ROW LENGTH and the batch width.
    //
    // LANES is the number of lanes cooperating on one row. The strided loop
    // runs ne0/32/LANES iterations and is followed by a log2(LANES)-step DPP
    // reduction, so the useful knob is how much work a lane gets before it has
    // to reduce. Narrowing the lane group raises that, and raises occupancy,
    // but it also cuts the block count that hides memory latency.
    //
    // Which effect wins is decided by the row length, and two models disagree
    // about the batch width alone, so that is the wrong axis. Measured pp512
    // at the ubatch, 2x MI50 -sm layer, narrow-lane against the 64-lane shape:
    //
    //                       ne0    K-blocks   width 2   width 3
    //   Qwen3.6-27B        5120       160      +13.8%    +2.1%
    //   Qwen3.6-35B-A3B    2048        64       -9.5%    -0.7%
    //
    // A 2048-wide row is 64 K-blocks, so splitting it over 16 lanes leaves 4
    // iterations against a 4-step reduction while cutting the grid by 16x -
    // the row is simply too short to pay for the lost parallelism. Gate on the
    // block count so the choice follows the shape and not the model.
    // Narrowing the lane group raises the work a lane does before it reduces,
    // and multiplies the rows a block covers, which shrinks the grid. Both
    // have a floor and BOTH must hold.
    //
    // A lane accumulates n_blocks/LANES times, then pays a log2(LANES)-step
    // reduction, so require at least four accumulations at the widest group we
    // would narrow to. Measured on two models: 160 and 128 blocks win, 64
    // loses at every lane width, so the break is between them.
    //
    // The grid condition is what the row length alone cannot see - a 48-row
    // tensor is a 2-block grid however long its rows are.
    constexpr int RP_NC_MIN_ACCUM   = 4;
    constexpr int RP_NC_LANES_WIDE  = 32;   // widest group we ever narrow to
    const int     nsm       = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int64_t n_blocks  = ne00 / 32;
    const int64_t min_grid  = 2LL * nsm;
    const bool    work_ok   = n_blocks >= RP_NC_MIN_ACCUM * RP_NC_LANES_WIDE;
    const bool    lanes16_ok = work_ok && (ne01 + 31) / 32 >= min_grid;
    const bool    lanes32_ok = work_ok && (ne01 +  7) /  8 >= min_grid;
    switch (ne11) {
        case 2: {
            if (lanes16_ok) {
                // 16 lanes to a row, 32 rows per block, one row per lane.
                const dim3 grid((ne01 + 31) / 32, 1, 1);
                mul_mat_vec_repacked_nc<32, 8, 2, 1, 16, WT><<<grid, 512, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys);
            } else {
                const dim3 grid((ne01 + 1) / 2, 1, 1);
                mul_mat_vec_repacked_nc<2, 2, 2, 1, 64, WT><<<grid, 128, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys);
            }
        } break;
        case 3: {
            if (lanes32_ok) {
                // 32 lanes to a row, 8 rows per block, one row per lane.
                const dim3 grid((ne01 + 7) / 8, 1, 1);
                mul_mat_vec_repacked_nc<8, 4, 3, 1, 32, WT><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys);
            } else {
                const dim3 grid((ne01 + 1) / 2, 1, 1);
                mul_mat_vec_repacked_nc<2, 1, 3, 2, 64, WT><<<grid, 64, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys);
            }
        } break;
        case 4: {
            const dim3 grid((ne01 + 1) / 2, 1, 1);
            mul_mat_vec_repacked_nc<2, 1, 4, 2, 64, WT><<<grid, 64, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys);
        } break;
        case 5: {
            const dim3 grid((ne01 + 1) / 2, 1, 1);
            mul_mat_vec_repacked_nc<2, 1, 5, 2, 64, WT><<<grid, 64, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys);
        } break;
        case 6: {
            const dim3 grid((ne01 + 1) / 2, 1, 1);
            mul_mat_vec_repacked_nc<2, 1, 6, 2, 64, WT><<<grid, 64, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys);
        } break;
        case 7: {
            const dim3 grid((ne01 + 1) / 2, 1, 1);
            mul_mat_vec_repacked_nc<2, 1, 7, 2, 64, WT><<<grid, 64, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys);
        } break;
        case 8: {
            const dim3 grid((ne01 + 1) / 2, 1, 1);
            mul_mat_vec_repacked_nc<2, 1, 8, 2, 64, WT><<<grid, 64, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys);
        } break;
        default: GGML_ABORT("nc mat-vec: unsupported batch width");
    }
}

// GGML_CUDA_RP_MMV1_LANES=16|32: lanes per row for the generic one-token mat-vec (default 64).
// A row needs 4 sub-blocks per lane, else the 64-lane shape stays.
static int rp_mmv1_lanes(const int64_t ne00) {
    static const int lanes_env = [] {
        const char * e = getenv("GGML_CUDA_RP_MMV1_LANES");
        const int    v = e != nullptr ? atoi(e) : 64;
        return v == 16 || v == 32 ? v : 64;
    }();
    return ne00 / 32 >= 4 * lanes_env ? lanes_env : 64;
}

template <ggml_type WT, bool FUSED>
static void rp_mmv1_launch(const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        const int64_t ne00, const int64_t ne01, cudaStream_t stream,
        const uint8_t * w_gate = nullptr, const float * x_bias = nullptr, const float * gate_bias = nullptr,
        const ggml_glu_op glu_op = GGML_GLU_OP_REGLU) {
    switch (rp_mmv1_lanes(ne00)) {
        case 16: {
            // 16 lanes to a row, 32 rows per block
            const dim3 grid((ne01 + 31) / 32, 1, 1);
            mul_mat_vec_rp<WT, 32, 8, false, 16, FUSED><<<grid, 512, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                nullptr, 1, 0, 0, 0,
                w_gate, x_bias, gate_bias, glu_op);
        } break;
        case 32: {
            // 32 lanes to a row, 8 rows per block
            const dim3 grid((ne01 + 7) / 8, 1, 1);
            mul_mat_vec_rp<WT, 8, 4, false, 32, FUSED><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                nullptr, 1, 0, 0, 0,
                w_gate, x_bias, gate_bias, glu_op);
        } break;
        default: {
            const dim3 grid((ne01 + 15) / 16, 1, 1);
            mul_mat_vec_rp<WT, 16, 16, false, 64, FUSED><<<grid, 1024, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                nullptr, 1, 0, 0, 0,
                w_gate, x_bias, gate_bias, glu_op);
        } break;
    }
}

// Dispatch one 2D slice: mat-vec vs tiled GEMM.
static void ggml_cuda_mul_mat_repacked_slice(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const uint8_t * w, const block_q8_1 * xq,
        float * dst_d, const int64_t ne00, const int64_t ne01, const int64_t ne11,
        cudaStream_t stream) {
    if (ne11 == 1) {
        switch (src0->type) {
            case GGML_TYPE_Q8_0: {
                const dim3 grid((ne01 + 15) / 16, 1, 1);
                // Measured A/B hook: route Q8_0 through the shared generic
                // mat-vec. If it holds parity the bespoke kernel retires.
                static const bool generic_mmv = getenv("GGML_RP_GENERIC_MMV") != nullptr;
                if (generic_mmv) {
                    mul_mat_vec_rp<GGML_TYPE_Q8_0, 16, 16, false><<<grid, 1024, 0, stream>>>(
                        w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                        nullptr, 1, 0, 0, 0);
                    break;
                }
                mul_mat_vec_q8_0_repacked<16, 16, false><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    nullptr, nullptr, nullptr, 0, 1, 0, 0, 0,
                    nullptr, nullptr, nullptr, GGML_GLU_OP_REGLU);
            } break;
            case GGML_TYPE_MXFP4:
                rp_mmv1_launch<GGML_TYPE_MXFP4, false>(w, xq, dst_d, ne00, ne01, stream);
                break;
            case GGML_TYPE_IQ4_NL:
                rp_mmv1_launch<GGML_TYPE_IQ4_NL, false>(w, xq, dst_d, ne00, ne01, stream);
                break;
            case GGML_TYPE_Q5_1:
                rp_mmv1_launch<GGML_TYPE_Q5_1, false>(w, xq, dst_d, ne00, ne01, stream);
                break;
            case GGML_TYPE_Q5_K:
                rp_mmv1_launch<GGML_TYPE_Q5_K, false>(w, xq, dst_d, ne00, ne01, stream);
                break;
            case GGML_TYPE_Q4_K:
                rp_mmv1_launch<GGML_TYPE_Q4_K, false>(w, xq, dst_d, ne00, ne01, stream);
                break;
            case GGML_TYPE_Q6_K:
                rp_mmv1_launch<GGML_TYPE_Q6_K, false>(w, xq, dst_d, ne00, ne01, stream);
                break;
            default: GGML_ABORT("unsupported repack type");
        }
        return;
    }

    // Multi-token: 64-wide GEMM for large batches, 32-wide for small ones.
    const int nrl  = MMQ_RP_Q8_NROW_LANES;
    const int mmq_bm = MMQ_RP_Q8_BM;
    if (ne11 >= 128) {
        const int bn = 64 * MMQ_RP_Q8_TN;
        const dim3 grid((ne01 + mmq_bm - 1) / mmq_bm,
                        (ne11 + bn - 1) / bn, 1);
        // Q4_K, Q5_K, Q6_K tile from repack-gcn-tune.h
        const dim3 grid_kq((ne01 + mmq_bm - 1) / mmq_bm, (ne11 + 64 * GGML_RP_KQ_DENSE_TN - 1) / (64 * GGML_RP_KQ_DENSE_TN), 1);
        switch (src0->type) {
            case GGML_TYPE_Q8_0: {
                // tile from repack-gcn-tune.h (default = MMQ_RP_Q8_TN / MMQ_RP_Q8_NROW_LANES)
                constexpr int tn_q8  = GGML_RP_Q8_DENSE_TN;
                constexpr int nrl_q8 = GGML_RP_Q8_DENSE_NRL;
                const dim3 grid_q8((ne01 + mmq_bm - 1) / mmq_bm, (ne11 + 64 * tn_q8 - 1) / (64 * tn_q8), 1);
                mmq_gemm_repacked<false, tn_q8, nrl_q8, GGML_TYPE_Q8_0, GGML_RP_Q8_DENSE_MINB><<<grid_q8, dim3(64, nrl_q8), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
            } break;
            case GGML_TYPE_MXFP4:
                mmq_gemm_repacked<false, MMQ_RP_Q8_TN, nrl, GGML_TYPE_MXFP4><<<grid, dim3(64, nrl), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_IQ4_NL:
                mmq_gemm_repacked<false, MMQ_RP_Q8_TN, nrl, GGML_TYPE_IQ4_NL><<<grid, dim3(64, nrl), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q5_1:
                mmq_gemm_repacked<false, MMQ_RP_Q8_TN, nrl, GGML_TYPE_Q5_1><<<grid, dim3(64, nrl), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q5_K:
                mmq_gemm_repacked<false, GGML_RP_KQ_DENSE_TN, GGML_RP_KQ_DENSE_NRL, GGML_TYPE_Q5_K, GGML_RP_KQ_DENSE_MINB><<<grid_kq, dim3(64, GGML_RP_KQ_DENSE_NRL), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q4_K:
                mmq_gemm_repacked<false, GGML_RP_KQ_DENSE_TN, GGML_RP_KQ_DENSE_NRL, GGML_TYPE_Q4_K, GGML_RP_KQ_DENSE_MINB><<<grid_kq, dim3(64, GGML_RP_KQ_DENSE_NRL), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q6_K:
                mmq_gemm_repacked<false, GGML_RP_KQ_DENSE_TN, GGML_RP_Q6K_DENSE_NRL, GGML_TYPE_Q6_K, GGML_RP_KQ_DENSE_MINB><<<grid_kq, dim3(64, GGML_RP_Q6K_DENSE_NRL), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            default: GGML_ABORT("unsupported repack type");
        }
    } else {
        const int bn = 32;
        const dim3 grid((ne01 + mmq_bm - 1) / mmq_bm,
                        (ne11 + bn - 1) / bn, 1);
        switch (src0->type) {
            case GGML_TYPE_Q8_0:
                mmq_gemm_repacked_w32<false, 1, nrl*2, GGML_TYPE_Q8_0><<<grid, dim3(32, nrl*2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_MXFP4:
                mmq_gemm_repacked_w32<false, 1, nrl*2, GGML_TYPE_MXFP4><<<grid, dim3(32, nrl*2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_IQ4_NL:
                mmq_gemm_repacked_w32<false, 1, nrl*2, GGML_TYPE_IQ4_NL><<<grid, dim3(32, nrl*2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q5_1:
                mmq_gemm_repacked_w32<false, 1, nrl*2, GGML_TYPE_Q5_1><<<grid, dim3(32, nrl*2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q5_K:
                mmq_gemm_repacked_w32<false, 1, nrl*2, GGML_TYPE_Q5_K><<<grid, dim3(32, nrl*2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q4_K:
                mmq_gemm_repacked_w32<false, 1, nrl*2, GGML_TYPE_Q4_K><<<grid, dim3(32, nrl*2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q6_K:
                mmq_gemm_repacked_w32<false, 1, nrl*2, GGML_TYPE_Q6_K><<<grid, dim3(32, nrl*2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            default: GGML_ABORT("unsupported repack type");
        }
    }
    GGML_UNUSED(ctx);
}

// Fused MMV entry for repacked weights (dense): single-token only, fuses the up and
// gate dot products (shared quantized input) plus optional biases and the GLU op.
// Dispatch: ggml_cuda_try_fuse `{op,op,GLU}` and `{op,ADD}` repack branches.
void ggml_cuda_mul_mat_vec_repacked_fused(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[1]  == (size_t) dst->ne[0] * sizeof(float));
    GGML_ASSERT(dst->ne[1] == 1);   // fused MMV is single-token only
    GGML_ASSERT(fusion != nullptr);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    GGML_ASSERT(ne10 == ne00);

    cudaStream_t stream = ctx.stream();

    const uint8_t * w;
    if (src0->view_src != nullptr && ggml_cuda_repack_tensor_supported(src0->view_src)) {
        w = repack_view_get_cached(src0, src0->view_src, stream);
    } else {
        w = (const uint8_t *) src0->data;
    }

    const uint8_t * w_gate = nullptr;
    if (fusion->gate != nullptr) {
        const ggml_tensor * gate = fusion->gate;
        if (gate->view_src != nullptr && ggml_cuda_repack_tensor_supported(gate->view_src)) {
            w_gate = repack_view_get_cached(gate, gate->view_src, stream);
        } else {
            w_gate = (const uint8_t *) gate->data;
        }
    }

    const float * x_bias     = fusion->x_bias     ? (const float *) fusion->x_bias->data     : nullptr;
    const float * gate_bias  = fusion->gate_bias  ? (const float *) fusion->gate_bias->data  : nullptr;
    const ggml_glu_op glu_op = fusion->glu_op;

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const int64_t x_stride    = ne10_padded / QK8_1;

    ggml_cuda_pool_alloc<block_q8_1> src1_q8_1_own;
    block_q8_1 * src1_q8_1_d;
    {
        const int64_t s11 = src1->nb[1] / sizeof(float);
        const int64_t s12 = src1->nb[2] / sizeof(float);
        const int64_t s13 = src1->nb[3] / sizeof(float);
        src1_q8_1_d = repack_quantize_src1_q8_1(ctx, src0, src1, ne10, ne10_padded,
            s11, s12, s13, 1, ne12, ne13,
            (size_t) (ne13 * ne12 * x_stride), src1_q8_1_own, stream);
    }
    for (int64_t i3 = 0; i3 < ne13; i3++) {
    for (int64_t i2 = 0; i2 < ne12; i2++) {
        const block_q8_1 * xq = src1_q8_1_d
                          + (i3 * ne12 + i2) * x_stride;
        float * dst_d = (float *)((char *) dst->data + i3 * dst->nb[3] + i2 * dst->nb[2]);
        // Bias is shaped like the single-token dst ([ne0, 1, ne2]): per-channel stride ne01.
        const float * x_bias_s    = x_bias    ? x_bias    + (i3 * ne12 + i2) * ne01 : nullptr;
        const float * gate_bias_s = gate_bias ? gate_bias + (i3 * ne12 + i2) * ne01 : nullptr;

        if (src0->type == GGML_TYPE_MXFP4) {
            rp_mmv1_launch<GGML_TYPE_MXFP4, true>(w, xq, dst_d, ne00, ne01, stream, w_gate, x_bias_s, gate_bias_s, glu_op);
        } else if (src0->type == GGML_TYPE_IQ4_NL) {
            rp_mmv1_launch<GGML_TYPE_IQ4_NL, true>(w, xq, dst_d, ne00, ne01, stream, w_gate, x_bias_s, gate_bias_s, glu_op);
        } else if (src0->type == GGML_TYPE_Q5_K) {
            rp_mmv1_launch<GGML_TYPE_Q5_K, true>(w, xq, dst_d, ne00, ne01, stream, w_gate, x_bias_s, gate_bias_s, glu_op);
        } else if (src0->type == GGML_TYPE_Q4_K) {
            rp_mmv1_launch<GGML_TYPE_Q4_K, true>(w, xq, dst_d, ne00, ne01, stream, w_gate, x_bias_s, gate_bias_s, glu_op);
        } else if (src0->type == GGML_TYPE_Q6_K) {
            rp_mmv1_launch<GGML_TYPE_Q6_K, true>(w, xq, dst_d, ne00, ne01, stream, w_gate, x_bias_s, gate_bias_s, glu_op);
        } else {
            const dim3 grid((ne01 + 15) / 16, 1, 1);
            mul_mat_vec_q8_0_repacked<16, 16, false, 64, true><<<grid, 1024, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                nullptr, nullptr, nullptr, 0, 1, 0, 0, 0,
                w_gate, x_bias_s, gate_bias_s, glu_op);
        }
    }
    }
}
