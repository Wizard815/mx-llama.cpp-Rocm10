#pragma once

// Q8_0 repacked GEMM tile config on gfx906 (prefill), see mul-mat.cu (dense, >= 128
// tokens) and mul-mat-id.cu (MoE, 32-wide path). TN = columns per thread (the tile
// is CW*TN tokens wide), NRL = row lanes per block (each thread owns 64/NRL rows;
// must leave 64/NRL a multiple of 4), MINB = __launch_bounds__ second argument, which
// HIP turns into amdgpu_waves_per_eu: minimum waves per SIMD, so the VGPR budget is
// 256/MINB (2 -> 128, 3 -> 84). Defaults are the previous hard-wired values;
// scripts/gfx906-q8-gemm-sweep.sh overrides them per candidate.
#ifndef GGML_RP_Q8_DENSE_TN
#define GGML_RP_Q8_DENSE_TN   MMQ_RP_Q8_TN          // 2
#endif
#ifndef GGML_RP_Q8_DENSE_NRL
#define GGML_RP_Q8_DENSE_NRL  MMQ_RP_Q8_NROW_LANES  // 4
#endif
// MoE lane width: the tile is CW*TN tokens and a thread owns 64/NRL rows x TN tokens.
// gfx906 default CW 8 / TN 4 / NRL 8: the 32-token tile (~ tokens per expert at
// -ub 1024, 256 experts) with each LDS weight read feeding 4 tokens instead of 1.
// Against CW 32 / TN 1 (the old hard-wired tile) on Tiel-Coder-35B-A3B Q8_0, 2x MI50:
// LDS wait / VALU active 1.27 -> 0.01, MoE up -6.5%, down -3.2%, pp2048 +2.1%,
// pp8192 +1.9%, PPL identical. One-wave blocks at 14 KiB LDS run 1 wave/SIMD
// whatever the VGPR count, so the compiler drops MINB here (196 VGPR, no spills).
#ifndef GGML_RP_Q8_MOE_W32_CW
#define GGML_RP_Q8_MOE_W32_CW  8
#endif
#ifndef GGML_RP_Q8_MOE_W32_TN
#define GGML_RP_Q8_MOE_W32_TN  4
#endif
#ifndef GGML_RP_Q8_MOE_W32_NRL
#define GGML_RP_Q8_MOE_W32_NRL 8
#endif
// MoE kernel options (mmq_gemm_repacked_impl OPT): bit 0 = skewed LDS weight tile
// (a CW 8 wave reads 8 row groups that otherwise share banks). On by default: LDS bank
// conflicts 19.7% -> 1.1% of the kernel, MoE up/down -2.5%/-1.7%, prompt +1% on real
// text, PPL identical (Tiel-Coder-35B-A3B Q8_0, 2x MI50). Run-time override:
// GGML_CUDA_REPACK_MOE_OPT=0/1.
// Bit 1 = skip the column groups past the end of the expert's tokens (a tile is CW*TN
// tokens, an expert with n tokens left uses ceil(n/CW) of the TN groups). Same results.
// 2-3% slower on MI50 at -ub 512..2048 (35B-A3B Q8_0, experts partly on CPU), so off by default: GGML_CUDA_REPACK_MOE_OPT=3 turns it on.
#ifndef GGML_RP_Q8_MOE_OPT
#define GGML_RP_Q8_MOE_OPT 1
#endif
// MoE: use the 32-wide tile while n_assign < FACTOR * 128 * n_expert (64-wide otherwise)
#ifndef GGML_RP_Q8_MOE_W32_FACTOR
#define GGML_RP_Q8_MOE_W32_FACTOR 2
#endif
#ifndef GGML_RP_Q8_DENSE_MINB
#define GGML_RP_Q8_DENSE_MINB 2
#endif
// Dense prefill tile of the repacked Q4_K, Q5_K and Q6_K weights (>= 128 tokens), same meaning as the
// Q8_0 values above. Defaults are the hard-wired values. Their weight decode needs more registers than
// Q8_0: with LLVM 18 at -O3 the default tile wants 159 / 161 / 228 VGPR against the 128 that MINB 2
// allows and spills 81 / 88 / 88 per lane; NRL 8 (8 rows per thread) fits in 118..124, MINB 1 gives
// all 256 at one wave per SIMD. Not measured on MI50; check the spills of the ROCm compiler with
// -DGGML_HIP_EXPORT_METRICS=ON before a run.
#ifndef GGML_RP_KQ_DENSE_TN
#define GGML_RP_KQ_DENSE_TN   MMQ_RP_Q8_TN          // 2
#endif
#ifndef GGML_RP_KQ_DENSE_NRL
#define GGML_RP_KQ_DENSE_NRL  MMQ_RP_Q8_NROW_LANES  // 4
#endif
#ifndef GGML_RP_KQ_DENSE_MINB
#define GGML_RP_KQ_DENSE_MINB 2
#endif
// Q6_K has its own NRL. ROCm 7.1 clang: NRL 4 = 128 VGPR with 35 spilled, NRL 8 = 108 VGPR and no spill (Q4_K and Q5_K do not spill at NRL 4).
// MI50 16 GB, 150 W, 9B Q6_K, -ub 512: pp512 842.7 -> 865.8 t/s, pp2048 836.4 -> 858.3 t/s. -DGGML_RP_Q6K_DENSE_NRL=4 is the old tile.
#ifndef GGML_RP_Q6K_DENSE_NRL
#define GGML_RP_Q6K_DENSE_NRL 8
#endif
#ifndef GGML_RP_Q8_MOE_W32_MINB
#define GGML_RP_Q8_MOE_W32_MINB 2
#endif
