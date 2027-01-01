# gfx906 + ROCm 10 combo build

This fork ports gfx906 (AMD Instinct MI50/MI60)-specific fixes and optimizations from
several community forks on top of [mxxm-t/mx-llama.cpp](https://github.com/mxxm-t/mx-llama.cpp),
built against a custom ROCm 10 distribution from
[TheRock-gfx906](https://github.com/Wizard815/TheRock-gfx906) (gfx906 isn't an officially
supported target upstream — official support starts at gfx908).

## Upstream base

Merged up to mxxm-t/mx-llama.cpp `c4d12e2c0` (Oct 15 2026, includes llama.cpp tag b11553),
plus these later ggml-org/llama.cpp commits cherry-picked for HIP/GCN:

- `62bacfa01` conv2d: SIMT implicit GEMM on AMD without WMMA (gfx906 has no WMMA/MFMA)
- `9d1878a43` HIP: `__builtin_amdgcn_perm` for Q1_0 unpacking
- `2744e48d1` faster MMVQ for low-bit types, incl. GCN nwarps tuning for Q3_K/Q6_K
- `5aeac37a3` fattn-tile: skip OOB checks for the last full KV tile
- `99db719bd` fattn-vec: fix shared-memory write-after-read hazard on KQ
- `b68449857` mmf: use the device warp size (wave64) in the MUL_MAT_ID MMF check
- `623c16393` rms_norm float4 variants (merged with mx-llama.cpp's clamped-grid kernel flag)
- `13786fbb3` drop captured CUDA/HIP graphs when the legacy pool frees memory (gfx906 uses the
  legacy pool with `GGML_HIP_NO_VMM=ON` and HIP graphs)

## What's ported here that isn't in mxxm-t/mx-llama.cpp

- `ggml/src/ggml-cuda/rope.cu` - `__sincosf` fusion in `rope_yarn` (from iacopPBK/llama.cpp-gfx906)
- `ggml/src/ggml-cuda/gfx906-sgemm.cuh` - custom tiled SGEMM kernel for gfx906 (from iacopPBK)
- `ggml/src/ggml-cuda/mmq-config-gfx906.cuh` - one MI50-measured Q5_K J=64 tile override
  (I=64 vs the GCN table's I=128, +15-35% measured) from mixa3607/ML-gfx906's
  `mxxm-gfx906-kcase.patch`
- `mmq-config-gcn.cuh` - GCN MMQ retune from llama.cpp draft PR #30021 (8-wave tiles and J=24/40/48
  rows at small batch sizes, dp4a only; also used by gfx906 under the overrides above). Only matters
  for weights MMQ sees: types the repack buffer does not take (Q4_0, Q4_1, Q5_0, Q2_K, Q3_K, IQ1-3,
  IQ4_XS, ...) and every type under `--no-repack`. `-DGGML_HIP_GCN_MMQ_LEGACY=ON` builds the previous
  table (`mmq-config-gcn-legacy.cuh`) for A/B. Plus the #30837 static_assert (DP4A tile height must
  be a multiple of the warp size).
- `-DGGML_FATTN_TILE_GCN_UPSTREAM_30344` (in `CMAKE_HIP_FLAGS`) opts into the two FA tile rows of
  llama.cpp draft PR #30344 the gfx906 default lacks: (256,256,16) and (64,64,32) = 256,2,64,32.
  Off by default, not measured on MI50.
- `GGML_OP_SOLVE_TRI` crash fix - gfx906's rocBLAS `strsm` has no gfx906 kernel, so for
  n > 64 or k > 32 the op is reported unsupported on gfx906 and runs on the CPU instead of
  crashing (affects Gated Delta Network models: Qwen3.5, Qwen3-Next, Kimi Linear)
- Turbo KV cache compression (`--cache-type-k/v turbo2/turbo3/turbo4`) - ~3.3x KV cache
  capacity at a generation-speed cost, via a rotate/quantize/dequantize scheme requiring
  flash attention; ported from moriyasujapan/llamacpp-gfx-906-turbo-gemma4 (a bugfixed
  version of arte-fact/llamacpp-gfx-906-turbo's original). The turbo FA vec instances are
  always compiled; the f16-q8_0 instance is no longer forced in, add it with
  `-DGGML_CUDA_FA_QUANTS=f16-q8_0` if you run f16 K with q8_0 V (otherwise that pair is
  converted to f16 at run time). **Multi-GPU layer-split is unverified** - the shared
  rotation-matrix tensor is allocated on whichever GPU's context builds first. Test this
  first on real hardware.
- turbo5 / turbo6 KV cache types (5.125 / 6.125 bits per value, 32/64-entry codebooks, ported
  from TheTom/llama-cpp-turboquant PR #381). They are meant as V types with a q8_0 K
  (`-ctk q8_0 -ctv turbo5|turbo6`); as K types they lose quality. Head size must be 128 or 256.
  FA vec instances: q8_0/f16 K with turbo5/turbo6 V, and turbo5/turbo5, turbo6/turbo6. Mixed
  turbo/plain K/V pairs are rotated correctly: Q is rotated iff K is turbo, the attention
  output is inverse-rotated (with V's rotation) iff V is turbo.
- Tensor-split helpers: meta-backend split rules for the turbo WHT op and for elementwise ops
  between a MIRRORED and a split operand; backend sampling under `-sm tensor` when the output
  is mirrored (also enabled for MTP)
- Custom all-reduce peer access: let the driver decide, clear the sticky HIP error on refusal
- `GGML_HIP_RCCL` defaults to ON
- MTP verify-pass mat-vec from rayakame/llama.cpp-gfx906 (v0.7.0): register-cached and
  row-group mat-vec kernels for 2..8 token columns (Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q8_0, Q2_K,
  Q3_K and the IQ types), so a draft of several tokens is verified without falling to MMQ; a
  per-type and per-row-count mat-vec/MMQ switch for GCN (upstream #32805's VEGA20 rule is kept
  for NVFP4). Q8_0 weights in the repack buffer keep the fork's own repacked path.
- Exact top-k fast path in `common_sampler` (also with penalties, DRY and a logit bias), and
  MTP drafts of several requests padded to one length so they verify in one pass (rayakame).
- `-mllvm -amdgpu-sched-strategy=max-ilp` compiler flag recommended at build time (see below)
- From kinchahoy/llama-of-vega.cpp: graph startup churn no longer counts toward the
  "unstable graph" cutoff, so a run that changes shape while warming up keeps its HIP
  graphs (6943a105); cheaper IQ2_S/IQ3_XXS sign handling on gfx906 in mat-vec and MMQ
  (210b13ec, same results bit for bit).
- From thejacer/slop.cpp: an opt-in pinned upload ring for the small per-token graph
  inputs (`GGML_CUDA_UPLOAD_RING=1`, see below).

## Now upstream (dropped from this fork)

- `mmq-config-gcn.cuh` (wave64 GCN MMQ table, llama.cpp PR #27841), the gfx906 MMQ dispatch,
  and the gfx906 J>64 occupancy gate are mx-llama.cpp's own now (the gate lives in the host
  tile-width loop in `mmq.cu`). This fork keeps only the Q5_K override above.
- `gcn_repack/` (Q3_K..Q6_K three-plane repack from sixvolts/llamacpp-gfx906-furnace) was
  already dropped for mx-llama.cpp's native K-quant repack in the q8_0 repack buffer type.
- The llama.cpp cherry-picks this fork carried (#29941, #27694, #29903, #28498, #29675, #29096,
  #29393, #29633, #28751, #27663, #29309, #27530, #29217) and their local fixups are all in
  the new base.

Flash-attention on gfx906 already uses the native `v_dot2_f32_f16` instruction upstream
(`common.cuh`'s `V_DOT2_F32_F16_AVAILABLE` gate includes `__gfx906__`) - no separate port
needed there.

## Runtime switches

Every fork feature that changes speed has an environment switch, so an A/B needs
no rebuild. Defaults are what a plain launch gets.

| Switch | Default | Effect |
|---|---|---|
| `GGML_CUDA_DISABLE_FUSION=1` | off | all CUDA/HIP graph fusions off (upstream switch) |
| `GGML_CUDA_NO_ADD_NORM_FUSION=1` | off | residual ADD -> RMS_NORM -> MUL fusion off |
| `GGML_CUDA_NO_GDN_GATE_FUSION=1` | off | GDN gate ADD -> SOFTPLUS -> MUL (+ SIGMOID) fusion off |
| `GGML_CUDA_NO_GDN_L2_NORM_PAIR_FUSION=1` | off | GDN q/k l2 norms in one launch off |
| `GGML_MMVQ_GCN_MC=0` | on | rayakame's 2..8 column row-group mat-vec off. `_MC_Q4K`, `_MC_Q8`, `_MC_Q2K`, `_MC_Q3K`, `_MC_IQ2S`, `_MC_IQ3XXS`, `_MC_IQ3S`, `_MC_IQ4NL`, `_MC_IQ4XS` `=0` turn off one type; `_MC_LDS=0` keeps Q5_K/Q6_K activations out of LDS; `_MC_GROUPS`, `_MC_WARPS`, `_MC_WPE` set the shape |
| `GGML_MMVQ_GCN_TABLE=0` | on | the per-type mat-vec/MMQ column limit on GCN off. `GGML_MMVQ_GCN_MAX=n` or `GGML_MMVQ_GCN_MAX_<TYPE>=n` set the limit, `GGML_MMVQ_GCN_ROWS` (8192) the row count that splits the table |
| `LLAMA_SAMPLER_SPARSE_TOPK=0` | on | exact top-k fast path in the common sampler off |
| `LLAMA_ARG_SPEC_DRAFT_P_MIN_PAD=n` | 3 | from n drafting requests on, an MTP draft below p-min is padded to the longest confident one so all verify in one pass; 0 = off |
| `GGML_CUDA_FEWROW_F32=0/512/1024` | 1 (auto) | few-row F32 mat-vec on GCN: off, or a forced block size |
| `GGML_GDN_NO_COLTHREAD=1` | off | skip mx's column-thread GDN kernel; the chunked kernel and its gfx906 tuning run instead |
| `GGML_CUDA_GDN_DECODE_MC=1` | off | GDN decode multi-column layout (measured slower; only reached with `GGML_GDN_NO_COLTHREAD=1`) |
| `GGML_CUDA_REPACK_MOE_OPT=0..3` | 1 | bit mask for the repacked Q8_0 MoE GEMM (prefill): bit 0 = LDS skew; bit 1 = skip the column groups a partly filled expert tile does not use (a tile is 32 tokens in 4 groups of 8; at `-ub 512` with 256 experts an expert gets ~16). Same results. Bit 1 measured 2-3% slower on MI50 (35B-A3B Q8_0, experts partly on CPU, `-ub 512..2048`), so it stays off. `GGML_CUDA_REPACK_TILE_STATS=1` with `GGML_CUDA_DISABLE_GRAPHS=1` prints how full the tiles are |
| `GGML_CUDA_REPACK_Q8_1_CACHE_GEMM=0` | on | repacked tiled GEMM (prefill, 17+ tokens dense, 9+ tokens MoE): q/k/v and expert gate/up share one quantized copy of their input instead of one quantize pass each; `GGML_CUDA_Q8_1_CACHE=0` turns this off too |
| `--no-repack` | repack on | plain weight layout, no gfx906 repacked GEMM (the mixa Q5_K MMQ tile only matters then) |
| `GGML_CUDA_MMQ_GCN_STREAM_K=0` | on | GCN MMQ without stream-k (as before upstream #30022) |
| `GGML_ENABLE_CUSTOM_AR=0` | on | tensor-split custom P2P AllReduce off |
| `GGML_TP_AR_BF16_MIN_NE=N` | 0 (off) | AllReduce messages of N+ elements travel as BF16 on the P2P broadcast kernel (also with RCCL on) and no longer go to the F32 two-shot kernel, which took every message of 262144+ elements (128 tokens x 2048) before, so prefill never used BF16. `GGML_TP_AR_TWOSHOT=1` still forces two-shot. Try `32768` for prefill |
| `GGML_SCHED_BARRIER_ALWAYS=1` | off | the scheduler waits before every split again (old behaviour) |
| `LLAMA_MTP_DEFERRED_PREFILL=0` | on | MTP: build the draft KV per prompt chunk instead of once after prefill |
| `LLAMA_MTP_NO_KV_ONLY=1` | off | MTP: the prefill replay runs the full draft head |
| `LLAMA_MTP_DRAFT_PIPELINE=1` | off | MTP: give the draft context a pipeline ring |
| `LLAMA_MTP_TENSOR_MIRROR=1` | off | MTP under `-sm tensor`: mirror the output head so the GPU sampler can run |
| `LLAMA_MTP_DRAFT_VOCAB=K` | off | MTP draft scores only the first K token ids (layer split) |
| `LLAMA_MOE_CACHE_SWAP_GAIN=F` | off | MoE cache with `--moe-cache-cpu-share` above 0: once full, upload a missing expert only if it is hotter than the coldest cached one by F uses (Strata's rule, its default is 1.5), the CPU computes the other misses. See `docs/moe-cache.md`. No gain on an MI50 (Qwen3.6 35B, 2026-12-28) |
| `LLAMA_MOE_CACHE_IN_GRAPH=1` or `2` | off | MoE cache: look up and fill the cache on the GPU for up to 8 tokens, without a round trip to the host per layer. `1` keeps everything on one stream, `2` copies on side streams next to the matmuls. Needs `-lm none`. See `docs/moe-cache.md`. Built for gfx906, not run on an MI50 yet |
| `LLAMA_MOE_RANDOM_ROUTING=1` | off | benchmark only: random expert choice, for MoE cache tests |
| `LLAMA_LOAD_BUFFER_MB=N` | 64 | read chunk for `-lm none` loads (was 1 MB); `-lm none` reloads from the page cache after a swap, `dio` always reads the disk |
| `GGML_CUDA_FA_GQA_PAD=0` | on | tile FA: no padding of GQA groups 3 and 5..7 to 4/8 heads per block (1..8 tokens) |
| `GGML_CUDA_RP_NC_SPLIT=0` | on | repacked dense mat-vec: 9..16 tokens go to the tiled GEMM again instead of two narrow passes |
| `GGML_CUDA_REPACK_KQUANT_DENSE_FUSION=1` | off | repacked dense Q4_K / Q5_K / Q6_K / IQ4_NL: the one-token FFN up + gate + GLU (and mat-vec + bias) run as one fused launch, as Q8_0 does. Not measured on MI50 |
| `GGML_CUDA_RP_MMV1_LANES=16` or `=32` | 64 | lanes per row of the generic repacked one-token mat-vec (all repacked types but Q8_0, fused or not). Rows shorter than 128 sub-blocks per 32 lanes keep 64. The summation order changes, so results are not bit-identical. Not measured on MI50 |
| `-lm dio-auto` | off (`-lm dio`) | direct I/O, but chunks already in the page cache are read buffered from RAM; checked per chunk with `preadv2(RWF_NOWAIT)`. Linux only, elsewhere it is `-lm none` |
| `LLAMA_DIO_AUTO_FILL=0/1` | auto | `-lm dio-auto` cache misses: 1 = read buffered so the next load is from RAM, 0 = read with O_DIRECT (no cache fill). Auto fills when the file fits in MemAvailable with 1/8 spare |
| `GGML_FA_TILE_GFX906=1` | off | tile FA head 256, 2 Q heads per block: rayakame's MI50 rows for 1..8 tokens (128 threads, nbatch_K 32); used for 1 token always and for 2..8 tokens from 1024 K/V rows on. Off = the GCN table. Off by default: on this fork's MI50s (2026-11-27 A/B) GQA 2 at 1..8 tokens was 5-33% slower from 1024 K/V rows on, faster only at 512 rows. 2 heads per block means GQA 2 (or 10, 14, ...); GQA 6 gets there only with `GGML_CUDA_FA_GQA_PAD=0`, since by default 1..8 tokens of GQA 3 and 5..7 are padded to 4/8 heads per block. Quantized K/V at 1..2 tokens use the vec kernel instead |
| `GGML_FA_KV_PREFETCH=0` or a mask | 32 (9+ tokens) | tile FA head 256, 2 Q heads per block (same GQA limits as above; GQA 6 from 9 tokens on uses it with the 32-column GCN row): load the next K/V chunk into registers while the current one is computed. Same math; results can differ in the last bits where a variant's occupancy changes the number of parallel blocks. The value is a bit mask of the column counts that prefetch (62 = all); 1 token from 32K K/V rows on never prefetches. Only 32 columns measured faster on MI50 (16 tokens GQA 6: -11% FA time f16, -7% q8_0), so the other widths are opt-in |
| `GGML_FA_TILE_SPARSE=0` | on | tile FA for sparse attention masks (Qwen4 QSA keeps about 2048 cells per token): list the K/V rows that the mask keeps and read only those. For a q8_0 K/V cache only those rows are converted to f16, and 1..2 tokens use this kernel instead of the vec kernel, which reads the whole cache for every token. Starts at about 8K K/V rows, 16K for 2 or more tokens. GQA must be even. Models without a sparse mask, turbo and other quantized caches are unchanged. Measured with Qwen4 on this fork's MI50 (2026-12-29): 36 to 52 t/s at 64K, 26 to 46 t/s at 128K. Port of upstream's sparse tile FA (#32741) and of centlakestefan/llama.cpp-mi50 cc73f80b8 |
| `GGML_FA_TILE_QKV=N` | 0 (off) | tile FA for 1..2 tokens over a quantized K/V cache when N or more Q heads share a K/V head (GQA ratio), also without a sparse mask. The vec kernel reads the quantized cache once per Q head, this path converts it to f16 once and packs up to 8 Q heads per block. `8` (or `1`) is the rule of centlakestefan/llama.cpp-mi50 `8129ce4cc`, whose author measured Mistral 5 Nano (GQA 16, q8_0 K/V, 2x MI50) at 25.1 to 40.9 t/s at 128K. `6` adds models like Qwen3.8 27B (GQA 6, padded to 8), which nobody has measured. Ratios below 4 and 9 or more that are not a multiple of 4 stay with the vec kernel, as do turbo caches. No extra VRAM: prompt processing already reserves the f16 copy. Not run on this fork's MI50s yet |
| `GGML_CUDA_UPLOAD_RING=1` | off | small `set_tensor` uploads (up to 1 MiB, the graph inputs of every token) go through an 8 MiB pinned ring on a per-device upload stream, with no host sync per upload; every later reader of that device's memory waits on the upload event. Not with `GGML_CUDA_NO_PINNED=1` |
| `GGML_CUDA_GDN_PROLOGUE=1` | off on wave64 | upstream's fused GDN prologue (q/k/g/beta read raw, #33868, #34076). On gfx906 it would bypass the fork's colthread and chunked GDN kernels, so it is opt-in until an MI50 A/B |
| `GGML_MMVQ_GCN_MAX_Q4_0=4` | 8 | Q4_0 (and `_Q4_1`) mat-vec to MMQ crossover. Upstream #33448 switches Vega20 to MMQ above 4 columns for Q4_0/Q4_1 and above 5 for the K-quants; the fork keeps its own per-type GCN table (row-group mat-vec is faster at 2..8 columns), so try upstream's values with these variables |
| `GGML_CUDA_CPY_VEC=0` | on | same-type strided 2D CPY/CONT (e.g. the attention gate CONT) as uint4/u32 row copies without 64-bit index divisions (rayakame v0.8.0, 805a5ca0) |
| `GGML_FA_NO_SPLIT=0` | on | FA: no KV split (parallel_blocks = 1) when the query tiles fill 2 waves (4 above 4096 KV rows), mask scan from 256 queries, longest causal tiles first in the tile kernel; GCN only (rayakame v0.8.0, 828de827) |
| `GGML_CUDA_RMS_NORM_MB=0` | on | RMS norm (and norm x weight) of 1..8 F32 rows with 4096+ columns spread over up to 32 wave64 blocks that meet at a per-stream L2 slot; skipped while concurrent streams run (rayakame v0.8.0, d3487591; the fork port leaves out the q8_1 and residual variants) |
| `GGML_CUDA_TOPK_MOE_WAVE=0` | on | top-k MoE routing for 512 experts, top-10 (Qwen3.5/Qwen4 MoE) in one wave64 per row on Vega20, no bias or groups (vega fcc5218b..3be5bd77) |
| `GGML_HIP_GRAPH_REINSTANTIATE=1` | off | re-instantiate HIP graphs instead of `hipGraphExecUpdate`, which leaks ~1 MiB per request on ROCm (issue 10713) |

Build-time A/B options (not on by default until measured on MI50; Docker: `GFX906_HIP_FLAGS` / `GFX906_HIP_MAX_ILP` in `.env`):

| Build option | Default | Effect |
|---|---|---|
| `-DGGML_HIP_FA_VEC_MIN_BLOCKS=2` or `4` | 1 | FA vec kernel occupancy (llama-of-vega measured 4 faster; with ROCm 6.4 clang this fork's q8_0/turbo vec kernels then spill 200-1100 bytes per lane) |
| `-DGGML_HIP_DPP_REDUCE=0` | on (DPP) | warp sums with DPP/swizzle instead of LDS shuffles; upstream merged PR #32215 with DPP on for HIP (+5% tg on MI100, not bit-identical to the shuffles), so the fork follows it since the 2026-12 upstream merge; `=0` goes back to the shuffles |
| `-DGGML_RP_Q6K_DENSE_NRL=4` (in `CMAKE_HIP_FLAGS`) | 8 | rows per thread of the dense prefill tile (128+ tokens) of repacked Q6_K. With ROCm 7.1 clang NRL 4 spills 35 VGPRs and NRL 8 none; MI50 16 GB at 150 W, 9B Q6_K, `-ub 512`: +2.7% pp512, +2.6% pp2048 with 8. `=4` is the old tile |
| `-DGGML_RP_KQ_DENSE_NRL=8`, `-DGGML_RP_KQ_DENSE_MINB=1`, `-DGGML_RP_KQ_DENSE_TN=1` (in `CMAKE_HIP_FLAGS`) | 4, 2, 2 | the same tile for repacked Q4_K/Q5_K (TN and MINB also apply to Q6_K), like the `GGML_RP_Q8_DENSE_*` values of Q8_0 in `q8_repack/repack-gcn-tune.h`. Q4_K/Q5_K do not spill at the defaults with ROCm 7.1 clang, so they stay. `-DGGML_HIP_EXPORT_METRICS=ON` shows the spills, check results with `test-backend-ops -o MUL_MAT_REPACK` |
| `-DGGML_HIP_MAX_ILP=ON` | OFF | max-ilp per file except `mmvq.cu`; drop the global `-amdgpu-sched-strategy=max-ilp` from the HIP flags then |

Checking the FA tile rows and K/V prefetch on MI50: `scripts/gfx906-fa-prefetch-ab.sh` builds
`build-fa-ab` with tests, reports VGPR spills of the head-256 tile kernels, runs test-backend-ops
FLASH_ATTN_EXT against the CPU and times the head-256 cases with the switches above off and on
(including `GGML_CUDA_FA_GQA_PAD=0`), and runs llama-bench when `MODEL` is set. Results go to
`fa-ab-<date>/summary.md`. `DEVICES="0 1"` runs each card.

Checking the sparse tile FA (`GGML_FA_TILE_SPARSE`) on MI50, from a build with `-DLLAMA_BUILD_TESTS=ON`:

```bash
# results against the CPU, must all pass
GGML_FA_TILE_SPARSE=1 test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT
# time per op: Qwen4 shape, 1 and 4 tokens, 8K to 128K K/V rows
for s in 0 1; do GGML_FA_TILE_SPARSE=$s test-backend-ops perf -b ROCm0 -o FLASH_ATTN_EXT -p n_kv_max=2051; done
# end to end, with a Qwen4 model
for s in 0 1; do GGML_FA_TILE_SPARSE=$s llama-bench -m MODEL -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 64 -d 0,16384,65536,131072 -r 3; done
```

Checking the tile FA for quantized K/V (`GGML_FA_TILE_QKV`) on MI50, from the same build:

```bash
# results against the CPU, must all pass
GGML_FA_TILE_QKV=4 test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT
# time per op: GQA 4, 6, 8 and 16, 1K to 128K K/V rows. Shows the GQA ratio from which the switch wins
for n in 0 4; do GGML_FA_TILE_QKV=$n test-backend-ops perf -b ROCm0 -o FLASH_ATTN_EXT -p 'nb=1,.*type_K=q8_0.*kv_view=0,.*n_kv_max=0'; done
# end to end: N=8 for a model with GQA 8 or more, N=6 for GQA 6
for n in 0 N; do GGML_FA_TILE_QKV=$n llama-bench -m MODEL -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 64 -d 0,16384,65536,131072 -r 3; done
```

## Build

Requires a gfx906 ROCm 10 install from
[TheRock-gfx906](https://github.com/Wizard815/TheRock-gfx906) at `/opt/rocm` (or `$ROCM_PATH`).

```bash
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
cmake -S . -B build -GNinja \
    -DGGML_HIP=ON \
    -DGGML_HIP_GRAPHS=ON \
    -DGGML_HIP_RCCL=ON \
    -DAMDGPU_TARGETS=gfx906 \
    -DCMAKE_BUILD_TYPE=Release \
    -DHIP_COMPILER=clang \
    -DCMAKE_CXX_FLAGS="-O3 -Wno-unused-command-line-argument" \
    -DCMAKE_HIP_FLAGS="-mllvm -amdgpu-sched-strategy=max-ilp" \
    -DLLAMA_BUILD_TESTS=OFF
cmake --build build --config Release -j"$(nproc)"
```

A companion Docker setup (multi-stage build against the ROCm 10 tarball, with
`/dev/kfd`/`/dev/dri` passthrough for container-based testing) exists locally but is not
yet published.
