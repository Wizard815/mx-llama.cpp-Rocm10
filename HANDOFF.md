# HANDOFF: mx-llama.cpp-Rocm10

State on 2026-12-24. Read this first, then `GFX906-ROCM10.md` (every switch and the build).

**Which branch to start from:** work on `master`. The owner merged PRs 12 and 14 into it on 2026-12-24. That broke the build, and PR 23 (`9dea17bc4`) fixed it. **It compiles for gfx906 but has never run on a card.** For running servers, stay on the last tested commit, `0f30951f8`, until step 1 below passes.

## What this is

llama.cpp fork tuned for AMD gfx906 (MI50, MI60, Radeon VII) on a custom ROCm 10. It is the daily engine behind Argos. Default branch: `master`.

## State

- `master` at `0f30951f8` is the last tested point: PR 21 (upstream ggml-org/llama.cpp to `cd2112da`) was merged 2026-12-24. It passed on real gfx906 hardware on 2026-12-21 at `941fe116`: backend op tests, Q2_K, MTP loading, a daily model, and KV-cache-full (it fixes HTTP 500s when the unified KV cache fills up). Not run: RPC, and `-sm tensor` across two cards.
- `master` now also has PR 12 (prefill) and PR 14 (decode). The whole `ggml-hip` target builds for gfx906 at `9dea17bc4` with ROCm 7.1 packages, RCCL off. **Not built on the ROCm 10 SDK yet, and never run on a card together.** Do not deploy past `0f30951f8` before step 1 below.

## Branches that matter

| Branch | What it holds | State |
|---|---|---|
| `handoff` | Same code as `master`, plus this longer file | Nothing else waits on it |
| `claude/project-thread-mlxpmv` (PR 12, merged) | Prefill: shared q8_1 activation, Q6_K tile with 8 rows per thread, MoE column skip, BF16 all-reduce fix | Commit `34c28cd` built and ran. The head `d2b2cd6` only compiles, as part of `master` |
| `claude/project-thread-xjrtx1` (PR 14, merged) | Two decode switches, both off by default | Compiles as part of `master`, never run |
| `Tiles-Test` | rayakame's 64-row tiled weights | Built and tested on one 16 GB card. No PR to master until the owner says the two-card A/B is good. Now conflicts with master in `common.cuh`, `ggml-cuda.cu`, `mmvq.cu`, and in `tests/test-backend-ops.cpp`, which upstream split into `tests/test-backend-ops/` |
| `local/bonsai-sidecar` | Container files for the PrismML (Bonsai ternary) build | In use as a separate container |
| `mx-llamacpp-bonsai-wip` | Old one-binary Prism port | Does not build, see task 5 |
| `gemma-upstream-ports` | Gemma 4 fixes for `-sm tensor`, MTP drafter split and state save/restore | Commit `b8b1284e7` has no patch-identical commit on master. Check whether master already has the fixes another way before porting |

Other branches are already merged or old. `fair-prompt-scheduling`, both LoRA repack branches and `fix/gemma-tensor-split` have patch-identical commits on master.

## Build

See "Build" in `GFX906-ROCM10.md`. Add `-DLLAMA_BUILD_TESTS=ON` to get `test-backend-ops`, and `-DGGML_HIP_EXPORT_METRICS=ON` to see register spills. Keep `-mllvm -amdgpu-sched-strategy=max-ilp`.

No ROCm on the machine? Compile check only: Ubuntu 26.04 has ROCm 7.1 packages (`hipcc libhipblas-dev librocblas-dev`). Use `HIPCXX=/usr/lib/llvm-21/bin/clang++ cmake -DGGML_HIP=ON -DGGML_HIP_RCCL=OFF -DGPU_TARGETS=gfx906`. `ggml-hip` takes about 10 to 35 minutes on 4 cores. **Do this after every merge:** PRs 12 and 21 merged without a git conflict and still did not compile.

## Next tasks, in order

1. **Build `master` on the ROCm 10 SDK** and run `test-backend-ops test -b ROCm0 -o MUL_MAT`, then `-o MUL_MAT_ID` and `-o MUL_MAT_REPACK`. Known failure that master has too: IQ4_NL at n<=8. Report build errors first.
2. **A/B PR 12 and PR 14.** Decode: `llama-bench -m <Q6_K> -ngl 99 -fa 1 -p 0 -n 256 -r 5` with no env, then `GGML_CUDA_REPACK_KQUANT_DENSE_FUSION=1`, `GGML_CUDA_RP_MMV1_LANES=16`, `GGML_CUDA_RP_MMV1_LANES=32`, then fusion plus the better lane value. Prefill: `-p 512,2048 -n 0 -ub 512`. Known so far: q8_1 sharing +0.3 to 0.9%, Q6_K tile +2.7%, MoE column skip 2-3% slower (keep it off). Both are already on `master`: keep what wins, revert what loses.
3. **A/B the sparse flash attention port** (`GGML_FA_TILE_SPARSE=1`, off by default). It is ported from `centlakestefan/llama.cpp-mi50` commit `cc73f80b8` plus upstream's sparse tile FA. It compiles for gfx906 but has never run on a card. Commands are in `GFX906-ROCM10.md` under "Checking the sparse tile FA". The source's author reports Qwen4-35B-A3B with q8 KV on one MI50 going from 37 to 60 t/s at 64K and 24 to 53 t/s at 128K. If it wins here, make it the default. Alternative for dense models: `MuFengMuXue/llama.cpp-vega20` commit `e36f78a72`.
4. **2-bit repack** from `FirephoenixX02/llama.cpp-MI50`, branch `gfx906/mi50-optimization`, `9f3a607b8` and follow-ups. The author reports 31.8 to 46-52 t/s on Ternary-Bonsai-2.5-27B Q2_0.
5. **Bonsai without the sidecar.** Do not start by fixing `mx-llamacpp-bonsai-wip`. master now has Prism's Hadamard loading and the PTQ1_0 type from upstream. First run the Q2_0 Bonsai files on current master with `-sm layer -fa on`. If the output is coherent, only PQ2_0 and the PTQ1_0 GPU kernels are left to port from PrismML-Eng/llama.cpp branch `prism`. The WIP branch still has conflict markers in 7 files and deletes unrelated code (about 1,400 lines under `ggml-hexagon` and `DialogManageModels.svelte`), so never merge it as it is.
6. **Check the 2026-12-31 upstream sync on the MI50s** (328 commits, to `6ea86e841`). It builds on the CPU and for gfx906, and has not run on a card. See "Checking an upstream sync" below.
7. `test_systemone_shared_prompt` fails on master (child slots wait more than one batch for the parent) and needs its own fix.

## Checking an upstream sync

Compare with the build that runs now. Stop at the first failure.

1. `test-backend-ops test -b ROCm0` with `-o MUL_MAT`, `-o MUL_MAT_ID`, `-o MUL_MAT_REPACK`, `-o FLASH_ATTN_EXT` and `-o GATED_DELTA_NET`, then `test-fusion`.
2. Greedy output of the daily model with MTP on and off must be the same text (Q8_0 verify is exact only with the fork's warp layout).
3. `llama-bench -fa 1 -p 512,2048 -n 128 -r 5` on a repacked type (Q8_0 or Q4_K) and on one that goes through `mmq.cu` and `mmvq.cu` (Q4_0, IQ4_XS or Q3_K, or any type with `--no-repack`).
4. Two cards: one load and a long chat with `-sm layer`, then `-sm tensor`. If `-sm tensor` output is wrong, try `GGML_META_GRAPH_OPTIMIZE=0`.

## Traps

- Flash attention: keep this fork's `fattn*` files on every sync. Upstream's FA refactor (#32901 and everything after it) is held back on purpose. Porting it needs MI50 benchmarks.
- `cparams.rs_replay` is forced to `false` to keep the snapshot ring and the gfx906 GDN kernels.
- The fork keeps its own staged-input scheduler loop, its gfx906 MMVQ table (`mmvq-config-gfx906.cuh`, on top of upstream's `mmvq-config-vega20.cuh`), and `get_memory_layers_trunk_loaded()` for the Qwen hybrids.
- `GGML_FA_TILE_GFX906` is off and `GGML_FA_KV_PREFETCH` is 32 because the MI50 A/B showed no gain. GQA padding stays on (off was 16-31% slower at long context).
- Q8_0 warp layout must stay fixed so batched MTP verify is exact.
- Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, Q5_1 and MXFP4 go through `ggml-cuda/q8_repack/`, not `mmq.cu`. Tuning `mmq.cu` does nothing for them.
- CI: self-hosted jobs sit in the queue and get cancelled after 24 h. That is normal here.

## Rules

- Merge upstream with a merge commit, never a squash.
- Commit trailer here is `Assisted-by: <model>`, not `Co-authored-by`.
- A speed change goes to master only with an MI50 before/after. Otherwise leave it behind a switch that is off.
- No IP addresses, server paths or tokens in this public repo.
- Build and test on a real MI50 before you deploy: CI can't see speed or card faults.

## Also open

- Find why turbo4/turbo4 decodes about 30% slower than turbo4/q8_0 on the MI50. The full brief is on the share (`HomeLab/handoff`, `files/mx-llama/`).

## Don't
- Don't squash upstream syncs.
- Don't merge a fix before a live test.
- Don't put addresses, hostnames, logins, people's names or keys in this repo. Secrets live in environment files on the servers; docs name the variable only.
- Don't deploy, restart or change live settings without Wizard's OK. Tag the running image first so there is a way back.

## The rest of the notes
The full handoff (all systems, live paths, per-topic notes, project memory) is on the homelab NAS share: `HomeLab/handoff/START-HERE.md`. It isn't in this repo because it holds private details.
