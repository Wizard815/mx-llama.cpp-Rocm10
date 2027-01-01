// Shapes of the register-cached Q4_0/Q4_1 path of the MMVQ kernel (see ggml_cuda_mmvq_is_gfx906_q4_multicol):
// 2..4 columns (the MTP verify pass) and 5..8.
#ifndef GCN_MMVQ_Q4_RPB
#define GCN_MMVQ_Q4_RPB 4
#endif
#ifndef GCN_MMVQ_Q4_NW
#define GCN_MMVQ_Q4_NW 1
#endif
#ifndef GCN_MMVQ_Q4_RPB8
#define GCN_MMVQ_Q4_RPB8 4
#endif
#ifndef GCN_MMVQ_Q4_NW8
#define GCN_MMVQ_Q4_NW8 1
#endif
// 5..8 columns read their weights faster with half a block per thread, whatever VDR the type uses elsewhere.
#ifndef GCN_MMVQ_Q4_VDR8
#define GCN_MMVQ_Q4_VDR8 2
#endif

// MI50 tuning on top of the Vega 20 table. J goes up to 8 for every type but NVFP4: the crossover to MMQ
// depends on the row count too, so ggml_cuda_should_use_mmvq picks it (GGML_MMVQ_GCN_MAX and friends).
static constexpr __host__ __device__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config_gfx906(ggml_type type, int J, ggml_cuda_mmvq_k_mode k_mode) {
    // ~11 % faster decode when each thread reads a whole block
    CASE(GGML_TYPE_Q4_0, 128, 1, 2, 1, 4, 0, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q4_0, 128, 1, 1, 1, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_0, GCN_MMVQ_Q4_NW*64,  1, GCN_MMVQ_Q4_RPB,  2, 4,                0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_0, GCN_MMVQ_Q4_NW*64,  1, GCN_MMVQ_Q4_RPB,  3, 4,                0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_0, GCN_MMVQ_Q4_NW*64,  1, GCN_MMVQ_Q4_RPB,  4, 4,                0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_0, GCN_MMVQ_Q4_NW8*64, 1, GCN_MMVQ_Q4_RPB8, 5, GCN_MMVQ_Q4_VDR8, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_0, GCN_MMVQ_Q4_NW8*64, 1, GCN_MMVQ_Q4_RPB8, 6, GCN_MMVQ_Q4_VDR8, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_0, GCN_MMVQ_Q4_NW8*64, 1, GCN_MMVQ_Q4_RPB8, 7, GCN_MMVQ_Q4_VDR8, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_0, GCN_MMVQ_Q4_NW8*64, 1, GCN_MMVQ_Q4_RPB8, 8, GCN_MMVQ_Q4_VDR8, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    CASE(GGML_TYPE_Q4_1, 128, 1, 2, 1, 4, 0, GGML_CUDA_MMVQ_K_SMALL);
    CASE(GGML_TYPE_Q4_1, 128, 1, 1, 1, 4, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_1, GCN_MMVQ_Q4_NW*64,  1, GCN_MMVQ_Q4_RPB,  2, 4,                0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_1, GCN_MMVQ_Q4_NW*64,  1, GCN_MMVQ_Q4_RPB,  3, 4,                0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_1, GCN_MMVQ_Q4_NW*64,  1, GCN_MMVQ_Q4_RPB,  4, 4,                0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_1, GCN_MMVQ_Q4_NW8*64, 1, GCN_MMVQ_Q4_RPB8, 5, GCN_MMVQ_Q4_VDR8, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_1, GCN_MMVQ_Q4_NW8*64, 1, GCN_MMVQ_Q4_RPB8, 6, GCN_MMVQ_Q4_VDR8, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_1, GCN_MMVQ_Q4_NW8*64, 1, GCN_MMVQ_Q4_RPB8, 7, GCN_MMVQ_Q4_VDR8, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_1, GCN_MMVQ_Q4_NW8*64, 1, GCN_MMVQ_Q4_RPB8, 8, GCN_MMVQ_Q4_VDR8, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    // the same warp topology as at <= 4 columns keeps batched greedy MTP verification exact
    CASE(GGML_TYPE_Q8_0, 128, 1, 2, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    const ggml_cuda_mmvq_config config = ggml_cuda_mmvq_get_config_vega20(type, J, k_mode);
    if (config.type != GGML_TYPE_COUNT || type == GGML_TYPE_NVFP4) {
        return config;
    }
    return ggml_cuda_mmvq_get_config_gcn(type, J, k_mode);
}

static constexpr __host__ __device__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config_moe_gfx906(ggml_type type, int J, ggml_cuda_mmvq_k_mode k_mode) {
    const ggml_cuda_mmvq_config config = ggml_cuda_mmvq_get_config_moe_vega20(type, J, k_mode);
    if (config.type == GGML_TYPE_COUNT) {
        return config;
    }
    // same column limits as Vega 20, the kernel shape and vdr of this table
    const ggml_cuda_mmvq_config config_gfx906 = ggml_cuda_mmvq_get_config_gfx906(type, J, k_mode);
    return config_gfx906.type != GGML_TYPE_COUNT ? config_gfx906 : config;
}
