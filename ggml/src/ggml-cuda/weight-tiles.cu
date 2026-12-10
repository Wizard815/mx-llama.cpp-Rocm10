#include "weight-tiles.cuh"
#include "mmvq-q4-tiles.cuh"
#include "mmvq-q8-tiles.cuh"
#include "mmvq-kquant-tiles.cuh"
#include "mmvq-iq-tiles.cuh"

#include <atomic>

static std::atomic<uint64_t> planes_epoch{0};

uint64_t ggml_cuda_planes_epoch() {
    return planes_epoch.load(std::memory_order_relaxed);
}

void ggml_cuda_planes_bump_epoch() {
    planes_epoch.fetch_add(1, std::memory_order_relaxed);
}

// One entry per repacked layout. The first eligible one in this list repacks a weight.
struct tiles_family {
    bool   (*claims)(const ggml_tensor * tensor);
    bool   (*eligible)(const ggml_tensor * tensor, int device);
    void   (*repack)(const ggml_tensor * tensor, cudaStream_t stream);
    bool   (*unrepack)(const void * ptr, int device, cudaStream_t stream);
    bool   (*is)(const ggml_tensor * tensor);
    void   (*forget)(const void * base, size_t size);
    bool   (*set)(const ggml_tensor * tensor, const void * data, size_t offset, size_t size, cudaStream_t stream);
    bool   (*get)(const ggml_tensor * tensor, void * data, size_t offset, size_t size, cudaStream_t stream);
    bool   (*can_fuse_gate)(const ggml_tensor * up, const ggml_tensor * gate, int64_t ncols_dst);
    bool   (*can_run)(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_cuda_mm_fusion_args_host * fusion);
    void   (*mul_mat)(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                      const ggml_cuda_mm_fusion_args_host * fusion);
    size_t (*nbytes)(const ggml_tensor * tensor);
    char * (*unpack)(const ggml_tensor * tensor, char * dst, cudaStream_t stream);
};

#define TILES_FAMILY(p) { \
    ggml_cuda_##p##_tiles_claims, ggml_cuda_##p##_tiles_eligible, ggml_cuda_##p##_tiles_repack, ggml_cuda_##p##_tiles_unrepack, ggml_cuda_##p##_tiles, \
    ggml_cuda_##p##_tiles_forget, ggml_cuda_##p##_tiles_set, ggml_cuda_##p##_tiles_get, ggml_cuda_##p##_tiles_can_fuse_gate, \
    ggml_cuda_##p##_tiles_can_run, ggml_cuda_mul_mat_##p##_tiles, ggml_cuda_##p##_tiles_nbytes, ggml_cuda_##p##_tiles_unpack }

static const tiles_family tiles_families[] = {
    TILES_FAMILY(q4),
    TILES_FAMILY(q8),
    TILES_FAMILY(kquant),
    TILES_FAMILY(iq),
};

#undef TILES_FAMILY

#define FOR_EACH_FAMILY(f) for (const tiles_family & f : tiles_families) if (f.is != nullptr)

static const tiles_family * tiles_family_of(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->data == nullptr) {
        return nullptr;
    }
    FOR_EACH_FAMILY(f) {
        if (f.is(tensor)) {
            return &f;
        }
    }
    return nullptr;
}

bool ggml_cuda_tiles_claims(const ggml_tensor * tensor) {
    FOR_EACH_FAMILY(f) {
        if (f.claims(tensor)) {
            return true;
        }
    }
    return false;
}

bool ggml_cuda_planes_eligible(const ggml_tensor * tensor, const int device) {
    FOR_EACH_FAMILY(f) {
        if (f.eligible(tensor, device)) {
            return true;
        }
    }
    return false;
}

void ggml_cuda_planes_written(const ggml_tensor * tensor, const int device, cudaStream_t stream) {
    ggml_cuda_tiles_forget(tensor->data, ggml_nbytes(tensor));
    FOR_EACH_FAMILY(f) {
        if (f.eligible(tensor, device)) {
            f.repack(tensor, stream);
            return;
        }
    }
}

bool ggml_cuda_planes_unrepack(const ggml_tensor * tensor, const int device, cudaStream_t stream) {
    if (tensor == nullptr || tensor->data == nullptr) {
        return false;
    }
    FOR_EACH_FAMILY(f) {
        if (f.unrepack(tensor->data, device, stream)) {
            return true;
        }
    }
    return false;
}

bool ggml_cuda_tiles(const ggml_tensor * tensor) {
    return tiles_family_of(tensor) != nullptr;
}

void ggml_cuda_tiles_forget(const void * base, const size_t size) {
    FOR_EACH_FAMILY(f) {
        f.forget(base, size);
    }
}

bool ggml_cuda_tiles_set(const ggml_tensor * tensor, const void * data, const size_t offset, const size_t size, cudaStream_t stream) {
    const tiles_family * f = tiles_family_of(tensor);
    return f != nullptr && f->set(tensor, data, offset, size, stream);
}

bool ggml_cuda_tiles_get(const ggml_tensor * tensor, void * data, const size_t offset, const size_t size, cudaStream_t stream) {
    const tiles_family * f = tiles_family_of(tensor);
    return f != nullptr && f->get(tensor, data, offset, size, stream);
}

bool ggml_cuda_tiles_can_fuse_gate(const ggml_tensor * up, const ggml_tensor * gate, const int64_t ncols_dst) {
    const tiles_family * f = tiles_family_of(up);
    return f != nullptr && f->is(gate) && f->can_fuse_gate(up, gate, ncols_dst);
}

size_t ggml_cuda_tiles_nbytes(const ggml_tensor * tensor) {
    const tiles_family * f = tiles_family_of(tensor);
    GGML_ASSERT(f != nullptr);
    return f->nbytes(tensor);
}

char * ggml_cuda_tiles_unpack(const ggml_tensor * tensor, char * dst, cudaStream_t stream) {
    const tiles_family * f = tiles_family_of(tensor);
    GGML_ASSERT(f != nullptr);
    return f->unpack(tensor, dst, stream);
}

bool ggml_cuda_tiles_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    const tiles_family * f = tiles_family_of(src0);
    if (f == nullptr || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    // the tile kernels quantize src1 to q8_1
    const ggml_prec prec_src1 = dst->op == GGML_OP_MUL_MAT ? ggml_prec_get_src(dst, 1) : (fusion ? fusion->prec_src1 : GGML_PREC_UNDEFINED);
    if (prec_src1 == GGML_PREC_F32 || prec_src1 == GGML_PREC_BF16) {
        return false;
    }
    if (fusion && (fusion->shared_up || fusion->shared_gate || (fusion->gate && !f->is(fusion->gate)))) {
        return false;
    }
    if (!f->can_run(src0, src1, fusion)) {
        return false;
    }
    f->mul_mat(ctx, src0, src1, dst, fusion);
    return true;
}
