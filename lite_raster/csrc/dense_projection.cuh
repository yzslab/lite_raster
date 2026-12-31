// Match the separate FP32 activations for the full-gradient single-camera renderer.
extern "C" __device__ float __nv_expf(float);

namespace {
__device__ __forceinline__ Q normalize_dense_rotation(Q raw, float &length) {
    const float xy = __fadd_rn(__fmul_rn(raw.x, raw.x), __fmul_rn(raw.y, raw.y));
    const float zw = __fadd_rn(__fmul_rn(raw.z, raw.z), __fmul_rn(raw.w, raw.w));
    length = __fsqrt_rn(__fadd_rn(xy, zw));
    const float norm = length < 1e-12f ? 1e-12f : length;
    return Q(__fdiv_rn(raw.x, norm), __fdiv_rn(raw.y, norm),
             __fdiv_rn(raw.z, norm), __fdiv_rn(raw.w, norm));
}

__device__ __forceinline__ bool regular_direction(V d) {
    // Squaring this finite range neither underflows nor overflows as a vector
    // norm. The stock SH basis is then finite whenever its screen grad is 0.
    const float m = fmaxf(fmaxf(fabsf(d.x), fabsf(d.y)), fabsf(d.z));
    return isfinite(d.x) && isfinite(d.y) && isfinite(d.z)
           && m >= 0x1p-50f && m <= 0x1p50f;
}


__device__ __forceinline__ Activated dense_values(const lite_raster::ProjectionArgs &a, const float *logits, int i) {
    const int64_t offset = int64_t(i) * 3;
    const V s = glm::make_vec3(a.scale + offset);
    float length;
    const Q rotation = normalize_dense_rotation(glm::make_vec4(a.quat + int64_t(i) * 4), length);
    return {glm::make_vec3(a.mean + offset), V(__nv_expf(s.x), __nv_expf(s.y), __nv_expf(s.z)), rotation,
            __fdiv_rn(1.f, __fadd_rn(1.f, __nv_expf(-logits[i]))), length};
}

template<bool Count>
__global__ void dense_project(lite_raster::ProjectionArgs a, const float* logits, float* scales, float* opacity) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    const auto active = dense_values(a, logits, i);
    put3(scales + 3 * i, active.scale);
    lite_raster::ProjectionStep step{};
    step.opacity = opacity;
    V gm(0.f), gs(0.f);
    Q gq(0.f);
    project_view<0, false, false, Count>(a, step, i, gm, gs, gq, 0.f, &active);
}

__global__ void dense_adjoint(lite_raster::ProjectionArgs a, const float *logits, const float *shaped_opacity_grad,
                              const float *extra_scale_grad, float *logit_grad) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    const auto active = dense_values(a, logits, i);
    V gm(0.f), gs(0.f);
    Q gq(0.f);
    project_view<0, true, false>(a, NoStep{}, i, gm, gs, gq, 0.f, &active);
    const int64_t offset = int64_t(i) * 3;
    if (a.gm) put3(a.gm + offset, gm);
    if (a.gs) {
        if (extra_scale_grad) gs += glm::make_vec3(extra_scale_grad + offset);
        for (int k = 0; k < 3; ++k)
            a.gs[offset + k] = __fmul_rn(gs[k], active.scale[k]);
    }
    if (a.gq) {
        const float norm = active.length < 1e-12f ? 1e-12f : active.length;
        Q result;
        for (int k = 0; k < 4; ++k) result[k] = __fdiv_rn(gq[k], norm);
        if (!(active.length < 1e-12f)) {
            float d[4];
            for (int k = 0; k < 4; ++k)
                d[k] = __fmul_rn(-gq[k], __fdiv_rn(active.quat[k], norm));
            const float total = __fadd_rn(__fadd_rn(d[0], d[1]), __fadd_rn(d[2], d[3]));
            for (int k = 0; k < 4; ++k)
                result[k] = __fadd_rn(result[k], __fmul_rn(active.quat[k], total));
        }
        for (int k = 0; k < 4; ++k) a.gq[int64_t(i) * 4 + k] = result[k];
    }
    if (logit_grad) {
        const float g = shaped_opacity_grad[i], alpha = active.alpha;
        logit_grad[i] = __fmul_rn(__fmul_rn(g, __fadd_rn(1.f, -alpha)), alpha);
    }
}
__global__ void dense_project_exact(lite_raster::ProjectionArgs a, const float* logits,
                                                    float* scales, float* opacity, bool* visible, bool* sh_visible) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    const int64_t base = int64_t(i) * 3;
    const V raw = glm::make_vec3(a.scale + base);
    const V s(__nv_expf(raw.x), __nv_expf(raw.y), __nv_expf(raw.z));
    const float logit = logits[i];
    const float alpha = __fdiv_rn(1.f, __fadd_rn(1.f, __nv_expf(-logit)));
    put3(scales + base, s);
    lite_raster::ProjectionStep step{};
    step.opacity = opacity;
    const V mean = glm::make_vec3(a.mean + base);
    const float *v = a.view;
    const M rotation(v[0],v[4],v[8], v[1],v[5],v[9], v[2],v[6],v[10]);
    // Identical GLM expression and bounds to project_view. A point outside
    // this depth interval never takes the stock covariance/ellipse branch.
    const V m = rotation * mean + V(v[3], v[7], v[11]);
    if (m.z >= .01f && m.z <= 1.e10f) {
        float length;
        const Q quat = normalize_dense_rotation(glm::make_vec4(a.quat + int64_t(i) * 4), length);
        const Activated active{mean, s, quat, alpha, length};
        V gm(0.f), gs(0.f);
        Q gq(0.f);
        project_view<0, false, false, true>(a, step, i, gm, gs, gq, 0.f, &active);
    } else {
        static_cast<int *>(a.out[Radius])[i] = 0;
        a.tile_counts[i] = 0;
        step.opacity[i] = alpha;
        put3(out3(a.out[Direction], i), V(0.f));
    }
    const bool positive = static_cast<int *>(a.out[Radius])[i] > 0;
    const bool evaluates = positive && (a.tile_counts[i] > 0
                           || !regular_direction(glm::make_vec3(out3(a.out[Direction], i))));
    visible[i] = positive;
    sh_visible[i] = evaluates;
}

__device__ __forceinline__ void put_gradient(float &dst, float value, unsigned add, unsigned bit) {
    if (add & bit) {
        // Match the existing ATen FP32 accumulation, including subnormals.
        float sum;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(sum) : "f"(dst), "f"(value));
        dst = sum;
    } else {
        dst = value;
    }
}

__device__ __forceinline__ Q pullback_quaternion(Q gradient, Q quat, float length) {
    const float norm = length < 1e-12f ? 1e-12f : length;
    Q result;
    for (int k = 0; k < 4; ++k) result[k] = __fdiv_rn(gradient[k], norm);
    if (!(length < 1e-12f)) {
        float d[4];
        for (int k = 0; k < 4; ++k)
            d[k] = __fmul_rn(-gradient[k], __fdiv_rn(quat[k], norm));
        const float total = __fadd_rn(__fadd_rn(d[0], d[1]), __fadd_rn(d[2], d[3]));
        for (int k = 0; k < 4; ++k)
            result[k] = __fadd_rn(result[k], __fmul_rn(quat[k], total));
    }
    return result;
}

__device__ __forceinline__ void adjoint_exact_row(
        const lite_raster::ProjectionArgs &a, int i, const float *scale, const float *opacity,
        const float *d_opacity, float *d_logit, unsigned add) {
    const int64_t base = int64_t(i) * 3, qbase = int64_t(i) * 4;
    const V s = glm::make_vec3(scale + base);
    const Q raw = glm::make_vec4(a.quat + qbase);
    V gm(0.f), gs(0.f);
    Q gq(0.f), result_q(0.f);
    if (static_cast<const int *>(a.out[Radius])[i]) {
        float length;
        const Q quat = normalize_dense_rotation(raw, length);
        const Activated active{glm::make_vec3(a.mean + base), s, quat, opacity[i], length};
        project_view<0, true, false>(a, NoStep{}, i, gm, gs, gq, 0.f, &active);
        result_q = pullback_quaternion(gq, quat, length);
    } else if (!(isfinite(raw.x) && isfinite(raw.y) && isfinite(raw.z) && isfinite(raw.w))) {
        // Stock normalization VJP deliberately propagates invalid quaternions.
        // For a finite raw quaternion and zero upstream it is exactly +0.
        float length;
        const Q quat = normalize_dense_rotation(raw, length);
        result_q = pullback_quaternion(gq, quat, length);
    }
    for (int k = 0; k < 3; ++k) {
        put_gradient(a.gm[base + k], gm[k], add, 1);
        // Retain 0*scale even on rejected rows to match nonfinite behavior.
        put_gradient(a.gs[base + k], __fmul_rn(gs[k], s[k]), add, 2);
    }
    for (int k = 0; k < 4; ++k) put_gradient(a.gq[qbase + k], result_q[k], add, 4);
    const float alpha = opacity[i];
    const float g = __fmul_rn(__fmul_rn(d_opacity[i], __fadd_rn(1.f, -alpha)), alpha);
    put_gradient(d_logit[i], g, add, 8);
}

__global__ void dense_adjoint_exact(lite_raster::ProjectionArgs a, const float *scale, const float *opacity,
                            const float *d_opacity, float *d_logit, unsigned add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a.n) adjoint_exact_row(a, i, scale, opacity, d_opacity, d_logit, add);
}

}

extern "C" int projection_dense(const lite_raster::ProjectionArgs* args, const float* logits,
                                float* scales, float* opacity, bool* visible, bool* sh_visible, cudaStream_t stream) {
    if (!args->n) return cudaSuccess;
    const int blocks = (args->n - 1) / 128 + 1;
    if (visible)
        dense_project_exact<<<blocks, 128, 0, stream>>>(*args, logits, scales, opacity, visible, sh_visible);
    else
        dense_project<true><<<blocks, 128, 0, stream>>>(*args, logits, scales, opacity);
    return cudaGetLastError();
}

extern "C" int dense_projection_vjp(const lite_raster::ProjectionArgs *a, const float *logits,
                                      const float *d_opacity, const float *d_scale, float *d_logit,
                                      cudaStream_t stream) {
    if (!a->n) return cudaSuccess;
    const int blocks = (a->n - 1) / 128 + 1;
    dense_adjoint<<<blocks,128,0,stream>>>(*a, logits, d_opacity, d_scale, d_logit);
    return cudaGetLastError();
}

extern "C" int dense_projection_exact_vjp(const lite_raster::ProjectionArgs* a, const float* scale,
                                           const float* opacity, const float* d_opacity, float* d_logit,
                                           unsigned add, cudaStream_t stream) {
    if (!a->n) return cudaSuccess;
    const int blocks = (a->n - 1) / 128 + 1;
    dense_adjoint_exact<<<blocks, 128, 0, stream>>>(*a, scale, opacity, d_opacity, d_logit, add);
    return cudaGetLastError();
}
