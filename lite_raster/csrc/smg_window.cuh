#pragma once

// One thread owns one dense persistent Gaussian row. Match the existing
// Triton accumulator's FP32/FP64 rounding and its camera iteration order.
struct Window {
    float magnitude, views;
    double values[9];
    int64_t samples;

    __device__ Window(const lite_raster::ProjectionWindow &a, int i) {
        magnitude = a.magnitude[i];
        views = a.views[i];
        samples = a.samples[i];
        #pragma unroll
        for (int k = 0; k < 3; ++k) values[k] = a.first[int64_t(i) * 3 + k];
        #pragma unroll
        for (int k = 0; k < 6; ++k) values[k + 3] = a.second[int64_t(i) * 6 + k];
    }

    static __device__ __forceinline__ float mul(float left, float right) {
        float value;
        asm("mul.rn.f32 %0,%1,%2;" : "=f"(value) : "f"(left), "f"(right));
        return value;
    }
    static __device__ __forceinline__ float add(float left, float right) {
        float value;
        asm("add.rn.f32 %0,%1,%2;" : "=f"(value) : "f"(left), "f"(right));
        return value;
    }
    static __device__ __forceinline__ float root(float value) {
        float out;
        asm("sqrt.rn.f32 %0,%1;" : "=f"(out) : "f"(value));
        return out;
    }

    __device__ __forceinline__ void accumulate(const lite_raster::ProjectionWindow &a, int64_t row,
                                                const float (&world)[10]) {
        const auto v = a.absolute[row];
        const float x = mul(mul(v.x, float(a.loss_inverse)), a.scale[0]);
        const float y = mul(mul(v.y, float(a.loss_inverse)), a.scale[1]);
        magnitude = add(magnitude, root(add(mul(x, x), mul(y, y))));
        views = add(views, 1.f);
        // The allowed scale is a power of two and any finite FP32 value
        // remains finite after conversion and scaling to FP64.
        bool finite = true;
        #pragma unroll
        for (int k = 0; k < 9; ++k)
            finite &= (__float_as_uint(world[k]) & 0x7fffffffu) < 0x7f800000u;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            const double scale = k < 3 ? a.loss_inverse : a.moment_inverse;
            values[k] = __dadd_rn(values[k], finite ? __dmul_rn(double(world[k]), scale) : 0.);
        }
        if (finite)
            samples += int64_t(world[9]);
    }

    __device__ void store(const lite_raster::ProjectionWindow &a, int i) const {
        a.magnitude[i] = magnitude;
        a.views[i] = views;
        a.samples[i] = samples;
        #pragma unroll
        for (int k = 0; k < 3; ++k) a.first[int64_t(i) * 3 + k] = values[k];
        #pragma unroll
        for (int k = 0; k < 6; ++k) a.second[int64_t(i) * 6 + k] = values[k + 3];
    }
};
