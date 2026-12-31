// Accumulate the per-camera coefficient VJP into the GradAcc buffer.
#include "sh_color.cu"

namespace {

template<int Degree, int Capacity>
__global__ void sh_accumulate(Buffers buffers, int rows, int cameras) {
    constexpr int width = (Capacity - 1) * 3;
    constexpr int active = ((Degree + 1) * (Degree + 1) - 1) * 3;
    __shared__ float deltas[threads / warp][warp * (active ? active : 1)];
    const int lane = threadIdx.x % warp;
    const int row = blockIdx.x * threads + threadIdx.x;
    const int first = row - lane;
    if (first >= rows) return;

    bool contributes = false;
    if (row < rows)
        for (int camera = 0; camera < cameras; ++camera)
            contributes |= buffers.gate[camera * rows + row] != 0;
    float *tile = deltas[threadIdx.x / warp];
    if (row < rows) {
        float *dc = buffers.dc ? buffers.dc + int64_t(row) * 3 : nullptr;
        float *rest = Degree > 0 && contributes ? tile + lane * active : nullptr;
        // Reduce the views of the current batch first, as in the stock VJP.
        evaluate_views<Degree, true>(buffers, row, rows, cameras, 1 + active / 3, dc, rest);
    }
    if constexpr (Degree > 0) {
        const unsigned participating = __ballot_sync(0xffffffffu, contributes);
        if (!participating) return;
        __syncwarp();
        #pragma unroll
        for (int index = lane; index < warp * active; index += warp) {
            const int relative = index / active;
            if ((participating >> relative) & 1u) {
                const int64_t offset = int64_t(first + relative) * width + index % active;
                buffers.rest[offset] = __fadd_rn(buffers.rest[offset], tile[index]);
            }
        }
    }
}

template<int Capacity>
int launch_accumulate(Buffers buffers, int rows, int degree, int cameras, cudaStream_t stream) {
    const int blocks = (rows - 1) / threads + 1;
    switch (degree) {
        case 0:
            sh_accumulate<0, Capacity><<<blocks, threads, 0, stream>>>(buffers, rows, cameras);
            break;
        case 1:
            if constexpr (Capacity >= 4)
                sh_accumulate<1, Capacity><<<blocks, threads, 0, stream>>>(buffers, rows, cameras);
            break;
        case 2:
            if constexpr (Capacity >= 9)
                sh_accumulate<2, Capacity><<<blocks, threads, 0, stream>>>(buffers, rows, cameras);
            break;
        case 3:
            if constexpr (Capacity >= 16)
                sh_accumulate<3, Capacity><<<blocks, threads, 0, stream>>>(buffers, rows, cameras);
            break;
        case 4:
            if constexpr (Capacity >= 25)
                sh_accumulate<4, Capacity><<<blocks, threads, 0, stream>>>(buffers, rows, cameras);
            break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
}

extern "C" int add_sh_rest(void **p, int rows, int degree, int capacity, int cameras, cudaStream_t stream) {
    if (!rows) return cudaSuccess;
    if (capacity < (degree + 1) * (degree + 1)) return cudaErrorInvalidValue;
    Buffers buffers{(const float3 *)p[0], (float *)p[1], (float *)p[2], nullptr, (float *)p[3], (uint8_t *)p[4]};
    switch (capacity) {
        case 4: return launch_accumulate<4>(buffers, rows, degree, cameras, stream);
        case 9: return launch_accumulate<9>(buffers, rows, degree, cameras, stream);
        case 16: return launch_accumulate<16>(buffers, rows, degree, cameras, stream);
        case 25: return launch_accumulate<25>(buffers, rows, degree, cameras, stream);
        default: return cudaErrorInvalidValue;
    }
}
