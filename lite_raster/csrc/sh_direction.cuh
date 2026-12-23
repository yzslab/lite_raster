#pragma once

struct Dual {
    float value, x, y, z;
    __device__ Dual(float v=0, float dx=0, float dy=0, float dz=0): value(v), x(dx), y(dy), z(dz) {}
};
__device__ Dual operator+(Dual a, Dual b) {
    return {a.value+b.value,a.x+b.x,a.y+b.y,a.z+b.z};
}
__device__ Dual operator-(Dual a, Dual b) {
    return {a.value-b.value,a.x-b.x,a.y-b.y,a.z-b.z};
}
__device__ Dual operator-(Dual a) { return {-a.value,-a.x,-a.y,-a.z}; }
__device__ Dual operator*(Dual a, Dual b) {
    return {a.value*b.value,a.x*b.value+a.value*b.x,a.y*b.value+a.value*b.y,a.z*b.value+a.value*b.z};
}

template<int Degree>
__device__ float3 direction_grad(float3 direction, float3 g, const float *rest) {
    if constexpr (Degree==0) return {};
    const float norm2 = direction.x*direction.x+direction.y*direction.y+direction.z*direction.z;
    if (!(norm2>0.f)) return {};
    const float inv = rsqrtf(norm2);
    const float3 u = {direction.x*inv,direction.y*inv,direction.z*inv};
    Dual b[(Degree+1)*(Degree+1)];
    normalized_sh_basis<Degree>(Dual(u.x,1,0,0),Dual(u.y,0,1,0),Dual(u.z,0,0,1),b);
    float3 total{};
    #pragma unroll
    for (int k=1;k<(Degree+1)*(Degree+1);++k) {
        const float *c = rest+(k-1)*3;
        const float weight = (k<4?band1_scale:1.f)*(g.x*c[0]+g.y*c[1]+g.z*c[2]);
        total.x+=weight*b[k].x; total.y+=weight*b[k].y; total.z+=weight*b[k].z;
    }
    const float dot = total.x*u.x+total.y*u.y+total.z*u.z;
    return {(total.x-dot*u.x)*inv,(total.y-dot*u.y)*inv,(total.z-dot*u.z)*inv};
}
