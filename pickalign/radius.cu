#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

using Key = unsigned long long;
constexpr Key EMPTY = ~Key(0);
constexpr long long OFFSET = 1LL << 20;

__device__ Key cell_key(long long x, long long y, long long z) {
    return (Key(x + OFFSET) << 42) | (Key(y + OFFSET) << 21) | Key(z + OFFSET);
}

__device__ Key hash_key(Key k) {
    k ^= k >> 30;
    k *= 0xbf58476d1ce4e5b9ULL;
    k ^= k >> 27;
    k *= 0x94d049bb133111ebULL;
    return k ^ (k >> 31);
}

__global__ void build_table(const Key* sorted, int count, Key* keys, int* starts, int* ends, int mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || (i > 0 && sorted[i-1] == sorted[i])) return;
    Key k = sorted[i];
    int low = i + 1, high = count;
    while (low < high) {
        int mid = low + (high-low)/2;
        if (sorted[mid] == k) low = mid+1;
        else high = mid;
    }
    int slot = hash_key(k) & mask;
    while (atomicCAS(keys + slot, EMPTY, k) != EMPTY) slot = (slot + 1) & mask;
    starts[slot] = i;
    ends[slot] = low;
}

__global__ void query_table(const double* target, const Key* keys, const int* starts, const int* ends,
                            int mask, const double* source, int count, double cell, double radius, double* result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const double x = source[3*i], y = source[3*i+1], z = source[3*i+2];
    const long long ix = (long long)floor(x/cell), iy = (long long)floor(y/cell), iz = (long long)floor(z/cell);
    double best = radius*radius;
    for (int dx=-1; dx<=1; ++dx) for (int dy=-1; dy<=1; ++dy) for (int dz=-1; dz<=1; ++dz) {
        Key k = cell_key(ix+dx, iy+dy, iz+dz);
        int slot = hash_key(k) & mask;
        while (keys[slot] != EMPTY && keys[slot] != k) slot = (slot + 1) & mask;
        if (keys[slot] == EMPTY) continue;
        for (int j=starts[slot]; j<ends[slot]; ++j) {
            const double a=x-target[j*3], b=y-target[j*3+1], c=z-target[j*3+2];
            const double d=a*a+b*b+c*c;
            if (d<best) best=d;
        }
    }
    result[i] = sqrt(best);
}

extern "C" int build_hash(const Key* sorted, int count, Key* keys, int* starts, int* ends, int slots, void* stream) {
    if (count) build_table<<<(count+255)/256,256,0,(cudaStream_t)stream>>>(sorted,count,keys,starts,ends,slots-1);
    return int(cudaGetLastError());
}

extern "C" int query_hash(const double* target, const Key* keys, const int* starts, const int* ends,
                          int slots, const double* source, int count, double cell, double radius, double* result, void* stream) {
    if (count) query_table<<<(count+255)/256,256,0,(cudaStream_t)stream>>>(target,keys,starts,ends,slots-1,source,count,cell,radius,result);
    return int(cudaGetLastError());
}
