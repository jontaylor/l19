// An exact full-range search and a packed DP4A specialisation for the
// first two gains. Each block traces whole independent 2048-value pages.
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
using B = unsigned char;
using U = unsigned;
constexpr int P = 8640, S = 8192, INF = 1000000000;
#define CHECK(call)                                                                                \
  do {                                                                                             \
    cudaError_t rc = (call);                                                                       \
    if (rc != cudaSuccess) {                                                                       \
      fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(rc));                   \
      return int(rc);                                                                              \
    }                                                                                              \
  } while (0)
__device__ __forceinline__ int warp_min(unsigned mask, int value) {
#if __CUDA_ARCH__ >= 800
  return __reduce_min_sync(mask, value);
#else
  for (int stride = 16; stride; stride >>= 1)
    value = min(value, __shfl_xor_sync(mask, value, stride));
  return value;
#endif
}
__device__ int loss(short2 x, short2 y) {
  // Path-independent x^2 removed. |x|<=12288 |y|<=768.
  return y.x * (y.x - 2 * x.x) + y.y * (y.y - 2 * x.y);
}
__global__ void expand(const B *lut, short2 *tab, int gain) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  U z = s * 0x9e3779b9u, i = (z >> 16 & 1023) * 2;
  tab[s] =
      make_short2(lut[i] * ((z & 32768) ? -gain : gain), lut[i + 1] * ((z >> 31) ? -gain : gain));
}
// Every suffix reachable in 3 ticks. Spread <= 6*39M, sentinel never beats
// any reachable path. Normalize at every tick. First minimum wins all ties.
__global__ void exact(const short2 *x, const short2 *tab, B *back, B *digits, short2 *y) {
  constexpr int T = 512;
  __shared__ int a[S], red[16], shift;
  int i = threadIdx.x, p = blockIdx.x;
  back += size_t(p) * 1024 * S;
  for (int k = i; k < S; k += T)
    a[k] = k ? INF : 0;
  __syncthreads();
  for (int t = 0; t < 1024; t++) {
    short2 v = x[p * 1024 + t];
    int out[S / T], local = INF;
#pragma unroll
    for (int j = 0; j < S / T; j++) {
      int k = j * T + i, best = INF, tag = 0;
#pragma unroll 8
      for (int h = 0; h < 64; h++) {
        int val = a[h * 128 + k / 64] + loss(v, tab[h * S + k]);
        if (val < best) {
          best = val;
          tag = h;
        }
      }
      out[j] = best;
      local = min(local, best);
      back[t * S + k] = tag;
    }
    int w = warp_min(~0u, local);
    if (!(i % 32))
      red[i / 32] = w;
    __syncthreads();
    if (i < 32) {
      int m = warp_min(~0u, i < 16 ? red[i] : INF);
      if (!i)
        shift = m;
    }
    __syncthreads();
    for (int j = 0; j < S / T; j++)
      a[i + j * T] = min(INF, out[j] - shift);
    __syncthreads();
  }
  int k = S;
  for (int j = i; j < S; j += T)
    if (!a[j])
      k = min(k, j);
  int w = warp_min(~0u, k);
  if (!(i % 32))
    red[i / 32] = w;
  __syncthreads();
  if (!i) {
    int s = S;
    for (int j = 0; j < 16; j++)
      s = min(s, red[j]);
    for (int t = 1023; t >= 0; t--) {
      int state = s + S * back[t * S + s], idx = p * 1024 + t;
      digits[2 * idx] = (state >> 3) & 7;
      digits[2 * idx + 1] = state & 7;
      y[idx] = tab[state];
      s = state >> 6;
    }
  }
}
__device__ __forceinline__ int bytes4(int x, int y, int z, int w) {
  return int(U(x & 255) | (U(y & 255) << 8) | (U(z & 255) << 16) | (U(w & 255) << 24));
}
__device__ __forceinline__ int low(int v) { return v >= -128 && v <= 127 ? v : (v & 127); }
__device__ __forceinline__ int stateOf(int i, int j) {
  int g = i >> 2;
  return g * 64 + (i & 3) + 4 * ((j + g) & 15);
}
__device__ __forceinline__ int posOf(int k) {
  int g = k >> 6;
  return (((k >> 2) - g) & 15) * 512 + g * 4 + (k & 3);
}
template <bool C> __device__ __forceinline__ int loadcost(int *a, int z, int k) {
  if constexpr (C)
    return (unsigned(a[(z >> 1) * S + k]) >> (16 * (z & 1))) & 65535;
  else
    return a[z * S + k];
}
__global__ void divideFour(short2 *x, int n) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < n) {
    short2 v = x[j];
    x[j] = make_short2(v.x / 4, v.y / 4);
  }
}
__global__ void WAffine(const short2 *table, int *out, int gain) {
  int i = blockIdx.x * 256 + threadIdx.x;
  short2 a = table[(i & ~8191) + stateOf(i & 511, (i >> 9) & 15)];
  int x = a.x / gain, y = a.y / gain,
      b = (x * x + y * y - 576) * (gain / 8) + (gain == 8 ? 4032 : 3456);
  int hi = b / 127, lo = b % 127;
  if (lo < 0) {
    lo += 127;
    --hi;
  }
  out[i] = bytes4(-x, -y, lo, hi);
}
template <int K, bool C, bool R, bool Sparse, bool Narrow, bool Init>
__device__ __noinline__ void quarter_step(int t, int *a, int *red, int *shift, const short2 *x,
                                          const int *coeff, B *back) {
  static_assert(!C || ((K == 5 || K == 6) && !Sparse));
  int i = threadIdx.x, lo[K], hi[K], best[K][16], local[K], sub[K];
  bool norm = Init || t == 1023 || ((t - 2) & 7) == 0;
#pragma unroll
  for (int z = 0; z < K; z++) {
    short2 v = x[z * 1024 + t];
    int l = low(v.x), r = low(v.y);
    lo[z] = bytes4(l, r, 1, 127);
    hi[z] = bytes4((v.x - l) / 128, (v.y - r) / 128, 0, 0);
    local[z] = INT_MAX;
    sub[z] = 0;
#pragma unroll
    for (int j = 0; j < 16; j++)
      best[z][j] = INT_MAX;
  }
  constexpr int G = R ? 16 : 1;
  int H = Init ? (t == 2 ? 32 : 1) : 64;
#pragma unroll
  for (int b = 0; b < 16; b += G) {
    int parent = R ? i / 4 : (i + b * 512) / 64;
    if (Init && t < 2 && parent >= (t ? 64 : 1))
      continue;
#pragma unroll 1
    for (int h = 0; h < H; h++) {
      int prev[K];
#pragma unroll
      for (int z = 0; z < K; z++)
        prev[z] = loadcost<C>(a, z, h * 128 + parent);
#pragma unroll
      for (int j = b; j < b + G; j++) {
        int c = coeff[h * S + j * 512 + i];
#pragma unroll
        for (int z = 0; z < K; z++) {
          int score = __dp4a(lo[z], c, prev[z]);
          if constexpr (!Narrow)
            score += 128 * __dp4a(hi[z], c, 0);
          best[z][j] = min(best[z][j], score * 64 + h);
        }
      }
    }
  }
#pragma unroll
  for (int z = 0; z < K; z++) {
#pragma unroll
    for (int j = 0; j < 16; j++) {
      int key = best[z][j];
      if (norm)
        local[z] = min(local[z], key);
      back[(z * 1024 + t) * S + j * 512 + i] = key & 63;
    }
  }
  if (norm) {
#pragma unroll
    for (int z = 0; z < K; z++) {
      int w = warp_min(~0u, local[z]);
      if (!(i & 31))
        red[z * 16 + i / 32] = w;
    }
    __syncthreads();
    if (i < 32) {
#pragma unroll
      for (int z = 0; z < K; z++) {
        int w = warp_min(~0u, i < 16 ? red[z * 16 + i] : INT_MAX);
        if (!i)
          shift[z] = w >> 6;
      }
    }
    __syncthreads();
#pragma unroll
    for (int z = 0; z < K; z++)
      sub[z] = shift[z];
  } else {
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < 16; j++) {
    int k = R ? stateOf(i, j) : i + j * 512;
#pragma unroll
    for (int z = 0; z < K; z += (C ? 2 : 1)) {
      int value = (best[z][j] >> 6) - sub[z];
      if constexpr (C) {
        int other = 0;
        if (z + 1 < K)
          other = (best[z + 1][j] >> 6) - sub[z + 1];
        if (Init && best[z][j] == INT_MAX)
          value = other = 0;
        if ((unsigned(value) | unsigned(other)) > 65535u)
          asm volatile("trap;");
        a[(z >> 1) * S + k] = unsigned(value) | (unsigned(other) << 16);
      } else
        a[z * S + k] = value;
    }
  }
  __syncthreads();
}
template <int K, bool C, bool R, bool Sparse>
__global__ __launch_bounds__(512, 1) void quarter(const short2 *x, const short2 *tab,
                                                  const int *coeff, B *back, B *d, short2 *y) {
  extern __shared__ int a[];
  __shared__ int red[16 * K], shift[K];
  int p = blockIdx.x * K, i = threadIdx.x;
  x += p * 1024;
  back += size_t(p) * 1024 * S;
  if (i < (C ? (K + 1) / 2 : K))
    a[i * S] = 0;
  __syncthreads();
#pragma unroll 1
  for (int t = 0; t < 3; t++)
    quarter_step<K, C, R, Sparse, false, true>(t, a, red, shift, x, coeff, back);
#pragma unroll 1
  for (int t = 3; t < 1024; t++) {
    quarter_step<K, C, R, Sparse, true, false>(t, a, red, shift, x, coeff, back);
  }
  int zero[K];
#pragma unroll
  for (int z = 0; z < K; z++) {
    int k = S;
    for (int j = i; j < S; j += 512)
      if (!loadcost<C>(a, z, j))
        k = min(k, j);
    zero[z] = warp_min(~0u, k);
  }
  __syncthreads();
#pragma unroll
  for (int z = 0; z < K; z++)
    if (!(i & 31))
      red[16 * z + i / 32] = zero[z];
  __syncthreads();
  if (i < K) {
    int s = S;
    for (int j = 0; j < 16; j++)
      s = min(s, red[16 * i + j]);
    for (int t = 1023; t >= 0; t--) {
      int q = s + S * back[(i * 1024 + t) * S + (R ? posOf(s) : s)], idx = (p + i) * 1024 + t;
      d[2 * idx] = (q >> 3) & 7;
      d[2 * idx + 1] = q & 7;
      y[idx] = tab[q];
      s = q >> 6;
    }
  }
}
// Trace storage costs 8 MiB per page. Bound it to the active wave.
// The caller groups eligible pages, leaves all other pages in original
// integer units, and reverses the gather after the fits.
template <typename T> struct Buffer {
  T *p = nullptr;
  ~Buffer() {
    if (p)
      cudaFree(p);
  }
  cudaError_t alloc(size_t n) { return cudaMalloc(&p, n * sizeof(T)); }
};
template <int K>
int batch(const short *input, int n, int m, B *codes, short *values, const B *book, int wave) {
  Buffer<short2> x, y, table;
  Buffer<B> d, lut, trace;
  Buffer<int> weights;
  CHECK(x.alloc(wave * 1024));
  CHECK(y.alloc(wave * 1024));
  CHECK(d.alloc(wave * 2048));
  CHECK(table.alloc(524288));
  CHECK(lut.alloc(2048));
  CHECK(trace.alloc(size_t(wave) * 1024 * S));
  CHECK(cudaMemcpy(lut.p, book, 2048, cudaMemcpyHostToDevice));
  expand<<<2048, 256>>>(lut.p, table.p, 8 << m);
  if constexpr (K > 1) {
    CHECK(weights.alloc(524288));
    WAffine<<<2048, 256>>>(table.p, weights.p, 8 << m);
    CHECK(cudaFuncSetAttribute(quarter<K, true, true, false>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
  }
  for (int start = 0; start < n; start += wave) {
    int size = std::min(wave, n - start);
    CHECK(cudaMemcpy(x.p, input + start * 2048, size * 4096, cudaMemcpyHostToDevice));
    if constexpr (K > 1) {
      divideFour<<<4 * size, 256>>>(x.p, size * 1024);
      quarter<K, true, true, false>
          <<<size / K, 512, 98304>>>(x.p, table.p, weights.p, trace.p, d.p, y.p);
    } else {
      exact<<<size, 512>>>(x.p, table.p, trace.p, d.p, y.p);
    }
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(codes + start * 2048, d.p, size * 2048, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(values + start * 2048, y.p, size * 4096, cudaMemcpyDeviceToHost));
  }
  return 0;
}
extern "C" int solve(const short *input, int n, int m, B *codes, short *values, const B *book) {
  if (n < 1 || n > P || m < 0 || m > 2)
    return -1;
  bool compact = m < 2;
  for (int j = 0; j < n * 2048; j++) {
    int v = input[j];
    if (v < -12288 || v > 12288)
      return -2;
    compact &= (v & 3) == 0 && v >= -384 && v <= 384;
  }
  int dev;
  cudaDeviceProp props{};
  CHECK(cudaGetDevice(&dev));
  CHECK(cudaGetDeviceProperties(&props, dev));
  size_t free, total;
  CHECK(cudaMemGetInfo(&free, &total));
  int max_pages = int(std::min<size_t>(free / (12 << 20), 408));
  if (max_pages < 1)
    return -3;
  if (compact && props.sharedMemPerBlockOptin >= 98304 + 6 * 17 * 4) {
    int k = props.major >= 12 ? 5 : 6;
    int blocks = std::min(props.multiProcessorCount, max_pages / k);
    if (n % k == 0 && blocks > 0) {
      if (k == 5)
        return batch<5>(input, n, m, codes, values, book, blocks * 5);
      return batch<6>(input, n, m, codes, values, book, blocks * 6);
    }
  }
  return batch<1>(input, n, m, codes, values, book,
                  std::min(2 * props.multiProcessorCount, max_pages));
}
