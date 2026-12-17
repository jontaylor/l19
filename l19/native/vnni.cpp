#include <algorithm>
#include <cstdint>
#include <immintrin.h>
#include <omp.h>
#include <vector>
using namespace std;
using I = int64_t;
using B = uint8_t;
#include "offset.hpp"
template <int W, int shift>
int run(int pages, int L, int N, const int *x, const int *tab, const int16_t *tiles, B *path,
        int *y, I *score) {
  constexpr int M = 8192, interval = shift == 2 ? 4 : 8;
  int bad = 0;
#pragma omp parallel reduction(+ : bad) num_threads(min((pages + W - 1) / W, omp_get_max_threads()))
  {
    bad += omp_get_num_threads() != min((pages + W - 1) / W, omp_get_max_threads());
    vector<int> a(W * M), b(W * M);
    vector<B> back(static_cast<size_t>(W) * L / 2 * M);
#pragma omp for schedule(static)
    for (int p = 0; p < pages; p += W) {
      int count = min(W, pages - p);
      fill(a.begin(), a.end(), 1 << 30);
      I offset[W] = {}, residue[W] = {};
      for (int z = 0; z < W; z++)
        a[z * M] = 0;
      for (int t = 0; t < L / 2; t++) {
        __m512i src[W];
        int rem[W];
        for (int z = 0; z < W; z++) {
          int j = (p + min(z, count - 1)) * L + 2 * t;
          rem[z] = lower(x[j], x[j + 1], shift);
          residue[z] += rem[z];
          int u = x[j], v = x[j + 1];
          int lo = shift == 1 ? u + v : 2 * u, hi = shift == 1 ? u - v : 2 * v;
          src[z] = _mm512_set1_epi32(int(uint16_t(lo)) | (uint32_t(hi) << 16));
        }
        for (int k = 0; k < M; k += 64) {
          __m512i best[W][4];
          for (auto &v : best)
            for (auto &q : v)
              q = _mm512_set1_epi32(INT32_MAX);
          for (int h = 0; h < 64; h++) {
            __m512i base[W];
            for (int z = 0; z < W; z++)
              base[z] = _mm512_set1_epi32(a[z * M + h * 128 + k / 64] + h - (rem[z] << shift));
#pragma GCC unroll 4
            for (int r = 0; r < 4; r++) {
              auto row = _mm512_loadu_si512(tiles + 2 * (k * 64 + h * 64) + 32 * r);
#pragma GCC unroll 3
              for (int z = 0; z < W; z++) {
                auto d = _mm512_sub_epi16(src[z], row);
#if DOT
                auto v = _mm512_dpwssd_epi32(base[z], d, d);
#else
                auto v = _mm512_add_epi32(base[z], _mm512_madd_epi16(d, d));
#endif
                best[z][r] = _mm512_min_epi32(best[z][r], v);
              }
            }
          }
          for (int z = 0; z < W; z++)
            for (int r = 0; r < 4; r++)
              _mm512_storeu_si512(b.data() + z * M + k + r * 16, best[z][r]);
        }
        for (int z = 0; z < W; z++) {
          auto row = b.data() + z * M;
          int sub = ((t + 1) % interval) ? 0 : (*min_element(row, row + M) & ~63);
          offset[z] += sub;
          auto dest = back.data() + (t * W + z) * M;
#pragma omp simd
          for (int k = 0; k < M; k++) {
            dest[k] = row[k] & 63;
            a[z * M + k] = (row[k] & ~63) - sub;
          }
        }
      }
      for (int z = 0; z < count; z++) {
        auto row = a.data() + z * M;
        int s = min_element(row, row + M) - row;
        score[p + z] = ((offset[z] + row[s]) >> shift) + residue[z];
        for (int t = L / 2 - 1; t >= 0; t--) {
          int v = s + M * back[(t * W + z) * M + s], j = (p + z) * L + 2 * t;
          path[j] = (v >> 3) & 7;
          path[j + 1] = v & 7;
          y[j] = tab[2 * v];
          y[j + 1] = tab[2 * v + 1];
          s = v >> 6;
        }
        bad += s != 0;
      }
    }
  }
  return bad;
}
extern "C" int cpu(int dual, int threads, int pages, int L, int N, const int *x, const int *tab,
                   const int16_t *tiles, B *path, int *y, I *score) {
  if (threads < 1 || threads > 6 || pages < 1 || pages > 768 || L < 2 || L > 2048 || L % 2 ||
      N != 524288)
    return -1;
  omp_set_num_threads(threads);
  bool odd = false;
  for (int i = 0; i < pages * L; i++) {
    if (x[i] < -LIMIT || x[i] > LIMIT)
      return -2;
    odd |= (x[i] & 1);
  }
  if (odd != dual)
    return -3;
  return (odd ? run<WIDTH, 2> : run<WIDTH, 1>)(pages, L, N, x, tab, tiles, path, y, score);
}
