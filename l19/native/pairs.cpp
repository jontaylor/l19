#include <algorithm>
#include <cstdint>
#include <omp.h>
#include <vector>
#ifdef USE_NEON
#include <arm_neon.h>
#endif
using namespace std;
using B = uint8_t;
using I = int64_t;
constexpr int M = 8192, W = 2, V = 16;
#include "offset.hpp"
static inline void step(const int *a, int *b, const int16_t *tiles, const int u[W], const int v[W],
                        const int rem[W]) {
  for (int k = 0; k < M; k += V) {
#ifdef USE_NEON
    int32x4_t best[W][4];
    for (auto &p : best)
      for (auto &r : p)
        r = vdupq_n_s32(INT32_MAX);
#else
    alignas(64) int best[W][V];
    for (auto &p : best)
      fill_n(p, V, INT32_MAX);
#endif
    for (int h = 0; h < 64; h++) {
      auto tile = tiles + (k * 64 + h * V) * 2;
#ifdef USE_NEON
      auto x0 = vld1q_s16(tile), y0 = vld1q_s16(tile + V);
      auto x1 = vld1q_s16(tile + 8), y1 = vld1q_s16(tile + V + 8);
#endif
#pragma GCC unroll 2
      for (int z = 0; z < W; z++) {
        int base = a[z * M + h * 128 + k / 64] + h - 4 * rem[z];
#ifdef USE_NEON
        auto U = vdupq_n_s16(u[z]), D = vdupq_n_s16(v[z]);
        auto sum = vdupq_n_s32(base);
        auto block = [&](int16x8_t x, int16x8_t y, int r) {
          auto dx = vsubq_s16(U, x), dy = vsubq_s16(D, y);
          auto lo = vmlal_s16(sum, vget_low_s16(dx), vget_low_s16(dx));
          auto hi = vmlal_high_s16(sum, dx, dx);
          lo = vmlal_s16(lo, vget_low_s16(dy), vget_low_s16(dy));
          hi = vmlal_high_s16(hi, dy, dy);
          best[z][r] = vminq_s32(best[z][r], lo);
          best[z][r + 1] = vminq_s32(best[z][r + 1], hi);
        };
        block(x0, y0, 0);
        block(x1, y1, 2);
#else
#pragma omp simd
        for (int i = 0; i < V; i++) {
          int dx = u[z] - tile[i], dy = v[z] - tile[V + i];
          best[z][i] = min(best[z][i], base + dx * dx + dy * dy);
        }
#endif
      }
    }
    for (int z = 0; z < W; z++) {
#ifdef USE_NEON
      for (int j = 0; j < 4; j++)
        vst1q_s32(b + z * M + k + 4 * j, best[z][j]);
#else
      copy_n(best[z], V, b + z * M + k);
#endif
    }
  }
}
extern "C" int backend() {
#ifdef USE_NEON
  return 121401;
#else
  return 121400;
#endif
}
extern "C" int pairs(int threads, int pages, int L, const int *x, const int *tab,
                     const int16_t *tiles, B *path, int *y, I *score) {
  if (threads < 1 || threads > 6 || pages < 1 || pages > 768 || L < 2 || L > 2048 || L % 2)
    return -1;
  for (int i = 0; i < pages * L; i++)
    if (x[i] < -LIMIT || x[i] > LIMIT)
      return -2;
  int bad = 0;
#pragma omp parallel reduction(+ : bad) num_threads(min((pages + 1) / 2, threads))
  {
    bad += omp_get_num_threads() != min((pages + 1) / 2, threads);
    vector<int> a(W * M), b(W * M);
    vector<B> back(size_t(W) * L / 2 * M);
#pragma omp for schedule(static)
    for (int p = 0; p < pages; p += W) {
      int count = min(W, pages - p);
      fill(a.begin(), a.end(), 1 << 30);
      I offset[W] = {}, residue[W] = {};
      for (int z = 0; z < W; z++)
        a[z * M] = 0;
      for (int t = 0; t < L / 2; t++) {
        int u[W], v[W], rem[W];
        for (int z = 0; z < W; z++) {
          int j = (p + min(z, count - 1)) * L + 2 * t;
          rem[z] = lower(x[j], x[j + 1], 2);
          residue[z] += rem[z];
          u[z] = 2 * x[j];
          v[z] = 2 * x[j + 1];
        }
        step(a.data(), b.data(), tiles, u, v, rem);
        for (int z = 0; z < W; z++) {
          auto row = b.data() + z * M;
          int sub = (t + 1) % 4 ? 0 : (*min_element(row, row + M) & ~63);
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
        score[p + z] = ((offset[z] + row[s]) >> 2) + residue[z];
        for (int t = L / 2 - 1; t >= 0; t--) {
          int q = s + M * back[(t * W + z) * M + s], j = (p + z) * L + 2 * t;
          path[j] = (q >> 3) & 7;
          path[j + 1] = q & 7;
          y[j] = tab[2 * q];
          y[j + 1] = tab[2 * q + 1];
          s = q >> 6;
        }
        bad += s != 0;
      }
    }
  }
  return bad;
}
