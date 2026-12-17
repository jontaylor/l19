#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#ifndef LIMIT
#define LIMIT 12288
#endif
static_assert(LIMIT == 4096 || LIMIT == 12288);
// Inputs and outputs are in signed integer units. Subtract one common
// congruent lower bound, keeping predecessor tags independent of cost.
static inline int lower(int x, int y, int shift) {
  int u = std::max(0, std::abs(x) - 768), v = std::max(0, std::abs(y) - 768);
  int floor = u * u + v * v;
  return floor + ((x * x + y * y - floor) & ((64 >> shift) - 1));
}
constexpr int64_t D = 4LL * 2 * 4 * 12288 * 768;
static_assert(3 * D < (1LL << 30) && (1LL << 30) + 3 * D + 63 < INT32_MAX);
static_assert(7 * D + 63 < INT32_MAX && 11 * (D / 2) + 63 < INT32_MAX);
static_assert(2 * (12288 + 768) < 32768 && 8LL * (12288 + 768) * (12288 + 768) < INT32_MAX);
