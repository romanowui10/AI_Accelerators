#include "softmax.h"
#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <omp.h>

static void simd_row(const float* x, float* y, int N) {
    __m256 vmax = _mm256_set1_ps(x[0]);
    int j = 0;
    for (; j + 8 <= N; j += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(x+j));
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, vmax);
    float maximum = x[0];
    for (float v : lanes) maximum = std::max(maximum, v);
    for (; j < N; ++j) maximum = std::max(maximum, x[j]);

    // AVX2 has no native exponential; use scalar expf via std::exp(float).
    // Subtraction, sum reduction and normalization use explicit AVX2.
    const __m256 vm = _mm256_set1_ps(maximum);
    __m256 vsum = _mm256_setzero_ps();
    j = 0;
    for (; j + 8 <= N; j += 8) {
        _mm256_store_ps(lanes, _mm256_sub_ps(_mm256_loadu_ps(x+j), vm));
        for (float& v : lanes) v = std::exp(v);
        const __m256 e = _mm256_load_ps(lanes);
        _mm256_storeu_ps(y+j, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    _mm256_store_ps(lanes, vsum);
    float sum = 0.0f;
    for (float v : lanes) sum += v;
    for (; j < N; ++j) { y[j] = std::exp(x[j]-maximum); sum += y[j]; }
    const __m256 divisor = _mm256_set1_ps(sum);
    j = 0;
    for (; j + 8 <= N; j += 8) _mm256_storeu_ps(y+j, _mm256_div_ps(_mm256_loadu_ps(y+j), divisor));
    for (; j < N; ++j) y[j] /= sum;
}
void softmax_simd(const float* x, float* y, int M, int N, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = 0; i < M; ++i) simd_row(x+i*N, y+i*N, N);
}
