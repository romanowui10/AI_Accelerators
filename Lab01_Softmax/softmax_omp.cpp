#include "softmax.h"
#include "softmax_scalar.h"
#include <omp.h>
void softmax_omp(const float* x, float* y, int M, int N, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = 0; i < M; ++i) softmax_row(x + i*N, y + i*N, N);
}
