#include "softmax.h"
#include "softmax_scalar.h"
void softmax_naive(const float* x, float* y, int M, int N) {
    for (int i = 0; i < M; ++i) softmax_row(x + i*N, y + i*N, N);
}
