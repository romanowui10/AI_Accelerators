#include "softmax.h"
#include <algorithm>
#include <cmath>
#include <vector>

// Independent float32 reference: pairwise reduction, not the naive sum order.
static float pairwise_sum(const float* x, int n) {
    if (n <= 16) { float s = 0.0f; for (int i=0; i<n; ++i) s += x[i]; return s; }
    const int mid = n/2;
    return pairwise_sum(x, mid) + pairwise_sum(x+mid, n-mid);
}
void softmax_reference(const float* x, float* y, int M, int N) {
    for (int i=0; i<M; ++i) {
        const float* row = x+i*N;
        float* out = y+i*N;
        const float maximum = *std::max_element(row, row+N);
        std::transform(row, row+N, out, [maximum](float v){ return std::exp(v-maximum); });
        const float sum = pairwise_sum(out, N);
        std::transform(out, out+N, out, [sum](float v){ return v/sum; });
    }
}
