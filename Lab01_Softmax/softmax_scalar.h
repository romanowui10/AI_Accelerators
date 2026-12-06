#pragma once
#include <algorithm>
#include <cmath>
inline void softmax_row(const float* x, float* y, int N) {
    float maximum = x[0];
    for (int j = 1; j < N; ++j) maximum = std::max(maximum, x[j]);
    float sum = 0.0f;
    for (int j = 0; j < N; ++j) {
        y[j] = std::exp(x[j] - maximum);
        sum += y[j];
    }
    for (int j = 0; j < N; ++j) y[j] /= sum;
}
