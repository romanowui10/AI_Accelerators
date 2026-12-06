#pragma once
#include <cstddef>
#include <string>

void softmax_naive(const float* x, float* y, int M, int N);
void softmax_omp(const float* x, float* y, int M, int N, int threads);
void softmax_simd(const float* x, float* y, int M, int N, int threads);
void softmax_reference(const float* x, float* y, int M, int N);

#if ENABLE_CUDA
struct GpuInfo { std::string name; int major, minor, driver, runtime; std::size_t memory; };
GpuInfo gpu_info();
class GpuSoftmax {
public:
    GpuSoftmax(const float* x, int M, int N);
    ~GpuSoftmax();
    GpuSoftmax(const GpuSoftmax&) = delete;
    GpuSoftmax& operator=(const GpuSoftmax&) = delete;
    void run();
    double time_ms();
    void download(float* y);
    double end_to_end_ms(const float* x, float* y);
private:
    int M_, N_;
    float *x_ = nullptr, *y_ = nullptr;
};
#endif
