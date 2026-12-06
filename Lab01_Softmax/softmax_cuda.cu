#include "softmax.h"
#include <cuda_runtime.h>
#include <cfloat>
#include <chrono>
#include <stdexcept>

static void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
constexpr int BLOCK = 256;
__global__ void softmax_kernel(const float* x, float* y, int N) {
    const int tid = threadIdx.x;
    const int offset = blockIdx.x * N;
    __shared__ float shared[BLOCK];
    float maximum = -FLT_MAX;
    for (int j=tid; j<N; j+=BLOCK) maximum = fmaxf(maximum, x[offset+j]);
    shared[tid] = maximum;
    __syncthreads();
    for (int stride=BLOCK/2; stride>0; stride/=2) {
        if (tid < stride) shared[tid] = fmaxf(shared[tid], shared[tid+stride]);
        __syncthreads();
    }
    maximum = shared[0];
    // All threads must read the max before shared memory is reused.
    __syncthreads();
    float sum = 0.0f;
    for (int j=tid; j<N; j+=BLOCK) {
        float e = expf(x[offset+j] - maximum);
        y[offset+j] = e;
        sum += e;
    }
    shared[tid] = sum;
    __syncthreads();
    for (int stride=BLOCK/2; stride>0; stride/=2) {
        if (tid < stride) shared[tid] += shared[tid+stride];
        __syncthreads();
    }
    sum = shared[0];
    for (int j=tid; j<N; j+=BLOCK) y[offset+j] /= sum;
}
GpuInfo gpu_info() {
    cudaDeviceProp p{}; GpuInfo info{};
    check(cudaSetDevice(0), "cudaSetDevice");
    check(cudaGetDeviceProperties(&p, 0), "cudaGetDeviceProperties");
    check(cudaDriverGetVersion(&info.driver), "cudaDriverGetVersion");
    check(cudaRuntimeGetVersion(&info.runtime), "cudaRuntimeGetVersion");
    info.name=p.name; info.major=p.major; info.minor=p.minor; info.memory=p.totalGlobalMem;
    return info;
}
GpuSoftmax::GpuSoftmax(const float* x, int M, int N):M_(M),N_(N) {
    const auto bytes=static_cast<std::size_t>(M)*N*sizeof(float);
    try {
        check(cudaMalloc(&x_, bytes), "cudaMalloc input");
        check(cudaMalloc(&y_, bytes), "cudaMalloc output");
        check(cudaMemcpy(x_,x,bytes,cudaMemcpyHostToDevice), "upload");
    } catch (...) { cudaFree(x_); cudaFree(y_); throw; }
}
GpuSoftmax::~GpuSoftmax() { cudaFree(x_); cudaFree(y_); }
void GpuSoftmax::run() {
    softmax_kernel<<<M_,BLOCK>>>(x_,y_,N_);
    check(cudaGetLastError(), "kernel launch");
    check(cudaDeviceSynchronize(), "kernel sync");
}
struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreate(&value), "cudaEventCreate"); }
    ~Event() { cudaEventDestroy(value); }
};
double GpuSoftmax::time_ms() {
    Event start, stop;
    check(cudaEventRecord(start.value), "event start");
    softmax_kernel<<<M_,BLOCK>>>(x_,y_,N_);
    check(cudaGetLastError(), "kernel launch");
    check(cudaEventRecord(stop.value), "event stop");
    check(cudaEventSynchronize(stop.value), "event sync");
    float elapsed=0.0f;
    check(cudaEventElapsedTime(&elapsed,start.value,stop.value), "event elapsed");
    return elapsed;
}
void GpuSoftmax::download(float* y) {
    check(cudaMemcpy(y,y_,static_cast<std::size_t>(M_)*N_*sizeof(float),cudaMemcpyDeviceToHost), "download");
}
double GpuSoftmax::end_to_end_ms(const float* x, float* y) {
    const auto start=std::chrono::steady_clock::now();
    check(cudaMemcpy(x_,x,static_cast<std::size_t>(M_)*N_*sizeof(float),cudaMemcpyHostToDevice), "upload");
    run(); download(y);
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
}
