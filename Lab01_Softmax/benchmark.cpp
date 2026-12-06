#include "benchmark.h"
#include "softmax.h"
#include "config.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
#include <omp.h>
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
struct Shape { int m,n; };
struct Errors { double abs=0, rel=0, row=0; bool pass=true; };
static constexpr int PHYSICAL_CORES=6; // Ryzen 5 5600: change for another CPU.
static constexpr int SIMD_THREADS=4;
static constexpr double ABS_TOL=1e-6, REL_TOL=5e-5, ROW_TOL=5e-5;
static std::vector<float> make_input(Shape s) {
    std::mt19937 gen(2026u);
    std::uniform_real_distribution<float> dist(-8.0f,8.0f);
    std::vector<float> x(static_cast<std::size_t>(s.m)*s.n);
    for(float& v:x) v=dist(gen);
    // Include a uniform row and a large positive offset to test stability.
    std::fill_n(x.data(),s.n,1000.0f);
    if(s.m>1) for(int j=0;j<s.n;++j) x[s.n+j]+=1000.0f;
    return x;
}
static Errors compare(const std::vector<float>& y,const std::vector<float>& ref,Shape s) {
    Errors e;
    for(int i=0;i<s.m;++i) {
        double sum=0;
        for(int j=0;j<s.n;++j) {
            auto k=static_cast<std::size_t>(i)*s.n+j;
            if(!std::isfinite(y[k]) || y[k]<0) { e.pass=false; continue; }
            const double a=std::abs(static_cast<double>(y[k])-ref[k]);
            const double r=a/std::max(std::abs(static_cast<double>(ref[k])),1e-12);
            e.abs=std::max(e.abs,a); e.rel=std::max(e.rel,r); sum+=y[k];
        }
        e.row=std::max(e.row,std::abs(sum-1.0));
    }
    e.pass=e.pass && e.abs<=ABS_TOL && e.rel<=REL_TOL && e.row<=ROW_TOL;
    return e;
}
static double median(std::vector<double> samples) {
    std::sort(samples.begin(),samples.end());
    auto n=samples.size(); return n%2?samples[n/2]:(samples[n/2-1]+samples[n/2])*0.5;
}
template<class F> static double cpu_time(F f,int repeats) {
    f(); f(); // two warmups
    std::vector<double> samples;
    for(int i=0;i<repeats;++i) {
        auto start=Clock::now(); f(); auto end=Clock::now();
        samples.push_back(std::chrono::duration<double,std::milli>(end-start).count());
    }
    return median(samples);
}
static std::ofstream output(const fs::path& path) {
    std::ofstream out(path); if(!out) throw std::runtime_error("Cannot write output file: "+path.string());
    out<<std::setprecision(12); return out;
}
int benchmark(bool quick,bool plots) {
#ifndef NDEBUG
    std::cerr << "WARNING: Debug build. Select Release for report measurements.\n";
#endif
    const fs::path root=LAB_DIR;
    const fs::path dir=root/"results"/(quick?"quick":"full");
    fs::create_directories(dir);
    omp_set_dynamic(0);
    omp_set_num_threads(PHYSICAL_CORES);
    int actual_threads=0;
    #pragma omp parallel
    {
        #pragma omp single
        actual_threads=omp_get_num_threads();
    }
    if(actual_threads!=PHYSICAL_CORES) throw std::runtime_error("Expected 6 OpenMP threads; check OMP_THREAD_LIMIT or hardware configuration.");
    auto metadata=output(dir/"environment.txt");
    metadata<<"Expected CPU: AMD Ryzen 5 5600 (6 physical cores; verify on host)\n";
    if(const char* cpu=std::getenv("PROCESSOR_IDENTIFIER")) metadata<<"PROCESSOR_IDENTIFIER: "<<cpu<<'\n';
    metadata<<"OpenMP available processors: "<<omp_get_num_procs()<<"\nOpenMP maximum tested threads: "<<actual_threads<<"\nOpenMP macro: "<<_OPENMP<<"\nC++ compiler: "<<CXX_COMPILER_NAME<<"\nCMake: "<<CMAKE_VERSION_STRING<<'\n';
#ifdef NDEBUG
    metadata<<"Build: NDEBUG defined (use Release)\n";
#else
    metadata<<"Build: Debug - NOT for report\n";
#endif
#ifdef _MSC_VER
    metadata<<"CPU target options: /arch:AVX2 /fp:precise; CMake Release MSVC defaults (/O2 etc.); OpenMP via CMake\n";
#else
    metadata<<"CPU target options: -mavx2 -fno-fast-math; CMake Release defaults; OpenMP via CMake\n";
#endif
#if ENABLE_CUDA
    auto gpu=gpu_info();
    metadata<<"GPU: "<<gpu.name<<"\nCompute capability: "<<gpu.major<<'.'<<gpu.minor<<"\nGPU memory bytes: "<<gpu.memory<<"\nCUDA compiler: "<<CUDA_COMPILER_NAME<<"\nCUDA driver API version: "<<gpu.driver<<"\nCUDA runtime version: "<<gpu.runtime<<"\nCUDA architecture: 61 (default project target); no fast math\n";
    std::cout<<"GPU: "<<gpu.name<<'\n';
#else
    metadata<<"CUDA DISABLED (CPU-only test; incomplete lab)\n";
#endif
    const int repeats=quick?3:7;
    metadata<<"Warmup: 2; repetitions: "<<repeats<<"; median; CPU steady_clock; GPU CUDA events (kernel only)\n"
            <<"Input: float32 row-major, seed 2026, random [-8,8], first row uniform 1000, second row shifted by 1000\n"
            <<"Reference: independent float32 CPU pairwise sum\n"
            <<"OMP+SIMD uses 4 threads; vector exp is not used (scalar std::exp)\n"
            <<"GFLOPS model: M*(4*N-1), exp counted as one, max comparisons excluded\n"
            <<"GB/s model: 8*M*N useful bytes, not measured DRAM traffic\n"
            <<"Relative error denominator: max(abs(reference),1e-12)\n";
    metadata.flush();
    auto perf=output(dir/"measurements.csv");
    auto errors=output(dir/"correctness.csv");
    auto scaling=output(dir/"scaling.csv");
    perf<<"M,N,version,threads,time_ms,gflops,gb_s,speedup\n";
    errors<<"M,N,version,max_abs,max_rel,max_row_sum_error,pass\n";
    scaling<<"size,M,N,threads,time_ms,speedup\n";
#if ENABLE_CUDA
    auto transfers=output(dir/"cuda_transfers.csv");
    transfers<<"M,N,kernel_ms,with_transfers_ms\n";
#endif
    std::vector<Shape> shapes;
    if(quick) shapes={{128,1024},{1024,128},{1024,1024}};
    else {
        for(int n:{128,256,512,1024,2048,4096,8192}) shapes.push_back({1024,n});
        for(int m:{128,256,512,2048,4096,8192}) shapes.push_back({m,1024});
    }
    bool all_pass=true;
    for(auto s:shapes) {
        auto x=make_input(s); std::vector<float> y(x.size()), ref(x.size());
        softmax_reference(x.data(),ref.data(),s.m,s.n);
        double naive=0;
        auto record=[&](const char* name,int threads,double t) {
            if(t<=0) throw std::runtime_error("Timer returned nonpositive duration");
            const auto e=compare(y,ref,s); all_pass=all_pass && e.pass;
            const double ops=static_cast<double>(s.m)*(4.0*s.n-1.0);
            const double bytes=8.0*s.m*s.n;
            perf<<s.m<<','<<s.n<<','<<name<<','<<threads<<','<<t<<','<<ops/(t*1e6)<<','<<bytes/(t*1e6)<<','<<naive/t<<'\n';
            errors<<s.m<<','<<s.n<<','<<name<<','<<e.abs<<','<<e.rel<<','<<e.row<<','<<(e.pass?1:0)<<'\n';
            perf.flush(); errors.flush();
            std::cout<<"  "<<std::setw(11)<<name<<"  "<<std::fixed<<std::setprecision(4)<<t<<" ms  "<<(e.pass?"OK":"FAIL")<<'\n';
        };
        std::cout<<"\nShape "<<s.m<<" x "<<s.n<<std::endl;
        naive=cpu_time([&]{softmax_naive(x.data(),y.data(),s.m,s.n);},repeats); record("Naive",1,naive);
        for(int p:{1,2,4}) {
            const double t=cpu_time([&]{softmax_omp(x.data(),y.data(),s.m,s.n,p);},repeats);
            const std::string name="OMP_"+std::to_string(p); record(name.c_str(),p,t);
        }
        record("OMP_SIMD",SIMD_THREADS,cpu_time([&]{softmax_simd(x.data(),y.data(),s.m,s.n,SIMD_THREADS);},repeats));
#if ENABLE_CUDA
        GpuSoftmax device(x.data(),s.m,s.n);
        device.run(); device.run();
        std::vector<double> samples;
        for(int i=0;i<repeats;++i) samples.push_back(device.time_ms());
        const double kernel=median(samples); device.download(y.data()); record("CUDA",0,kernel);
        device.end_to_end_ms(x.data(),y.data()); device.end_to_end_ms(x.data(),y.data());
        samples.clear(); for(int i=0;i<repeats;++i) samples.push_back(device.end_to_end_ms(x.data(),y.data()));
        transfers<<s.m<<','<<s.n<<','<<kernel<<','<<median(samples)<<'\n'; transfers.flush();
#endif
    }
    const std::vector<Shape> scale_shapes=quick?std::vector<Shape>{{1024,128},{1024,512},{1024,1024}}:std::vector<Shape>{{1024,128},{1024,1024},{1024,8192}};
    const char* labels[]={"small","medium","large"};
    for(int i=0;i<3;++i) {
        auto s=scale_shapes[i]; auto x=make_input(s); std::vector<float> y(x.size()); double t1=0;
        std::cout<<"\nOpenMP scaling: "<<labels[i]<<std::endl;
        for(int p=1;p<=PHYSICAL_CORES;++p) {
            const double t=cpu_time([&]{softmax_omp(x.data(),y.data(),s.m,s.n,p);},repeats);
            if(p==1) t1=t;
            scaling<<labels[i]<<','<<s.m<<','<<s.n<<','<<p<<','<<t<<','<<t1/t<<'\n';
        }
    }
    perf.close(); errors.close(); scaling.close(); metadata.close();
#if ENABLE_CUDA
    transfers.close();
#endif
    std::cout<<"\nCorrectness: "<<(all_pass?"PASS":"FAIL")<<"\nResults: "<<dir.string()<<std::endl;
    if(plots) {
#ifdef _WIN32
        std::string cmd="py -3.15 ";
#else
        std::string cmd="python3 ";
#endif
        cmd+='"'+(root/"plot_results.py").string()+"\" \""+dir.string()+"\"";
        if(std::system(cmd.c_str())!=0) { std::cerr<<"Plot script failed; CSV files are saved. See README.\n"; return 2; }
    }
    return all_pass?0:1;
}
