#include "benchmark.h"
#include <exception>
#include <iostream>
#include <string>
int main(int argc, char** argv) {
    bool quick=false, plots=true;
    for (int i=1;i<argc;++i) {
        std::string arg=argv[i];
        if (arg=="--quick") quick=true;
        else if (arg=="--no-plots") plots=false;
        else { std::cerr << "Unknown option: " << arg << '\n'; return 1; }
    }
    try { return benchmark(quick,plots); }
    catch(const std::exception& e) { std::cerr << "ERROR: " << e.what() << '\n'; return 1; }
}
