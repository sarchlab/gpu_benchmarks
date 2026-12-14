#include "../tier3/rocblas/cases.h"
#include <cassert>

int main() {
    // Two distinct column-major matrices [1,3;2,4] and [5,7;6,8].
    std::vector<float> a{1,2,3,4,5,6,7,8}, x{1,2,3,4};
    assert(reference({2, "sgemv", "N", 2}, a, x) == std::vector<float>({7,10,43,50}));
    assert(reference({2, "sgemv", "T", 2}, a, x) == std::vector<float>({5,11,39,53}));
    std::vector<double> m{1,2,3,4}, b{5,6,7,8};
    assert(reference({2, "dgemm", "NN", 1}, m, b) == std::vector<double>({23,34,31,46}));
    assert(reference({2, "dgemm", "NT", 1}, m, b) == std::vector<double>({26,38,30,44}));
    assert(lookup("256\tdgemm\tNT\t1").tsv() == "256\tdgemm\tNT\t1");
    try {
        lookup("256\tdgemm\tNT\t8");
        return 1;
    } catch (const std::runtime_error&) {}
}
