#include "../tier3/rocfft/cases.h"
#include <cassert>

// Independent dense multidimensional DFT for small transforms, including batches.
static void check(Case c) {
    auto y = reference(c);
    const int n = c.volume();
    assert(y.size() == size_t(n*c.batch_count));
    for (int batch=0; batch<c.batch_count; ++batch) {
        for (int i=0; i<n; ++i) {
            Complex exact{};
            for (int j=0; j<n; ++j) {
                int dot = 0;
                for (int step=1; step<n; step*=c.size)
                    dot += ((i/step)%c.size)*((j/step)%c.size);
                int index = batch*n+j;
                exact += Complex(value(index,1), value(index,2)) *
                         std::polar(1.0, -2*std::acos(-1.0)*dot/c.size);
            }
            assert(std::abs(y[batch*n+i]-exact) < 1e-10);
        }
    }
}

int main() {
    for (const auto* row : {"16\t1\t1","32\t1\t8","8\t2\t1","2\t3\t1","4\t3\t1"})
        check(lookup(row));
    assert(lookup("4096\t1\t8").volume() == 4096);
    assert(lookup("32\t3\t1").volume() == 32768);
    try {
        lookup("4\t2\t8");
        return 1;
    } catch (const std::runtime_error&) {}
}
