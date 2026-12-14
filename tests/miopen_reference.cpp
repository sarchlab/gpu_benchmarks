#include "../tier3/miopen/cases.h"
#include "../tier3/miopen/selection.h"
#include <cassert>

int main() {
    const Case c = lookup("4\tconv2d\t3\tdirect");
    std::vector<float> x(c.channels()*16), w(c.outputs()*c.channels()*9);
    x[2*16+5] = 2;
    w[(3*16+2)*9+5] = 4;
    auto y = reference(c, x, w);
    assert(y[3*16+4] == 8);
    assert(std::count(y.begin(), y.end(), 0.0) == int(y.size())-1);

    const Case volume = lookup("3\tconv3d\t3\timplicit_gemm");
    std::vector<float> data(volume.channels()*27, 1), filter(8*4*27, 1);
    auto result = reference(volume, data, filter);
    assert(result.size() == 8*27);
    assert(result[0] == 4*8 && result[13] == 4*27 && result[26] == 4*8);

    const Case norm = lookup("4\tbatchnorm\t0\tnative");
    auto values = reference(norm, x, {});
    assert(values[2*16+5] == batchnorm(2, 2));

    const Solution first{"direct",1,0}, common{"direct",2,0}, implicit{"implicit_gemm",3,32};
    Catalog catalog{{4,{implicit,first,common}}, {8,{implicit,common}}};
    assert(select_solution(catalog,4,"direct",1).id == 2);
    assert(select_solution(catalog,4,"implicit_gemm",4).id == 3);
    catalog[8] = {first,common};
    assert(select_solution(catalog,4,"direct",2).id == 2);
    assert(select_solution(catalog,4,"direct",1).id == 1);
    catalog[4] = {first};
    catalog[8] = {implicit};
    assert(select_solution(catalog,4,"direct",2).id == 1);
    try {
        select_solution(catalog,8,"direct",2);
        return 1;
    } catch (const std::runtime_error&) {}
}
