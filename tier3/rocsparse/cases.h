#pragma once

#include "../blas_common/input.h"
#include <algorithm>
#include <cstdlib>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Case {
    int size;
    std::string operation, pattern;
    int rhs;
    bool sparse_rhs() const { return operation == "spgemm_numeric"; }
    const char* api() const {
        if (sparse_rhs()) return "rocsparse_spgemm";
        return rhs == 1 ? "rocsparse_spmv" : "rocsparse_spmm";
    }
    std::string tsv() const {
        return std::to_string(size)+"\t"+operation+"\t"+pattern+"\t"+std::to_string(rhs);
    }
    std::string json() const {
        std::ostringstream out;
        out << R"("size":)" << size << R"(,"operation":")" << operation
            << R"(","pattern":")" << pattern << R"(","rhs":)" << rhs;
        return out.str();
    }
};

inline Case lookup(const std::string& line) {
    static const Case cases[] = {
#include "cases.inc"
    };
    for (const auto& c : cases) if (c.tsv() == line) return c;
    throw std::runtime_error("configuration outside the rocSPARSE manifest");
}

inline Case single_case() {
    auto param = [](const char* name, const char* fallback) {
        const char* v = std::getenv(name);
        return std::string(v ? v : fallback);
    };
    const auto op = param("BENCH_PARAM_operation", "spmv");
    const char* rhs = op=="spmv" ? "1" : (op=="spmm" ? "16" : "0");
    return lookup(param("BENCH_PARAM_size","64") + "\t" + op + "\t" +
                  param("BENCH_PARAM_pattern","banded") + "\t" + param("BENCH_PARAM_rhs",rhs));
}

// Dense operands use val only, in row-major order.
struct Matrix {
    std::vector<int32_t> row, col;
    std::vector<float> val;
};

inline Matrix generate(const Case& c, bool right) {
    Matrix m;
    if (right && !c.sparse_rhs()) {
        for (int i=0; i<c.size*c.rhs; ++i) m.val.push_back(value(i,2));
        return m;
    }
    // Both left-hand patterns have exactly 5*n entries. Each step is
    // coprime to every size in the sweep, so columns never repeat in a row.
    constexpr int counts[] = {1,8,3,8,2,8,4,6};
    constexpr int steps[] = {5,7,11,13,17,19,23,29};
    const bool band = c.pattern=="banded";
    m.row.push_back(0);
    for (int r=0; r<c.size; ++r) {
        const int length = right ? 2 : (band ? 5 : counts[r%8]);
        const int start = right ? r : (band ? r+c.size-2 : 37*r+11);
        const int step = right || band ? 1 : steps[r%8];
        for (int j=0; j<length; ++j) m.col.push_back((start+j*step)%c.size);
        std::sort(m.col.end()-length, m.col.end());
        m.row.push_back(int32_t(m.col.size()));
    }
    for (size_t i=0; i<m.col.size(); ++i) m.val.push_back(1+value(i,right ? 2 : 1));
    return m;
}

inline Matrix reference(const Case& c, const Matrix& a, const Matrix& b) {
    Matrix out;
    if (c.sparse_rhs()) out.row.push_back(0);
    else out.val.resize(c.size*c.rhs);
    for (int r=0; r<c.size; ++r) {
        std::map<int32_t,float> sums;
        for (int i=a.row[r]; i<a.row[r+1]; ++i) {
            const int k = a.col[i];
            if (c.sparse_rhs()) {
                for (int j=b.row[k]; j<b.row[k+1]; ++j)
                    sums[b.col[j]] += a.val[i]*b.val[j];
            } else {
                for (int j=0; j<c.rhs; ++j)
                    out.val[r*c.rhs+j] += a.val[i]*b.val[k*c.rhs+j];
            }
        }
        if (c.sparse_rhs()) {
            for (auto [col,v] : sums) {
                out.col.push_back(col);
                out.val.push_back(v);
            }
            out.row.push_back(int32_t(out.col.size()));
        }
    }
    return out;
}
