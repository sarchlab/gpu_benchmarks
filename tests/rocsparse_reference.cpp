#include "../tier3/rocsparse/cases.h"
#include <cassert>

static std::vector<float> dense(const Matrix& m, int n) {
    if (m.row.empty()) return m.val;
    assert(m.row.size() == size_t(n+1));
    assert(m.row.front()==0 && m.row.back()==int(m.val.size()));
    std::vector<float> d(n*n);
    for (int i=0; i<n; ++i) {
        for (int j=m.row[i]; j<m.row[i+1]; ++j) {
            int col = m.col[j];
            assert(col>=0 && col<n && (j==m.row[i] || m.col[j-1]<col));
            d[i*n+col] = m.val[j];
        }
    }
    return d;
}

int main() {
    static const Case cases[] = {
#include "../tier3/rocsparse/cases.inc"
    };
    static_assert(sizeof(cases)/sizeof(Case)==88);
    for (const auto& c : cases) {
        const int n = c.size;
        const auto a = generate(c,false), b = generate(c,true);
        assert(a.row.size()==size_t(n+1) && a.col.size()==size_t(5*n));
        for (int r=0; r<n; ++r) {
            int count = a.row[r+1]-a.row[r];
            assert(count>0 && count<=8);
            if (c.pattern=="banded") assert(count==5);
            for (int j=a.row[r]+1; j<a.row[r+1]; ++j) assert(a.col[j]>a.col[j-1]);
        }
        auto result = reference(c,a,b);
        if (c.sparse_rhs()) {
            assert(b.val.size()==size_t(2*n));
            for (int r=0; r<n; ++r) {
                int count = result.row[r+1]-result.row[r];
                assert(count>0 && count<=16);
                if (c.pattern=="banded") assert(count==6);
            }
        }
        if (n!=32) continue;
        auto ad = dense(a,n), bd = dense(b,n), cd = dense(result,n);
        const int cols = c.sparse_rhs() ? n : c.rhs;
        for (int i=0; i<n; ++i)
            for (int j=0; j<cols; ++j) {
                float sum = 0;
                for (int k=0; k<n; ++k) sum += ad[i*n+k]*bd[k*cols+j];
                assert(cd[i*cols+j]==sum);
            }
    }
}
