#include <AMReX.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <limits>

using namespace amrex;

namespace {

// Non-integer data, so that the order of the sums matters.
template <typename MF>
void fill (MF& mf, int seed)
{
    using T = typename MF::value_type;
    auto const& ma = mf.arrays();
    ParallelFor(mf, mf.nGrowVect(), mf.nComp(),
    [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n) noexcept
    {
        ma[b](i,j,k,n) = T(((i*7 + j*13 + k*29 + n*31 + seed*37) % 101) - 50) / T(seed+3);
    });
}

struct Stat
{
    int nbad = 0;         // results that differ too much
    double maxdiff = 0;   // largest relative difference
    template <typename T>
    void add (T a, T b)
    {
        T const scale = std::max(std::abs(a), std::abs(b));
        double const d = (scale > 0) ? double(std::abs(a-b)/scale) : 0.0;
        maxdiff = std::max(maxdiff, d);
#if defined(AMREX_USE_GPU) || defined(__FP_FAST_FMA) || defined(__FP_FAST_FMAF)
        if (!(d <= 1.e4*double(std::numeric_limits<T>::epsilon()))) { ++nbad; }
#else
        // Same order of operations on CPU. With fused multiply-add the
        // compiler may contract the two loops differently.
        if (a != b) { ++nbad; }
#endif
    }
};

// Functions for several FabArrays against one call per FabArray, for counts
// that use all kernel sizes.
template <typename MF>
void check (BoxArray const& ba, int ncomp, int ng, Stat& stat)
{
    using T = typename MF::value_type;
    constexpr int nmax = 17;
    DistributionMapping dm(ba);
    Vector<MF> y(nmax);
    Vector<MF const*> py;
    for (int m = 0; m < nmax; ++m) {
        y[m].define(ba, dm, ncomp, ng);
        fill(y[m], m+1);
        py.push_back(&y[m]);
    }
    MF x(ba, dm, ncomp, ng);
    fill(x, 0);
    iMultiFab imask(ba, dm, 1, ng); // 0, 1 and 2
    MF rmask(ba, dm, 1, ng);        // 0, 0.5 and 1
    {
        auto const& ima = imask.arrays();
        auto const& rma = rmask.arrays();
        ParallelFor(imask, imask.nGrowVect(),
        [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
        {
            int const v = (i + 2*j + 3*k + 60) % 3;
            ima[b](i,j,k) = v;
            rma[b](i,j,k) = T(0.5)*T(v);
        });
    }
    Gpu::streamSynchronize();

    int const scomp = ncomp-1;
    for (int nvecs = 0; nvecs <= nmax; ++nvecs) {
        // x is one of the FabArrays in the second half of the cases
        Vector<MF const*> ys(py.begin(), py.begin()+nvecs);
        if (nvecs > 0 && nvecs%2 == 0) { ys[nvecs/2] = &x; }
        for (int nghost = 0; nghost <= ng; ++nghost) {
            IntVect const ngv(nghost);
            auto d0 = Dot(x, 0, ys, 0, ncomp, ngv, true);
            auto d1 = Dot(x, scomp, ys, 0, 1, ngv, true);
            auto d2 = Dot(imask, x, 0, ys, 0, ncomp, ngv, true);
            auto d3 = Dot(rmask, x, 0, ys, scomp, 1, ngv, true);
            // generic reduce with another operator
            auto mx = ParReducePerFabArray(TypeList<ReduceOpMax>{}, TypeList<T>{},
                                           ys, ngv, ncomp,
            [=] AMREX_GPU_DEVICE (int, int i, int j, int k, int n,
                                  Array4<T const> const& a) noexcept -> T
            {
                return std::abs(a(i,j,k,n));
            });
            if (int(d0.size()) != nvecs || int(d1.size()) != nvecs || int(d2.size()) != nvecs ||
                int(d3.size()) != nvecs || int(mx.size()) != nvecs) {
                ++stat.nbad;
                continue;
            }
            for (int m = 0; m < nvecs; ++m) {
                stat.add(d0[m], Dot(x, 0, *ys[m], 0, ncomp, ngv, true));
                stat.add(d1[m], Dot(x, scomp, *ys[m], 0, 1, ngv, true));
                stat.add(d2[m], Dot(imask, x, 0, *ys[m], 0, ncomp, ngv, true));
                stat.add(d3[m], Dot(rmask, x, 0, *ys[m], scomp, 1, ngv, true));
                auto const& yma = ys[m]->const_arrays();
                T const mx1 = ParReduce(TypeList<ReduceOpMax>{}, TypeList<T>{},
                                        *ys[m], ngv, ncomp,
                [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n) noexcept
                    -> GpuTuple<T>
                {
                    return { std::abs(yma[b](i,j,k,n)) };
                });
                if (mx[m] != mx1) { ++stat.nbad; }
            }
        }
    }
}

}

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        Box const domain(IntVect(0), IntVect(31));
        BoxArray one(domain);     // one box: not fused on GPU
        BoxArray many(domain);
        many.maxSize(IntVect(AMREX_D_DECL(8,16,13)));

        Stat stat;
        for (auto const& ba : {one, many}) {
            for (int ncomp : {1, 3}) {
                for (int ng : {0, 1}) {
                    check<MultiFab>(ba, ncomp, ng, stat);
                    check<fMultiFab>(ba, ncomp, ng, stat);
                }
            }
        }

        amrex::Print() << "Reductions for several FabArrays: " << stat.nbad << " mismatches, "
                       << "largest relative difference " << stat.maxdiff << "\n";
        AMREX_ALWAYS_ASSERT(stat.nbad == 0);
    }
    amrex::Finalize();
}
