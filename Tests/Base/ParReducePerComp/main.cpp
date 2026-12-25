#include <AMReX.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Print.H>

#if defined(AMREX_USE_EB) && (AMREX_SPACEDIM > 1)
#include <AMReX_EB2.H>
#include <AMReX_EB2_IF.H>
#include <AMReX_EBFabFactory.H>
#endif

#include <algorithm>
#include <cmath>
#include <limits>

using namespace amrex;

namespace {

// Integer values stored as Real, so that sums are exact in any order.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real value (int i, int j, int k, int n)
{
    return Real((((i*7 + j*13 + k*29 + n*31) % 101) + 101) % 101 - 50);
}

// Compare ParReducePerComp and ParReducePerBoxComp against ParReduce
// restricted to one component (and one box).  Return the number of mismatches.
int check (BoxArray const& ba, int ncomp, int ng)
{
    DistributionMapping dm(ba);
    MultiFab mf(ba, dm, ncomp, ng);
    iMultiFab imf(ba, dm, ncomp, ng);
    auto const& ma = mf.arrays();
    auto const& ima = imf.arrays();
    ParallelFor(mf, mf.nGrowVect(), ncomp,
    [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n) noexcept
    {
        ma[b](i,j,k,n) = value(i,j,k,n);
        ima[b](i,j,k,n) = (value(i,j,k,n) > Real(45)) ? 1 : 0;
    });
    Gpu::streamSynchronize();

    auto const& cma = mf.const_arrays();
    auto const& cima = imf.const_arrays();
    IntVect const nghost(ng);
    int nbad = 0;

    auto pc = ParReducePerComp(TypeList<ReduceOpMin,ReduceOpMax,ReduceOpSum>{},
                               TypeList<Real,Real,Real>{}, mf, nghost, ncomp,
    [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n) noexcept
        -> GpuTuple<Real,Real,Real>
    {
        Real v = cma[b](i,j,k,n);
        return {v, v, v};
    });
    auto pcsum = ParReducePerComp(TypeList<ReduceOpSum>{}, TypeList<Long>{}, imf, nghost, ncomp,
    [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n) noexcept -> GpuTuple<Long>
    {
        return { Long(cima[b](i,j,k,n)) };
    });
    auto pclog = ParReducePerComp(TypeList<ReduceOpLogicalOr,ReduceOpLogicalAnd>{},
                                  TypeList<int,int>{}, imf, nghost, ncomp,
    [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n) noexcept -> GpuTuple<int,int>
    {
        int v = cima[b](i,j,k,n);
        return {v, v};
    });
    if (int(pc.size()) != ncomp || int(pcsum.size()) != ncomp || int(pclog.size()) != ncomp) {
        return 1;
    }

    for (int n = 0; n < ncomp; ++n) {
        auto ref = ParReduce(TypeList<ReduceOpMin,ReduceOpMax,ReduceOpSum>{},
                             TypeList<Real,Real,Real>{}, mf, nghost,
        [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept -> GpuTuple<Real,Real,Real>
        {
            Real v = cma[b](i,j,k,n);
            return {v, v, v};
        });
        Long refsum = ParReduce(TypeList<ReduceOpSum>{}, TypeList<Long>{}, imf, nghost,
        [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept -> GpuTuple<Long>
        {
            return { Long(cima[b](i,j,k,n)) };
        });
        auto reflog = ParReduce(TypeList<ReduceOpLogicalOr,ReduceOpLogicalAnd>{},
                                TypeList<int,int>{}, imf, nghost,
        [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept -> GpuTuple<int,int>
        {
            int v = cima[b](i,j,k,n);
            return {v, v};
        });
        if (amrex::get<0>(pc[n]) != amrex::get<0>(ref) ||
            amrex::get<1>(pc[n]) != amrex::get<1>(ref) ||
            amrex::get<2>(pc[n]) != amrex::get<2>(ref)) { ++nbad; }
        if (pcsum[n] != refsum) { ++nbad; }
        if (amrex::get<0>(pclog[n]) != amrex::get<0>(reflog) ||
            amrex::get<1>(pclog[n]) != amrex::get<1>(reflog)) { ++nbad; }
    }

    auto pb = ParReducePerBoxComp(TypeList<ReduceOpMin,ReduceOpMax,ReduceOpSum>{},
                                  TypeList<Real,Real,Real>{}, mf, nghost, ncomp,
    [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n) noexcept
        -> GpuTuple<Real,Real,Real>
    {
        Real v = cma[b](i,j,k,n);
        return {v, v, v};
    });
    auto pbsum = ParReducePerBoxComp(TypeList<ReduceOpSum>{}, TypeList<Real>{}, mf, nghost, ncomp,
    [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n) noexcept -> GpuTuple<Real>
    {
        return { cma[b](i,j,k,n) };
    });
    const int nlocal = mf.local_size();
    if (int(pb.size()) != nlocal*ncomp || int(pbsum.size()) != nlocal*ncomp) { return 1; }

    for (int L = 0; L < nlocal; ++L) {
        for (int n = 0; n < ncomp; ++n) {
            ReduceOps<ReduceOpMin,ReduceOpMax,ReduceOpSum> rop;
            ReduceData<Real,Real,Real> rdata(rop);
            rop.eval(amrex::grow(mf.box(mf.IndexArray()[L]), nghost), rdata,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> GpuTuple<Real,Real,Real>
            {
                Real v = cma[L](i,j,k,n);
                return {v, v, v};
            });
            auto ref = rdata.value(rop);
            auto const& r = pb[L*ncomp+n];
            if (amrex::get<0>(r) != amrex::get<0>(ref) ||
                amrex::get<1>(r) != amrex::get<1>(ref) ||
                amrex::get<2>(r) != amrex::get<2>(ref) ||
                pbsum[L*ncomp+n] != amrex::get<2>(ref)) { ++nbad; }
        }
    }

    // MultiFab norms over a list of components, in reverse order.
    Vector<int> comps;
    for (int n = ncomp-1; n >= 0; --n) { comps.push_back(n); }
    auto nm0 = mf.norm0(comps, ng);
    for (int m = 0; m < ncomp; ++m) {
        if (nm0[m] != mf.norm0(comps[m], ng)) { ++nbad; }
    }
    if (mf.is_cell_centered()) {
        auto nm1 = mf.norm1(comps, ng);
        for (int m = 0; m < ncomp; ++m) {
            if (nm1[m] != mf.norm1(comps[m], ng)) { ++nbad; }
        }
        if (ng == 0) {
            // Sums of squares can exceed the exact integer range of float.
            auto nm2 = mf.norm2(comps);
            for (int m = 0; m < ncomp; ++m) {
                Real ref = mf.norm2(comps[m]);
                if (std::abs(nm2[m] - ref) > Real(100)*std::numeric_limits<Real>::epsilon()*ref) {
                    ++nbad;
                }
            }
        }
    }
    return nbad;
}

// Non-integer data, so that the order of the sums matters. All values are
// positive: the sums do not cancel, which keeps their differences small.
template <typename MF>
void fill (MF& mf, int seed)
{
    using T = typename MF::value_type;
    auto const& ma = mf.arrays();
    ParallelFor(mf, mf.nGrowVect(), mf.nComp(),
    [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n) noexcept
    {
        ma[b](i,j,k,n) = T(((i*7 + j*13 + k*29 + n*31 + seed*37) % 101) + 110) / T(seed+3);
    });
    Gpu::streamSynchronize();
}

struct Stat
{
    int nbad = 0;         // results that differ too much
    double maxdiff = 0;   // largest relative difference of the sums

    // Sums of several components against one component at a time
    template <typename T>
    void sum (T a, T b, bool exact = true)
    {
        T const scale = std::max(std::abs(a), std::abs(b));
        double const d = (scale > 0) ? double(std::abs(a-b)/scale) : 0.0;
        maxdiff = std::max(maxdiff, d);
#if defined(AMREX_USE_GPU) || defined(__FP_FAST_FMA) || defined(__FP_FAST_FMAF)
        amrex::ignore_unused(exact);
        if (!(d <= 1.e4*double(std::numeric_limits<T>::epsilon()))) { ++nbad; }
#else
        // Same order of operations on CPU. With fused multiply-add the
        // compiler may contract the two loops differently. The sum over
        // the MPI processes need not have the same order.
        if (exact ? (a != b) : !(d <= 1.e4*double(std::numeric_limits<T>::epsilon()))) { ++nbad; }
#endif
    }

    template <typename T>
    void same (T a, T b) { if (a != b) { ++nbad; } }
};

// The functions for a list of components against one component at a time.
// The list has more than 8 components, in a mixed order.
template <typename MF>
void check_comps (MF const& mf, MF const& w, int ng, Stat& stat)
{
    IntVect const nghost(ng);
    int const ncomp = mf.nComp();
    Vector<int> comps;
    for (int m = 0; m < 11; ++m) { comps.push_back((ncomp-1) - (m*2) % ncomp); }
    auto const nc = int(comps.size());

    for (bool local : {true, false}) {
        auto sm = mf.sum(comps, nghost, local);
        auto dt = amrex::Dot(mf, comps, w, 0, nghost, local);
        auto ni = mf.norminf(comps, nghost, local);
        if (int(sm.size()) != nc || int(dt.size()) != nc || int(ni.size()) != nc) {
            ++stat.nbad;
            return;
        }
        for (int m = 0; m < nc; ++m) {
            stat.sum(sm[m], mf.sum(comps[m], nghost, local), local);
            stat.sum(dt[m], amrex::Dot(mf, comps[m], w, 0, 1, nghost, local), local);
            stat.same(ni[m], mf.norminf(comps[m], 1, nghost, local));
        }
    }
    if (!mf.sum(Vector<int>{}, nghost).empty() ||
        !mf.norminf(Vector<int>{}, nghost).empty() ||
        !amrex::Dot(mf, Vector<int>{}, w, 0, nghost).empty()) { ++stat.nbad; }

    if constexpr (std::is_same_v<MF,MultiFab>) {
        for (bool local : {true, false}) {
            auto mn = mf.min(comps, ng, local);
            auto mx = mf.max(comps, ng, local);
            auto ni = mf.norminf(comps, nghost, local, true);
            auto n0 = mf.norm0(comps, ng, local, true);
            if (int(mn.size()) != nc || int(mx.size()) != nc || int(n0.size()) != nc) {
                ++stat.nbad;
                return;
            }
            for (int m = 0; m < nc; ++m) {
                stat.same(mn[m], mf.min(comps[m], ng, local));
                stat.same(mx[m], mf.max(comps[m], ng, local));
                stat.same(ni[m], mf.norminf(comps[m], 1, nghost, local, true));
                stat.same(n0[m], mf.norm0(comps[m], ng, local, true));
            }
        }
        if (!mf.min(Vector<int>{}).empty() || !mf.max(Vector<int>{}).empty()) { ++stat.nbad; }
        auto nm1 = mf.norm1(comps, ng);
        for (int m = 0; m < nc; ++m) {
            stat.sum(nm1[m], mf.norm1(comps[m], ng), false);
        }
        if (mf.is_cell_centered()) {
            auto nm2 = mf.norm2(comps);
            for (int m = 0; m < nc; ++m) {
                stat.sum(nm2[m], mf.norm2(comps[m]), false);
            }
        }
    }
}

template <typename MF>
void check_comps (BoxArray const& ba, int ncomp, int ng, Stat& stat)
{
    DistributionMapping dm(ba);
    MF mf(ba, dm, ncomp, ng);
    MF w(ba, dm, 1, ng);
    fill(mf, 4); // multiples of 1/7
    fill(w, 2);
    check_comps(mf, w, ng, stat);
}

#if defined(AMREX_USE_EB) && (AMREX_SPACEDIM > 1)
// With covered cells, which min, max and norminf skip. The covered cells
// have the largest or, in odd components, the smallest values.
void check_comps_eb (int ncomp, int ng, Stat& stat)
{
    Box const domain(IntVect(0), IntVect(31));
    RealBox const rb({AMREX_D_DECL(Real(0.),Real(0.),Real(0.))},
                     {AMREX_D_DECL(Real(1.),Real(1.),Real(1.))});
    Geometry const geom(domain, rb, CoordSys::cartesian, {AMREX_D_DECL(0,0,0)});
    EB2::SphereIF const sphere(Real(0.3), {AMREX_D_DECL(Real(0.45),Real(0.5),Real(0.55))}, false);
    EB2::Build(EB2::makeShop(sphere), geom, 0, 0);

    BoxArray ba(domain);
    ba.maxSize(16);
    DistributionMapping dm(ba);
    auto factory = makeEBFabFactory(geom, ba, dm, {2,2,2}, EBSupport::volume);
    MultiFab mf(ba, dm, ncomp, ng, MFInfo(), *factory);
    fill(mf, 4); // multiples of 1/7
    auto const& ma = mf.arrays();
    auto const& flagsma = factory->getMultiEBCellFlagFab().const_arrays();
    ParallelFor(mf, IntVect(ng), ncomp,
    [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n) noexcept
    {
        if (flagsma[b](i,j,k).isCovered()) { ma[b](i,j,k,n) *= (n%2 == 0) ? Real(1000.) : Real(-1000.); }
    });
    Gpu::streamSynchronize();
    AMREX_ALWAYS_ASSERT(mf.norminf(0, 1, IntVect(ng), false, true) < mf.norminf(0, 1, IntVect(ng)));
    AMREX_ALWAYS_ASSERT(mf.max(0, ng) > Real(0.0) && mf.min(1, ng) > Real(0.0));

    // The volume fraction as the weight, as in a solver for EB
    MultiFab const& vfrac = factory->getVolFrac();
    MultiFab w(ba, dm, 1, ng, MFInfo(), *factory);
    w.setVal(Real(0.0));
    MultiFab::Copy(w, vfrac, 0, 0, 1, 0);
    check_comps(mf, w, ng, stat);
}
#endif

}

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        int nfail = 0, ntest = 0;
        // Uniform boxes, many small boxes, and mixed box sizes; cell and nodal.
        for (int nodal = 0; nodal <= 1; ++nodal) {
        for (int n : {16, 64}) {
        for (IntVect const& mgs : {IntVect(32), IntVect(8), IntVect(AMREX_D_DECL(24,17,13))}) {
            BoxArray ba(Box(IntVect(-3), IntVect(n-4)));
            ba.maxSize(mgs);
            if (nodal) { ba.surroundingNodes(); }
            for (int ncomp : {1, 3}) {
            for (int ng : {0, 1}) {
                ++ntest;
                if (int nbad = check(ba, ncomp, ng); nbad > 0) {
                    ++nfail;
                    amrex::Print() << "FAIL: domain " << ba.minimalBox() << " nboxes "
                                   << ba.size() << " ncomp " << ncomp << " ng " << ng
                                   << " nbad " << nbad << "\n";
                }
            }}
        }}}
        amrex::Print() << ntest << " cases, " << nfail << " failures\n";
        AMREX_ALWAYS_ASSERT(nfail == 0);

        // Non-integer data: the functions for a list of components
        Stat stat;
        for (int nodal = 0; nodal <= 1; ++nodal) {
        for (IntVect const& mgs : {IntVect(32), IntVect(8), IntVect(AMREX_D_DECL(24,17,13))}) {
            BoxArray ba(Box(IntVect(-3), IntVect(60)));
            ba.maxSize(mgs);
            if (nodal) { ba.surroundingNodes(); }
            for (int ncomp : {1, 3, 10}) {
            for (int ng : {0, 1}) {
                check_comps<MultiFab>(ba, ncomp, ng, stat);
                check_comps<fMultiFab>(ba, ncomp, ng, stat);
            }}
        }}
#if defined(AMREX_USE_EB) && (AMREX_SPACEDIM > 1)
        for (int ng : {0, 1}) {
            check_comps_eb(3, ng, stat);
        }
#endif
        amrex::Print() << "Lists of components: " << stat.nbad
                       << " mismatches, largest relative difference of a sum "
                       << stat.maxdiff << "\n";
        AMREX_ALWAYS_ASSERT(stat.nbad == 0);
    }
    amrex::Finalize();
}
