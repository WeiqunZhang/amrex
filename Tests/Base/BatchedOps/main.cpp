#include <AMReX.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <limits>

using namespace amrex;

namespace {

template <typename MF>
void fill (MF& mf, int seed)
{
    using T = typename MF::value_type;
    auto const& ma = mf.arrays();
    ParallelFor(mf, mf.nGrowVect(), mf.nComp(),
    [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n) noexcept
    {
        ma[b](i,j,k,n) = T(1 + (i*7 + j*13 + k*29 + n*31 + seed*37) % 101) / T(seed+3);
    });
}

// Saxpy with several FabArrays against Saxpy with one FabArray at a time,
// for counts that use all kernel sizes.  Return the number of mismatches.
template <typename MF>
int check_saxpy (BoxArray const& ba, int ncomp, int ng, double& maxdiff)
{
    using T = typename MF::value_type;
    constexpr int nmax = 17;
    DistributionMapping dm(ba);
    Vector<MF> x(nmax);
    Vector<MF const*> px;
    Vector<T> c;
    for (int m = 0; m < nmax; ++m) {
        x[m].define(ba, dm, ncomp, ng);
        fill(x[m], m+1);
        px.push_back(&x[m]);
        c.push_back((m%2 == 0) ? T(m+1) : -T(0.5)*T(m+1));
    }
    MF y0(ba, dm, ncomp, ng);
    fill(y0, 0);
    Gpu::streamSynchronize();

    int nbad = 0;
    IntVect const ngv(ng);
    // all components, and a shifted subset of them
    int const nsub = (ncomp > 1) ? 2 : 1;
    for (int isub = 0; isub < nsub; ++isub) {
        int const scomp = isub;
        int const nc = ncomp - isub;
        for (int nvecs = 0; nvecs <= nmax; ++nvecs) {
            for (int nghost = 0; nghost <= ng; ++nghost) {
                MF y1(ba, dm, ncomp, ng);
                MF y2(ba, dm, ncomp, ng);
                LocalCopy(y1, y0, 0, 0, ncomp, ngv);
                LocalCopy(y2, y0, 0, 0, ncomp, ngv);
                for (int m = 0; m < nvecs; ++m) {
                    Saxpy(y1, c[m], x[m], scomp, 0, nc, IntVect(nghost));
                }
                Saxpy(y2, Vector<T>(c.begin(), c.begin()+nvecs),
                      Vector<MF const*>(px.begin(), px.begin()+nvecs),
                      scomp, 0, nc, IntVect(nghost));
                // the difference, including cells and components not updated
                Saxpy(y2, T(-1), y1, 0, 0, ncomp, ngv);
                auto const diff = norminf(y2, 0, ncomp, ngv);
                auto const ref = norminf(y1, 0, ncomp, ngv);
                if (!(diff <= T(100)*std::numeric_limits<T>::epsilon()*ref)) { ++nbad; }
                maxdiff = std::max(maxdiff, double(diff/ref));
            }
        }
    }
    return nbad;
}

// The same for an Array of FabArrays
int check_saxpy_array (BoxArray const& ba, double& maxdiff)
{
    constexpr int nvecs = 11;
    DistributionMapping dm(ba);
    using AMF = Array<MultiFab,2>;
    Vector<AMF> x(nvecs);
    Vector<AMF const*> px;
    Vector<Real> c;
    AMF y1, y2;
    for (int idim = 0; idim < 2; ++idim) {
        for (int m = 0; m < nvecs; ++m) {
            x[m][idim].define(ba, dm, 1, 0);
            fill(x[m][idim], 2*m+idim+1);
        }
        y1[idim].define(ba, dm, 1, 0);
        y2[idim].define(ba, dm, 1, 0);
        fill(y1[idim], idim);
        fill(y2[idim], idim);
    }
    for (int m = 0; m < nvecs; ++m) {
        px.push_back(&x[m]);
        c.push_back(Real(1)/Real(m+2));
    }
    Gpu::streamSynchronize();

    for (int m = 0; m < nvecs; ++m) { Saxpy(y1, c[m], x[m], 0, 0, 1, IntVect(0)); }
    Saxpy(y2, c, px, 0, 0, 1, IntVect(0));
    Saxpy(y2, Real(-1), y1, 0, 0, 1, IntVect(0));
    auto const diff = norminf(y2, 0, 1, IntVect(0));
    auto const ref = norminf(y1, 0, 1, IntVect(0));
    maxdiff = std::max(maxdiff, double(diff/ref));
    return (diff <= Real(100)*std::numeric_limits<Real>::epsilon()*ref) ? 0 : 1;
}

}

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        Box const domain(IntVect(0), IntVect(31));
        BoxArray one(domain);     // one box: not fused on GPU
        BoxArray many(domain);
        many.maxSize(8);

        int nbad = 0;
        double maxdiff = 0; // largest relative difference
        for (auto const& ba : {one, many}) {
            for (int ncomp : {1, 3}) {
                for (int ng : {0, 1}) {
                    nbad += check_saxpy<MultiFab>(ba, ncomp, ng, maxdiff);
                    nbad += check_saxpy<fMultiFab>(ba, ncomp, ng, maxdiff);
                }
            }
            nbad += check_saxpy_array(ba, maxdiff);
        }

        amrex::Print() << "Saxpy with several FabArrays: " << nbad << " mismatches, "
                       << "largest relative difference " << maxdiff << "\n";
        AMREX_ALWAYS_ASSERT(nbad == 0);
    }
    amrex::Finalize();
}
