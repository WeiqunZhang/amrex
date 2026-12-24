#include <AMReX.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_NonLocalBC.H>
#include <AMReX_Print.H>

using namespace amrex;

// NonLocalBC::FillPolar must fill all ghost cells outside the x-faces,
// including the case of more ghost cells than half of the cells in x.

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int value (int i, int j, int k) noexcept { return i + 100*(j + 100*(k+10)); }

int test (IntVect const& ncell, int max_grid_size, IntVect const& ng)
{
    Box const domain(IntVect(0), ncell-1);
    BoxArray ba(domain);
    ba.maxSize(max_grid_size);
    iMultiFab mf(ba, DistributionMapping{ba}, 1, ng);

    // Ghost cells outside the x-faces are unknown. The ones that are only
    // outside the z-faces are a source for FillPolar.
    int const nx = ncell[0];
    int const ny = ncell[1];
    auto const& ma = mf.arrays();
    ParallelFor(mf, ng, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k)
    {
        bool const inside = i >= 0 && i < nx && j >= 0 && j < ny;
        ma[b](i,j,k) = inside ? value(i,j,k) : -1;
    });
    Gpu::streamSynchronize();

    NonLocalBC::FillPolar(mf, domain);

    auto const& ca = mf.const_arrays();
    Long nwrong = ParReduce(TypeList<ReduceOpSum>{}, TypeList<Long>{}, mf, ng,
    [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) -> GpuTuple<Long>
    {
        if (i >= 0 && i < nx) { return {0}; }
        int const is = (i < 0) ? -1-i : 2*nx-1-i;
        int const js = (j < ny/2) ? j+ny/2 : j-ny/2;
        return { ca[b](i,j,k) != value(is,js,k) };
    });
    ParallelDescriptor::ReduceLongSum(nwrong);
    amrex::Print() << "domain " << ncell << " max_grid_size " << max_grid_size
                   << " ng " << ng << ": " << nwrong << " wrong ghost cells\n";
    return (nwrong != 0);
}

}

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        int nfail = 0;
        for (int nx : {3, 4, 5, 8, 16}) {
            for (int ny : {8, 16}) {
                for (int mgs : {4, 8, 32}) {
                    for (int n : {1, 2, 3, 4}) {
                        if (n > nx) { continue; }
                        nfail += test(IntVect(AMREX_D_DECL(nx,ny,6)), mgs, IntVect(n));
                    }
                }
            }
        }
        nfail += test(IntVect(AMREX_D_DECL(4,16,6)), 4, IntVect(AMREX_D_DECL(3,1,2)));
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(nfail == 0, "FillPolar test failed");
        amrex::Print() << "SUCCESS\n";
    }
    amrex::Finalize();
}
