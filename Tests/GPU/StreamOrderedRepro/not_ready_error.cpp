// A stale hipErrorNotReady aborts in MFIter::Finalize on ROCm 6.x. See README.md.
#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Print.H>
#include <cmath>

using namespace amrex;

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        BoxArray ba(Box(IntVect(0), IntVect(31))); // one box: a one-lane loop
        MultiFab mf(ba, DistributionMapping(ba), 1, 0);
        Vector<void*> bufs(101); // one more than the stream's wait-list limit
        for (auto& p : bufs) { p = The_Arena()->alloc(64); }
        Gpu::synchronize();

        Gpu::StreamOrderedRegion region;
        for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
            auto const& a = mf.array(mfi);
            // A slow kernel, so the event recorded by the 101st free is not ready.
            amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                Real x = 0;
                for (int n = 0; n < 1000000; ++n) { x += std::sin(x + n); }
                a(i,j,k) = x;
            });
            for (void* p : bufs) { Gpu::freeAsync(The_Arena(), p); }
        } // ROCm 6.x: "GPU last error detected ... hipErrorNotReady"
        amrex::Print() << "PASS\n";
    }
    amrex::Finalize();
}
