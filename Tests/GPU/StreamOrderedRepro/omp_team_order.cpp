// In a StreamOrderedRegion, OpenMP worker threads run a one-stream MFIter loop
// before GPU work queued ahead of the team. See README.md.
#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Print.H>
#include <cmath>
#include <cstdlib>

using namespace amrex;

int main (int argc, char* argv[])
{
    // CUDA: lazy loading delays a kernel's first launch until the GPU is idle,
    // which hides the wrong order.
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);
    amrex::Initialize(argc, argv);
    {
        MFIter::allowMultipleMFIters(true);
        BoxArray ba(Box(IntVect(0), IntVect(AMREX_D_DECL(127,15,15))));
        ba.maxSize(16); // 8 boxes
        DistributionMapping dm(ba);
        MultiFab outer(ba, dm, 1, 0), src(ba, dm, 1, 0), dst(ba, dm, 1, 0);
        src.setVal(0.0);
        dst.setVal(-1.0);
        Gpu::synchronize();
        {
            Gpu::StreamOrderedRegion region;
            for (MFIter omfi(outer); omfi.isValid(); ++omfi) {
                if (omfi.LocalIndex() != 2) { continue; } // an iteration on stream 2
                // K: src >= 1, slowly, queued on stream 2 for all boxes.
                for (int b = 0; b < src.size(); ++b) {
                    auto const& s = src.array(b);
                    amrex::ParallelFor(src[b].box(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                        Real x = 0;
                        for (int n = 0; n < 200000; ++n) { x += std::sin(x + n); }
                        s(i,j,k) = 1.0 + x*x;
                    });
                }
                // Program order: dst = src runs after K.
#pragma omp parallel
                for (MFIter mfi(src, MFItInfo().SetNumStreams(1)); mfi.isValid(); ++mfi) {
                    auto const& s = src.const_array(mfi);
                    auto const& d = dst.array(mfi);
                    amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                        d(i,j,k) = s(i,j,k);
                    });
                }
            }
        }
        Gpu::synchronize();
        int nstale = 0;
        for (int b = 0; b < dst.size(); ++b) {
            if (dst[b].min<RunOn::Device>() < 1.0) { ++nstale; }
        }
        amrex::Print() << (nstale ? "FAIL: " : "PASS: ") << nstale << " of " << dst.size()
                       << " boxes copied src before K had run\n";
    }
    amrex::Finalize();
}
