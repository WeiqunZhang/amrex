// A cached ParallelFor(mf) box table is read before its copy to the device. See README.md.
#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Print.H>

using namespace amrex;

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        BoxArray ba(Box(IntVect(0), IntVect(63)));
        ba.maxSize(32); // 8 boxes
        MultiFab mf(ba, DistributionMapping(ba), 2, 1);
        mf.setVal(0.0); // all cells, with the ghost cells
        Gpu::DeviceVector<unsigned int> work(1);
        auto* pw = work.data();
        Gpu::synchronize();

        {
            Gpu::StreamOrderedRegion region;
            for (Gpu::StreamIter sit(2); sit.isValid(); ++sit) {
                const int comp = sit(); // iteration 0: stream 0, iteration 1: stream 1
                if (comp == 0) {
                    // A slow kernel: earlier work of iteration 0 on its stream.
                    amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE (int) {
                        unsigned int x = 1;
                        for (int n = 0; n < 100000000; ++n) { x = x*1664525U + 1013904223U; }
                        *pw = x;
                    });
                }
                // The first operation on the valid cells only (nghost = 0).
                // Iteration 0 builds the box table and queues its copy to the
                // device behind the slow kernel. Iteration 1 finds the table
                // in the cache.
                mf.setVal(1.0, comp, 1);
            }
        }
        Gpu::streamSynchronize();

        const auto mn = mf.min(1);
        const auto mx = mf.max(1);
        amrex::Print() << "comp 1: min = " << mn << ", max = " << mx << " (expect 1)\n"
                       << ((mn == 1 && mx == 1) ? "PASS\n" : "FAIL\n");
    }
    amrex::Finalize();
}
