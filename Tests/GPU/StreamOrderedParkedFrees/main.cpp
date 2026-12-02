// Gpu::streamSynchronize() after a loop leaves Gpu::freeAsync memory held. See README.md.
#include <AMReX.H>
#include <AMReX_CArena.H>
#include <AMReX_Gpu.H>
#include <AMReX_Print.H>

using namespace amrex;

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        Gpu::DeviceVector<unsigned int> work(2);
        auto* pw = work.data();
        Gpu::synchronize();

        auto* arena = dynamic_cast<CArena*>(The_Arena());
        const auto used0 = arena->heap_space_actually_used();

        {
            Gpu::StreamOrderedRegion region;
            for (Gpu::StreamIter sit(2); sit.isValid(); ++sit) {
                const int it = sit(); // iteration 0: stream 0, iteration 1: stream 1
                // A slow kernel, so the event recorded by the 101st free is not ready.
                amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE (int) {
                    unsigned int x = 1;
                    for (int n = 0; n < 100000000; ++n) { x = x*1664525U + 1013904223U; }
                    pw[it] = x;
                });
                // 150 temporaries, like an MFIter loop with a The_Async_Arena
                // temporary per box and 150 boxes per stream.
                for (int n = 0; n < 150; ++n) {
                    Gpu::freeAsync(The_Arena(), The_Arena()->alloc(1024));
                }
            }
        }

        Gpu::streamSynchronize();
        const auto held = arena->heap_space_actually_used() - used0;
        Gpu::synchronize();
        const auto held_all = arena->heap_space_actually_used() - used0;
        amrex::Print() << "after Gpu::streamSynchronize(): " << held << " bytes still held (expect 0)\n"
                       << "after Gpu::synchronize():       " << held_all << " bytes still held\n"
                       << ((held == 0) ? "PASS\n" : "FAIL\n");
    }
    amrex::Finalize();
}
