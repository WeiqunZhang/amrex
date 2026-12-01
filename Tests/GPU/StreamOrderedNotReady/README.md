# Stale hipErrorNotReady in a Gpu::StreamOrderedRegion (PR 6296)

Needs ROCm 6.x to fail.

Inside a `Gpu::StreamOrderedRegion`, the 101st pending `Gpu::freeAsync` on a
stream makes `StreamManager::retire_wait_list` call `hipEventQuery`. While the
stream is still busy, the query returns `hipErrorNotReady`. That is expected
and ignored, but on ROCm 6.x it stays as the thread's last HIP error. No other
HIP call follows before `AMREX_GPU_ERROR_CHECK()` in `MFIter::Finalize`.

    make -j16 USE_HIP=TRUE
    ./main3d.*.ex

| Runtime        | Expected                                                       |
|----------------|----------------------------------------------------------------|
| ROCm 6.x       | abort: `GPU last error detected in file ...AMReX_MFIter.cpp`   |
| ROCm 7.x, CUDA | prints `PASS`                                                  |

Please report the ROCm version (`hipconfig --version`) with the output. A
`PASS` on ROCm 6.x means the problem does not reproduce there.

Checked on CUDA 13.5 (RTX 5070): prints `PASS`. Under gdb, `cudaEventQuery`
returns `cudaErrorNotReady` (600) and the next CUDA runtime call is the
`cudaGetLastError` of `MFIter::Finalize`. Not yet built or run with HIP.
