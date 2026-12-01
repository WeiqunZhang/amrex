# Reproducers for two Gpu::StreamOrderedRegion problems (PR 6296)

Each is one short program, built here with GNU make. `REPRO` selects it.
The executable is `<REPRO>3d.*.ex`.

## not_ready_error: stale hipErrorNotReady (needs ROCm 6.x)

Inside a `Gpu::StreamOrderedRegion`, the 101st pending `Gpu::freeAsync` on a
stream makes `StreamManager::retire_wait_list` call `hipEventQuery`. While the
stream is still busy, the query returns `hipErrorNotReady`. That is expected
and ignored, but on ROCm 6.x it stays as the thread's last HIP error. No other
HIP call follows before `AMREX_GPU_ERROR_CHECK()` in `MFIter::Finalize`.

    make -j16 REPRO=not_ready_error USE_HIP=TRUE
    ./not_ready_error3d.*.ex

| Runtime        | Expected                                                       |
|----------------|----------------------------------------------------------------|
| ROCm 6.x       | abort: `GPU last error detected in file ...AMReX_MFIter.cpp`   |
| ROCm 7.x, CUDA | prints `PASS`                                                  |

Please report the ROCm version (`hipconfig --version`) with the output. A
`PASS` on ROCm 6.x means the problem does not reproduce there.

Checked on CUDA 13.5 (RTX 5070): prints `PASS`. Under gdb, `cudaEventQuery`
returns `cudaErrorNotReady` (600) and the next CUDA runtime call is the
`cudaGetLastError` of `MFIter::Finalize`.

## omp_team_order: OpenMP workers run ahead of earlier GPU work

An iteration of a multi-stream `MFIter` loop (on stream 2) queues a slow
kernel K that sets `src`. It then runs `dst = src` in an `omp parallel`
`MFIter` loop with `SetNumStreams(1)`. The worker threads queue their kernels
on their own stream (0), which is not ordered after stream 2, so they copy
`src` before K has run. Thread 0 is on stream 2 and is correct.

    make -j16 REPRO=omp_team_order USE_CUDA=TRUE USE_OMP=TRUE   # or USE_HIP=TRUE
    OMP_NUM_THREADS=1 ./omp_team_order3d.*.ex
    OMP_NUM_THREADS=4 ./omp_team_order3d.*.ex

Result on CUDA 13.5 (RTX 5070):

| OMP_NUM_THREADS | Output                                             |
|-----------------|----------------------------------------------------|
| 1               | `PASS: 0 of 8 boxes copied src before K had run`   |
| 2               | `FAIL: 4 of 8 boxes copied src before K had run`   |
| 4               | `FAIL: 6 of 8 boxes copied src before K had run`   |
| 8               | `FAIL: 7 of 8 boxes copied src before K had run`   |

The program sets `CUDA_MODULE_LOADING=EAGER`. With CUDA's default lazy
loading, the first launch of a kernel waits until the GPU is idle, which
hides the wrong order.
