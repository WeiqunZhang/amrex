# OpenMP workers run ahead of earlier GPU work in a Gpu::StreamOrderedRegion (PR 6296)

An iteration of a multi-stream `MFIter` loop (on stream 2) queues a slow
kernel K that sets `src`. It then runs `dst = src` in an `omp parallel`
`MFIter` loop with `SetNumStreams(1)`. The worker threads queue their kernels
on their own stream (0), which is not ordered after stream 2, so they copy
`src` before K has run. Thread 0 is on stream 2 and is correct.

    make -j16 USE_CUDA=TRUE      # or USE_HIP=TRUE; USE_OMP=TRUE is the default here
    OMP_NUM_THREADS=1 ./main3d.*.ex
    OMP_NUM_THREADS=4 ./main3d.*.ex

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
