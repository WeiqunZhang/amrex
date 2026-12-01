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

## Proposed fix

Clear the last error after a not-ready query, as `AMReX_Arena.cpp` does for
the failures it tolerates:

```diff
--- a/Src/Base/AMReX_GpuDevice.cpp
+++ b/Src/Base/AMReX_GpuDevice.cpp
@@ -296,7 +296,12 @@ StreamManager::retire_wait_list ()
     std::deque<EventFrees> released;
     while (!pending.empty()) {
         auto err = AMREX_HIP_OR_CUDA(hipEventQuery, cudaEventQuery)(pending.front().event);
-        if (err == AMREX_HIP_OR_CUDA(hipErrorNotReady, cudaErrorNotReady)) { break; }
+        if (err == AMREX_HIP_OR_CUDA(hipErrorNotReady, cudaErrorNotReady)) {
+            // Not an error. Clear it, so that a later AMREX_GPU_ERROR_CHECK
+            // does not report it (ROCm 6 keeps the last return code).
+            (void)amrex::gpuGetLastError();
+            break;
+        }
         AMREX_HIP_OR_CUDA( AMREX_HIP_SAFE_CALL(err);, AMREX_CUDA_SAFE_CALL(err); )
         released.push_back(std::move(pending.front()));
         pending.pop_front();
```

The fix is not applied on this branch. With it applied, this test builds and
prints `PASS` on CUDA 13.5. It has not been run on ROCm 6.x: if the test
aborts there, please rerun it with this change and report whether it passes.
