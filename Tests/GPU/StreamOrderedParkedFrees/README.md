# Gpu::freeAsync memory still held after Gpu::streamSynchronize() (PR 6296)

Inside a `Gpu::StreamOrderedRegion`, the 101st pending `Gpu::freeAsync` on a
stream makes `StreamManager::retire_wait_list` move the stream's frees behind
an event (`m_event_frees`). At the end of a `StreamIter` or `MFIter` loop,
`StreamSequencer::join` hands only the frees that are not yet behind an event
(`StreamManager::take_wait_list`) to the stream the program continues on. The
groups behind an event stay with their stream. `Gpu::streamSynchronize()`
after the loop does not release them. They are released when that stream next
retires a list or is synchronized, e.g., by `Gpu::synchronize()`.

    make -j16 USE_CUDA=TRUE      # or USE_HIP=TRUE
    ./main3d.*.ex

| Problem | Output                                                                       |
|---------|------------------------------------------------------------------------------|
| Present | `after Gpu::streamSynchronize(): 103424 bytes still held (expect 0)`, `FAIL` |
| Absent  | `after Gpu::streamSynchronize(): 0 bytes still held (expect 0)`, `PASS`      |

103424 bytes are the 101 frees of 1024 bytes that stream 1 moved behind an
event.

Checked on CUDA 13.5 (RTX 5070): `FAIL` in 5 of 5 runs. The same program
without the `StreamOrderedRegion` line holds 0 bytes. It needs the slow
kernel: on an idle stream the event is ready at once and the frees are
released. Not yet built or run with HIP.

## Proposed fix

Hand the groups behind an event to the continuing stream too. That stream is
ordered after the loop's streams, so it can release them:

```diff
--- a/Src/Base/AMReX_GpuDevice.cpp
+++ b/Src/Base/AMReX_GpuDevice.cpp
@@ -346,8 +346,25 @@ StreamManager::free_async (Arena* arena, void* mem) {
 Vector<std::pair<Arena*, void*>>
 StreamManager::take_wait_list () {
     decltype(m_free_wait_list) taken{};
-    std::lock_guard<std::mutex> lock(m_mutex);
-    m_free_wait_list.swap(taken);
+#if defined(AMREX_USE_CUDA) || defined(AMREX_USE_HIP)
+    decltype(m_event_frees) event_frees{};
+#endif
+    {
+        std::lock_guard<std::mutex> lock(m_mutex);
+        m_free_wait_list.swap(taken);
+#if defined(AMREX_USE_CUDA) || defined(AMREX_USE_HIP)
+        m_event_frees.swap(event_frees);
+#endif
+    }
+#if defined(AMREX_USE_CUDA) || defined(AMREX_USE_HIP)
+    // The lists retired behind an event go with the rest: the stream that
+    // takes them is ordered after this one.
+    for (auto& ef : event_frees) {
+        AMREX_HIP_OR_CUDA( AMREX_HIP_SAFE_CALL(hipEventDestroy(ef.event));,
+                           AMREX_CUDA_SAFE_CALL(cudaEventDestroy(ef.event)); )
+        taken.insert(taken.end(), ef.frees.begin(), ef.frees.end());
+    }
+#endif
     return taken;
 }
 
```

The fix is not applied on this branch. With it applied, this test prints
`PASS` in 5 of 5 runs on CUDA 13.5, and `Tests/GPU/StreamOrderedRegion` still
passes (18 PASS, 1 SKIP that needs OpenMP).

With this change, memory behind a loop stream's event is released with the
continuing stream's frees, not as soon as its own event completes.
