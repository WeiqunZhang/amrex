# Cached ParallelFor(mf) box table read before its copy in a Gpu::StreamOrderedRegion (PR 6296)

`ParallelFor(mf, ...)` on a multi-box FabArray uses a table of boxes that is
cached for the BoxArray, DistributionMapping and number of ghost cells.
`detail::build_par_for_boxes` queues the table's copy to the device on the
current stream only. Inside a `Gpu::StreamOrderedRegion`, the other streams of
a `StreamIter` or `MFIter` loop are not ordered after that copy. An iteration
on another stream that finds the table in the cache can run its kernel before
the copy. Outside the region the host sync at the end of `setVal` hides this.

    make -j16 USE_CUDA=TRUE      # or USE_HIP=TRUE
    ./main3d.*.ex

| Problem | Output                                              |
|---------|-----------------------------------------------------|
| Present | `comp 1: min = 0, max = 0 (expect 1)`, then `FAIL`  |
| Absent  | `comp 1: min = 1, max = 1 (expect 1)`, then `PASS`  |

The kernel reads an uninitialized table, so other wrong values or a crash are
possible too.

Checked on CUDA 13.5 (RTX 5070): `FAIL` in 5 of 5 runs. The same program
without the `StreamOrderedRegion` line gives min = max = 1. It needs earlier
work on the stream: it still fails with a kernel 1000 times shorter than the
one here, and passes with none. Not yet built or run with HIP.

## Proposed fix

Order the other streams of the loop after the copy, as
`FabArray::build_arrays` does:

```diff
--- a/Src/Base/AMReX_MFParallelForG.H
+++ b/Src/Base/AMReX_MFParallelForG.H
@@ -35,6 +35,9 @@ void build_par_for_boxes (char*& hp, BoxIndexer*& pboxes, Vector<Box> const& box
 
     auto dp = (char*) The_Arena()->alloc(nbytes);
     Gpu::htod_memcpy_async(dp, hp, nbytes);
+    // The table is cached. Other iterations of a multi-stream loop may use
+    // it on their own streams, which have to be ordered after the copy.
+    Gpu::orderLoopStreamsAfterCurrent();
     pboxes = (BoxIndexer*)dp;
 }
 
```

The fix is not applied on this branch. With it applied, this test prints
`PASS` in 5 of 5 runs on CUDA 13.5, and `Tests/GPU/StreamOrderedRegion` still
passes (18 PASS, 1 SKIP that needs OpenMP).

`TagVector::define` in `AMReX_TagParallelFor.H` queues the same kind of copy
for tags that are cached. This test does not exercise it.
