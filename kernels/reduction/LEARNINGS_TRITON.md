# reduction: Triton learnings

What writing [`reduction_triton.py`](reduction_triton.py) taught. CUDA C++ lessons are in
[`LEARNINGS_CUDA_CPP.md`](LEARNINGS_CUDA_CPP.md); general Triton lessons in
[`learnings/TRITON_GENERAL.md`](../../learnings/TRITON_GENERAL.md). The problem, variants,
performance and open issues are in [`README.md`](README.md).

---

## 1. A fixed two-pass `solve()` silently summed only part of the array (2026-11-17)

An earlier `solve()` (now commented out) ran two passes: pass 1 wrote one partial sum per 1024-element
block, pass 2 reduced the partials into `output[0]`. At N = 10M it returned 5.5e11 instead of ~5e13.

- Pass 1 makes 9,766 partials. Pass 2 was launched with `cdiv(9766, 1024)` = **10 programs**, each
  summing 1024 partials and storing to `output_ptr + pid`. So `output[0]` got only the first program's
  sum (the first ~1M elements), and programs 1-9 **stored past the end** of the 1-element output.
- The store mask `pid < num_programs` is always true, so it guarded nothing.
- Under `TRITON_INTERPRET=1` the out-of-bounds stores showed up as heap corruption
  (`free(): invalid next size`). On the GPU nothing crashed.
- It only "worked" at small N (8,192 elements → 8 partials → 1 program in pass 2).

The current `solve()` loops passes until one program is left, which is correct. Lesson: when a pass
writes into a smaller buffer, check that the number of programs matches the number of outputs, and
mask stores against the **buffer's** size, not the grid's.

## 2. The check: `triton.testing.assert_close` has loose defaults

`triton.testing.assert_close(x, y)` defaults to **atol = 1e-2, rtol = 0** (verified 2026-12-02 in the
installed Triton 3.4.0 source). That's not the same as `torch.testing.assert_close` (float32:
rtol 1.3e-6, atol 1e-5) or LeetGPU (atol = rtol = 1e-5). Comparing two float32 sums that were added
in a different order then fails for reasons unrelated to the kernel. Use a float64 reference
(`torch.sum(input.double())`) and pass the tolerances explicitly. The floating-point side of this is
an open question: [`LEARNINGS_CUDA_CPP.md`](LEARNINGS_CUDA_CPP.md) §8.

## 3. `do_bench` hides host launch overhead (measured 2026-11-17, RTX 4090, N = 4,194,304)

The multi-pass `solve()` does 2 `torch.full` allocations and 3 Triton launches from Python per call.

| measurement | multi-pass `solve()` | `torch.sum` |
| --- | --- | --- |
| `do_bench` (GPU time) | 36.9 us | 32.7 us |
| back-to-back wall time per call | **118 us** (CPU-bound) | 19 us |

`do_bench` measures the GPU's work, so the ~80 us of Python-side cost per call doesn't appear. Running
the same `solve()` as a CUDA graph gave 33.8 us, close to `do_bench`, which confirms that the GPU part
is small. Measure back-to-back wall time too when the host does work per call. General background:
[`learnings/PROFILING_GENERAL.md`](../../learnings/PROFILING_GENERAL.md) §5 (host-side vs GPU-side
launch overhead).

Same day, Claude compared alternative designs in a scratch script (not in the repo), `do_bench` at
N = 4,194,304: one launch with `tl.sum` + `tl.atomic_add` 35.9 us; persistent loop + atomic 36.5 us;
persistent loop + tiny second pass 31.8 us. At N = 100M all designs were within 80.6-82.2% of spec.
These are the planned Triton rewrites in the README's open issues.
