# reduction: CUDA C++ learnings

What writing the CUDA C++ reductions taught. Lessons that apply beyond reduction are in
[`learnings/CUDA_CPP_GENERAL.md`](../../learnings/CUDA_CPP_GENERAL.md). The problem, variants,
performance and open issues are in [`README.md`](README.md).

---

## 1. Accumulate in a register, write shared memory once
*Added 2026-11-26, from reviewing [`reduction_smem_tree.cu`](reduction_smem_tree.cu).*

In `reduction_smem_tree.cu`, each thread first sums its share of the block's elements into its own
shared-memory slot `blockpartialsum_smem[tid]`, and then the block does a tree reduction over the
slots. The first phase reads and writes shared memory on **every** loop iteration. We can avoid that:
each thread accumulates in a **register** (a local `float`), and writes the result to its
shared-memory slot **once**, just before the tree reduction.

**Current code:**
```cpp
blockpartialsum_smem[threadIdx.x] = 0;

__syncthreads();

for (int i = tid; i < BLOCK_SIZE; i += blockDim.x)
{
    if ((block_start + i) < N)
    {
        blockpartialsum_smem[tid] += input[block_start + i];   // smem read + write every iteration
    }
}

__syncthreads(); // tree based reduction should only start once the shared memory array is fully computed
```

**With a register accumulator:**
```cpp
float acc = 0.0f;                                // one register per thread

for (int i = tid; i < BLOCK_SIZE; i += blockDim.x)
{
    if ((block_start + i) < N)
    {
        acc += input[block_start + i];           // register only, no shared memory traffic
    }
}

blockpartialsum_smem[tid] = acc;                 // one shared-memory write per thread

__syncthreads(); // tree based reduction should only start once the shared memory array is fully computed
```

The tree reduction after this is unchanged.

**Three points when making the change:**

1. **`0.0f`, not `0`.** The `f` makes it a float literal. Plain `0` works here, but the habit
   matters: an unsuffixed literal like `0.5` is a `double`, and a `double` in an expression pulls
   the calculation into slow double-precision math on the GPU.
2. **The old zeroing and the `__syncthreads()` after it go away.** `blockpartialsum_smem[tid] = acc;`
   sets every slot, so there's nothing left to zero. (That sync wasn't needed even before: each
   thread zeroed and then accumulated into **its own** slot, and a thread always sees its own
   earlier writes. `__syncthreads()` is needed only when a thread reads data that a **different**
   thread wrote, as in the tree reduction, where thread `tid` reads slot `tid + stride`.)
3. **The write `blockpartialsum_smem[tid] = acc;` goes before the `__syncthreads()`, and every
   thread does it unconditionally.** That includes threads in the last block whose elements are
   all past `N`: their `acc` stays `0.0f`. The tree reads all `blockDim.x` slots, so a slot that
   was never written would add garbage. Keeping the `if` inside the loop and the write after the
   loop handles this.

**Expected speedup: small.** At N = 100M the kernel was already at 94% of peak DRAM bandwidth
(0.421 ms, RTX 4090), so the shared-memory traffic removed here wasn't the bottleneck. The gains
are cleaner code and one fewer barrier. Re-time after the change to confirm.

---

## 2. Why N = 100M can fail the tolerance: too many adds into one float
*Added 2026-11-26, from testing [`reduction_smem_tree.cu`](reduction_smem_tree.cu) and
[`reduction_smem_atomic.cu`](reduction_smem_atomic.cu) on an RTX 4090.*

Both kernels pass the LeetGPU check (`|got - ref| <= atol + rtol * |ref|`, atol = rtol = 1e-5,
`ref` summed in `double` on the host) for N = 1 … 15M. At N = 100M with values in [0, 1000] both fail:
error ~6.7e5 against a tolerance of 5.0e5.

**This isn't a bug; it comes from the design.** Each block adds its partial sum into `output[0]`
with one `atomicAdd`, so the final float receives N / 1024 ≈ **97,700 additions**. The running total
grows to ~5e10, and at that size neighbouring floats are 4096 apart, so each add rounds by up to
±2048. Those rounding errors pile up. The error is set by **how many additions go into one float
and how large that float is**, not by the kernel's logic.

- With values in [-1000, 1000] the sum mostly cancels (~5e6), so the rounding stays small and the
  check passes, but the margin is thin because `rtol * |ref|` is also small.
- LeetGPU's large test is N = 15M (values in [0, 1000]), which passes.
- **The fix is structural:** fewer partial sums going into the final float. A grid-stride loop
  (a fixed number of blocks, each summing many elements), or a second pass over the per-block
  partial sums. Both are the next variants on the roadmap.

---

## 3. All threads atomically adding to one address: contention and run-to-run variation
*Added 2026-11-26, from timing [`reduction_smem_atomic.cu`](reduction_smem_atomic.cu).*

| N = 100M, RTX 4090 | time | GB/s | % of 1,008 GB/s spec |
|---|---|---|---|
| `reduction_smem_tree.cu` | 0.422 ms | 948 | 94.1% |
| `reduction_smem_atomic.cu` | 2.594 ms | 154 | 15.3% |

**Why the atomic version is ~6x slower:** all 128 threads of a block `atomicAdd` into the **same
shared-memory address** (`block_sum`). Atomics to one address can't run in parallel; the hardware
does them one after another. That's 1,024 sequential adds per block, so the kernel is limited by
that serial chain, not by DRAM. The tree version does the same work with `log2(128) = 7` parallel
rounds.

**The result changes from run to run.** The order in which the atomics land isn't fixed, and
floating-point addition isn't associative, so the last bits change between runs. At N = 1024 with
values in [-1000, 1000] (sum ≈ 530), 5 runs gave errors from 1.2e-4 to 6.4e-3 against a tolerance of
5.3e-3: 2 of 5 failed. A 100M run once failed with error 9.8 against a tolerance of 4.6 (sum ≈ 4.6e5).
The tree version varies too (its per-block `atomicAdd` order isn't fixed), but much less.

Lesson: atomics on a **single** hot address serialize. Use them for the last step (one per block),
not for every element.

---

## 4. Timing a reduction: bytes, the copy reference, and the L2 cache
*Added 2026-11-26.*

- **Bytes moved = N x 4** (the input is read once; the single-float write is negligible). The D2D
  copy moves 2 x N x 4 (read + write).
- **"% of D2D copy" above 100% is normal here** (the tree reduction: 103.6% at N = 100M). A read-only
  stream is a little easier on DRAM than the copy's mix of reads and writes, so a reduction can beat
  the copy's GB/s. Compare against the spec too.
- **LeetGPU's benchmark size measures the L2 cache, not DRAM bandwidth.** N = 4,194,304 floats is
  only 16 MB, which fits in the RTX 4090's 72 MB L2. When the same input is timed over and over
  without flushing L2 (our `time_gpu()` loop), every call after the first reads the input from L2,
  so the "GB/s" is L2 bandwidth: the tree kernel shows **135% of the DRAM spec**, which DRAM can't
  deliver. `do_bench` flushes L2 before every call, so the Triton and torch numbers at this size
  *are* DRAM reads, but of a transfer too small to reach full speed (launch and ramp-up time
  dominate). Either way, **the 4M number isn't the true DRAM bandwidth**: use N = 100M (400 MB, far
  bigger than L2) for that. Whether LeetGPU's own timer flushes L2 isn't known, so its score for
  this problem may include L2 hits. See
  [`learnings/PROFILING_GENERAL.md`](../../learnings/PROFILING_GENERAL.md) §6 (do_bench flushes L2)
  and §8 (problem-size regimes).

**All variants at both sizes** (RTX 4090, 1,008 GB/s spec; medians, 3 runs each, which agreed to
within ~1 us; measured 2026-11-26):

| variant | timer | N = 4,194,304 (16 MB) | N = 100,000,000 (400 MB) |
|---|---|---|---|
| `reduction_smem_tree.cu` | `time_gpu` (L2 warm) | 12.3 us, 1,365 GB/s, **135% (L2)** | 0.422 ms, 948 GB/s, **94.1%** |
| `reduction_smem_atomic.cu` | `time_gpu` (L2 warm) | 161.8 us, 104 GB/s, 10.3% | 2.594 ms, 154 GB/s, 15.3% |
| `reduction_smem_tree_warp_shuffle.cu` (2026-11-28) | `time_gpu` (L2 warm) | 11.3 us, 1,490 GB/s, **148% (L2)** | 0.422 ms, 948 GB/s, **94.1%** |
| `reduction_warp_shuffle.cu` (2026-11-28) | `time_gpu` (L2 warm) | 11.3 us, 1,490 GB/s, **148% (L2)** | 0.422 ms, 948 GB/s, **94.1%** |
| `reduction_triton.py` (multi-pass) | `do_bench` (L2 flushed) | 36.0-36.9 us, ~460 GB/s, ~46% | 0.488 ms, 819 GB/s, 81.2% |
| `torch.sum` | `do_bench` (L2 flushed) | 32.8 us, 512 GB/s, 50.8% | 0.483 ms, 828 GB/s, 82.1% |
| D2D copy (reference) | each script's own | `cudaMemcpy` ~2,980 GB/s (L2, not DRAM); `copy_` 819 GB/s | `cudaMemcpy` 915 GB/s; `copy_` 914 GB/s |

- **At 100M the comparison is fair** (both timers read DRAM; L2 can't hold 400 MB), and the
  shared-memory tree kernel beats `torch.sum` by ~13 percentage points (94.1% vs 82.1%).
- **At 4M the CUDA and Triton/torch rows aren't comparable:** the CUDA rows read from a warm L2,
  the others from DRAM after a flush.
- **On 2026-11-28 at 4M, both warp-shuffle kernels, the tree kernel (11.3 us) and the `cudaMemcpy`
  all landed on exactly 11.3 us:** a launch/timer floor, so 4M can't tell these variants apart.
  The tree kernel's 12.3 us above is from the 2026-11-26 run.
- At 100M the tree kernel failed the tolerance in 1 of 3 runs (a small sum, -6.5e5, so a small
  `rtol x |ref|`; see §2).

---

## 5. First warp shuffle: `__shfl_down_sync` for the last 5 tree rounds
*Added 2026-11-27, from [`reduction_smem_tree_warp_shuffle.cu`](reduction_smem_tree_warp_shuffle.cu).*
Q&A notes on how the shuffle works (mask vs `width`, out-of-range lanes, partial warps):
[`learnings/WARP_SHUFFLE_GENERAL.md`](../../learnings/WARP_SHUFFLE_GENERAL.md).

The tree reduction in `reduction_smem_tree.cu` runs down to stride 1 through shared memory, with a
`__syncthreads()` after every round. Once the stride is 16 or less, all the slots still being added
belong to warp 0 (threads 0-31), so the last 5 rounds can use a warp shuffle instead:

```cpp
while (stride > 0)   // stride = 16, 8, 4, 2, 1
{
    blockpartialsum_smem[tid] += __shfl_down_sync(0xffffffff, blockpartialsum_smem[tid], stride);
    stride /= 2;
}
```

**What `__shfl_down_sync(mask, value, delta)` does:** every lane passes in `value` and gets back the
`value` of lane `lane + delta` of the **same warp**. The data moves from register to register,
without going through shared memory. It works only inside one warp (32 lanes): to combine values
from different warps you still need shared memory (or atomics).

**The mask** is a 32-bit value with one bit per lane (`0xffffffff` = all 32). The lanes set in it
must all call the same `__shfl_down_sync`, and the call waits until they have all arrived. So no
`if (tid < stride)` around it (as the shared-memory tree has): every lane in the mask has to execute
it. That wait covers **only the masked lanes of this warp**, never other warps, so it can't replace a
`__syncthreads()` when data crosses warps.

**Why the last 5 rounds need no `__syncthreads()`:** a barrier is needed only when a thread reads
shared memory that a **different** thread wrote. Here each thread reads and writes only its own slot
`smem[tid]`, and the other lane's value arrives through the shuffle, already synchronized by it.

**Lanes whose source is past lane 31 get their own value back.** At stride 16, lanes 16-31 have no
lane `+16` in the warp, so they receive their own value and double it (in the shared-memory tree,
the `if (tid < stride)` just skips them). This is harmless: each round lane 0 reads lane `stride`,
and lanes below `stride` always hold correct partial sums, so the doubled values never reach lane 0.
Warps 1-3 also run the loop on their own slots; their results are never used.

**Tested 2026-11-26 (RTX 4090):**
- On a fixed seed, the result is bit-identical to `reduction_smem_tree.cu` for every single-block
  size (N = 1 … 1025). Lane `i` adds lane `i + stride`, the same pairing as the tree, so the
  rounding is the same.
- Larger N differs only through the order of the per-block `atomicAdd`s.
- `compute-sanitizer`: memcheck 0 errors, racecheck 0 hazards.
- Same time: 0.421 ms vs 0.4211 ms at N = 100M (the kernel is DRAM-bound, and the 5 rounds were a
  tiny part of it).
- The occasional failure at N = 100M with values in [-1000, 1000] is the §2 tolerance limit, seen
  with the tree version too (1 of 10 vs 2 of 10 random runs), not the shuffle.

**Why this isn't the optimal pattern:** the values still live in the 128-float shared-memory array,
and each shuffle round reads and writes it. The usual pattern keeps the per-thread sum in a register
(§1), shuffles it within **every** warp, writes one value per warp to a small shared array
(4 floats), does one `__syncthreads()`, and lets warp 0 shuffle those 4 values. That's the next
variant.

## 6. Register shuffle + per-warp partials: the hang and the race (2026-11-28, `reduction_warp_shuffle.cu`)

Two bugs in the first version of the two-stage shuffle (every warp shuffles its register sum, lane 0
writes it to `warp_partialsum[NUM_WARPS]`, warp 0 shuffles those 4 values):

**1. The kernel hung: the loop counter was updated inside a lane guard.**

```cuda
while (new_stride > 0) {
    if (lane_id < NUM_WARPS) {      // only lanes 0..3 get in here
        ... __shfl_down_sync(mask, ...);
        new_stride /= 2;            // lanes 4..31 never halve their copy
    }
}
```

`new_stride` is a local variable, so **each thread has its own copy**. Lanes 4–31 never reach the
halving, so their loop never ends. Since Volta, lanes in a warp are scheduled independently, so they
just spin forever, the kernel never finishes, and the host blocks in `cudaDeviceSynchronize()`.
Fix: put the guard **around** the loop (`if (active) { while (...) {...} }`), so every thread that
enters the loop also updates its counter. Rule: a loop's exit condition must be updated by every
thread that runs the loop.

**2. Race between the two stages: a `__syncthreads()` was missing.** Lane 0 of each of the 4 warps
writes `warp_partialsum[warp_id]`, then warp 0 reads all 4 entries. Without a barrier, warp 0 can
read an entry before warps 1–3 have written it. `__syncthreads()` between the writes and warp 0's
reads fixes it. (`compute-sanitizer --tool racecheck`: 0 hazards after the fix.)

**Side note: lanes outside the mask.** With `mask = 0b1111` and stride 2, lane 2 asks for lane 4's
value, but lane 4 isn't in the mask, so the result is undefined. That's harmless here because only
lane 0's final value is used, and lane 0 only ever reads from lanes 1 and 2.

**Later cleanup (2026-11-28): no guard, full mask.** Warp 0 now loads into a register with a
ternary, `float val = (lane_id < NUM_WARPS) ? warp_partialsum[lane_id] : 0.0f;`, and all 32 lanes
run the shuffle loop from stride 16 with mask `0xffffffff`. The guard on the *load* is all that's
needed: the extra lanes hold 0, which adds nothing. This removes the `if`, the `__ballot_sync`, the
out-of-mask reads above, and the power-of-2 assumption on `NUM_WARPS` (any `NUM_WARPS` up to 32
works). Same speed (0.422 ms at 100M), racecheck and memcheck clean.

---

## 7. Grid-stride: fewer `atomicAdd`s, better accuracy (2026-12-02, `reduction_grid_stride.cu`)

A fixed grid of `numSMs x blocksPerSM` = 128 x 12 = **1,536 blocks** (from the occupancy API, see
[`CUDA_CPP_GENERAL.md`](../../learnings/CUDA_CPP_GENERAL.md) §11), each thread summing ~509 elements
in a register through a grid-stride loop, then the same two-stage warp shuffle as §6 and one
`atomicAdd` per block. RTX 4090, N = 100M, seed 42 (tolerance ~49).

**Accuracy: this is the fix for §2.** `output[0]` now receives 1,536 additions instead of ~97,700.

| variant | `atomicAdd`s into `output[0]` | abs error (several runs) |
| --- | --- | --- |
| `reduction_warp_shuffle.cu` | ~97,700 | 15-51 |
| `reduction_grid_stride.cu` | 1,536 | 0.8-7.2 |

The improvement comes from the per-thread **register** sums: the large running total in
`output[0]` gets few additions, so it rounds few times. The result still changes slightly from run
to run, because the order of the 1,536 atomics changes. For bit-identical results, use a second pass:
per-block partials into a buffer, then one small block sums them.

**Speed: about the same (425 us vs 422 us).** At 100M both are limited by DRAM bandwidth, and fewer
blocks don't reduce the bytes read. The ~3 us (0.7%) gap is at the end of the kernel: with exactly
one block per resident slot, all 1,536 blocks start together and finish together, so every SM does
its final shuffle + `atomicAdd` at the same moment while no loads are running. With more blocks, a
new block starts as soon as one finishes and the final reductions overlap with other blocks' loads:

| blocks (`maxBlocks` x) | time at N = 100M |
| --- | --- |
| 1,536 (x1) | 425.0 us |
| 3,072 (x2) | 425.0 us |
| 6,144 (x4) | 422.9 us |
| 24,576 (x16) | 423.9 us |
| 98,304 (x64, about the old kernel's 97,657) | 421.9 us |

The file keeps x1 (fewest atomics) with a commented-out `* 16`.

**Bug on the way (from editing the block-stride kernel):** `input[block_start + i]` with
`i` already starting at the global thread id. Wrong sum (error 22,430), out-of-bounds reads at the
end of the array, and 439 us instead of 425 (every warp's read shifted off its 128-byte boundary).
Details in `CUDA_CPP_GENERAL.md` §11.4.

**To revisit: loop unrolling and "loads in flight".** Claude tested a scratch copy with
`#pragma unroll 4` on the grid-stride loop; the time didn't change (425 us). Not yet understood
here: what unrolling is, what "loads in flight per thread" means, and why it didn't matter at full
occupancy (48 warps per SM). Come back to this before writing it up as a learning.

---

## 8. To revisit: floating-point error arithmetic, and how to use `atol` / `rtol`

*Added 2026-12-02 as an open question, not a lesson yet. The user wants to understand this in a later
session (possibly a new Claude session), so the context is written out here.*

**The sentence that triggered it** (header of [`reduction_grid_stride.cu`](reduction_grid_stride.cu)):
"far fewer atomicAdds ... so the float32 rounding error at 100M drops from ~37 to ~2-7 (tolerance ~49)".

**Where those three numbers come from.** All three are at N = 100M, values uniform in [-1000, 1000],
`mt19937 gen(42)`, RTX 4090, reference `ref` summed in `double` on the host (`main()` of each `.cu`):

| number | what it is | how it was obtained |
| --- | --- | --- |
| **~49** | the allowed error: `tol = atol + rtol * abs(ref)` | **computed**: atol = rtol = 1e-5 (LeetGPU's values), ref = -4,890,854.23, so tol = 1e-5 + 1e-5 x 4,890,854.23 = 48.9 |
| **~37** | `abs(got - ref)` for `reduction_warp_shuffle.cu` | **measured**, one run on 2026-12-02 (got -4,890,817.0). Over several runs it was 15-51, so it sometimes fails (§2) |
| **~2-7** | `abs(got - ref)` for `reduction_grid_stride.cu` | **measured**, ~8 runs on 2026-12-02: 0.77 to 7.23 |

So 37 and 2-7 are **observations**, not predictions. What's not understood yet is how to *estimate*
them in advance, and why they vary run to run.

**Questions to work through:**
1. Float32 basics: 24-bit mantissa, machine epsilon (2^-23, about 1.19e-7), the spacing between
   neighbouring floats ("ulp") and how it grows with magnitude (at ~5e10 neighbours are 4096 apart, §2).
2. Rounding error of one addition (at most half an ulp of the result), and how errors build up over
   many additions: worst case grows with the number of adds, random-sign errors grow more like
   sqrt(number of adds). Why the size of the **running total** matters more than the inputs.
3. Apply that to the kernels: per-thread register sums (8 elements in `reduction_warp_shuffle.cu`,
   ~509 in `reduction_grid_stride.cu`), the warp shuffles, then ~97,700 vs 1,536 `atomicAdd`s into
   `output[0]`. Can the observed 15-51 and 0.8-7 be estimated from that?
4. Why the result changes run to run: `atomicAdd` order changes, and float addition isn't associative
   (`(a + b) + c != a + (b + c)` in general).
5. **`atol` and `rtol`.** The usual check is `abs(got - ref) <= atol + rtol * abs(ref)`:
   - `rtol` (relative) scales with the size of the answer: "agree to about 5 significant digits" for 1e-5.
   - `atol` (absolute) is a floor that matters when the answer is near 0, where `rtol * abs(ref)` would be ~0.
   - Why the [-1000, 1000] test is harder than [0, 1000]: the sum cancels to ~5e6 instead of ~5e10, so
     `rtol * abs(ref)` is tiny, while the rounding error still comes from the large partial sums.
   - How to choose tolerances for a reduction, given that the error grows with N.
6. **Different tools, different defaults** (verified 2026-12-02):
   - LeetGPU: atol = rtol = 1e-5, float64 reference.
   - `torch.testing.assert_close` for float32: rtol = 1.3e-6, atol = 1e-5.
   - `triton.testing.assert_close`: atol = **1e-2**, rtol = **0** by default.
     [`reduction_triton.py`](reduction_triton.py) passes `rtol=1e-5` and leaves atol at 1e-2.
   - `numpy.isclose` / `allclose`: same formula, `abs(a - b) <= atol + rtol * abs(b)` (not
     symmetric: `b` is the reference).

**Starting points:** §2 (the ±2048 rounding example at ~5e10), §3 (run-to-run variation), §7
(grid-stride accuracy table), and the check at the end of `main()` in any `.cu` here.
