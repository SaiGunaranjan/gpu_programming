# softmax: CUDA C++ learnings

What writing the CUDA C++ softmax taught. General CUDA lessons are in
[`learnings/CUDA_CPP_GENERAL.md`](../../learnings/CUDA_CPP_GENERAL.md), and the shuffle Q&A is in
[`learnings/WARP_SHUFFLE_GENERAL.md`](../../learnings/WARP_SHUFFLE_GENERAL.md). The math (one
reduction over (max, denominator) pairs) is in [`LEARNINGS_TRITON.md`](LEARNINGS_TRITON.md) §1.

*Added 2026-12-22, from debugging stage 1 (`softmax_denom_max_kernel`) in [`softmax_two_kernel.cu`](softmax_two_kernel.cu).
§7-9 (N = 1, stage 2, the check) added 2026-12-23. §10 (threads that don't divide the block) added 2026-12-24.*

**How stage 1 works.** Each block takes 1024 (max, denominator) pairs and walks through them in
windows of 256, one element per thread. For each window it finds the max (shuffle inside each warp,
then warp 0 combines the warps), rescales the denominators to that max, and sums them the same way.
`solve()` repeats passes until one pair is left.

Line numbers in the quoted reports are from the time of the bug, not from the current file.

**The bugs, in the order they were found:**

| # | Symptom | Found with | Cause | Hint that helped | Fix |
| --- | --- | --- | --- | --- | --- |
| 1 | `identifier "old_max" is undefined` | compiler | declared inside an `if { }` | where does a variable's life end? An `if` controls who uses it, not who has it | declare at the top of the kernel (§2) |
| 2 | races on `warp_max` and `warp_denom_sum` | `racecheck` | warp 0 read the other warps' results without a barrier | none: the `racecheck` report named both lines | two `__syncthreads()` (§3) |
| 3 | out-of-bounds read of `old_denom` | `memcheck` | buffer allocated for 1 float, 2 needed | is the index wrong, or the buffer size? Read the *first* error in the report | allocate enough floats (§4) |
| 4 | denominator exactly 2x too big for some N | comparing with the host | shuffles and barriers inside `if (global_idx < num_ele)` | what do the full mask and `__syncthreads()` expect from the threads that skipped the `if`? Which lines really need the check? | guard only the loads, neutral values elsewhere (§5) |
| 5 | garbage output for N = 1 | `initcheck` | the pass loop never ran, so `old_denom` was never written | *should I start?* and *should I continue?* are separate questions | `(num_ele > 1) \|\| FIRST_PASS` (§7) |
| 6 | "Softmax incorrect", but the output was right | comparing with a `double` reference | the check used `!=` on floats | do CPU `exp` and GPU `__expf` agree to the last bit? | compare with a tolerance (§9) |
| 7 | wrong output when `threadsPerBlock` doesn't divide `BLOCK_SIZE` | comparing with a `double` reference | some threads left the window loop early | the loop condition decides two things: does this thread *run* the window, and does it *have an element*? How many windows should every thread run? | every thread runs every window, only the loads are guarded (§10) |
| 8 | the kernel never finished, for every size | it hung | the `while` loop's counter was never increased | which variable decides when the loop stops, and where does it change? | a `for` loop (§10) |

---

## 1. `compute-sanitizer` + `-lineinfo`: the tool names the line

```bash
nvcc -arch=native -lineinfo softmax_two_kernel.cu -o softmax
compute-sanitizer --tool memcheck  ./softmax    # out-of-bounds accesses, failed CUDA API calls
compute-sanitizer --tool racecheck ./softmax    # shared-memory races
compute-sanitizer --tool initcheck ./softmax    # reads of global memory that was never written
```

**`-lineinfo` is what makes the report useful.** The same race, compiled without and with it:

```
Race reported between Write access at void softmax_denom_max_kernel<...>(...)+0x3b0
Race reported between Write access at void softmax_denom_max_kernel<...>(...)+0x3b0 in softmax_two_kernel.cu:76
```

Without it you only get an offset into the machine code. It keeps the optimizations on, unlike `-G`.

**How to read a report:**
1. **Start with the first error.** Later ones are often just consequences of it (§4).
2. **The reported line is where the problem shows up**, not always where it was caused (§4).
3. **Read the address lines.** "1 bytes after the nearest allocation ... of size 4 bytes" says how big
   the buffer really is.

**What each tool can't tell you:**

| Bug | `racecheck` | `memcheck` | Output |
| --- | --- | --- | --- |
| missing barrier (§3) | **reports it** | not its job | can look **correct** |
| buffer too small (§4) | 0 hazards | **reports it** | wrong |
| skipped shuffles and barriers (§5) | not its job | **0 errors** | **wrong** |

So run the tools **and** compare against a reference. Neither replaces the other.

## 2. A variable lives only inside its `{ }`

```cpp
if (local_tid == 0)
{
    float old_max = -INFINITY;     // born here ...
}                                  // ... gone here

if (lane_id == 0) new_max = fmaxf(max_across_warps, old_max);   // error: "old_max" is undefined
```

**The thinking behind the bug:** only thread 0 needs `old_max`, and every use is also on thread 0, so
declaring it only for thread 0 should work.

**Hint:** would `if (x == 0) { int a = 5; }  if (x == 0) { printf("%d", a); }` compile in plain C++?

**Why it fails:** this is ordinary C++ scope and has nothing to do with threads. `local_tid` is known
only at run time. The compiler doesn't compare the two conditions, it only checks whether the name is
declared in the current or an enclosing `{ }`.

**Fix:** declare it at the top of the kernel, for every thread.

```cpp
float old_max = -INFINITY;
float old_denom_sum = 0.0f;
```

Every thread gets its own private copy, and only thread 0 updates its copy. The unused copies do no
harm. **An `if` controls which threads *use* a variable, not which threads *have* it.** Shared memory
isn't needed either, because no other thread reads these values.

## 3. Lane 0 writes, warp 0 reads: that needs a barrier

```cpp
if (lane_id == 0) warp_max[warp_id] = reg_val;      // written by lane 0 of EVERY warp

__syncthreads();                                    // <- was missing

if (warp_id == 0)
    float max_across_warps = lane_id < num_warps ? warp_max[lane_id] : -INFINITY;   // read by warp 0
```

The same pattern appears again with `warp_denom_sum`, so it needed a second barrier.

**How it was found:** `racecheck` with `-lineinfo` named both lines, the write and the read:

```
Error: Race reported between Write access at ... softmax_two_kernel.cu:76
    and Read access at ... softmax_two_kernel.cu:85 [224 hazards]
```

**Why the shuffle doesn't cover this:** `__shfl_down_sync` makes the lanes of **one warp** wait for
each other. Here warp 0 reads what **other warps** wrote, and only `__syncthreads()` waits for the
whole block.

**A correct answer doesn't prove there's no race.** With either barrier removed, N = 2000 still
printed the right max and denominator (checked 2026-12-22, NVIDIA L4), while `racecheck` reported the
race. The other warps just happened to finish first.

The third barrier, after `new_max` is computed, is the same rule: warp 0 writes it, every warp reads it.

## 4. Out-of-bounds read: the index was right, the buffer was too small

```
Invalid __global__ read of size 4 bytes
    at softmax_denom_max_kernel ... in softmax_two_kernel.cu:113       <- reg_denom = old_denom[global_idx];
    by thread (1,0,0) in block (0,0,0)
    Address ... is out of bounds
    and is 1 bytes after the nearest allocation ... of size 4 bytes
```

**Hints:** thread 1 reads `old_denom[1]`, and pass 2 really has 2 elements (N = 2000 → 2 blocks). So is
the index wrong, or the buffer? And what was the *first* error in the report?

**Cause:** `old_denom` was allocated for 1 float, because pass 1 doesn't use it. The first error was
actually this one, before the bad read:

```
cudaErrorInvalidValue "invalid argument" on CUDA API call to cudaMemcpy
```

After pass 1, `solve()` copied 2 floats into the 1-float buffer. The copy failed, and nobody noticed:
**CUDA calls return an error code, they don't stop the program.**

**Why the same idea worked in Triton:**

| | What it does | Size |
| --- | --- | --- |
| Python: `old_denom = new_denom` | the name now refers to the new tensor | the new tensor's |
| C++: `cudaMemcpy(old_denom, new_denom, ...)` | copies bytes into the **old** buffer | still the old one |

**Fix:** allocate `old_denom` with N floats. That is more than needed: it is first filled after pass 1,
with one float per block, so `ceil(N / BLOCK_SIZE)` is enough.

**C++ pointers can be re-pointed too.** `old_denom = new_denom;` is legal and copies only the address.
Swapping the two pointers after each pass would avoid the copies. How that works and what to watch for:
[`CUDA_CPP_GENERAL.md`](../../learnings/CUDA_CPP_GENERAL.md) §12.4.

## 5. Guard the loads, not the shuffles and barriers

This was the most important one. The whole loop body was inside the bounds check:

```cpp
// WRONG
if (global_idx < num_ele)
{
    vals[...] = old_max_val[global_idx];
    ... __shfl_down_sync(0xffffffff, ...);     // the mask promises that all 32 lanes come here
    ... __syncthreads();                       // needs every thread of the block
}
```

In a partly filled window, the threads past the end skip everything. In pass 2 of N = 2000, only 2 of
the 256 threads went in. That breaks two promises:

- **`__shfl_down_sync(0xffffffff, ...)`**: every lane in the mask must make the call. Reading from a
  lane that didn't is **undefined**: a wrong value, a hang, or something that looks fine.
- **`__syncthreads()`**: every thread of the block must reach it, or none.

**What it looked like.** The host denominator is 1.582 in every row:

| N | Device denominator |
| --- | --- |
| 1000, 1024, 1025, 2048 | 1.582 (correct, partly by luck) |
| 1500, 2000, 3000, 41000, 500000 | **3.164** (exactly 2x) |

`memcheck` reported 0 errors on the wrong runs, because no access was out of bounds.

This is not a race. A race is two threads touching the same memory without ordering. Here some threads
never show up at all.

**Two possible fixes, and why the mask is the wrong one:**
- **Shrink the mask** to the lanes that have data. This doesn't help `__syncthreads()`, which has no
  mask. Also, a warp with no data would never write its `warp_max[warp_id]`, and warp 0 reads the
  entries of all the warps.
- **Move the guard** so that every thread takes part. This is the fix that was used.

**Fix:** only the two global reads need the check. Threads without an element supply a **neutral
value**, one that can't change the result.

```cpp
if (global_idx < num_ele)
    vals[i % blockDim.x] = old_max_val[global_idx];
else
    vals[i % blockDim.x] = -INFINITY;          // never changes a max

...shuffles and barriers, run by every thread...

float reg_denom;
if (global_idx < num_ele)
    reg_denom = old_denom[global_idx];
else
    reg_denom = 0.0f;                          // never changes a sum
```

- The `else` for `vals` matters: the array is reused for every window, so without it a thread past the
  end would leave the **previous** window's value there.
- In the first pass no `0.0f` is needed: `exp(-INFINITY - new_max)` is already 0.
- Triton does the same: masked lanes load `-inf` and 0 ([`LEARNINGS_TRITON.md`](LEARNINGS_TRITON.md) §1).

**Rule: put the bounds check on the memory access. Shuffles and barriers stay outside it.**

## 6. Test with data that can fail

The test input was `1, 2, ..., N`. Its max is always the last element, so `exp(x - max)` is almost 0
everywhere else, and the denominator is 1.582 for any large N. A block could drop its whole result
without changing the answer.

Better inputs: random values in (-10, 10) as LeetGPU uses, all equal (denominator = N exactly),
descending, and one large value at the front. Compute the reference in `double`. Also choose N to
hit partly filled windows (1500, 2000), not just powers of two.

**Result after the fixes** (2026-12-22, NVIDIA L4): correct on all four kinds of input for N = 2 to
5,000,000, with a worst relative error of 2.3e-7 (LeetGPU allows 1e-5). `memcheck`, `racecheck` and
`initcheck` were clean on the `1..N` input for N = 2 to 1,050,000. N = 1 was still open at that point
(fixed since, §7).

## 7. N = 1: the loop must run at least once
*Added 2026-12-23.*

**Symptom:** for N = 1 the output was garbage. `while (num_ele > 1)` never ran, so nothing ever wrote
`old_denom`, and stage 2 divided by uninitialized memory.

**The kernel already handled N = 1.** In the first pass, thread 0 computes `exp(x - x) = 1`. The other
255 threads hold `-INFINITY` and add `exp(-INFINITY - x) = 0`. So it writes max = x and denominator = 1,
without reading `old_denom`. It just never got launched.

| Loop condition | What happens |
| --- | --- |
| `while (num_ele > 1)` | N = 1 never enters |
| `while (num_ele >= 1)` | **never ends, for any N**: `num_ele` settles at `ceil(1 / 1024) = 1` |
| `while ((num_ele > 1) \|\| FIRST_PASS)` | correct, **the fix used** |
| `do { ... } while (num_ele > 1);` | also correct |

*Should I start?* and *should I continue?* are two different questions. A plain `while` uses one condition
for both. Here the answer to the first is always yes.

Setting `old_denom[0] = 1` before the loop would be another way, but `cudaMemset` can't write `1.0f`
([`CUDA_CPP_GENERAL.md`](../../learnings/CUDA_CPP_GENERAL.md) §12.3).

## 8. Stage 2: give the kernel the buffers it already has
*Added 2026-12-23, from `softmax_kernel`.*

After the last pass, `old_max_val[0]` and `old_denom[0]` hold the final max and denominator, in GPU
memory. The first version copied each into its own 1-float buffer (`max_val_d`, `denom_d`) and passed
those to `softmax_kernel`. The kernel only reads element 0, so it can take the originals:

```cpp
softmax_kernel<BLOCK_SIZE><<<blocksPerGrid, threadsPerBlock>>>(input, output, N, old_max_val, old_denom);
```

That removes two `cudaMalloc`, two `cudaMemcpy` and two `cudaFree` calls, and the
`cudaDeviceSynchronize()` before the copies. The sync inside the pass loop isn't needed either ([`CUDA_CPP_GENERAL.md`](../../learnings/CUDA_CPP_GENERAL.md)
§4.2). Checked in a test copy: still correct on all 56 cases. `softmax_two_kernel.cu` now does all of this.

**Alternatives that were considered:**
- `max_val_d = old_max_val[0]` in `solve()`: the CPU can't read a GPU address, so it crashes (general §12.1).
- Passing `max_val` and `denom` as plain floats: works, but the CPU must first wait for the GPU and copy
  them back (general §12.2).

The saving is tiny at large N, since each copy is 4 bytes. At LeetGPU's N = 500,000 the whole run is
short, so every extra call is a bigger share of it.

## 9. "Softmax incorrect" from a correct kernel: the check was wrong
*Added 2026-12-23.*

The first full run printed `expected 0.000000, got 0.000000` and `83 of 2000 elements differ`. The
kernel was right. The check in `main` had two problems, and fixing it can add a third:

1. **`!=` between floats.** `exp` on the CPU and `__expf` on the GPU don't agree to the last bit. The
   worst relative difference was 3.4e-6, inside LeetGPU's 1e-5
   ([`CUDA_CPP_GENERAL.md`](../../learnings/CUDA_CPP_GENERAL.md) §3.1).
2. **`%f` hides small numbers.** It prints 6 decimals, so everything here showed as 0. Use `%e` or `%g`.
3. **A large `atol` accepts anything.** Softmax outputs get tiny as N grows, so `atol = 1e-5` can pass
   an all-zero output. Rely on `rtol`. See [`LEARNINGS_TRITON.md`](LEARNINGS_TRITON.md) §2.

`main` now uses a tolerance and reports "Softmax correct". Which types to use, why the reference should be
computed in `double`, and which wrong outputs this check still lets through (all NaN, and zeros at large N):
[`CUDA_CPP_GENERAL.md`](../../learnings/CUDA_CPP_GENERAL.md) §3.3.

**Result** (2026-12-23, NVIDIA L4), against a `double` reference: all 56 cases correct at `rtol = 1e-5`,
for N = 1 to 5,000,000 on five kinds of input, plus LeetGPU's `[1000, 1, 2, 3]`. Worst relative error 3.7e-6.

## 10. When `threadsPerBlock` doesn't divide `BLOCK_SIZE`: separate "runs" from "has an element"
*Added 2026-12-24.*

The window loop used to be `for (int i = local_tid; i < BLOCK_SIZE; i += blockDim.x)`. With 256 threads and
`BLOCK_SIZE` = 520, the last window has 8 elements, so only 8 threads (all in warp 0) ran it. If the block is
smaller than the thread count, some threads never enter the loop at all.

**What went wrong.** Warps 1 to 7 skipped the last window, so they didn't write `warp_denom_sum`. Warp 0 still
read their slots and got the sums of the **previous** window, which were then counted twice. With 520 equal
inputs, the denominator should be 520:

| | elements counted | denominator |
| --- | --- | --- |
| windows 1 and 2 | 256 + 256 | 512 |
| window 3, the 8 real elements | 8 | 520 |
| window 3, leftovers of warps 1-7 | 7 x 32 = 224 | **744** (measured) |

The shuffles were wrong too: lane 0 reads lane 16, which wasn't there. `synccheck` reported 0 errors on the
wrong runs, so only a check against a correct reference found this.

**First idea: reset `vals` to `-INFINITY` before the loop and after every window.** This changes nothing. Each
thread reads only its own `vals` slot, right after writing it, so a leftover there can't reach the result.
When looking for leftovers, ask **who reads this slot, and did someone write it in this window?** Here that
points at `warp_max` and `warp_denom_sum`.

**Second idea: change the shuffle mask.** Not enough, for the same reasons as in §5: a barrier has no mask, and
lane 0's first shuffle would read lane 16, which isn't in the smaller mask.

**The fix is §5 again, one level up.** Two changes:
1. The loop runs `ceil(BLOCK_SIZE / blockDim.x)` windows for **every** thread, so the full mask and the barriers stay
   correct.
2. Both global loads also check `i < BLOCK_SIZE`. Threads without an element supply -INFINITY or 0.

The general pattern is in [`CUDA_CPP_GENERAL.md`](../../learnings/CUDA_CPP_GENERAL.md) §4.1e.

**A bug on the way:** the first version was a `while (count < num_loops)` loop that never increased `count`, so it
hung, even for sizes that divide evenly. In a `for` loop the counter's start, limit and update are on one line,
which makes this hard to forget. When a kernel hangs for every size, check the loop before the logic.

**Result** (2026-12-24, NVIDIA L4), 44 cases per row (N = 1 to 1,050,000, four kinds of input, `double` reference):

| threads / `BLOCK_SIZE` | old loop | new loop |
| --- | --- | --- |
| 256 / 1024, 256 / 512 (divides) | 44 | 44 |
| 256 / 520 | 11 | 44 |
| 128 / 520 | 15 | 44 |
| 64 / 520 | 16 | 44 |
| 256 / 300 | 11 | 44 |
| 256 / 100 (block smaller than the threads) | 35 | 44 |
| 96 / 1024 | 17 | 44 |

The new loop also passes for 32 / 33, 32 / 1024, 512 / 520, 1024 / 520, 1024 / 100 and 1024 / 1024, and
`memcheck` and `racecheck` are clean. Speed at 256 / 1024 is unchanged.
