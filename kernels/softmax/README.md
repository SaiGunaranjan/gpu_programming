# softmax

Softmax of a 1-D float32 array of length N:
`output[i] = exp(input[i] - max) / sum_j exp(input[j] - max)`, where `max` is the largest input.

Source: LeetGPU -- https://leetgpu.com/challenges/softmax

`solve(input, output, N)`, with `1 <= N <= 500,000`. LeetGPU checks the result against
`torch.max` / `torch.exp` / `torch.sum` with `atol = rtol = 1e-5`, and creates `output` with
`torch.empty`. Its tests include N = 1 (`[5.0]`), all-equal values, and a large max
(`[1000, 1, 2, 3]`, which overflows `exp` without the max subtraction).

Subtracting the max keeps every `exp` argument at or below 0, so nothing overflows. The kernel needs
two numbers from the **whole** array (the max and the denominator) before it can write any output,
so it is a reduction followed by an element-wise pass. The **online softmax** trick (carry a running
max and a denominator that is rescaled whenever the max grows) lets max and denominator be found in
one reduction instead of two. It is the core of FlashAttention.

Memory-bound. A two-kernel version moves at least 3 x N x 4 B (read input for the reduction, read it
again and write output for the normalize pass).

## Variants

| File | Description | Status |
| --- | --- | --- |
| `softmax_triton_two_kernel.py` | Triton, two kernels. **Stage 1** (`softmax_denom_max_kernel`, run in passes): each program takes a `BLOCK_SIZE` (1024) slice of (max, denominator) pairs, finds the slice's max `m`, and rescales every denominator to it: `d = sum d_i * exp(m_i - m)`. It writes one (max, denominator) pair per program. `solve()` repeats passes until one pair is left (about log_1024(N) passes: 2 for N = 500,000). The first pass (`FIRST_PASS: tl.constexpr` = True) treats every element as (input[i], 1) without loading any denominators, so it reads only the input (20 → 12 bytes moved per element; see "Performance"). **Stage 2** (`softmax_kernel`): `exp(x - max) / denom` per element. Correct vs a float64 reference at LeetGPU's tolerance for N = 1 ... 10M (checked 2026-12-11). The final pass reads the last `old_*` pair, so N = 1 (no passes) works. | correct, timed |
| `softmax_two_kernel.cu` | CUDA C++, the same two stages. **Stage 1**: each block reduces 1024 (max, denominator) pairs in windows of `threadsPerBlock` (256 by default), one element per thread: `__shfl_down_sync` inside each warp, then warp 0 combines the per-warp results through shared memory, and the running denominator is rescaled whenever the max grows. `solve()` repeats passes until one pair is left; the first pass reads only the input, and always runs, so N = 1 works. **Stage 2**: `exp(x - max) / denom` per element. Correct vs a float64 reference at `rtol = 1e-5` for N = 1 ... 5,000,000 on five kinds of input (checked 2026-12-23, worst relative error 3.7e-6), and with 32, 64, 128, 256, 512 and 1024 threads per block (checked 2026-12-24, N = 1 ... 1,050,000). `threadsPerBlock` doesn't have to divide `BLOCK_SIZE`. See [`LEARNINGS_CUDA_CPP.md`](LEARNINGS_CUDA_CPP.md). | correct, not timed |

## Benchmark shape

**N = 100,000,000 floats** in `main` (400 MB in, 400 MB out), above LeetGPU's limit of 500,000 on
purpose: LeetGPU's N = 500,000 is 2 MB, which **fits in the L2 cache** (72 MB on the RTX 4090), so
it can't show DRAM speed (as in the reduction, [`../reduction/README.md`](../reduction/README.md),
"Benchmark shape"). 500,000 is timed too, because it is what LeetGPU measures.

## Performance

One row per revision; see the timing method in [`../README.md`](../README.md#timing-method).
Measured 2026-12-11 with `triton.testing.do_bench(warmup=50, rep=500)`, median of 3 runs (the runs
agreed to within 1 us), input `torch.randn` with seed 42. The script's own timing block (`main`,
same format as the other Triton operators: median / min / mean, effective GB/s, % of spec and of the
D2D copy) reproduces them: 1,311.7 us for Triton, 3,454.0 us for torch, 877.6 us for the copy.

**Why two GB/s columns here.** In the earlier operators (vector add, ReLU, transpose, reduction)
every version moved the same bytes, so GB/s = bytes / time ranked the versions exactly like time
did: faster always meant more GB/s. Here the versions move **different** amounts (20, 12 and 24 B
per element), so time and actual GB/s can disagree: the first version has the higher actual GB/s
but is slower. Effective GB/s puts every row back on the same byte count.

How the columns are computed:
- **Actual GB/s** = bytes the variant really moves (column "B/elem" x N) / time. It shows how busy
  DRAM was, not how much useful work was done.
- **Effective GB/s** = the bytes the job needs at minimum (12 B per element for a two-kernel
  softmax: read, read again, write) / time. Same numerator for every row, so it ranks the rows the
  same way as time does.
- **% of spec** = GB/s / 1,008 GB/s, the theoretical DRAM peak below (10501 MHz x 2 x 48 B), for
  each of the two GB/s columns. Example: 916 / 1,008 = 90.8%.
- **% of torch** = torch time / variant time, so above 100% = faster than torch. Example:
  3.4570 / 1.3106 = 263.8%, i.e. 2.64x faster. (Same definition as in the other operators.)

### Measured on

| | |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4090, compute capability 8.9 (sm_89) |
| SMs, L2 | 128 SMs, 72 MB L2 |
| Memory | 24 GB GDDR6X, 384-bit bus, 10501 MHz |
| Theoretical peak DRAM BW | 10501 MHz x 2 x 48 B = **1,008 GB/s** |
| Practical peak (D2D copy) | `y.copy_(x)`, 100M floats: 0.8755 ms, **914 GB/s** (90.7% of spec) |
| Software | driver 595.112.07, CUDA 12.8, torch 2.8.0+cu128, Triton 3.4.0 |
| Launch config | BLOCK_SIZE 1024, 4 warps (default), both kernels |

### N = 100,000,000

| Variant (file @ commit) | Change | B/elem | Time (ms) | Actual GB/s (% of spec) | Effective GB/s, 12 B/elem (% of spec) | % of torch |
| --- | --- | --- | --- | --- | --- | --- |
| `softmax_triton_two_kernel.py` @ `959defc` | first version: `torch.ones(N)` starting denominators | 20 | 2.1443 | 933 (92.5%) | 560 (55.5%) | 161.2% |
| `softmax_triton_two_kernel.py` @ `5f196c2` | `FIRST_PASS` constexpr: first pass reads only the input | 12 | **1.3106** | 916 (90.8%) | **916 (90.8%)** | **263.8%** |
| torch: `max`, `exp`, `sum`, divide (LeetGPU's reference) | baseline | 24 | 3.4570 | 694 (68.9%) | 347 (34.4%) | 100% |
| `y.copy_(x)` | reference: one copy | 8 | 0.8755 | 914 (90.7%) | | |

- **5 movements → 3.** Each movement is 4 B per element. Before: write the ones, read input + ones
  (stage 1, pass 1), read input + write output (stage 2) = 20 B. After: read input (stage 1), read
  input + write output (stage 2) = 12 B, the minimum for two kernels.
- **It now runs at copy speed:** stage 2 is one copy (0.8755 ms) and stage 1 is a read-only half
  copy (0.438 ms); together 1.313 ms, against 1.3106 ms measured. Both versions run at ~91-93% of
  spec, so the 1.64x speed-up comes entirely from moving fewer bytes.
- **Why the first row's actual GB/s is *higher* although it is slower.** Both versions keep DRAM
  at about its limit, so actual GB/s is about the same; the first one just spends 8 of its 20 bytes
  per element on wasted traffic (writing the ones, then reading them back), so it takes longer. It is
  even slightly higher because part of its time is the `torch.ones(N)` fill, and a write-only fill
  runs faster than a copy (957 vs 914 GB/s measured). **Time decides which version is better**; to
  compare on a bandwidth scale, use effective GB/s (560 → 916).
- **Torch baseline:** `torch.softmax(x, dim=0)` on one 100M-long row takes 24.6 ms (49 GB/s, as if
  one block handled the whole row), so the baseline is LeetGPU's reference formula, which runs 4
  kernels and moves 24 B per element. The later stage-1 passes and the scalar loads are negligible.
- **An intermediate version** created the 1-element `old_denom` with `torch.tensor([1], device=
  'cuda')`: 1.3783 ms here, and 8x slower at 500k (below). See
  [`LEARNINGS_TRITON.md`](LEARNINGS_TRITON.md) §4.

### N = 500,000 (LeetGPU's size; fits in L2)

| Variant (file @ commit) | `do_bench` (ms) | back-to-back wall time per call (ms) |
| --- | --- | --- |
| `softmax_triton_two_kernel.py` @ `959defc` | 0.0205-0.0215 | 0.152 |
| `softmax_triton_two_kernel.py` @ `5f196c2` | 0.0195-0.0205 | 0.148 |
| (intermediate: `torch.tensor([1], device='cuda')`) | 0.1792 | 0.174 |
| torch: `max`, `exp`, `sum`, divide | 0.0266 | 0.061 |
| `y.copy_(x)` | 0.0113 | 0.009 |

- At this size the bytes barely matter: the input is read from L2 in stage 2 (`do_bench` flushes L2
  before each call, not between the kernels inside it), and the time is mostly launches.
- **Wall time is host-bound** (~0.15 ms vs ~0.02 ms of GPU time): Python allocations (`torch.full`
  per pass) and 3 launches per call. `do_bench` hides it
  ([`../reduction/LEARNINGS_TRITON.md`](../reduction/LEARNINGS_TRITON.md) §3). That's the next
  step (buffers allocated once, no fills).

## Open issues

- **The check in `main` still passes an all-zero output.** It uses `atol = rtol = 1e-5`, and an
  element passes if it is within `atol + rtol * |ref|`. At `main`'s N = 100M every output is below
  1.8e-6, so `atol` alone covers them all. `atol = 0` catches it. See
  [`LEARNINGS_TRITON.md`](LEARNINGS_TRITON.md) §2.
- **Host overhead (deferred, user's decision 2026-12-11; revisit later):** per call, 2 `torch.full` per pass (each launches a fill kernel) plus the
  1-element `old_denom`, and 1 launch per pass plus the normalize kernel. Next step: allocate the
  pass buffers once (two buffers, ping-pong, or one per level: a pass can't write into the buffer
  it reads) and skip the fills, since the kernel writes every slot it later reads.
  `do_bench` hides it ([`../reduction/LEARNINGS_TRITON.md`](../reduction/LEARNINGS_TRITON.md) §3).
- **`softmax_two_kernel.cu`:**
  - **The check in `main` is still too loose (deferred, user's decision 2026-12-23; revisit once the
    topic is clear).** NaN is now caught, but an output that is 1% too big everywhere passes: the largest
    output is only about 4e-5 at N = 500,000, so `atol = 1e-5` hides it. To do, in this order: compute
    the host reference in `double` (the `float` host sum is off by 4e-4, more than `rtol`), then lower
    `atol`, and print with `%e`. Questions to work through first: "Topics to revisit" in
    [`CUDA_CPP_GENERAL.md`](../../learnings/CUDA_CPP_GENERAL.md).
  - **Does `vals` need shared memory at all?** (added 2026-12-24; do this before timing.) Every access is
    `vals[local_tid]`, so each thread only uses its own slot, and shared memory is for passing values between
    threads. A register might do. To work out: `reg_val` is overwritten by the max shuffle, but the
    denominator step needs the original value.
  - **`solve()` does extra work around the kernels** (added 2026-12-24; do both before the final timing).
    Measured in test copies on an NVIDIA L4:
    - **Allocate and free the working buffers outside the timed part.** `cudaMalloc` / `cudaFree` on every
      call take most of the time at N = 500,000 (0.77 ms per call, 0.04 ms without them).
    - **Drop the copy of the input.** It moves 8 of the 20 bytes per element. Without it (and with the
      buffers outside), N = 100M takes 5.0 ms instead of 12.6 ms, the same as Triton. To work out: pass 1
      only reads `old_max_val`, so what can it be given instead, and which buffers do later passes need?
  - **Time it on the RTX 4090** (deferred, user's decision 2026-12-24; after the two items above). Add the timing
    code to `main` and a row to the performance tables. All the timings here are from that GPU, so numbers from
    another GPU can't go in the same table.
