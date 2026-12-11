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
| `softmax_triton_two_kernel.py` | Triton, two kernels. **Stage 1** (`softmax_denom_max_kernel`, run in passes): each program takes a `BLOCK_SIZE` (1024) slice of (max, denominator) pairs, finds the slice's max `m`, and rescales every denominator to it: `d = sum d_i * exp(m_i - m)`. It writes one (max, denominator) pair per program. `solve()` repeats passes until one pair is left (about log_1024(N) passes: 2 for N = 500,000). The first pass starts from (input[i], 1). **Stage 2** (`softmax_kernel`): `exp(x - max) / denom` per element. Correct vs a float64 reference at LeetGPU's tolerance for N = 1 ... 10M (checked 2026-12-11). The final pass reads the last `old_*` pair, so N = 1 (no passes) works. | correct, not timed |

## Benchmark shape

N = 500,000 floats (LeetGPU's): 2 MB in, 2 MB out. This **fits in the L2 cache** (72 MB on the
RTX 4090), so back-to-back timings will show L2 speed, not DRAM speed, as in the reduction
([`../reduction/README.md`](../reduction/README.md), "Benchmark shape"). To be decided: whether to
time a larger N as well.

## Performance

Not timed yet. When it is: one row per revision, with a "Measured on" block (see
[`../README.md`](../README.md#timing-method)).

## Open issues

- **The check in `main` still passes an all-zero output.** It uses `atol = rtol = 1e-5`, and an
  element passes if it is within `atol + rtol * |ref|`. At `main`'s N = 100M every output is below
  1.8e-6, so `atol` alone covers them all. `atol = 0` catches it. See
  [`LEARNINGS_TRITON.md`](LEARNINGS_TRITON.md) §2.
- **The first pass reads twice the data it needs.** `solve()` builds `torch.ones(N)` as the
  starting denominators, so pass 1 reads 8 B per element instead of 4 (plus the 4 B write to fill
  the ones). Every starting denominator is 1, so it is known without a load.
- **Host overhead:** per call, 1 `torch.ones` + 2 `torch.full` per pass, and 3 kernel launches.
  `do_bench` hides it ([`../reduction/LEARNINGS_TRITON.md`](../reduction/LEARNINGS_TRITON.md) §3).
- Not written yet: timing, torch baseline, CUDA C++ variants.
