# softmax: Triton learnings

What writing the Triton softmax taught. General Triton lessons are in
[`learnings/TRITON_GENERAL.md`](../../learnings/TRITON_GENERAL.md). The problem, variants,
performance and open issues are in [`README.md`](README.md).

---

## 1. Max and denominator in one reduction: rescale the denominator when the max changes
*Added 2026-12-11, from `softmax_denom_max_kernel` in [`softmax_triton_two_kernel.py`](softmax_triton_two_kernel.py).*

Softmax needs `M = max(x)` and `D = sum exp(x_i - M)`. Done naively that is two reductions over the
input: one for `M`, then one for `D`. Instead, carry a **pair** (m, d) for every chunk of the array:
`m` is the chunk's max and `d = sum exp(x_i - m)` over the chunk, measured against the chunk's own max.

Two pairs (m1, d1) and (m2, d2) combine into one:

```
m = max(m1, m2)
d = d1 * exp(m1 - m) + d2 * exp(m2 - m)
```

Why it works: `d1 * exp(m1 - m) = sum exp(x_i - m1) * exp(m1 - m) = sum exp(x_i - m)`. Multiplying by
`exp(m1 - m)` moves the denominator from the old max to the new one. Since `m >= m1`, the factor
is at most 1, so nothing overflows.

- **Start:** every single element is the pair (x_i, 1): its own max, and `exp(x_i - x_i) = 1`.
- **Tree:** the combine rule is associative, so it can run as a tree, exactly like the sum in the
  reduction: each program merges a 1024-pair slice into one pair (`tl.max`, then `tl.sum` of the
  rescaled denominators), and `solve()` runs passes until one pair is left.
- **Masked lanes** load `m = -inf, d = 0`: `0 * exp(-inf - m) = 0 * 0 = 0`, so they add nothing.
  (If a whole slice were `-inf`, `-inf - (-inf)` = NaN. LeetGPU's inputs never do this.)
- The same rule, applied element by element in a loop (a running max and a running denominator), is
  the **online softmax** that FlashAttention uses.

## 2. The `main` check: `triton.testing.assert_close` can't see softmax errors
*Added 2026-12-11.*

`triton.testing.assert_close` defaults to `atol = 1e-2, rtol = 0`
([`../reduction/LEARNINGS_TRITON.md`](../reduction/LEARNINGS_TRITON.md) §2). Softmax outputs sum
to 1, so with N = 500,000 the largest is about 4e-5: every output is far below `atol`, and an
all-zero output passes. The check has to scale with the outputs: pass `rtol` (LeetGPU uses
atol = rtol = 1e-5), and compare against a float64 reference. Measured 2026-12-11 against
`torch.softmax(input.double())`: max relative error 1.9e-6 at N = 500,000.

The tolerance test is `|out - ref| <= atol + rtol * |ref|` (numpy `assert_allclose`), so `atol` is a
floor that applies to every element. If it is above the outputs, nothing can fail. Measured
2026-12-11 (RTX 4090, `torch.randn`, seed 42): does an **all-zero** output pass?

| check | N = 500,000 (max output 4e-5) | N = 100,000,000 (max output 1.8e-6) |
| --- | --- | --- |
| `rtol = 1e-5` (atol stays 1e-2) | passes | passes |
| `atol = 1e-5, rtol = 1e-5` (LeetGPU's) | fails | **passes** |
| `atol = 0, rtol = 1e-5` | fails | fails |

`atol` has to be well below the output values, and those shrink as 1/N. Even LeetGPU's `atol = 1e-5`
is above most outputs at N = 500,000 (typical output ~2e-6).

