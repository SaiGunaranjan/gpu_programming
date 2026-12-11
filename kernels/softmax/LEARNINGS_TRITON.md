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

## 3. A `tl.constexpr` flag instead of a second kernel (2026-12-11)
*From the `FIRST_PASS` change in [`softmax_triton_two_kernel.py`](softmax_triton_two_kernel.py).*

The first pass is special: every starting denominator is 1, so it doesn't need to load any. Instead
of a second kernel, one kernel takes `FIRST_PASS: tl.constexpr` and branches on it with `if
FIRST_PASS:`. Because the flag is a compile-time constant, Triton compiles **one version of the
kernel per value**, each with only its own branch: no run-time branch, no unused load. (The same
reason `BLOCK_SIZE` is a `tl.constexpr`.)

Related gotcha: **a Python int argument equal to 1 also becomes a constant.** Triton specializes
integer arguments that equal 1. Passing `old_denom = 1` worked for N > 1 (the first pass never loads
it), but at N = 1 no pass runs, the int reached `tl.load(denom)` in the normalize kernel, and
compilation failed with `'constexpr_type' object has no attribute 'is_ptr'`. `tl.load` needs a
pointer, i.e. a tensor on the GPU.

## 4. `torch.tensor([...], device='cuda')` blocks the CPU; `torch.full` doesn't (2026-12-11)
*From the 1-element `old_denom` in [`softmax_triton_two_kernel.py`](softmax_triton_two_kernel.py).*

To get rid of `torch.ones(N)`, `old_denom` became a 1-element tensor holding 1.0 (needed for N = 1,
see §3). The first try, `torch.tensor([1], device='cuda')`, made `solve()` **8x slower at N = 500k**.
Switching to `torch.full((1,), 1, device='cuda')` fixed it.

**What each one does**

| | `torch.tensor([1], device='cuda')` | `torch.full((1,), 1, device='cuda')` |
| --- | --- | --- |
| Where the value starts | in a Python list, on the CPU | nowhere: the value is a kernel argument |
| Steps | allocate on the GPU, then **copy** the value from CPU memory to the GPU | allocate on the GPU, then launch a tiny **fill kernel** that writes 1.0 |
| Does the CPU wait? | **yes**: a copy from ordinary (pageable) CPU memory returns only when the copy is done, and the copy runs only after **all earlier GPU work** in the stream has finished | **no**: the fill kernel is queued like any other launch, and the CPU moves on at once |
| Same family | `torch.tensor(list_or_numpy, device=...)`, `t.to('cuda')`, `t.cuda()` on a CPU tensor | `torch.ones`, `torch.zeros`, `torch.empty` (no fill at all), `torch.full_like` |

**Why the wait costs so much.** Normally the CPU runs ahead: it queues kernel launches while the GPU
is still busy, so the GPU always has the next kernel waiting. `do_bench` calls `solve()` many times
in a row, so the copy in call k+1 makes the CPU wait until call k's kernels have finished. Then the
CPU starts queuing call k+1's launches (each ~5-20 us of Python + Triton launch work), and **the GPU
sits idle until each one arrives**. The GPU work at 500k is only ~20 us, so that idle time dominates.
At 100M the kernels take long enough that it mostly overlaps.

Measured (RTX 4090, `do_bench` median), same kernels, only the 1-element `old_denom` changed:

| `old_denom` created with | N = 500,000 | N = 100,000,000 |
| --- | --- | --- |
| `torch.tensor([1], device='cuda')` | 0.1792 ms | 1.3783 ms |
| `torch.full((1,), 1, device='cuda')` | 0.0195 ms | 1.3106 ms |

8x at 500k, and +0.07 ms even at 100M. The wall time per call (back to back) barely changed (0.174
vs 0.148 ms at 500k): the CPU work per call is the same, but with the copy the GPU can no longer
overlap it, so `do_bench`, which measures GPU time, suddenly sees it.

**Rule:** inside a function that is timed or called often, make constants on the GPU with
`torch.full` / `torch.ones` / `torch.zeros` (or `torch.empty` when the kernel writes every element),
not from Python lists or CPU tensors. The same goes for `.item()`, `.cpu()` and `print(t)` on a GPU
tensor: each one makes the CPU wait for the GPU.
