"""Softmax of a 1-D float32 array, in Triton, with two kernels.

    output[i] = exp(input[i] - max) / denom,   denom = sum_j exp(input[j] - max)

Stage 1 (softmax_denom_max_kernel), a tree reduction over (max, denominator) pairs:
  - Every element starts as the pair (x_i, 1).
  - Each program merges a BLOCK_SIZE (1024) slice of pairs into one pair:
        m = max(m_i),   d = sum d_i * exp(m_i - m)
    Multiplying by exp(m_i - m) moves each denominator from its old max to the new one.
  - solve() repeats passes until one pair is left: ceil(log_1024(N)) passes
    (2 for N = 500,000, 3 for N = 100M). That pair is the global max and denominator.
Stage 2 (softmax_kernel): out = exp(x - max) / denom, one program per 1024 elements.

FIRST_PASS: memory traffic per element, 20 B -> 12 B
  The first version built torch.ones(N) as the starting denominators, so every element
  moved 5 times (4 B each): write the ones, read input + ones (pass 1), read input +
  write output (stage 2). Every starting denominator is 1, so the first pass doesn't
  need to load it: with FIRST_PASS (a tl.constexpr, so Triton compiles a separate
  version of the kernel and the `if` costs nothing at run time) the first pass reads
  only the input. That leaves the 3 movements a two-kernel softmax can't avoid:
      stage 1: read the input            = half a copy
      stage 2: read input + write output = one copy
  Measured on an RTX 4090, N = 100M (do_bench median):
      before (torch.ones(N)):  2.144 ms
      after  (FIRST_PASS):     1.311 ms
      copy 0.876 ms + half a copy 0.438 ms = 1.313 ms, so stage 1 + stage 2 now run at copy speed.
  Details and the 500k numbers: README.md, "Performance".
"""

import torch
import triton
import triton.language as tl
import numpy as np


# Stage 2: each program normalizes BLOCK_SIZE elements with the global max and denominator
# from stage 1 (both 1-element tensors on the GPU).
@triton.jit
def softmax_kernel(input, output, N, max_val, denom, BLOCK_SIZE: tl.constexpr):
    # input = input.to(tl.pointer_type(tl.float32))
    # output = output.to(tl.pointer_type(tl.float32))

    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offset = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offset < N

    inp = tl.load(input + offset, mask = mask, other = 0)
    maxval = tl.load(max_val)
    denom = tl.load(denom)

    out = tl.exp(inp - maxval) / denom

    tl.store(output + offset, out, mask = mask)



# Stage 1, one pass: each program merges a BLOCK_SIZE slice of (max, denominator) pairs
# into one pair and stores it at index pid.
# FIRST_PASS = True: the pairs are (input[i], 1). The denominators are all 1, so they are
# not loaded (old_denom is unused): this pass reads only the input.
# FIRST_PASS = False: the pairs come from the previous pass, so both arrays are loaded.
# Masked lanes load m = -inf, d = 0, so they add 0 * exp(-inf) = 0 to the sum.
@triton.jit
def softmax_denom_max_kernel(old_max_val, old_denom, new_max_val, new_denom, num_ele, FIRST_PASS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # input = input.to(tl.pointer_type(tl.float32))
    # output = output.to(tl.pointer_type(tl.float32))

    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offset = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_ele

    old_max = tl.load(old_max_val + offset, mask = mask, other = float('-inf'))
    new_max = tl.max(old_max, axis = 0)
    if FIRST_PASS == True:     # resolved at compile time (constexpr): no run-time branch
        # every starting d_i is 1, so sum d_i * exp(m_i - m) = sum exp(x_i - m)
        new_den = tl.sum(tl.exp(old_max - new_max), axis = 0)
    else:
        # rescale each denominator from its own max m_i to the slice max new_max
        old_den = tl.load(old_denom + offset, mask = mask, other = 0.0)
        new_den = tl.sum(old_den * tl.exp(old_max - new_max), axis = 0)

    tl.store(new_max_val + pid, new_max)
    tl.store(new_denom + pid, new_den)

# input, output are tensors on the GPU
def solve(input: torch.Tensor, output: torch.Tensor, N: int):
    
    old_max_val = input
    old_denom = torch.full((1,), 1, dtype = torch.float32, device = 'cuda') # Avoid populating a tensor of N ones and instead just pass a dummy value for 1st iteration. Here the dummy value is just a scalar 1 (so that N = 1 case is also catered to!), but it is never read inside the kernel in the first pass!
    # Also, torch.full directly initializes memory on the gPU unslike torch.tensor which first creates on CPU and then copies to GPU!
    # old_denom = torch.ones((N,), dtype = torch.float32, device = 'cuda')
    BLOCK_SIZE = 1024
    num_ele = N
    FIRST_PASS = True
    # Each pass shrinks num_ele pairs to cdiv(num_ele, BLOCK_SIZE) pairs, until one is left.
    # N = 1: no pass runs, and stage 2 uses (input[0], 1) directly.
    while (num_ele > 1):

        grid = (triton.cdiv(num_ele, BLOCK_SIZE), )
        new_max_val = torch.full(grid, float('inf'), device = 'cuda')
        new_denom = torch.full(grid, float('inf'), device = 'cuda')
        softmax_denom_max_kernel[grid](old_max_val, old_denom, new_max_val, new_denom, num_ele, FIRST_PASS, BLOCK_SIZE = BLOCK_SIZE)
        old_max_val = new_max_val
        old_denom = new_denom
        num_ele = old_max_val.shape[0]
        if FIRST_PASS == True:
            FIRST_PASS = False


    grid = (triton.cdiv(N, BLOCK_SIZE),)
    softmax_kernel[grid](input, output, N, old_max_val, old_denom, BLOCK_SIZE = BLOCK_SIZE)




def torch_softmax_ref(input):
    """LeetGPU's reference: max, exp, sum, divide (4 kernels, 24 B moved per element).
    torch.softmax(input, dim=0) is not used as the baseline: on one long row it is ~20x slower
    (24.6 ms at N = 100M, see README.md "Performance")."""
    max_val = torch.max(input)
    exp_x = torch.exp(input - max_val)
    return exp_x / torch.sum(exp_x)


def bench(fn, warmup_ms, reps_ms):
    """Times fn with do_bench; returns (median, min, mean) in ms per call."""
    rawtimes_ms = triton.testing.do_bench(fn, warmup=warmup_ms, rep=reps_ms, return_mode='all')
    return np.median(rawtimes_ms), np.min(rawtimes_ms), np.mean(rawtimes_ms)


def gb_per_s(num_bytes, ms):
    """Bytes moved / seconds, in GB/s (decimal GB, like NVIDIA's spec sheets)."""
    return num_bytes / (ms * 1e-3) / 1e9


def print_row(name, times_ms, bw, copy_bw, peak_spec):
    median_ms, min_ms, mean_ms = times_ms
    print(f"{name:<16}: {median_ms*1e3:.1f} / {min_ms*1e3:.1f} / {mean_ms*1e3:.1f} us {bw:.1f} GB/s "
          f"( {(bw/peak_spec)*100:.1f}% of spec, {(bw/copy_bw)*100:.1f}% of D2D copy)")


if __name__ == '__main__':

    N = 100_000_000 # 500_000 is the leetgpu setting but fits into L2.
    torch.manual_seed(42)
    input = torch.randn(N, dtype = torch.float32, device = 'cuda')
    output = torch.full((N,), float('inf'), device = 'cuda')
    solve(input, output, N)
    

    output_torch = torch.softmax(input, dim = 0)

    triton.testing.assert_close(output, output_torch, atol = 1e-5, rtol = 1e-5)
    print("OK  manual    max abs diff =", (output.squeeze() - output_torch).abs().max().item())

    warmup_ms = 100
    reps_ms = 100

    copy_dst = torch.empty_like(input)
    copy_times = bench(lambda: copy_dst.copy_(input), warmup_ms, reps_ms)
    manual_times = bench(lambda: solve(input, output, N), warmup_ms, reps_ms)
    torch_times = bench(lambda: torch_softmax_ref(input), warmup_ms, reps_ms)

    copy_bytes = 2.0 * N * input.element_size() # read input, write copy_dst
    # Effective bandwidth: the minimum bytes a two-kernel softmax needs, the same for every row
    # (stage 1 reads the input, stage 2 reads it again and writes the output). torch's 4 kernels
    # really move 24 B per element; this counts only the 12 B the job needs (README.md "Performance").
    kern_bytes = 3.0 * N * input.element_size()
    peak_spec = 1008 # In GBps, RTX 4090: 10501 MHz x 2 (GDDR6X) x 48 B bus. Update when the pod's GPU changes

    copy_bw = gb_per_s(copy_bytes, copy_times[0])     # medians
    manual_bw = gb_per_s(kern_bytes, manual_times[0])
    torch_bw = gb_per_s(kern_bytes, torch_times[0])

    print(f"N={N}, warm-up {warmup_ms} ms, reps {reps_ms} ms (median / min / mean); GB/s = effective (12 B/elem)")
    print_row("D2D copy", copy_times, copy_bw, copy_bw, peak_spec)
    print_row("triton 1024", manual_times, manual_bw, copy_bw, peak_spec)
    print_row("torch max/exp/..", torch_times, torch_bw, copy_bw, peak_spec)


    