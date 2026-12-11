import torch
import triton
import triton.language as tl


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



@triton.jit
def softmax_denom_max_kernel(old_max_val, old_denom, new_max_val, new_denom, num_ele, BLOCK_SIZE: tl.constexpr):
    # input = input.to(tl.pointer_type(tl.float32))
    # output = output.to(tl.pointer_type(tl.float32))

    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offset = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_ele

    old_max = tl.load(old_max_val + offset, mask = mask, other = float('-inf'))
    old_den = tl.load(old_denom + offset, mask = mask, other = 0.0)

    new_max = tl.max(old_max, axis = 0)
    new_den = tl.sum(old_den * tl.exp(old_max - new_max), axis = 0)

    tl.store(new_max_val + pid, new_max)
    tl.store(new_denom + pid, new_den)

# input, output are tensors on the GPU
def solve(input: torch.Tensor, output: torch.Tensor, N: int):
    
    old_max_val = input
    old_denom = torch.ones((N,), dtype = torch.float32, device = 'cuda')
    BLOCK_SIZE = 1024
    num_ele = N
    while (num_ele > 1):

        grid = (triton.cdiv(num_ele, BLOCK_SIZE), )
        new_max_val = torch.full(grid, float('inf'), device = 'cuda')
        new_denom = torch.full(grid, float('inf'), device = 'cuda')
        softmax_denom_max_kernel[grid](old_max_val, old_denom, new_max_val, new_denom, num_ele, BLOCK_SIZE = BLOCK_SIZE)
        old_max_val = new_max_val
        old_denom = new_denom
        num_ele = old_max_val.shape[0]


    grid = (triton.cdiv(N, BLOCK_SIZE),)
    softmax_kernel[grid](input, output, N, old_max_val, old_denom, BLOCK_SIZE = BLOCK_SIZE)




if __name__ == '__main__':

    N = 100_000_000 # 500_000 is the leetgpu setting but fits into L2.
    torch.manual_seed(42)
    input = torch.randn(N, dtype = torch.float32, device = 'cuda')
    output = torch.full((N,), float('inf'), device = 'cuda')
    solve(input, output, N)
    

    output_torch = torch.softmax(input, dim = 0)

    triton.testing.assert_close(output, output_torch, atol = 1e-5, rtol = 1e-5)
    print("OK  manual    max abs diff =", (output.squeeze() - output_torch).abs().max().item())


    