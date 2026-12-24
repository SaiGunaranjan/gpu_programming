/*
Softmax, two kernels: output[i] = exp(input[i] - max) / sum_j exp(input[j] - max).

Stage 1 (softmax_denom_max_kernel, run in passes): reduces the array to one (max, denominator) pair.
Each block takes BLOCK_SIZE pairs and writes one. It walks through them in windows of blockDim.x
elements, one per thread. In each window, every warp reduces its 32 values with __shfl_down_sync, and
then warp 0 combines the per-warp results. When the max grows, the denominator so far is rescaled by
exp(old_max - new_max), so one reduction finds both values. solve() repeats passes until one pair is left.

Stage 2 (softmax_kernel): exp(x - max) / denominator for every element.

Requirements:
- threadsPerBlock % 32 == 0 (the shuffles use a full mask, so every warp needs 32 lanes).
- threadsPerBlock <= 1024 (the CUDA maximum per block; warp_max and warp_denom_sum are sized for it).
threadsPerBlock doesn't have to divide BLOCK_SIZE, and can be larger than it: every thread runs every
window, and only the loads check whether the thread has an element.

TODO (details in README.md, "Open issues"):
- check whether vals can be a register instead of shared memory
- allocate and free the working buffers outside the timed part, and drop the copy of the input
- add timing
- in main: double reference, then a smaller atol

Bugs found while writing this, and what they taught: LEARNINGS_CUDA_CPP.md.
Build and run: see kernels/README.md (Build and run section).
*/

#include <cuda_runtime.h>
#include <math.h>
#include <cmath>
#include <vector>
using namespace std;
#include <cstdio>
#include <random>
#include <algorithm> // required for std::max_element

// Stage 2. max_val and denom are pointers because the values were computed on the GPU: passing them as
// plain floats would mean copying them to the CPU first, and waiting for the GPU.
template<int BLOCK_SIZE>
__global__ void softmax_kernel(const float* input, float* output, int N, float* max_val, float* denom)
{
    int tid = threadIdx.x;
    int block_start = blockIdx.x * BLOCK_SIZE;
    for (int i = tid; i < BLOCK_SIZE; i += blockDim.x)
    {
        int global_ind = block_start + i;
        if (global_ind < N) output[global_ind] = __expf(input[global_ind] - max_val[0]) / denom[0];
    }
}

// Stage 1. Reduces each block's BLOCK_SIZE (max, denominator) pairs to one pair.
// FIRST_PASS: every element is the pair (input[i], 1), so old_denom isn't read.
template<int BLOCK_SIZE>
__global__ void softmax_denom_max_kernel(float* old_max_val, float* old_denom, float*  new_max_val, float* new_denom, int num_ele, bool FIRST_PASS)
{
    int local_tid = threadIdx.x;
    int block_start = blockIdx.x * BLOCK_SIZE;
    int num_warps = blockDim.x / 32;
    int warp_id = local_tid / 32;  // which warp of the block this thread is in
    int lane_id = local_tid % 32;  // its position in that warp

    // Running pair for the windows done so far. Every thread has a copy, but only thread 0 uses it.
    float old_max = -INFINITY;
    float old_denom_sum = 0.0f;
    __shared__ float new_max;
    __shared__ float new_denom_sum;

    // This window's values, used for the max and again for the denominator. Dynamic shared memory, one float
    // per thread: the size in bytes (smem_bytes) is passed at launch, so it follows threadsPerBlock.
    // Thread local_tid uses slot vals[local_tid] in every window.
    extern __shared__ float vals[];
    __shared__ float warp_max[32];       // one per warp; a block has at most 1024 / 32 = 32 warps
    __shared__ float warp_denom_sum[32];

    // Every thread runs every window, even when it has no element in the last one, because the shuffles and
    // barriers below need all threads. (A loop on i < BLOCK_SIZE would let some threads leave early.)
    const int num_windows = (BLOCK_SIZE + blockDim.x - 1) / blockDim.x; // rounded up

    for (int window = 0; window < num_windows; window++)
    {
        int i = local_tid + window * blockDim.x; // position in this block's BLOCK_SIZE elements
        int global_idx =  block_start + i;

        // Does this thread have an element? Not if it's past the end of the array, or past the end of this
        // block (that element belongs to the next block).
        bool has_element = (global_idx < num_ele) && (i < BLOCK_SIZE);

        // Only the loads are guarded. Threads without an element still take part in the shuffles and barriers
        // below, with values that can't change the result (-INFINITY for the max, 0 for the sum).
        if (has_element)
            vals[local_tid] = old_max_val[global_idx];
        else
            vals[local_tid] = -INFINITY;

        // No barrier needed: each thread reads back the slot it wrote itself
        float reg_val = vals[local_tid];

        int stride = 32/2;

        // Max within each warp
        while (stride > 0)
        {
            reg_val = fmaxf(reg_val, __shfl_down_sync(0xffffffff, reg_val, stride));
            stride /= 2;
        }

        if (lane_id == 0) warp_max[warp_id] = reg_val;

        __syncthreads();
        // Lane 0 of every warp must have written warp_max before warp 0 reads it

        // Max across warps (warp 0 only)
        if (warp_id == 0)
        {
            float max_across_warps = lane_id < num_warps ? warp_max[lane_id] : -INFINITY;
            stride = 32/2;

            while (stride > 0)
            {
                max_across_warps = fmaxf(max_across_warps, __shfl_down_sync(0xffffffff, max_across_warps, stride));
                stride /= 2;
            }

            if (lane_id == 0) new_max = fmaxf(max_across_warps, old_max);

        }

        __syncthreads();
        // Warp 0 must have written new_max before every warp reads it

        // Rescale each element's denominator to the new max
        float reg_denom_corr;
        if (FIRST_PASS)
        {
            reg_denom_corr =  __expf(vals[local_tid] - new_max);
        }
        else
        {
            float reg_denom;
            if (has_element)
                reg_denom = old_denom[global_idx];
            else
                reg_denom = 0.0f;

            reg_denom_corr = reg_denom * __expf(vals[local_tid] - new_max);
        }

        // Sum within each warp
        stride = 32/2;
        while (stride > 0)
        {
            reg_denom_corr += __shfl_down_sync(0xffffffff, reg_denom_corr, stride);
            stride /= 2;
        }

        if (lane_id == 0) warp_denom_sum[warp_id] = reg_denom_corr;

        __syncthreads();
        // Lane 0 of every warp must have written warp_denom_sum before warp 0 reads it

        // Sum across warps (warp 0 only)
        if (warp_id == 0)
        {
            float denom_sum_across_warps;
            denom_sum_across_warps = lane_id < num_warps ? warp_denom_sum[lane_id] : 0.0f;

            stride = 32/2;
            while (stride > 0)
            {
                denom_sum_across_warps += __shfl_down_sync(0xffffffff, denom_sum_across_warps, stride);
                stride /= 2;
            }

            // Combine this window with the windows before it, then carry the pair to the next window
            if (lane_id == 0)
            {
                new_denom_sum = old_denom_sum * __expf(old_max - new_max) + denom_sum_across_warps;

                old_max = new_max;
                old_denom_sum = new_denom_sum;
            }
        }
    }

    // One pair per block
    if (local_tid == 0)
    {
        new_max_val[blockIdx.x] = old_max;
        new_denom[blockIdx.x] = old_denom_sum;
    }

}

extern "C" void solve(const float* input, float* output, int N)
{
    int threadsPerBlock = 256;
    const int BLOCK_SIZE = 1024;

    // Working buffers for the passes. old_max_val starts as a copy of input, because the passes overwrite
    // it and softmax_kernel still needs the input. old_denom is first written after pass 1.
    float* old_max_val;
    size_t old_max_bytes = N * sizeof(float);
    cudaMalloc(&old_max_val, old_max_bytes);
    cudaMemcpy(old_max_val, input, old_max_bytes, cudaMemcpyDeviceToDevice);

    size_t smem_bytes = threadsPerBlock * sizeof(float); // for vals in stage 1; passed at launch, in bytes

    float* old_denom;
    size_t old_denom_bytes = N * sizeof(float);
    cudaMalloc(&old_denom, old_denom_bytes);

    float* new_max_val;
    float* new_denom;
    bool FIRST_PASS = true;

    int num_ele = N;
    int blocksPerGrid = (num_ele + BLOCK_SIZE - 1) / BLOCK_SIZE;

    size_t new_max_val_bytes = blocksPerGrid * sizeof(float);

    cudaMalloc(&new_max_val, new_max_val_bytes);
    cudaMalloc(&new_denom, new_max_val_bytes);

    while ((num_ele > 1) || (FIRST_PASS)) // FIRST_PASS: run at least once, so N = 1 works
    {

        // 0xFF bytes are NaN as floats, so a slot the kernel misses is easy to spot
        cudaMemset(new_max_val, 0xFF, new_max_val_bytes);
        cudaMemset(new_denom, 0xFF, new_max_val_bytes);

        softmax_denom_max_kernel<BLOCK_SIZE><<<blocksPerGrid, threadsPerBlock, smem_bytes>>>(old_max_val, old_denom, new_max_val, new_denom, num_ele, FIRST_PASS);

        // No cudaDeviceSynchronize() needed: the kernel, the copies below and the next launch are on the same
        // stream, so they run in order, and the CPU doesn't use any GPU result here.

        // This pass's output is the next pass's input
        cudaMemcpy(old_max_val, new_max_val, new_max_val_bytes, cudaMemcpyDeviceToDevice);
        cudaMemcpy(old_denom, new_denom, new_max_val_bytes, cudaMemcpyDeviceToDevice);

        num_ele = blocksPerGrid;
        blocksPerGrid = (num_ele + BLOCK_SIZE - 1) / BLOCK_SIZE;
        new_max_val_bytes = blocksPerGrid * sizeof(float);

        if (FIRST_PASS) FIRST_PASS = false;

    }

    // The passes leave the final max in old_max_val[0] and the final denominator in old_denom[0], already in
    // GPU memory. softmax_kernel reads only element 0, so we pass these buffers directly:
    // - no separate 1-float buffers and no extra copies;
    // - no copy to the CPU, which would have to wait for the GPU. (solve() runs on the CPU, so it can't
    //   read old_max_val[0] itself: that is a GPU address.)
    blocksPerGrid = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    softmax_kernel<BLOCK_SIZE><<<blocksPerGrid, threadsPerBlock>>>(input, output, N, old_max_val, old_denom);
    cudaDeviceSynchronize();

    cudaFree(old_max_val);
    cudaFree(old_denom);
    cudaFree(new_max_val);
    cudaFree(new_denom);

}

int main()
{

    int N = 500'000; // LeetGPU measures performance at N = 500,000
    size_t input_bytes = N * sizeof(float);

    vector<float> input_h(N);
    vector<float> output_h(N);
    vector<float> output_from_device(N);

    // random_device rd;
    mt19937 gen(42);
    uniform_real_distribution<float> dis(-10.0f, 10.0f);

    for (int i = 0; i < N; i++)
    {
        input_h[i] = dis(gen);
    }

    float max_val_h = *max_element(input_h.begin(), input_h.end()); // max_element returns an iterator/pointer and hence we need to dereference it to get the value
    float denom_h = 0.0f;

    for (int i = 0; i < N; i++)
    {
        denom_h += exp(input_h[i] - max_val_h);
    }

    for (int i = 0; i < N; i++)
    {
        output_h[i] = (exp(input_h[i] - max_val_h)) / denom_h;
    }

    float* input_d;
    float* output_d;

    cudaMalloc(&input_d, input_bytes);
    cudaMalloc(&output_d, input_bytes);

    cudaMemcpy(input_d, input_h.data(), input_bytes, cudaMemcpyHostToDevice);

    solve(input_d, output_d, N);

    cudaMemcpy(output_from_device.data(), output_d, input_bytes, cudaMemcpyDeviceToHost);

    int mismatches = 0;
    const int max_print = 5;
    double atol = 1e-5, rtol = 1e-5; // leetgpu uses atol = rtol = 1e-5?
    double abs_err;
    double tol;
    for (int i=0; i<N; i++)
    {

        abs_err = fabs(output_h[i] - (double)output_from_device[i]);
        tol = atol + rtol * fabs(output_h[i]);
        if ((abs_err > tol) || (isnan(abs_err))) // This check is needed since for NaN, both abs_err > tol, abs_err <= tol evaluate to False and the check will not count NaNs as mismatches
        {
            if (mismatches < max_print)
            {
                printf("Mismatch at output[%d]: expected %f, got %f\n",
                        i, output_h[i], output_from_device[i]);
            }
            mismatches++;
        }

    }
    if (mismatches == 0) printf("Softmax correct\n");
    else                 printf("Softmax incorrect: %d of %d elements differ\n", mismatches, N);

    cudaFree(input_d);
    cudaFree(output_d);

}
