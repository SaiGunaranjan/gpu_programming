# CUDA C++: general learnings

Lessons that apply across problems: compiling, shared memory, barriers, floating point, launch
configuration, debugging, memory spaces, vectorized (`float4`) access and alignment, matrices as 1-D
storage with a 2-D view (masks, warps loading a tile), branches vs predication (warp divergence), sizing the grid from occupancy (grid-stride loops, C++ scope rules), device pointers in host code (values vs pointers, `cudaMemset`, swapping buffers). Lessons specific to one problem live next to its code, in
`kernels/<op>/LEARNINGS_CUDA_CPP.md`. Triton counterpart: [`TRITON_GENERAL.md`](TRITON_GENERAL.md). Bank conflicts and coalescing:
[`MEMORY_ACCESS_GENERAL.md`](MEMORY_ACCESS_GENERAL.md). Warp shuffles (`__shfl_down_sync`, masks,
two-stage block reduction): [`WARP_SHUFFLE_GENERAL.md`](WARP_SHUFFLE_GENERAL.md).

Grouped by topic, not by date. Each entry says **when** it was added and **which kernel** it came
from. Add new entries to the matching section, or start a new section. Build and run commands live
in [`kernels/README.md`](../kernels/README.md); this file explains *why* the flags matter.

**Topics to revisit**
- [ ] §4.1b, "guard each access, no `return`".
- [ ] **CUDA streams: what "on the same stream" means** (§4.2; added 2026-12-23, from
  `softmax_two_kernel.cu`). Questions to work through: what is a stream, and what is the default stream?
  Which calls go into a stream (launches, `cudaMemcpy`, `cudaMemset`) and which don't (`cudaMalloc`,
  `cudaFree`)? What happens with two streams, and how do you make one wait for the other?
  What do the `...Async` versions change?
- [ ] **Float32 rounding error, and `atol` / `rtol`**: written out in
  [`kernels/reduction/LEARNINGS_CUDA_CPP.md`](../kernels/reduction/LEARNINGS_CUDA_CPP.md) §8.
  Also for the check in `softmax_two_kernel.cu` (added 2026-12-23; background in §3.3): when does `atol`
  decide the result, and when does `rtol`? How should `atol` compare with the size of the outputs? Why
  does a `float` sum of 500,000 values drift by 4e-4? Why must the reference be `double` before `atol`
  is lowered?
- [ ] **Loop unrolling and "loads in flight"**: same file, §7.

---

## 1. Compiling (`nvcc`)

### 1.1 `-arch` must match the GPU you run on, or use `-arch=native`
*Added 2026-10-21, from `1d_convolution_v1.cu`*

- `-arch=sm_XX` builds machine code (SASS) for one GPU generation.
  - RTX PRO 6000 Blackwell = `sm_120`
  - RTX A4000 (Ampere) = `sm_86`
- The pod's GPU can change between sessions. Check it with `nvidia-smi`, or let nvcc pick:
  ```bash
  nvcc -arch=native 1d_convolution_v1.cu -o 1d_convolution_v1
  ```
- **Wrong arch fails silently.** A binary built for `sm_120` and run on an `sm_86` card does not
  crash. The launch fails with `cudaErrorNoKernelImageForDevice` ("no kernel image is available"),
  the kernel never runs, and the output buffer stays all zeros. Only an error check or
  `compute-sanitizer` shows this. See §5.1.

### 1.2 `-c` compiles without linking
*Added 2026-10-21, from `1d_convolution_v1.cu` header comment*

`nvcc -c file.cu -o file.o` produces an object file. That is useful before `main()` exists, since
an executable needs a `main`. Once `main` is written, drop `-c` and output an executable.

### 1.3 `-fmad=false` turns off fused multiply-add
*Added 2026-10-21*

Use it **only** to check that CPU/GPU mismatches come from rounding. Never leave it in a real
build. See §3.

---

## 2. Shared memory

Bank conflicts (padding, swizzling) and DRAM coalescing have their own file:
[`MEMORY_ACCESS_GENERAL.md`](MEMORY_ACCESS_GENERAL.md).

### 2.1 A static `__shared__` array needs a compile-time size
*Added 2026-10-21, from `1d_convolution_v1.cu` (the notes in its closing comment)*

This does **not** compile ("cannot have static storage duration"):
```cpp
int num_elements_max = blockDim.x + MAX_KERNEL_SIZE - 1;
__shared__ float shared_mem_array[num_elements_max];
```
- `MAX_KERNEL_SIZE` is a `#define`. The preprocessor pastes in the number, so it's a constant.
- `blockDim.x` is only known at **launch**. The same compiled kernel can be launched with 128,
  256 or 1024 threads. A runtime value plus a constant is still a runtime value. That makes this
  a variable-length array (VLA), and `__shared__` memory can't be a VLA.
- A plain `int` variable isn't a compile-time constant even when it's built only from constants.
  Use `constexpr`.

**Two fixes:**
1. **Compile-time block size** (what v1 does): `#define BLOCK_SIZE 256`, then use it both in the
   kernel and in the launch:
   ```cpp
   constexpr int num_elements_max = BLOCK_SIZE + MAX_KERNEL_SIZE - 1;
   __shared__ float shared_mem_array[num_elements_max];
   ```
2. **Dynamic shared memory**: declare `extern __shared__ float smem[];` and pass the size in
   bytes as the **third** launch parameter: `kernel<<<grid, block, smem_bytes>>>(...)`. The host
   can then size it from the real `kernel_size` instead of `MAX_KERNEL_SIZE`. This shows up
   everywhere in real kernels.

### 2.2 Tiled-load checklist (bugs found while writing v1)
*Added 2026-10-21, from `1d_convolution_v1.cu`. Status column checked against v1 on 2026-10-21.*

| # | pitfall | status in v1 |
|---|---|---|
| 1 | **Early `return` before `__syncthreads()`.** The CUDA guide only allows `__syncthreads()` inside a branch if every thread in the block takes the same branch. In practice, on current GPUs, exited threads stop counting and the barrier releases once the remaining threads arrive, so nothing hangs or errors. **The real danger:** exited threads skip their share of the tile load. Safer pattern: don't return; guard the load and the store with `if`s instead. | **present but harmless.** `if (global_tid > input_size) return;` does fire for `input_size=300, kernel_size=5` (threads 301–511), but those threads only own slots past the end of `input`. Results are correct and all 4 sanitizer tools report 0 errors. **Tested 2026-10-21:** changing the exit to `global_tid >= output_size` makes threads 296–299 skip loading `input[296..299]`, and outputs 292–295 come out wrong (e.g. 0.56 vs 0.001). The sanitizers still report 0 errors, because initcheck only tracks global memory, not shared. |
| 2 | **Global index for shared slot `i`.** Slot `local_tid + i` must hold `input[blockIdx.x*blockDim.x + local_tid + i]`. Adding the thread index twice (`global_tid + i` with `i` starting at `local_tid`) is wrong. | fixed (loop starts at `i = 0`) |
| 3 | **Bounds on the tile load.** The last block can read past `input_size`. Guard every global load. | fixed |
| 4 | **Off-by-one in the guard.** Valid indices are `0 … size-1`, so the out-of-range test is `>=`, not `>`. | `> input_size` remains, but loads and stores are guarded separately, so it's harmless |
| 5 | **Tile size vs. `kernel_size`.** Each block needs only `blockDim.x + kernel_size - 1` elements. Loading `blockDim.x + MAX_KERNEL_SIZE - 1` is correct but wastes loads. Dynamic shared memory (§2.1, fix 2) solves this. | still loads the max size |

### 2.3 How many `__syncthreads()`? One per write → read handoff, not one per load
*Added 2026-10-21, from `1d_convolution_v2.cu` (loads both the input tile and the filter into
shared memory)*

A barrier is needed only **between threads writing shared memory and other threads reading it**.
Two loads in a row that write *separate* regions, with no reads in between, need **one** barrier
after both:
```cpp
// load input tile → smem_input   (writes)
// load filter     → smem_kernel  (writes, different region)
__syncthreads();                  // one barrier: both regions complete before any read
// compute: reads smem_input and smem_kernel
```
A barrier between the two loads protects nothing. It only makes every thread wait for the slowest
one before starting its filter loads.

**Rule:** write → `__syncthreads()` → read. Place a barrier where reads of *other threads'* data
begin. (A tiled matmul loop needs a *second* barrier per iteration, for the opposite handoff:
everyone must finish **reading** a tile before anyone **overwrites** it with the next one.)

**Triton equivalent: none needed.** In Triton you work on whole tiles (`tl.load`, `tl.dot`) and
never write a shared-memory slot per thread. The compiler stages tiles through shared memory and
inserts the barriers itself (`cp.async.wait_group` + `bar.sync`, seen in the matmul PTX; see the
Triton notes Q1, Q18–Q20). The only manual one, `tl.debug_barrier()` (= `__syncthreads()`), is for
rare cases where threads of one program hand data to each other through **global** memory
(`tl.store` then `tl.load`), which the compiler doesn't track. *(Added 2026-10-22.)*

### 2.4 Shared memory limits: per block vs per SM, and why static arrays stop at 48 KB
*Added 2026-11-06, from `matrix_transpose_smem.cu` with `BM = BK = 128`*

A 128×129 `float` tile (66,048 bytes) fails at **compile time**:
```
ptxas error : Entry function '...' uses too much shared data (0x10200 bytes, 0xc000 max)
```
`0xc000` is 49,152 bytes = 48 KB, even though the GPU (RTX 4090, sm_89) has 100 KB per SM.
There are three different limits. Query them with `cudaGetDeviceProperties`:

| property | sm_89 value | what it is |
|---|---|---|
| `sharedMemPerMultiprocessor` | 102,400 (100 KB) | **Hardware, per SM.** Shared by all blocks resident on that SM. |
| `sharedMemPerBlockOptin` | 101,376 (99 KB) | **Hardware-derived, per block.** The per-SM 100 KB minus a 1 KB per-block system reserve (`reservedSharedMemPerBlock` = 1,024). One block can never use more, even when it's alone on the SM. |
| `sharedMemPerBlock` | 49,152 (48 KB) | **Software default, per block.** Kept for backward compatibility (older GPUs had 48 KB). Going above it needs an explicit opt-in. Also the hard ceiling for **static** `__shared__` arrays. |

The analogy with threads: a block can have at most 1,024 threads, while an SM can hold 1,536
(48 warps on sm_89). Per-block limits decide **whether a kernel can launch**; per-SM limits decide
**how many blocks run at once** (occupancy).

**Why the error is at compile time.** A static array (`__shared__ float t[BM][BK+1];`) has its
size fixed in the binary, so ptxas checks it against 48 KB and refuses. Static shared memory can
never exceed 48 KB, on any GPU.

**Going above 48 KB: dynamic shared memory plus an opt-in.**
1. Declare `extern __shared__ float smem[];` (1-D, so index it yourself; see §6.4) and pass the size
   in bytes as the third launch parameter: `kernel<<<grid, block, smem_bytes>>>(...)` (also §2.1, fix 2).
2. Before the launch, raise the kernel's limit:
   `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);`
   Without it, a launch asking for more than 48 KB fails **at run time** (check `cudaGetLastError()`).

**Static and dynamic can be mixed, and the opt-in limit counts both.** A kernel can have static
`__shared__` arrays (≤ 48 KB in total) plus a dynamic one. The 99 KB opt-in limit applies to
**static + dynamic together** (≤ 101,376 bytes on sm_89). `cudaFuncSetAttribute` only raises the
dynamic part, and only the dynamic part can grow past 48 KB, because the size of a static array is
checked when the code is compiled, before any attribute is read at launch. *(Tested 2026-11-06 on an
RTX 4090: attribute 101,376 accepted, 101,377 rejected with `invalid argument`.)*

See the CUDA C++ Programming Guide, the shared memory section (dynamic allocation and the opt-in).

**The 100 KB is itself a split.** Each Ada SM has 128 KB of on-chip memory that works as both L1
cache and shared memory. The driver splits it (the "carveout"), and at most 100 KB can be shared
memory; the rest stays L1. `cudaFuncAttributePreferredSharedMemoryCarveout` is a hint for the split.

**Occupancy cost of a big tile** (transpose, 256 threads per block):

| tile | smem per block (+1 KB reserve) | blocks per SM by smem | threads per SM |
|---|---|---|---|
| 64×65 floats | 16,640 B → ~17.3 KB | 5 | 1,280 of 1,536 |
| 128×129 floats | 66,048 B → ~65.5 KB | 1 | 256 of 1,536 |

Fewer resident warps means less work to hide memory latency. Whether the bigger tile pays off is
for the timing to show.

### 2.5 Dynamic shared memory: the size goes to one launch, and the array's name is yours to choose
*Added 2026-12-24, from `vals` in `softmax_two_kernel.cu`*

```cpp
// host, in solve()
size_t smem_bytes = threadsPerBlock * sizeof(float);     // a number: how many BYTES to reserve
stage1_kernel<<<blocksPerGrid, threadsPerBlock, smem_bytes>>>(...);

// kernel
extern __shared__ float vals[];                          // an array of FLOATS: the reserved memory itself
```

**The two sides aren't connected by name.** The launch passes only a number. `extern __shared__` gives the
kernel the start of whatever was reserved. So name the array after what it holds: the first version called
it `smem_bytes` in the kernel too, and `smem_bytes[3]` then looks like byte 3 when it is the 4th float.

**Several arrays share one region.** Two `extern __shared__` arrays in a kernel start at the same address, so
they overlap. Declare one, reserve enough for all, and split it by hand:
```cpp
extern __shared__ float smem[];
float* a = smem;
float* b = smem + n;             // launch with 2 * n * sizeof(float)
```

**The size belongs to a launch, so give it to the kernel that declares the array.** The compiler can't check
this. In the first version the size was passed to the stage 2 launch, while `vals` is in the stage 1 kernel:

| threads per block | result with the size on the wrong launch (NVIDIA L4) |
|---|---|
| 32, 64, 128, 256 | correct output, memcheck 0 errors |
| 512, 1024 | "illegal memory access"; memcheck: `Invalid __shared__ write of size 4 bytes` |

The small sizes were luck: `vals` sat past the block's own shared arrays, most likely in spare space, because
the GPU reserves shared memory in larger chunks than asked for. So a correct output and a clean memcheck at
one size don't prove the size is right. **Test the largest `threadsPerBlock` too.**

---

## 3. Floating point: CPU vs GPU results

### 3.1 Compare floats with a tolerance, not `!=`
*Added 2026-10-21, from `1d_convolution_v1.cu`*

**Symptom:** v1 reported 139 of 511 outputs "not matching", yet the printed values looked
identical. `cout` prints only 6 significant digits. At 9 digits:
```
output_cpu[0] = 0.492379606, output_gpu[0] = 0.492379636   // diff ≈ 3e-8 (~1 ULP)
```
**Check:**
```cpp
#include <cmath>
if (fabsf(cpu[i] - gpu[i]) > 1e-5f * fmaxf(1.0f, fabsf(cpu[i]))) { /* real mismatch */ }
```
To see more digits: `#include <iomanip>`, then `cout << std::setprecision(9)`.

### 3.2 FMA (fused multiply-add) is why the last bit differs
*Added 2026-10-21*

FMA computes `a*b + c` in **one instruction with one rounding**. Without it, the multiply and the
add are each rounded:
```
no FMA:  t = round(a*b);  acc = round(acc + t)    // 2 roundings (what the CPU code did)
FMA:     acc = round(acc + a*b)                    // 1 rounding  (what nvcc emits by default)
```
- nvcc fuses `*` then `+` into FMA by default (`-fmad=true`; shows up as `FFMA` in SASS).
- It's the GPU's basic arithmetic unit: same cost as one add, half the instructions. GPU FLOPS
  ratings count one FMA as 2 FLOPs.
- FMA results are usually *slightly more* accurate, not less.
- Proof for v1: `-fmad=true` gave 139 mismatches; `-fmad=false` gave **0**.
- Per-operation control in CUDA: `__fmaf_rn(a,b,c)` forces an FMA. `__fmul_rn` and `__fadd_rn`
  are never fused. On the CPU, `std::fma(a,b,c)`.
- Different summation order (e.g. parallel reductions) is the other main reason GPU and CPU
  results don't match bit for bit.

### 3.3 Writing the check in `main`: types, casts and what it can miss
*Added 2026-12-23, from the tolerance check in `kernels/softmax/softmax_two_kernel.cu`*

```cpp
double abs_err = fabs(output_h[i] - (double)output_from_device[i]);
double tol     = atol + rtol * fabs(output_h[i]);
if (abs_err > tol) mismatches++;
```

**Which types?**
- **Mismatch counter:** `int` is enough when `N` is an `int`, because the count can't exceed `N`. `long long`
  is only a safe habit for bigger counts. The `printf` format must match: `%d` for `int`, `%lld` for
  `long long`.
- **`atol`, `rtol`, `abs_err`, `tol`:** `float` would mostly work, since 1e-5 is about 100x coarser than
  float rounding. `double` adds almost no rounding error of its own, and it's needed once the reference
  is `double`.

**One cast is enough.** When one side of a `-` is `double`, C++ converts the other side too.

**A cast can't bring back lost precision, so compute the reference in `double`.** Casting a `float` result
to `double` keeps its error. Relative error of a softmax denominator summed one element at a time in
`float` on the host (random inputs in (-10, 10)):

| N | relative error |
|---|---|
| 2,000 | 1e-6 |
| 500,000 | **4e-4**, 40x larger than `rtol = 1e-5` |
| 100,000,000 | **7e-2** |

At those sizes the reference is less accurate than the kernel it is checking. Declare the sum as `double`,
and do each step in `double` too: `denom_h += exp((double)input_h[i] - max_val_h);`

**`(double)x` and `static_cast<double>(x)` do the same conversion.** `static_cast` is the safer C++ style:
it's easy to search for, and it rejects dangerous conversions that `(type)x` silently allows.

**Check that the check can fail.** Give it bad outputs on purpose. Elements flagged, with softmax on random
inputs and `atol = rtol = 1e-5`:

| bad output | N = 2,000 | N = 500,000 | N = 100M |
|---|---|---|---|
| all zeros | 664 | 34,674 (7%) | **0: passes** |
| all NaN | **0: passes** | **0: passes** | **0: passes** |

- **NaN passes** because every comparison with NaN is false, including `abs_err > tol`. Write it as
  `if (!(abs_err <= tol))`, or test `isnan` as well.
- **Zeros pass** when `atol` is larger than the outputs. Choose `atol` well below the values being checked.
  With `atol = 1e-37`, every zero was caught. Exactly 0 can be too strict: values below about 1e-38 are
  subnormal, and a float can't store them to full precision.

---

## 4. Launch configuration

### 4.1 Bounds checks: does every kernel need `if (tid >= n) return;`?
*Added 2026-10-21, from `1d_convolution_v1.cu`. ⏳ **To revisit:** the "guard each access" style
(4.1b) wasn't fully clear yet.*

**Short answer:** every kernel needs a **bounds check**, but it doesn't have to be a `return`.

**Why a check is needed.** The grid is rounded *up* so every element gets a thread:
```cpp
blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;   // n=300, 256 threads → 2 blocks = 512 threads
```
Threads 300–511 have no element. Without a check they read or write past the end of the arrays.
Sometimes that crashes; sometimes it silently corrupts other data.

#### 4.1a Style 1: early `return`

```cpp
__global__ void scale(const float* in, float* out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;          // extra threads leave immediately
    out[tid] = 2.0f * in[tid];
}
```
Fine when **each thread works alone**: it reads its own element and writes its own element, with
no `__syncthreads()` and no warp operations (`__shfl_sync`, ...) after the `return`.

#### 4.1b Style 2: guard each access, no `return`

**The problem with `return` in a tiled kernel.** In the convolution, a thread has **two jobs**:

1. **Helper job:** load its share of the input tile into shared memory, for *all* threads in the
   block to use.
2. **Own job:** compute one output element.

A thread with no output element (job 2 not needed) may still have job 1 to do. If it `return`s, its
part of the tile is never loaded, and **other** threads read garbage from shared memory. That's
exactly what happened in the `>= output_size` experiment (§2.2 #1): threads 296–299 returned,
`input[296..299]` was never loaded, and outputs 292–295 came out wrong.

**The fix: no thread leaves early.** Everyone runs the whole kernel. You only wrap each **memory
access** that could go out of range in its own `if`:

```cpp
__global__ void conv1d(const float* input, const float* kernel, float* output,
                       int input_size, int kernel_size) {
    int local_tid  = threadIdx.x;
    int block_start = blockIdx.x * blockDim.x;           // first input index of this block's tile
    int global_tid = block_start + local_tid;
    int output_size = input_size - kernel_size + 1;
    int tile_size  = blockDim.x + kernel_size - 1;        // elements this block needs
    __shared__ float tile[BLOCK_SIZE + MAX_KERNEL_SIZE - 1];

    // Job 1 (helper): every thread helps load the tile.
    for (int i = local_tid; i < tile_size; i += blockDim.x) {
        if (block_start + i < input_size)                 // guard #1: don't read past input
            tile[i] = input[block_start + i];
    }

    __syncthreads();                                      // every thread reaches this: none returned

    // Job 2 (own): only threads with a real output element compute and store.
    if (global_tid < output_size) {                       // guard #2: don't write past output
        float acc = 0.0f;
        for (int j = 0; j < kernel_size; j++)
            acc += tile[local_tid + j] * kernel[j];
        output[global_tid] = acc;
    }
}
```

Compared with an early `return`:

| | early `return` | guard each access |
|---|---|---|
| threads with no output | leave at the top | stay, help load the tile, reach the barrier, then skip the store |
| out-of-range read of `input` | prevented by leaving | prevented by guard #1 |
| out-of-range write of `output` | prevented by leaving | prevented by guard #2 |
| `__syncthreads()` | not every thread reaches it | **every** thread reaches it |
| tile fully loaded? | only if the exited threads happened to own no needed slot | yes, always |

**One-line version:** `return` asks "does this *thread* have work?"; guards ask "is this *memory
access* in range?". In a kernel where threads help each other, only the second question is safe.

#### 4.1c Style 3: grid-stride loop

```cpp
for (int i = tid; i < n; i += blockDim.x * gridDim.x) { out[i] = 2.0f * in[i]; }
```
Launch a fixed number of blocks (e.g. a few per SM). Each thread handles several elements, and the
loop condition *is* the check.

#### 4.1d Other things an early `return` breaks
- **Warp-level operations** like `__shfl_sync(0xffffffff, ...)` or `__reduce_add_sync`. The
  `0xffffffff` mask promises all 32 threads of the warp take part. If some have returned, the
  result is undefined. Common in reductions.
- **When can the check be dropped?** Only if the size is guaranteed to be a multiple of the block
  size (e.g. `assert(n % BLOCK_SIZE == 0)` on the host). Most people keep it anyway, because it
  costs almost nothing.

#### 4.1e A loop condition can be an early exit too
*Added 2026-12-24, from `softmax_two_kernel.cu`*

```cpp
for (int i = threadIdx.x; i < BLOCK_SIZE; i += blockDim.x) { ...shuffles, barriers... }
```
There is no `return` here, but if `blockDim.x` doesn't divide `BLOCK_SIZE`, some threads leave the loop one
round before the others. With 256 threads and `BLOCK_SIZE` = 520, only 8 threads run the last round.

The condition `i < BLOCK_SIZE` answers two questions at once. **Split them:**

| question | decided by | same for every thread? |
|---|---|---|
| Does this thread **run** this round? | the loop: `round < ceil(BLOCK_SIZE / blockDim.x)` | yes, always |
| Does this thread **have an element** in it? | a guard on each global load or store | no |

```cpp
const int num_rounds = (BLOCK_SIZE + blockDim.x - 1) / blockDim.x;     // rounded up
for (int round = 0; round < num_rounds; round++)
{
    int i = threadIdx.x + round * blockDim.x;
    bool has_element = (i < BLOCK_SIZE) && (block_start + i < n);
    float x = has_element ? in[block_start + i] : NEUTRAL;             // 0 for a sum, -INFINITY for a max
    ...shuffles and barriers, run by every thread...
}
```
Both parts of `has_element` matter: `< n` is the end of the array, `< BLOCK_SIZE` is the end of this block's
share. Without the second, a block also counts elements that belong to the next block.

If the body has no shuffles or barriers (each thread works alone), the simple loop is fine.
The full story, with the wrong results: [softmax `LEARNINGS_CUDA_CPP.md`](../kernels/softmax/LEARNINGS_CUDA_CPP.md) §10.

**Rule of thumb:** always check bounds. Use `return` only when nothing after it needs every thread
of the block or warp.

### 4.2 Kernel launches are asynchronous: when do you need `cudaDeviceSynchronize()`?
*Added 2026-10-22, from the question "does a Triton kernel also need one?"*

A launch (`kernel<<<...>>>` in CUDA, `kernel[grid](...)` in Triton) only **queues** the kernel on a
GPU stream and returns to the CPU immediately. Work on the same stream runs **in order**. An
explicit wait is only needed when the **CPU** must know the GPU has finished.

| situation | CUDA C++ | Triton / PyTorch |
|---|---|---|
| next GPU op uses the result (same stream) | ordered automatically | ordered automatically (Triton launches on PyTorch's current stream) |
| copy the result back to the CPU | `cudaMemcpy` device→host **waits for the kernel** | `.cpu()`, `.item()`, `print()`, `.tolist()` wait automatically |
| **timing** | sync needed (or CUDA events) | `torch.cuda.synchronize()`, or `triton.testing.do_bench` (syncs for you) |
| **report a kernel error at the right line** | `cudaDeviceSynchronize()` return value (§5.1) | `torch.cuda.synchronize()` right after the launch while debugging |

So the `cudaDeviceSynchronize()` in `solve()` (v1/v2) isn't needed for correct results, because
the `cudaMemcpy` back to the host already waits. It's still useful for timing and for checking
errors. Without a sync, a timer measures only how long it took to *queue* the launch, and a crash
inside the kernel is reported at some later API call.

*Added 2026-12-23, from `kernels/softmax/softmax_two_kernel.cu`, which launches a kernel in a loop:*

- **A chain of kernels and device→device copies needs no sync between the steps**, because they share
  a stream. Removing both syncs from the softmax `solve()` (inside the pass loop and before the final
  kernel) left all 56 test cases correct.
- **The CPU can keep working while the GPU runs.** Updating `num_ele` or `blocksPerGrid` for the next
  pass is safe, because kernel arguments are captured at launch: changing the variable afterwards
  doesn't affect a kernel that is already queued.
- **The question to ask:** does the CPU need a GPU *result*, or need to know the GPU has *finished*?
  If neither, no sync.
- This holds for **one stream**. Work on different streams has no guaranteed order.
- **`cudaFree` isn't a kernel and isn't queued in a stream.** It's a CPU call that acts when it is called.
  It's still safe right after a launch, because for `cudaMalloc` memory it waits for the GPU first.
  Measured with a 218 ms kernel (NVIDIA L4): `cudaFree` right after the launch returned after 218 ms, even
  for a buffer the kernel didn't use. The CUDA docs only say it "**may** perform implicit
  synchronization", so don't use it as your sync. `cudaFreeAsync` (for `cudaMallocAsync` memory) is
  the version that is queued in a stream: it returned in 0.03 ms.
- **So a `cudaFree` inside a timed function hides a sync.** Allocate and free outside the timed part.


### 4.3 `blockDim` = threads per block, never outputs per block
*Added 2026-10-24*

`blockDim` is exactly the 2nd `<<< >>>` argument: threads per block, per dimension.
`dim3 block(16,16)` → `blockDim.x = 16`, `blockDim.y = 16`; total = `blockDim.x*blockDim.y*blockDim.z`
= 256. CUDA doesn't know how many outputs a thread computes.

| variable | meaning | set by |
|---|---|---|
| `gridDim` | number of **blocks** in the grid | 1st launch argument |
| `blockDim` | number of **threads** per block | 2nd launch argument |
| `blockIdx` | this block's position, `0 … gridDim-1` | hardware |
| `threadIdx` | this thread's position in its block, `0 … blockDim-1` | hardware |

Threads per block equals outputs per block **only when each thread computes one output**, as in
the convolution kernels (256 = 256). That's why `blockIdx.x*blockDim.x + threadIdx.x` works as an
output index there. In the 4×4-per-thread matmul: 256 threads but 64×64 = 4,096 outputs per block,
so output indexing uses your own `BM/BN/TM/TN` ([matmul learnings §6](../kernels/matmul/LEARNINGS_CUDA_CPP.md)).

**Order and limits** *(added 2026-10-24)*: `kernel<<<grid, block>>>`, grid **first**. With
`grid(256,256)`, `block(16,16)`: `gridDim.x = 256`, `blockDim.x = 16`. Swapping them still compiles
but asks for 65,536 threads per block, so the launch fails (silently without an error check, §5.1).
Limits: **≤ 1,024 threads per block** in total (`x*y*z`); grid `x` ≤ 2³¹−1, `y`, `z` ≤ 65,535.

### 4.4 The execution model: every thread runs the same kernel (SPMD)
*Added 2026-10-27, from debugging the `A_smem` print in `matmul_v1.cu` (now `matmul_2d_blocktiling.cu`)*

Every thread of every block runs **the same kernel code**, top to bottom. Only the ID values
differ, and the code turns them into different behaviour:
- **which data**: index arithmetic (`row0 = threadIdx.y * 4`);
- **which code**: `if` conditions (`if (gr < M)`, a debug-print condition).

This is **SPMD** (single program, multiple data). Triton is the same one level up: every *program*
(`tl.program_id`) runs the kernel on a different tile.

- **An `if` only controls the code inside its braces.** Debug print: all threads copy (no condition)
  → `__syncthreads()` → *one* thread prints (a condition on `blockIdx` **and** `threadIdx`). A
  thread condition on the print doesn't take anyone out of the copy, and
  any thread can print the whole tile because shared memory is visible to the whole block.
  Without the thread condition, all 256 threads print it.
- **Keep `__syncthreads()` outside such `if`s:** every thread must reach it (§2.2 #1).
- **Blocks run in no guaranteed order**, not all at once (as many as fit on the SMs). No barrier
  across blocks inside a kernel; `__syncthreads()` is per block.
- **Warps execute each instruction together.** If threads of one warp take different sides of an
  `if`, the warp runs both sides one after the other (**divergence**). Harmless for a debug print;
  costly in hot loops. Not every `if` is a branch, though: see §10.

**CUDA vs Triton, same model one level apart** *(added 2026-10-27)*:

| | CUDA C++ | Triton |
|---|---|---|
| you write the kernel for | one **thread** | one **program** (a tile) |
| IDs | `threadIdx` + `blockIdx` | `tl.program_id` only (= `blockIdx`; no `threadIdx`) |
| threads inside a program/block | you write the `threadIdx` math | compiler generates `num_warps × 32` threads and splits the tile by layout (Triton notes Q3/Q4) |

Underneath, every hardware thread runs the same compiled kernel in both. Triton just writes the
thread level for you, so load/compute mappings, coalescing and barriers are your job in CUDA C++
and compiler choices in Triton.
---

## 5. Debugging

### 5.1 Check errors, and use `compute-sanitizer`
*Added 2026-10-21*

CUDA API calls and kernel launches report errors by return code. Nothing is printed unless you
check:
```cpp
kernel<<<grid, block>>>(...);
cudaError_t err = cudaGetLastError();          // launch errors (bad config, wrong arch)
if (err != cudaSuccess) printf("launch: %s\n", cudaGetErrorString(err));
err = cudaDeviceSynchronize();                 // errors while the kernel ran
if (err != cudaSuccess) printf("run: %s\n", cudaGetErrorString(err));
```
`compute-sanitizer ./binary` catches API errors and out-of-bounds memory accesses, with no code
changes.

### 5.2 Read the SASS to see what the compiler actually did
*Added 2026-10-21*

SASS is the GPU's real machine code. It shows exactly which loads happen, where, and how the loops
were unrolled:
```bash
nvcc -arch=native -cubin 1d_convolution_v1.cu -o v1.cubin
cuobjdump -sass v1.cubin | grep -E 'LDG|LDS|LDC|FFMA'
```
| instruction | meaning |
|---|---|
| `LDG` | load from **global** memory (through L1/L2) |
| `LDS` / `STS` | load from / store to **shared** memory |
| `LDC` | load from **constant** memory |
| `FFMA` | fused multiply-add, FP32 (§3.2) |

Example from v1: the convolution loop was unrolled 16 at a time, with one `LDG` per `kernel[j]` and
one `LDS` per `shared_mem_array[local_tid+j]`. That's how §6.2 was confirmed.


### 5.3 Two errors seen while writing the tiled matmul
*Added 2026-10-27*

**`cudaErrorInvalidConfiguration` (error 9): the launch itself was rejected**, before any thread
ran. Usual causes: a **grid dimension of 0** (e.g. a ceiling-division formula that rounds down for
small sizes), more than **1,024 threads per block**, or more **shared memory** than the per-block
limit. Debug by printing `grid.x/.y` and `block.x/.y` just before the launch and checking them
against hand-computed values. Test any `cdiv` formula on a tiny case first (`cdiv(5, 2)` must be 3).

**`arr[a, b]` is not 2D indexing.** Inside `[ ]` the comma is C++'s **comma operator**: evaluate
`a`, discard it, keep `b`. So `A_smem[r, c]` = `A_smem[c]` (a whole row), and nvcc warns
`expression has no effect`. 2D arrays need `A_smem[r][c]`.

### 5.4 A missing `;` after a `struct` breaks the *next* line, so the error points to the wrong place
*Added 2026-11-07, from `kernels/matrix_transpose/matrix_transpose_smem.cu` (the `Timing` struct)*

Which `}` needs a `;`:

| the `}` closes... | `;` after it? | examples |
| --- | --- | --- |
| a block of code | no | function body, `if`/`else`, `for`/`while`, `namespace` |
| a type definition | **yes** | `struct`, `class`, `union`, `enum` |
| an expression inside a statement | **yes** | `auto fn = [&] { ... };`, `int a[] = {1, 2, 3};` |

**Why a struct needs it:** a struct definition is a declaration, and C++ lets you declare variables
of the new type in the same statement, after the `}`: `struct Timing { ... } t1, t2;`. So after
the `}` the compiler waits for variable names or a `;`.

**The symptom:** with `struct Timing { ... }` and no `;`, the compiler folds the next line into the
same declaration. Here the next line was `template <typename F>`, so nvcc reported
`error: "template" is not allowed` at **line 22**, while the bug was at **line 20**. It also broke
the parse of the kernel's own `template<int BM, int BK>` further down, which produced about ten
follow-on errors (`identifier "BM" is undefined`, `"lin_tid" is undefined`, ...).

**Lesson:** fix the **first** error and recompile. Follow-on errors are often just noise. When an
error makes no sense on its line, look at the line **above** it, especially a `}` that closes a
`struct` or `class`.

---

## 6. Memory spaces

### 6.1 Overview: where data can live
*Added 2026-10-21*

| space | declared as | scope / lifetime | size (typical) | speed | good for |
|---|---|---|---|---|---|
| registers | local variables (`float acc`) | one thread | 255 regs/thread max | fastest | accumulators, per-thread values |
| shared | `__shared__` | one block, for the kernel's duration | ~48–100 KB per block (depends on GPU) | ~L1 speed | tiles reused by many threads in a block (§2) |
| constant | `__constant__` at file scope | all threads, set from the host | **64 KB** total | fast **when a warp reads the same address** | small read-only data like convolution filters |
| global | `cudaMalloc` pointer | all threads, until `cudaFree` | GBs (DRAM) | slowest; cached in L2 (+ L1) | inputs/outputs |

### 6.2 Warp broadcast: same-address reads are cheap
*Added 2026-10-21, from `1d_convolution_v1.cu`*

In v1, every thread reads `kernel[j]` from **global** memory in its inner loop (confirmed in SASS:
one `LDG` per `j`, §5.2). That costs less than "256 threads × DRAM" because:

1. **Broadcast.** All 32 threads of a warp read the *same* `kernel[j]` at the same time. The
   hardware merges this into one request and sends the value to all 32 threads. So it's one load
   per warp per `j`, not one per thread.
2. **Caching.** The filter is at most 8 KB (2047 floats). After the first touch it stays in L2,
   usually in L1 too. DRAM is read about once.

What's left to pay: every warp still issues a load for every `j` and waits on L1/L2 latency.

The same reasoning applies to the input tile: neighbouring blocks' overlapping halos mostly come
from L2, not DRAM.

The same broadcast rule holds in shared memory (many threads reading one word = no bank conflict);
see [`MEMORY_ACCESS_GENERAL.md`](MEMORY_ACCESS_GENERAL.md), key takeaway 2 and Q11.

### 6.3 Options for a small read-only array that every thread reads (e.g. a convolution filter)
*Added 2026-10-21, from `1d_convolution_v1.cu`*

| option | how | notes |
|---|---|---|
| **`__constant__` memory** (best fit) | `__constant__ float kernel_c[MAX_KERNEL_SIZE];` at **file scope**; fill from the host with `cudaMemcpyToSymbol(kernel_c, kernel_h, bytes)`; read as `kernel_c[j]` in the kernel (no pointer argument) | The textbook choice for convolution filters. The constant cache is built for warp-uniform reads. **But:** if threads in a warp read *different* addresses, the reads are serialized, which is slow. 64 KB limit. Takes nothing from the shared-memory budget. |
| shared memory | a second `__shared__` array, filled by the block before `__syncthreads()` | Also fast for broadcast. Uses up to 8 KB more shared memory per block and needs a copy step. |
| `const float* __restrict__` | add `__restrict__` to the pointer parameter | Promises the compiler no other pointer writes to this data, which lets it use the read-only cache path. Smallest change, smallest gain. |

### 6.4 2D arrays vs 1D indexing
*Added 2026-10-23*

| memory | 2D indexing? | example |
|---|---|---|
| fixed-size local array (registers) | **yes** | `float acc[TM][TN]; acc[i][j] += a[i]*b[j];` |
| static shared array | **yes** | `__shared__ float As[BM][BK]; As[r][c]` |
| global memory (`cudaMalloc` pointer) | **no**, compute the offset | `A[row*K + col]`. A `float*` has no shape (like Triton's `stride_am`/`stride_an`) |
| dynamic shared (`extern __shared__`) | 1D, **or** cast to a 2D view if the column count is compile-time | `float (*As)[BK] = reinterpret_cast<float (*)[BK]>(smem); As[r][c]` |

- `acc[i][j]` is laid out row-major, identical to `acc[i*TN + j]`: same machine code.
- **No `std::vector` in device code.** It's host-only and allocates on the heap. Use plain arrays.
- **What keeps an array in registers is constant indices, not 1D vs 2D.** Registers can't be indexed
  by a runtime value, so keep loops over `i`, `j` unrolled (`#pragma unroll`, constant `TM`/`TN`).
  Otherwise the compiler may move the array to **local memory** (DRAM). For small arrays it can
  sometimes avoid that.
- **Check:** `nvcc -Xptxas -v` prints registers used, `bytes stack frame` and spills per kernel.
  Tested 2026-10-23: `float acc[4][4]` with unrolled loops gave 40 registers, 0 stack, 0 spills.
  Even a runtime index `acc[r%4][r%4]` stayed at 0 stack for this small array.

**Clarification: loop variables as indices are fine** *(added 2026-10-23, follow-up question "so
we can't use `acc[i][j]` with loop variables?")*

You can, and that's the normal way to write it. The requirement is that the loop gets
**unrolled**:
- **Registers have no addresses.** They're named in the instruction itself (`R4`, `R5`, ...),
  fixed at compile time. No instruction means "register number `i`" for a runtime `i`. (Shared
  and global memory are addressable, which is why runtime indices work there.)
- **Unrolling turns loop variables into constants.** With constant bounds, the compiler copies the
  body and puts the actual numbers in place of `i` and `j`:
  ```cpp
  acc[0][0] += a[0] * b[0];    // → FFMA R4,  R20, R24, R4
  acc[0][1] += a[0] * b[1];    // → FFMA R5,  R20, R25, R5
  ...                          // 16 copies; no i, no j left (register numbers illustrative)
  ```
  So "indices known at compile time" means known **after unrolling**.

| code | in registers? | why |
|---|---|---|
| `for (i < TM)`, `TM` compile-time | ✅ | unrolled, so `i` becomes 0..TM-1 |
| `for (i < tm)`, `tm` a runtime argument | ❌ likely not | can't unroll, so `acc[i]` needs a runtime index |
| `acc[threadIdx.x % 4]`, `acc[data[k]]` | ❌ maybe not | the index depends on runtime values |

❌ means the compiler may move `acc` to addressable **local memory** (DRAM, slow). Tiny arrays can
sometimes escape this. `#pragma unroll` makes sure the loop is unrolled; the compiler usually
unrolls small constant-bound loops anyway.

**One-line rule** *(added 2026-10-23)*: runtime loop bounds are fine **unless** the loop variable
indexes a **per-thread local array** you want in registers (`acc[]`, `a[]`, `b[]`). The loop
variable itself is always a register, and that's fine. Example: in `1d_convolution_v2.cu`, every
loop (`k < kernel_size`, ...) has runtime bounds and that's correct. Those loops only index shared
and global memory, and `acc` is a scalar `float` (one register, no index). The register-array
concern applies to kernels like matmul, where each thread keeps a small array (its `TM×TN` tile).

---

## 7. Matmul tiling

Matmul-specific notes (tile levels, the outer product, index mappings, bounds when loading tiles,
stress testing) are in [`kernels/matmul/LEARNINGS_CUDA_CPP.md`](../kernels/matmul/LEARNINGS_CUDA_CPP.md).

---

## 8. Vectorized access (`float4`) and alignment

*Added 2026-11-08, from the discussion after timing `kernels/matrix_transpose/` (the smem kernel uses only
32-bit accesses; the README's float4 TODO). Not yet used in any kernel here.*

### 8.1 What `float4` is and why it helps

`float4` is a built-in struct of 4 floats (`.x .y .z .w`): 16 bytes, declared **16-byte aligned**. Loading one
makes the compiler emit **one 128-bit load** (SASS `LDG.E.128`, PTX `ld.global.v4.f32`) instead of four 32-bit
ones (`LDG.E`). Stores likewise.

```cpp
float  a = in[i];                                   // 32-bit load  -> 1 register
float4 v = reinterpret_cast<const float4*>(in)[k];  // 128-bit load -> 4 registers: in[4k .. 4k+3]
```

Same bytes, fewer instructions: one warp instruction moves 32 x 16 B = **512 B** instead of 128 B, so more bytes
are in flight per instruction (Little's law, [`PROFILING_GENERAL.md`](PROFILING_GENERAL.md) §9). On the A100, a
plain copy kernel reached ~74% of spec with 4-byte accesses and ~85% with `float4`, more than `cudaMemcpy`.

### 8.2 Alignment: what it is

**Memory is just a flat list of bytes; nothing is carved up.** "16-byte aligned" is a property of the address
*number*: it is a multiple of 16 (the low 4 bits are `0000`), like the centimetre marks on a millimetre ruler.

The same flat strip of bytes, with a tick at every address that is a multiple of 16. The ticks mark off
**16-byte boxes** (box number = `address / 16`, position inside the box = `address % 16`); they're a way of
*numbering* bytes, not walls in memory:

```
address: 4096            4112            4128
         |               |               |
bytes:   f0f0f0f0f1f1f1f1f2f2f2f2f3f3f3f3f4f4f4f4f5f5f5f5f6f6f6f6f7f7f7f7 ...   (one flat strip)
         \_____ box 256 _____/\_____ box 257 _____/
```

(Drawing the strip wrapped every 16 bytes, one box per line, is the same picture: like text wrapped at a fixed
line width, it's still one string. These boxes have nothing to do with the rows of a matrix.)

The boxes matter because of the **hardware**: the load unit, L1 and buses are wired to move whole boxes,
picked by the upper address bits. A 128-bit load is wired as "fetch one box"; it has no circuit to take half of
one box and half of the next. So an aligned `float4` (f0..f3 = box 256, f4..f7 = box 257) is fine, and one
starting at f2 fails with **`misaligned address`**. GPUs chose not to build the split-and-stitch path (x86 CPUs
do, at some cost).

**Why the ticks can't move: the address bits are wired.** The memory system splits every address by its binary
bits: the **upper bits pick the unit** (box, sector, cache line, bank, DRAM row) and the **lower bits pick the byte
inside it**. Picking bits costs nothing (it's just which wires go where), while splitting at arbitrary boundaries
would need arithmetic in the address path, so almost every CPU and GPU works this way (NVIDIA's exact internals
aren't public; the principle is standard).

```
address 4100 = 0001 0000 0000 0100
               ^^^^^^^^^^^^^^ ^^^^
               which 16-B box  byte inside the box (low 4 bits)
```

| hardware level | unit | "which unit" | "where inside" |
| --- | --- | --- | --- |
| shared memory | 32 banks x 4 B | bank = (address / 4) % 32 | low 2 bits |
| L1 / L2 cache | 128 B lines, 32 B sectors | line = address / 128 | low 7 bits |
| DRAM | 32-64 B bursts, KB-sized rows | upper bits | lower bits |

The load/store unit checks each access against its size: an N-byte access needs its low log2(N) bits zero (`float`
2 bits, `float2` 3, `float4` 4). That guarantees the access sits inside one unit at every level, so the data path can
move it in one piece with byte lanes in fixed positions (box byte 0 → register byte 0, ...). A misaligned `float4`
(e.g. at 4100) would need two fetches plus a byte shifter to stitch them; GPUs don't build that path for vector
loads, so the check fails with `misaligned address`. Software can't declare "4100 is my new tick": you choose where
your **data** starts, not where the hardware's units are.

The general rule (natural alignment): an N-byte access must start at a multiple of N. `float` 4 B, `float2` /
`double` 8 B, `float4` 16 B. The larger units (32 B sectors, 128 B lines) don't cause errors; crossing them only
costs extra transfers (coalescing, [`MEMORY_ACCESS_GENERAL.md`](MEMORY_ACCESS_GENERAL.md)).

**Which float indices may start a `float4`:** element `i` is at `base + 4i`, which is a multiple of 16 exactly
when `i` is a multiple of 4 (given an aligned `base`). With `reinterpret_cast<float4*>(p)[k]`, vector `k` starts
at float `4k`, so it's always aligned **if `p` is**. `(float4*)(p + 1)` starts 4 bytes off: every access misaligned.

### 8.3 Who guarantees what

| layer | role |
| --- | --- |
| DRAM | flat bytes, no structure |
| hardware (load unit, caches) | fixed boundaries from address bits; a 128-bit access can't cross a 16 B boundary |
| compiler | the pointer type picks the **step size** (`p[1]` = +4 B, `p4[1]` = +16 B) and the **instruction width**; it trusts casts (no check), and aligns variables it places itself (`float4` locals, `__shared__` arrays, struct members) |
| `cudaMalloc` | software policy: every allocation starts at a multiple of 256 (so of 16 too) |

**A cast changes nothing in memory.** `float4* p4 = (float4*)p;` holds the same address number. Only the
compiler's reading changes: like reading the same book word by word vs line by line.

**`cudaMalloc` never "runs out of aligned addresses":** it takes memory in big, aligned chunks and rounds every
allocation up to its granularity (>= 256 B; `cudaMalloc(4)` still uses >= 256 B), so every block and every free gap
starts aligned. The failure that can happen is **no contiguous free range big enough** (`cudaErrorMemoryAllocation`
even with enough total free memory), and GPU virtual memory mostly hides physical fragmentation.

### 8.4 Matrices: when the row length matters

- **Row-agnostic ops** (copy, elementwise add/scale): treat the matrix as one flat array. A `float4` may span two
  rows (with `cols = 6`, vector 1 = `(0,4) (0,5) (1,0) (1,1)`), and that's fine. Only `rows x cols` must be a
  multiple of 4, or handle the last 1..3 elements with a scalar tail.
- **Row-aware ops** (transpose, 2-D tiling): a thread wants 4 neighbours **in the same row**, and every row segment
  must start aligned. Row `r` starts at element `r x cols`, so **`cols` must be a multiple of 4** (with `cols = 6`,
  every odd row starts at byte offset 24, 72, ...: misaligned). Otherwise: scalar fallback for the leftover columns,
  or check up front and use the scalar kernel.
- **Both conditions are needed: aligned `base` AND `cols % 4 == 0`.** Row `r` starts at
  `base + r x cols x 4` bytes. `cols % 4 == 0` only makes the row starts *evenly spaced* in whole 16-byte boxes,
  measured **from `base`**; alignment is about the **absolute** address. If `base` is off a tick, every row is off by
  the same amount (example `cols = 8`, 32 B per row):

  | row | base = 4096 (aligned) | base = 4100 (4 B off) |
  | --- | --- | --- |
  | 0 | 4096 ✅ | 4100 ❌ |
  | 1 | 4128 ✅ | 4132 ❌ |
  | 2 | 4160 ✅ | 4164 ❌ |

  Like fence posts every 16 m starting at 4 m: evenly spaced, none on a 16 m mark. `cudaMalloc` gives the aligned
  `base`; the problem size gives `cols % 4 == 0`; the run-time check in §8.6 tests both.
- **4 elements, not 16:** the hardware needs 16 **bytes** = 4 floats, so `cols % 4 == 0` is the real requirement.
  LeetGPU's transpose (7000 x 6000) qualifies on both sides, so a hand-written CUDA `float4` kernel can vectorize
  both loads and stores.
- **Triton is stricter than the hardware.** It can't see stride values at compile time, so it specializes integer
  arguments on one test only: **divisible by 16 (elements)**. It then knows the alignment and vectorizes; otherwise
  it plays safe with scalar accesses. In the transpose: input stride 6000 = 16 x 375 → vectorized **loads**; output
  stride 7000 = 16 x 437.5 → scalar **stores**, even though 7000 is divisible by 4 and `float4` would be legal.

### 8.5 For the float4 transpose (TODO)

4 neighbours in an input row become 4 neighbours in an output **column**, so you can't store the `float4` you
loaded. Shared memory does the regrouping: load a `float4` from an input row into the tile; on the store side,
gather 4 values that are consecutive **down a tile column** (consecutive along the output row) and store them as one
`float4`. Re-check the thread count per tile and whether the +1 padding still avoids bank conflicts. Suggested
warm-up: a `float4` copy or vector add first.
Note for the smem tile: with `float tile[64][65]` (+1 padding) the tile **rows** are not 16-byte aligned (see
§8.6), so read and write the smem tile with scalar accesses, or pick a padding / swizzle that keeps rows aligned.

### 8.6 Making sure the base pointer is aligned
*Added 2026-11-08*

`reinterpret_cast<float4*>(p)[k]` is aligned for every `k` **only if `p` is**. You can't move `p`, so either you
**know** it's aligned from where it came, or you **check** at run time and pick a path.

**Where `p` comes from**

| where `p` comes from | 16-byte aligned? |
| --- | --- |
| `cudaMalloc` | ✅ guaranteed: 256-byte aligned, and 256 = 16 x 16, so every multiple of 256 is a multiple of 16 (in binary: low 8 bits zero ⇒ low 4 bits zero). One big alignment covers every smaller one (4, 8, 16, 32, 128) |
| a fresh PyTorch CUDA tensor (`torch.empty`, `randn`, ...) | ✅ the caching allocator also hands out large-aligned blocks |
| **a pointer with an offset**: `p + 1`, a tensor slice like `x[:, 1:]`, or `x[1:]` with odd `cols` | ❌ not necessarily: the offset moves it off the 16-byte ticks. `p + n` is aligned only if `n % 4 == 0` (floats) |
| a `__shared__` or local array you declare | ✅ if declared as `float4`, or with `__align__(16)` / `alignas(16)`. A plain `float` array is only promised **4**-byte alignment |

**Check at run time** (the safe pattern for `solve`, which gets raw pointers from an unknown caller):

```cpp
#include <cstdint>   // uintptr_t
bool aligned16(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

if (aligned16(input) && aligned16(output) && cols % 4 == 0 && rows % 4 == 0)
    transpose_float4<<<...>>>(...);   // fast path
else
    transpose_scalar<<<...>>>(...);   // always works
```

`reinterpret_cast<uintptr_t>(p)` turns the pointer into its plain address number; `% 16` asks "is it on a tick?".
Triton does the same test automatically (`arg % 16 == 0` in `triton/backends/compiler.py`). A third option for flat
1-D kernels is **peeling**: scalar for the first 1..3 elements up to a tick, `float4` for the middle, scalar tail.

**Shared memory: who picks the address.** Shared memory has its own address space per block, starting at 0. There
is no run-time allocator: the **compiler** lays out the static `__shared__` arrays at fixed offsets, honouring each
type's alignment and inserting padding where needed. Measured on the A100 (`__cvta_generic_to_shared` gives the
offset):

```cpp
__shared__ float  a[3];                  // @ 0    (12 B)
__shared__ float4 b[4];                  // @ 16   (12..15 padding: float4 needs a multiple of 16)
__shared__ float  c[5];                  // @ 80
__shared__ __align__(16) float d[8];     // @ 112  (c ends at 100; padded to 112)
__shared__ float  tile[64][65];          // @ 144; tile[1] @ 404, tile[2] @ 664, tile[4] @ 1184
```

- **Order:** in both tests on nvcc 12.8 the arrays were placed in declaration order, each padded up to its type's
  alignment (a second test: `float p[1]; float4 q[1]; float r[1]; float4 s[1]; double t[1]` → 0, 16, 32, 48, 64, wasting
  12 bytes after each `float`). The CUDA docs don't promise the order, so never compute one array's address from
  another's; only each array's own alignment is guaranteed. Grouping arrays from largest alignment to smallest avoids
  the padding. **Unused** `__shared__` arrays are removed entirely (a 1 KB untouched array added 0 bytes: 72 bytes smem).
- So yes: a `float4` (or `__align__(16)`) smem array starts at a multiple of 16 (0, 16, 32, ...). A plain `float` array
  happened to land on 0 or 144 here, but only 4-byte alignment is promised: declare it `float4` or `__align__(16)` if
  you'll read it with `float4`.
- **The array start isn't enough for a 2-D tile.** Each row of `tile[64][65]` is 65 x 4 = 260 bytes, and 260 % 16 = 4.
  Rows 1, 2, 3 start 4, 8, 12 bytes off a tick (404, 664, ...); only every 4th row (1184) is aligned. The +1 padding
  that avoids bank conflicts breaks `float4` access to the tile rows. A row length that is a multiple of 4 floats
  (e.g. `[64][68]`, padding +4) keeps every row aligned, but changes the bank pattern: re-check conflicts.

---

## 9. Matrices in memory: 1-D storage, 2-D view

*Added 2026-11-10, from debugging and timing `kernels/matrix_transpose/matrix_transpose_smem_float4.cu`
(questions: "how is a 35 x 35 matrix laid out?", "where do `rows`/`cols` come from in the mask?", "what do the
warps do when a tile row isn't a multiple of 32?").*

### 9.1 A matrix is one flat block; `cols` is what makes it 2-D

- `cudaMalloc(rows * cols * sizeof(float))` gives **one contiguous run** of floats, no gaps. Row-major: row 0,
  then row 1 right after it. For 35 x 35: `[0][34]` is at byte 136, `[1][0]` (the 36th float) at byte 140.
- Memory has no rows. The 2-D view exists only in **two integers** and one formula:
  `flat = r * cols + c`. The same 1024 floats are 32 x 32, 16 x 64 or 8 x 128 depending on `cols`: `(1, 0)` is
  flat 32, 64 or 128. Every choice runs without error; only the shape the data was **written with** gives the
  right answer (`main` fills `input_h[i*cols + j]` with `cols = 6000`, so the kernel must use 6000 too).
  That's why every kernel takes `rows` and `cols` as arguments: it's the only place the shape exists.
- **Static arrays bake the stride into the type.** `__shared__ float A[32][32]` is also one flat block; the
  compiler turns `A[r][c]` into `base + (r*32 + c) * 4`. The +1 padding (`tile[64][65]`) is just a different
  stride (65), which is how it shifts each row by one bank.
- **No bounds checking anywhere.** `A[0][40]` silently becomes `A[1][8]`; past the last row is off the end of the
  array (in C++ strictly undefined behaviour). Staying inside the shape is the kernel's job.
- Row length in bytes decides row alignment (§8.4): 35 floats = 140 B, not a multiple of 16, so rows 1, 2, ...
  aren't 16-byte aligned. `cudaMallocPitch` pads each row to an aligned *pitch* (then index with `r * pitch`);
  plain `cudaMalloc` (what LeetGPU uses) never pads.

### 9.2 Why the bounds mask is 2-D

The mask `r < rows && c < cols` checks that a coordinate **exists in the matrix** before it's turned into a flat
index. The formula is one-to-one only inside that range. Outside it still produces a number, just the wrong one.
Example: 35 x 35 matrix, 32 x 32 tiles, so edge tiles have threads for columns 35..63:

| missing check | example | result |
| --- | --- | --- |
| `c < cols` | `(0, 36)` → flat 36 = `[1][1]` | **wraps into the next row**: wrong element, no error (a write corrupts real data) |
| `r < rows` | `(40, 0)` → flat 1400 > 1224 | **past the end of the buffer**: illegal memory access, or garbage |

A single `flat < rows*cols` check would only catch the second case.
**`float4` version:** a `float4` at `(r, c)` covers `c..c+3`. `c < cols` only proves the first float exists; the
rest can wrap into row `r+1`. If `cols % 4 == 0` (and `c` is a multiple of 4), `c < cols` implies `c + 3 < cols`,
so the single check is enough. That's why the LeetGPU shape 7000 x 6000 needs no extra handling.

### 9.3 Loading a tile: what each warp touches

The usual loop (as in `matrix_transpose_smem.cu`) walks a **tile-local** index `i` and splits it:

```cpp
for (int i = lin_tid; i < BM*BK; i += num_threads) {
    int row = i / BK, col = i % BK;                            // tile coordinate
    int r = block_start_row + row, c = block_start_col + col;  // matrix coordinate
    if (r < rows && c < cols) tile[row][col] = input[r*cols + c];
}
```

- **`col = i % BK < BK`** keeps a thread out of the neighbouring tile on the right; **the loop bound
  `i < BM*BK`** keeps `row < BM` (the first float4 bug mixed units here and ran off the bottom of the tile).
  `blockIdx` (via `block_start_*`) says *which* tile; `i` only ever covers this one.
- **A tile is not contiguous in DRAM** (only its smem copy is). Tile rows are `cols` floats apart in the matrix.
- Consecutive `i` = consecutive floats **within a tile row**. When a warp's 32 lanes cross the end of a tile row,
  `i % BK` wraps them to the next tile row and the address **jumps**. From `(row, BK-1)` to `(row+1, 0)`:
  `+cols` down one row, `-(BK-1)` back to column 0, so the jump is **`cols - (BK-1)` floats** (BK = 35,
  cols = 6000: 5,966 floats). It depends on `cols`, not on `blockIdx` (the tile position cancels out).
- **Tile width a multiple of 32** (e.g. BK = 64): warps tile each row exactly and never straddle a row end.
  Jumps happen only **between** warps, which costs nothing: each warp issues its own request and gets its own
  sectors anyway. What matters is the 32 addresses *inside* a warp (see
  [`MEMORY_ACCESS_GENERAL.md`](MEMORY_ACCESS_GENERAL.md) takeaway 6).
- **Tile width not a multiple of 32** (e.g. BK = 35): some warps make **two** contiguous runs instead of one. That
  means more sectors and transactions: coalescing **degrades** but doesn't break (nothing like the strided naive
  kernel). Lanes are **not** idle because of the width: `i % BK` gives every lane an element.
- **Full efficiency also needs aligned run starts:** a 128-byte warp run starting on a 32-byte sector boundary
  touches 4 sectors, otherwise 5. Holds for 7000 x 6000 with BK = 64 (row = 24,000 B, a multiple of 32).

**Where idle threads come from:**

1. **Tile area vs thread count**, on the **last pass** of the loop: if `BM*BK % num_threads != 0`, the last pass
   has fewer elements than threads. 35 x 35 = 1225 with 256 threads: 4 full passes (1,024) + a 5th with
   **201 active, 55 idle**. 64 x 64 = 4096 with 256 threads divides evenly: none.
2. **Tiles at the matrix edge** (not at every tile boundary: where two interior tiles meet, every thread works).
   The `if` turns off lanes whose `(r, c)` is outside the matrix. The hardware masks those lanes; the warp doesn't
   "know" anything, each thread evaluates its own condition. 7000 x 6000 with 64 x 64 tiles:
   - **right edge:** 6000 = 93 x 64 + **48** → in every tile row, warp 1 (cols 32..63) has 16 active, 16 idle
     lanes (**part of a warp**);
   - **bottom edge:** 7000 = 109 x 64 + **24** → tile rows 24..63 don't exist, so their warps are **entirely idle**;
   - **corner tile:** both.

**Summary**

| | coalescing within a warp | idle threads |
| --- | --- | --- |
| tile width a multiple of 32 | one contiguous run per warp | none (if `BM*BK % threads == 0`) |
| tile width not a multiple of 32 | some warps split into 2 runs (more sectors) | only on the last pass, if `BM*BK % threads != 0` |
| tiles at the matrix edge | same as above | lanes whose `(abs_row, abs_col)` is outside the matrix |

---

## 10. Branches, predication and warp divergence

*(added 2026-11-16, from `kernels/relu/relu_naive.cu` and `relu_float4.cu`, SASS read on an RTX 4090)*

### 10.1 What warp divergence is

The 32 threads of a warp execute one instruction at a time, together. If some lanes take the `if`
side and others the `else` side, the warp runs **both** sides one after the other, with the lanes
that don't belong to each side switched off. That is divergence. It costs time only when both sides
are long **and** it happens in many warps.

### 10.2 A short `if` is usually not a branch: predication

For a short `if`/`else` (or `?:`), the compiler doesn't emit a jump. It computes a per-lane
true/false flag (a predicate register `P0`..`P6`) and uses it to pick the result or switch an
instruction off. Every lane runs the same instructions, so there is nothing to diverge.

ReLU's `x < 0 ? 0.0f : x` in the float4 kernel becomes a compare and a select:

```
FSETP.GEU.AND P0, PT, R8, RZ, PT   // P0 = (x >= 0), per lane
FSEL R8, R8, RZ, P0                // R8 = P0 ? x : 0   (a select, no jump)
STG.E.128 [R6.64], R8
```

The naive kernel's `if (x < 0) out = 0; else out = x;` keeps both stores, each guarded by the flag:

```
@P1  STG.E [R4.64], R3    // lanes with x >= 0 store x
@!P1 STG.E [R4.64], RZ    // the other lanes store 0
```

Every lane steps through both instructions; each is switched off in the lanes it doesn't apply to.
No jump, no divergence. The `if`/`else` form and the `?:` form compile to the same kind of code, so
pick whichever reads better.

### 10.3 Bounds and tail checks are real branches, but almost never divergent

`if (tid_global < N)`, `if (tidx4_global < N/4)` and `else if (tidx4_global == N/4)` compile to
real jumps (`@P0 BRA ...`), since their bodies contain loads and stores. But all 32 lanes of a warp
agree on the answer, except in the **one warp that contains the end of the array**. ReLU at
N = 25M: 781,250 warps (naive) or 195,313 warps (float4), and at most 1 diverges. In the float4
kernel that is also the warp where a single lane writes the 1-3 tail floats while the other 31 wait.

Divergence hurts when the condition depends on the lane in a way that splits *every* warp, e.g.
`if (tid % 2)` inside a hot loop, with long bodies on both sides. A condition on `tid / 32` (the warp
ID) never splits a warp.

### 10.4 In a memory-bound kernel it wouldn't show anyway

Both ReLU kernels run at ~91% of the 1,008 GB/s spec, the same as a D2D copy. The time is spent
waiting on DRAM; a few extra instructions per warp fit inside that wait.

### 10.5 Side note: what the compiler did with the float4 tail loop

In `relu_float4.cu` the compiler checks `N % 4 > 0` once at the start and jumps to one of two copies
of the main loop, so with N % 4 == 0 the tail check costs nothing. In the other copy it unrolled
`for (j = 0; j < N % 4; j++)` into blocks of 16, 8 and 4 iterations, because it doesn't know
`N % 4` is at most 3. Bigger code, not slower code. To check a question like this, read the SASS
(§5.2): `cuobjdump -sass <binary>`, then look for `BRA` (jumps) vs `FSEL` / `@P` (predication).

---

## 11. Sizing the grid from the GPU: occupancy API, grid-stride loops, and C++ scope rules

*(added 2026-12-02, from writing `kernels/reduction/reduction_grid_stride.cu` on an RTX 4090)*

### 11.1 How many blocks fit on the GPU at once: `cudaOccupancyMaxActiveBlocksPerMultiprocessor`

A grid-stride kernel launches a fixed number of blocks, picked from the GPU rather than from N. The
natural choice is "as many blocks as can be resident at the same time":

```cuda
int dev, numSMs, blocksPerSM;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev);      // 128 on the RTX 4090
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, my_kernel,      // the compiled kernel
                                              threadsPerBlock,              // 128
                                              0);                           // dynamic smem bytes
int maxBlocks = numSMs * blocksPerSM;                                       // 128 x 12 = 1,536
```

The API looks at the **compiled** kernel (registers per thread, static shared memory per block) plus
the threads per block and dynamic shared memory you pass, and returns how many blocks fit on one SM.
Whichever resource runs out first sets the limit. For the reduction kernel (12 registers, 128 B smem,
128 threads) the limit was the SM's 1,536-thread cap: 1,536 / 128 = 12 blocks (48 warps).

Take `min(maxBlocks, blocks actually needed for N)` so a small N doesn't launch empty blocks. The
result is a ceiling, not a target: fewer blocks are often just as fast (see the reduction LEARNINGS
§7 for the effect of using more).

### 11.2 A template kernel must be passed with its template argument filled in

```cuda
template <int NUM_WARPS> __global__ void reduction_kernel(...);

cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, reduction_kernel<int>, 128, 0);       // error
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, reduction_kernel<NUM_WARPS>, 128, 0); // OK
```

A template is not a function yet; `reduction_kernel<4>` is. Each template value is compiled
separately and can use a different number of registers, so the occupancy query must name **the same
instantiation you launch**. Here the template parameter is a *value* (`int NUM_WARPS`), so it needs a
number such as `4` or a `const int`, not the type `int`. The error message blames the API ("no
instance of overloaded function ... matches", argument 2 is `<unknown-type>`), not the template.

### 11.3 C++ scope: globals are initialized once, and calls belong inside functions

Two errors from the same file:

1. **A function call can't be a statement outside a function.** Writing
   `cudaGetDevice(&dev);` at file scope (next to the global variables) doesn't compile: outside a
   function C++ only allows declarations (variables, functions, types). Declare the variables
   globally if you like, but make the calls inside `main()` (or `solve()`).
2. **A global's initializer runs once, before `main()`, not every time it is used.**
   `int maxBlocks = blocksPerSM * numSMs;` at file scope ran when the program started, when both
   inputs were still 0 (globals without an initializer start at zero). Filling in `numSMs` and
   `blocksPerSM` later in `main()` doesn't update `maxBlocks`; it's not a formula. The launch then got
   0 blocks and failed with `invalid configuration argument`. Fix: compute the product after the
   queries, inside `main()`.

Related trap: `solve()` wrote `blocksPerGrid = min(blocksPerGrid, ...)` back into the same global,
so each call started from the previous call's result. Use a local variable for the per-call value.

**`static` local variables** (noted for later; not used yet): a `static` variable inside a function
is created once and keeps its value between calls, like a global, but only that function can see it.
That's the usual way to make `solve()` self-contained: query the occupancy on the first call only.

```cuda
void solve(...) {
    static int maxBlocks = 0;                 // set up once, survives between calls
    if (maxBlocks == 0) { /* query numSMs, blocksPerSM */ maxBlocks = numSMs * blocksPerSM; }
    ...
}
```

### 11.4 Grid-stride loop: index and stride

```cuda
int tid = blockIdx.x * blockDim.x + threadIdx.x;        // this thread's global id
for (int i = tid; i < N; i += blockDim.x * gridDim.x)   // stride = all threads in the grid
    acc += input[i];
```

In every iteration the 32 lanes of a warp read 32 consecutive floats, so the loads stay coalesced.
`tid` already includes the block's offset; adding a block offset again (left over from a block-stride
kernel, `input[block_start + i]`) skips elements, reads past the end of the array, and shifts every
warp's read off its 128-byte boundary (5 sectors instead of 4). In the reduction this gave an error
of 22,000 instead of ~3, and a ~4% slowdown. `compute-sanitizer --tool memcheck` catches the
out-of-bounds part.

---

## 12. Device pointers in host code
*Added 2026-12-23, from `solve()` in [`kernels/softmax/softmax_two_kernel.cu`](../kernels/softmax/softmax_two_kernel.cu).
The behaviour below was checked with small test programs.*

`solve()` runs on the **CPU**. A pointer from `cudaMalloc` is a variable on the CPU that holds a **GPU
address**. The CPU can store it, copy it, swap it and pass it to a kernel, but it can't read or write
the data behind it.

### 12.1 The CPU can't read `d_ptr[0]`

```cpp
float max_val = old_max_val[0];     // in solve(): segmentation fault
```

It compiles, because to the compiler it is an ordinary `float*`. To get the value on the CPU, use
`cudaMemcpy(&max_val, old_max_val, sizeof(float), cudaMemcpyDeviceToHost)`.

**First ask whether the CPU needs the value at all.** If only the next kernel uses it, pass the pointer
and let the kernel read `ptr[0]`.

### 12.2 Passing a value or a pointer to a kernel

| | `kernel(..., float max_val)` | `kernel(..., const float* max_val)` |
|---|---|---|
| use it when | the CPU already knows the value (`N`, a flag) | the value was **computed on the GPU** |
| cost for a GPU-computed value | copy to the CPU first, and the CPU **waits** for the GPU | none: no copy, no wait |
| inside the kernel | `max_val` | `max_val[0]`, a small global read |

### 12.3 `cudaMemset` sets bytes, so it can't write `1.0f`

It repeats **one byte** over the whole buffer:

| byte | as a `float` |
|---|---|
| `0x00` | `0.0f` |
| `0x01` | 2.4e-38, **not** 1 |
| `0xFF` | NaN |

A float is `(-1)^sign x 1.fraction x 2^(exponent - 127)`. For 1.0 = 1.0 x 2^0:

```
sign  exponent (127)   fraction
 0     01111111        00000000000000000000000
0011 1111 1000 0000 0000 0000 0000 0000   ->  3F 80 00 00
```

The four bytes differ, so no single repeated byte can produce it. (The *integer* 1 is `00 00 00 01`.)

- **`0xFF` is a useful debug fill:** a slot that the kernel forgot to write shows up as NaN. The same
  bits are 2^32 - 1 as an `unsigned int`, but NaN as a `float`.
- To fill a buffer with `1.0f`, copy it from the CPU or write it in a kernel.

### 12.4 Multi-pass kernels: swap the pointers instead of copying (ping-pong)

When each pass reads `old` and writes `new`, the result has to become the next pass's input. Copying it
back works. Swapping the two pointers does the same without moving any data:

```cpp
std::swap(old_buf, new_buf);        // #include <utility>; exchanges two addresses on the CPU
```

| | reads (`old`) | writes (`new`) | after the swap, `old` is |
|---|---|---|---|
| pass 1 | A | B | B, pass 1's result |
| pass 2 | B | A | A, pass 2's result |

- **Swap after every pass, including the last.** Right after a pass the result is in `new`. It is in
  `old` only after the swap. Skip the last swap and the next kernel gets the previous pass's data.
- **Pass 2 writes into buffer A**, so A must not be the caller's `input`. Give the loop its own copy.
- **Each buffer must be big enough for whatever is written into it.** In a reduction every pass writes
  less than the one before, so this holds automatically.
- **Compare Python:** `old = new` also only re-points a name. The difference is that C++ doesn't free
  the old buffer: if you overwrite its only pointer, it leaks. A swap keeps both pointers.
