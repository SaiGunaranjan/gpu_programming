# CUDA `__shfl_down_sync` Q&A Study Notes

A chronological Q&A record of questions and explanations covering how `__shfl_down_sync` works under the hood, synchronization masks, warp-level vs. block-level reductions, and handling partial warps safely.

*Added 2026-12-11: the user's Q&A notes from a separate Claude session (written 2026-12-05, while
writing the warp-shuffle reductions), brought in unchanged apart from this header and the review note
at the end. Where they were applied: [`kernels/reduction/LEARNINGS_CUDA_CPP.md`](../kernels/reduction/LEARNINGS_CUDA_CPP.md)
§5 (first shuffle, last 5 tree rounds), §6 (register shuffle + per-warp partials: the hang from a
guard around the shuffle, Q7/Q8 here) and §7 (grid-stride). Related: barriers and warp operations
after an early `return`, [`CUDA_CPP_GENERAL.md`](CUDA_CPP_GENERAL.md) §4.*

---

### Q1: What does `__shfl_down_sync` do?

**Answer:**
`__shfl_down_sync` is a CUDA warp-level primitive that lets a thread read a variable directly from a higher-indexed lane (`lane_id + delta`) within the same warp, synchronized across a specified thread mask.

* **Signature:** `__shfl_down_sync(unsigned mask, T var, unsigned int delta, int width = warpSize)`
* **Register-to-register exchange:** It moves register values directly between lanes in a warp, avoiding shared memory stores, loads, and address registers.
* **Direction (`+ delta`):** Lane `i` retrieves `var` from lane `i + delta` (or within a sub-warp of size `width`).
* **Mask (`mask`):** A 32-bit mask (such as `0xffffffff` for all lanes in a 32-thread warp) specifying which participating lanes must synchronize and execute the shuffle together.

**Common Use Case: Warp Reduction**
```cpp
for (int offset = 16; offset > 0; offset /= 2) {
    val += __shfl_down_sync(0xffffffff, val, offset);
}
```
At the end of the loop, lane `0` holds the reduced value for the warp.

---

### Q2: For the above code example, lane 0 reads `val` from lane `0 + offset` (say 16 in the first iteration). What about lane 16? Lane 16 ideally reads from `16 + 16 = lane 32` which is outside the warp. What is preventing this read? The mask?

**Answer:**
**The hardware instruction itself prevents the out-of-bounds read, not the `mask`.** When `lane_id + delta >= width` (such as lane `16 + 16 = 32` for `width = 32`), the instruction simply returns the calling thread's own `val` unchanged.

* **Hardware clamping (`SHFL.DOWN`):** The underlying SASS instruction (`SHFL.DOWN`) checks whether `lane_id + delta` exceeds the upper bound of the subgroup (`width`, which defaults to `32`). Because `16 + 16 = 32` is out of bounds, the hardware clamps the source lane to the thread's own lane (`16`), returning lane 16's own `val`.
* **What the `mask` actually does:** The `0xffffffff` mask tells the warp scheduler which threads must converge and participate in the warp-level barrier before executing the shuffle. It does **not** filter out-of-bounds source indices.
* **Effect on the first iteration (`offset = 16`):**
  * Lanes `0–15` add `val` from lanes `16–31` to their own `val`.
  * Lanes `16–31` read their own `val` and double it (`val += val`), which is harmless because those upper lanes aren't used in subsequent steps—only lane `0` holds the final valid result.
* **Important Caveat for Partial Warps:** While out-of-bounds lane indices safely return the thread's own value, reading from an **in-bounds lane that exited early** (for example, `if (tid < N) { ... __shfl_down_sync(...); }`) is undefined behavior. Every thread included in `mask` must execute the instruction.

---

### Q3: I didn't fully understand what the mask does and why it is populated with all 1s. Also, in the first iteration lanes 16–31 read and return their own values resulting in doubling of the lane register `val` from lanes 16 to 31. What happens in the 2nd iteration when the offset has become 8? Lanes 0 to 7 sum the value from lanes 8 to 15. What happens from lanes 16 to 23—do they also sum their corresponding lanes from lanes 24 to 31, and lanes 24 onwards again just double their values?

**Answer:**
**Yes, your trace of the 2nd iteration is completely accurate**, and the `mask` (`0xffffffff`) acts as a **warp-level synchronization barrier** telling the GPU which threads must arrive at the shuffle instruction before the register exchange happens.

#### 1. What the `mask` (`0xffffffff`) Actually Does
In CUDA (Volta architecture and newer), threads in a warp can execute independently (Independent Thread Scheduling). If lane `0` tries to read lane `16`'s register before lane `16` has finished computing `val`, lane `0` would read stale data.

* **Synchronization barrier:** Each bit in the 32-bit `mask` corresponds to a lane (`bit 0` = lane `0`, ..., `bit 31` = lane `31`).
* **Why all `1`s (`0xffffffff`):** `0xffffffff` in hexadecimal is `11111111_11111111_11111111_11111111` in binary (32 ones). It tells the GPU: *"Wait until all 32 threads in this warp reach this exact line of code before exchanging any registers."*
* **What happens if a thread in the mask never arrives:** If you pass `0xffffffff` inside an `if (tid < 10)` branch, lanes `10–31` never execute the instruction, causing a **deadlock** (the warp hangs waiting forever) or undefined behavior.

#### 2. Tracing the 2nd Iteration (`offset = 8`)
Because `0xffffffff` keeps all 32 threads active on every loop iteration, all 32 lanes execute the shuffle during `offset = 8`:

| Lane Range | Target Source (`lane + 8`) | Out of Bounds (`>= 32`)? | What Happens to `val` |
| :--- | :--- | :--- | :--- |
| **Lanes 0–7** | Lanes `8–15` | No | Sums `val[0..7] + val[8..15]` (holds true partial sum of 16 elements) |
| **Lanes 8–15** | Lanes `16–23` | No | Sums `val[8..15] + val[16..23]` (garbage/unused intermediate value) |
| **Lanes 16–23** | Lanes `24–31` | No | Sums their doubled `val` with doubled `val` from lanes `24–31` |
| **Lanes 24–31** | Lanes `32–39` | **Yes** (`>= 32`) | Hardware clamps to self; doubles their already-doubled `val` again |

* **Why this "extra work" is fine:** All 32 threads in a warp execute the same instruction in lockstep (SIMT), so deactivating upper lanes wouldn't save clock cycles. Only **lane `0`** matters at the end.

---

### Q4: So `__syncthreads()` is used to sync and ensure all the threads within a thread block have reached that line of code, whereas the mask here in `__shfl_down_sync` has an implicit sync for all the threads "within a warp". Am I right?

**Answer:**
**Yes, you are spot on.** Both act as execution barriers, but they operate at different scopes and handle memory differently:

| Feature | `__syncthreads()` | `mask` in `__shfl_down_sync` |
| :--- | :--- | :--- |
| **Scope** | **Entire Thread Block** (up to 1,024 threads across multiple warps) | **Single Warp** (only the specific lanes set to `1` in the 32-bit mask) |
| **Purpose** | Synchronizes execution **and** flushes shared/global memory writes so all warps see updated memory | Synchronizes execution **only** for the participating lanes so registers are safe to read |
| **Mechanism** | Hardware block-level barrier (`BAR.SYNC`), which pauses warps until every warp in the block arrives | Warp-level convergence barrier (`WARPSYNC`), ensuring specified lanes within that warp reach the instruction together |
| **Divergence Rule** | **Every** thread in the block must hit it (or none at all) to avoid deadlock | Only the threads whose bits are `1` in `mask` must hit it |

---

### Q5: This is all valid for within 1 warp. Let's say I have multiple warps. Then if we invoke `__shfl_down_sync` in a `for` loop, the value `val` corresponding to the 1st lane of each warp has the sum from the remaining lanes of their respective warps. Am I right? In that case, how can we sum/accumulate the total?

**Answer:**
**Yes, you are completely right.** When you run that warp-shuffle loop across a block with multiple warps, **lane `0` of every warp** ends up holding the partial sum for its own 32-thread warp (e.g., in a 256-thread block with 8 warps, threads `0, 32, 64, ..., 224` each hold a warp sum).

Because `__shfl_down_sync` cannot cross warp boundaries, you combine those warp sums using **shared memory** and **`__syncthreads()`** in a **two-stage block reduction**:

1. **Stage 1 (Intra-warp reduction via registers):** Every warp reduces its 32 values down to its own lane `0` using `__shfl_down_sync`.
2. **Store warp totals to shared memory:** Lane `0` of each warp writes its partial sum into a small `__shared__` array indexed by `warpId`.
3. **Block-wide barrier (`__syncthreads()`):** Wait until all warps have finished writing to shared memory.
4. **Stage 2 (Inter-warp reduction in Warp 0):** Only the first warp (`warpId == 0`) reads those warp sums from shared memory and runs `__shfl_down_sync` one final time. Thread `0` of the block now holds the grand total.

```cpp
__inline__ __device__ float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ float blockReduceSum(float val) {
    // Max 32 warps per block (1024 threads / 32 = 32)
    static __shared__ float shared[32];

    int lane   = threadIdx.x % warpSize; // Thread index within the warp (0..31)
    int warpId = threadIdx.x / warpSize; // Which warp this thread belongs to (0..31)

    // 1. Reduce within each warp
    val = warpReduceSum(val);

    // 2. Lane 0 of each warp writes its partial sum to shared memory
    if (lane == 0) {
        shared[warpId] = val;
    }

    // 3. Wait for all warps to write their sums
    __syncthreads();

    // 4. Read the warp sums into Warp 0 (pad unused lanes with 0.0f)
    int numWarps = (blockDim.x + warpSize - 1) / warpSize;
    val = (threadIdx.x < numWarps) ? shared[lane] : 0.0f;

    // 5. Final warp reduction performed only by Warp 0
    if (warpId == 0) {
        val = warpReduceSum(val);
    }

    // Thread 0 of the block (lane 0 of warp 0) now holds the total block sum
    return val;
}
```

---

### Q6: Let's say I want to shuffle data across registers of only the 1st `M` threads within a warp (`M < 32`). How can we do that using `__shfl_down_sync`? Is it through the `mask` or the `width` argument?

**Answer:**
**You use the `mask` argument (combined with a thread branch) to restrict execution to the first `M` threads, whereas `width` partitions the entire 32-thread warp into multiple smaller sub-warps.**

| Parameter | What It Actually Does | When to Use It |
| :--- | :--- | :--- |
| **`mask`** | Selects **which specific lanes** in the 32-thread warp participate in the synchronization and shuffle. | When only a subset of threads (e.g., lanes `0` to `M - 1`) are active and executing the shuffle. |
| **`width`** | Splits the 32-thread warp into `32 / width` **independent parallel sub-warps** (must be a power of 2: `2, 4, 8, 16, 32`). | When you want **all 32 threads** active, running multiple independent reductions at once (e.g., `width = 8` reduces lanes `0–7`, `8–15`, `16–23`, and `24–31` simultaneously). |

#### Case A: `M` is a power of 2 (e.g., `M = 8` or `16`)
```cpp
// Example: M = 8 (lanes 0..7)
unsigned mask = (1U << M) - 1; // 0x000000ff for M = 8

if (lane < M) {
    for (int offset = M / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(mask, val, offset); // width defaults to 32
    }
}
```

#### Case B: `M` is NOT a power of 2 (e.g., `M = 10` or `M = 13`)
If `M = 10` and you only use `mask = (1U << 10) - 1`, starting `offset = 8` causes lane `2` to read from lane `10` (an inactive thread excluded from `mask`), causing undefined behavior. Instead, keep all 32 lanes active and pad inactive lanes with `0.0f`:

```cpp
// Safe for ANY M (1..32), no mask bit-twiddling needed
val = (lane < M) ? val : 0.0f;
for (int offset = 16; offset > 0; offset /= 2) {
    val += __shfl_down_sync(0xffffffff, val, offset);
}
```

---

### Q7: So `if (lane < condition)` and the `mask` have to agree, else there will be a deadlock?

**Answer:**
**Yes, the active threads entering the branch and the `1` bits in `mask` must match exactly**—otherwise you risk a deadlock or undefined behavior.

| Mismatch Case | Example | What Happens |
| :--- | :--- | :--- |
| **`mask` expects MORE threads than enter the `if`** | `if (lane < 8)` with `mask = 0xffffffff` | **Deadlock / Hang.** Lanes `0–7` reach `__shfl_down_sync` and stall forever waiting for lanes `8–31` (which took the `else` path and never execute the instruction). |
| **`mask` specifies FEWER threads than enter the `if`** | `if (lane < 16)` with `mask = 0x000000ff` (only lanes `0–7`) | **Undefined behavior.** Lanes `8–15` execute the instruction without being included in the barrier mask, violating CUDA's warp-synchronous contract. |

**Safe Dynamic Pattern (`__ballot_sync`):**
```cpp
bool active = (lane < M);
unsigned mask = __ballot_sync(0xffffffff, active);

if (active) {
    // Only threads where 'active == true' enter here,
    // and 'mask' has 1s in those exact bit positions.
    val = __shfl_down_sync(mask, val, offset);
}
```

---

### Q8: But when doing reduction within each warp, initially the offset is 16 (and eventually goes down to 0), so then only lane 0 to lane 15 are participating in the first iteration; subsequently, in the next iteration, the offset becomes 8, so lanes 0 to 7 participate in the reduction, right? Then the mask also should keep changing since the active/participating threads are changing, right? How come we still set the mask to `0xffffffff` at each iteration?

**Answer:**
**Because there is no `if` statement gating the loop—all 32 threads in the warp are still physically executing the `__shfl_down_sync` instruction on every iteration.**

* **Logical Participation vs. Physical Execution:**
  * **Logically (for the math):** At `offset = 8`, only lanes `0–7` hold meaningful partial sums that will eventually reach lane `0`.
  * **Physically (for the hardware):** Lanes `8–31` **also** enter the loop, execute `__shfl_down_sync`, and run `val += ...` on every single iteration (`offset = 16, 8, 4, 2, 1`).
* **Why an `if (lane < offset)` guard would actually break it:**
  ```cpp
  // ❌ BROKEN CODE — DO NOT DO THIS
  for (int offset = 16; offset > 0; offset /= 2) {
      if (lane < offset) {
          unsigned mask = (1U << offset) - 1;
          val += __shfl_down_sync(mask, val, offset);
      }
  }
  ```
  In iteration 1 (`offset = 16`), lane `0` needs to read `val` from **lane `16`**. If lane `16` is blocked by `if (lane < 16)`, lane `16` is inactive at the shuffle instruction, making lane `0`'s read from lane `16` **undefined behavior**. The "receiver" lanes (`0..15`) *need* the "sender" lanes (`16..31`) to stay active and execute the shuffle instruction together so their registers are valid and synchronized.

---

### Q9: Let's say I have an `smem` array of 4 elements, and we have to reduce over the 4 elements. Then in that case, we definitely have to guard lanes 4 to 31 since there is no data for them to access beyond 4 elements, right?

**Answer:**
**You guard the *shared memory load* (`lane < 4`), not the shuffle itself—lanes 4 to 31 simply load `0.0f` (the identity element) into their register and still participate in the warp shuffle.**

#### Approach 1: Guard Only the Load, Shuffle All 32 Lanes (Recommended)
```cpp
// Guard ONLY the shared memory read
float val = (lane < 4) ? smem[lane] : 0.0f;

// No branch needed for the shuffle—all 32 lanes participate safely
for (int offset = 16; offset > 0; offset /= 2) {
    val += __shfl_down_sync(0xffffffff, val, offset);
}
// Lane 0 holds smem[0] + smem[1] + smem[2] + smem[3]
```
* **Why this is preferred:** Adding `0.0f` from lanes `4–31` doesn't change the sum, and you avoid branching or custom masks. (Since lanes `4–31` hold `0.0f`, you can also start `offset` at `2` instead of `16` to save 3 loop iterations while still keeping `0xffffffff`.)

#### Approach 2: Guard Both the Load and the Shuffle (`mask = 0x0000000f`)
```cpp
if (lane < 4) {
    float val = smem[lane];
    // 0x0000000f = binary 0000...1111 (lanes 0, 1, 2, 3)
    for (int offset = 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0x0000000f, val, offset);
    }
    // Lane 0 holds the sum
}
```
* **Why `offset` starts at `2` (not `16`):** If `offset` were `16`, `8`, or `4`, lane `0` would attempt to read from lane `16`, `8`, or `4` (outside the `if (lane < 4)` block), causing undefined behavior. Starting at `offset = 2` ensures lanes `0–1` read only from lanes `2–3`, which are active inside the branch.

---

### Review note (added 2026-12-11)

**Reading from a lane outside the mask gives an undefined *value*, not a crash.** The CUDA
Programming Guide: if the source lane is inactive, the value returned is undefined. That only
matters if the result is used. In Q6 Case A (`M = 8`, `offset = 4`) lanes 4-7 read lanes 8-11,
which are outside the mask, so lanes 4-7 get garbage; in Q9 Approach 2 the same happens to lanes
2-3 at `offset = 2`. Lane 0 never reads those garbage values (its chain is 0+4, 0+2, 0+1 in Case A),
so the final sum in lane 0 is still right. Q6 Case B's `M = 10` example is different: there lane 2
reads lane 10 at `offset = 8`, and that garbage **does** flow into lane 0 (lane 0 reads lane 2 at
`offset = 2`). Rule: every lane whose value reaches lane 0 must read only from lanes in the mask;
padding with `0.0f` and shuffling all 32 lanes (Case B's fix, Q9 Approach 1) avoids the question.

