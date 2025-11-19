#### Nume: Stoica Mihai-Bogdan
#### Grupa: 335CA

# Matrix Optimization

## Overview

The goal of this assignment is to implement 3 functions that follow the same
computational routine based on the following pseudocode:

```code
C = B * Aᵗ  
D = Cᵗ * A  
i = 0  
while (i < N) {  
    y = Cᵗ * x  
    x = C * y  
    i += 1  
}  
y = D * x  
```
The loop of size N is the main computational bottleneck because it involves repeated matrix-vector multiplications with large matrices C and Ct.
Each iteration performs two multiplications: first y = Ct * x, then x = C * y.
Since C and Ct are generally large dense or sparse matrices, these multiplications have a high computational cost, typically O(M²) or O(M·K) depending on matrix sizes and sparsity. 
Repeating this N times multiplies the workload, making it the dominant factor in runtime. 
This iterative process is necessary to progressively refine the vector x, often used in methods like power iteration or eigenvalue approximations. Optimizing these operations (e.g., exploiting cache related implementations) is critical for performance.
## Rules

We have to first establish a set of rules for the implementation of the functions.

1. No mathematical optimizations are allowed.

2. Implementation in C.

3. The BLAS version must have all the calculation done using the BLAS library.

4. No memory leaks are allowed.

Using the rules above, we can implement the required functions which are titled `my_solver`, because the main file will be compiled in 3 different executables.

## Function Breakdown

This section contains the breakdown of the functions.

### No optimization variant

This implementation is the most straightforward one. No gimmick, no tricks, just
the code as it is in the pseudocode.

I first alloc the memory for the matrices and vectors. Then I fill them as required.
If they are transposited, I transpose them.

I chose to alloc the memory first because it's easier for the compiler to
optimized the code and reduce the number of system calls. This is a common
practice in C programming so that we reduce the number of kernel to user
mode transitions.

Example:
```c
for (i = 0; i < N; ++i)
        for (j = 0; j < N; ++j)
            At[j * N + i] = A[i * N + j];
```

The computational complex step is the one where we do the `while` loop.
The complexity is at least `O(N^2)`.

Forgot to mention that the matrices are stored in a 1D array, so the access is done
using the formula `i * N + j` for the i-th row and j-th column.

![Neoptimized vs Blas](./graphs/neopt_vs_blas.png)

As you can see in the graph above, the BLAS version is much faster compared
to the non-optimized version. Both functions show exponential growth in
execution time as the **N** increases, but the BLAS version scales much better initially.
In contrast, the Neoptimized version's runtime increases rapidly even for moderate sizes.

Last but not least, let's analyze the cache performance for the neoptimized variant:

| Metric             | Value            | Description                                                                 |
|--------------------|------------------|-----------------------------------------------------------------------------|
| **I refs**         | 10,301,297,846   | Total number of instructions executed.                                      |
| **I1 misses**      | 1,699            | Instruction L1 cache misses.                                                |
| **LLi misses**     | 1,619            | Instruction last-level cache (LLC) misses.                                  |
| **D refs**         | 5,151,741,906    | Total number of data memory accesses.                                       |
| **D1 misses**      | 152,539,641      | Data L1 cache misses.                                                       |
| **LLd misses**     | 123,033          | Data last-level cache (LLC) misses.                                         |
| **D1 miss rate**   | 3.0%             | Miss rate for L1 data cache.                                                |
| **LLd miss rate**  | 0.0%             | Miss rate for last-level data cache.                                        |
| **LL refs**        | 152,541,340      | Total memory accesses that reached the LLC.                                 |
| **LL misses**      | 124,652          | Total LLC misses (instruction + data).                                      |
| **LL miss rate**   | 0.0%             | Overall LLC miss rate.                                                      |
| **Branches**       | 261,990,675      | Total number of branches executed.                                          |
| **Mispredicts**    | 672,138          | Number of branch mispredictions.                                            |
| **Mispred rate**   | 0.3%             | Branch misprediction rate.  

These results indicate:

- A **very low instruction cache miss rate**, which suggests good instruction locality.

- A **moderate L1 data miss rate** (~3%) but an extremely **low last-level cache miss rate**, meaning most data is effectively served by upper cache levels.

- **Branch prediction** is working efficiently, with only 0.3% mispredictions across 260 million branches.

Overall, the performance is significantly impacted by L1 data cache misses, but deeper cache levels handle memory well, and instruction fetching is efficient.

### BLAS variant

#### Key details

- Memory allocated first for compiler optimization and to reduce the number of system calls.

- Matrixes are still stored in a 1D array, so the access is done using the formula `i * N + j` for the i-th row and j-th column.

- The BLAS version is implemented using the `cblas` library.

- **Matrix Multiplication** is done using the `cblas_dgemm` function and computes: `C`, `D` and `Ct`.

- Operates with **CblasRowMajor** flag for row-major order(it's C, no Fortran).

- **CblasNoTrans/CblasTrans** flags are used to indicate whether the matrix should be transposed or not.

- **1.0** is the alpha value for the multiplication, and **0.0** is the beta value for the addition.

- **Vector multiplication** is done using the `cblas_dgemv` function(used inside the iteration loop for computing intermediate vectors `y` and `x`).

![Blas vs Optimized](./graphs/opt_vs_blas.png)

Even when comparing my optimized version with the BLAS version, the BLAS remains
the king. The optimized version is faster than the non-optimized version, but
the BLAS version still wipes the floor with it. We can observe that the difference
is not as big, but it is still very significant.

I tried to go to the open source repo to see if I understand the code of `dgemm`, but
I have to say that the code is very hard to follow. Tried scouring the **kernel/** folder
to read the architecture specific code(for my ryzen 7 5800H and for Intel Xeon - where the testing is done). Too much assembly for my taste.
Even with my limited understanding, I can see that the code uses a lot of prefetching, pointer arithmetic and power of 2 numbers(4, 8, 16, 32). In addition to this, the code also makes use of the `if` instruction in combination with bitwise operations(maybe it's common practice to make the code more predictable and maybe mathematically optimized).

Anyway, let's stop the rambling and get to the cache performance of the BLAS version:

| Metric             | Value       | Explanation                                         |
|--------------------|-------------|-----------------------------------------------------|
| Instruction refs   | 594,698,405 | Number of instruction fetches                       |
| L1 instruction misses| 21,635     | Misses in L1 instruction cache (very low)          |
| Last level instruction misses| 3,385 | Misses beyond L1 instruction cache (minimal)       |
| L1 instruction miss rate | 0.00%   | Very good instruction cache usage                    |
| Last level instruction miss rate | 0.00% | Excellent instruction cache performance           |
| Data refs          | 213,626,237 | Number of data memory accesses (reads + writes)    |
| L1 data misses     | 18,135,959  | Misses in L1 data cache (~8.5% miss rate)           |
| Last level data misses| 159,660   | Misses beyond L1 data cache (~0.1% miss rate)       |
| L1 data miss rate  | 8.5%        | Moderate data cache misses, expected for memory-intensive BLAS |
| Last level data miss rate | 0.1%   | Most data misses served by last-level cache          |
| Last level refs    | 18,157,594  | Number of last-level cache accesses                  |
| Last level misses  | 163,045     | Number of misses at last-level cache (very low)     |
| Branches           | 9,866,817   | Number of branch instructions executed               |
| Branch mispredicts | 155,448     | Branch prediction errors (~1.6%)                     |
| Mispredict rate    | 1.6%        | Low branch misprediction rate, efficient execution   |

These results indicate:

- **Instruction cache** is very efficient, with almost no misses.

- **Data cache misses at L1 are moderate (~8.5%)**, which is expected due to the large matrix operations with high memory bandwidth demands.

- **Last-level cache (LL) misses are very low (~0.1%)**, indicating the cache hierarchy is effective.

- **Branch misprediction rate is low (1.6%)**, showing efficient control flow and few pipeline stalls.

- Overall, the BLAS variant performs well with respect to cache usage, balancing heavy data movement with effective caching and prefetching.

### Optimized variant

This implementation focuses on maximizing cache utilization and register-level optimization for matrix operations involved in the solver.

#### Key details

- **Blocking technique** for matrix multiplication to improve cache locality:
  - Divides matrices into smaller blocks (default block size: 32) that fit better in CPU caches.
  - Significantly reduces cache misses compared to naive matrix multiplication.

- **Register optimization**:
  - Uses `register` keyword to hint the compiler to keep frequently used variables in CPU registers.
  - Loop unrolling in vector operations to enhance instruction-level parallelism

- **Pointer arithmetic and manual loop chunking**:
  - Processes matrix and vector data in chunks (e.g., 8 elements) to maximize cache line usage.

- Matrices `C` and `D` are zero-initialized via pointers for speed.

#### Algorithm Steps:

1. Compute **C = B * Aᵀ** using blocked multiplication.
2. Compute **D = Cᵀ * A** with the same cache-aware blocking.
3. Iteratively update vectors:
   - **y = Cᵀ * x**
   - **x = C * y**
4. Compute final output vector:
   - **y = D * x**

![Optimized vs NonOptimized](./graphs/neopt_vs_opt.png)

As you can see in the graph, the optimized version is faster by quite a bit than the neoptimized version.
On a larger N value, the difference is even more pronounced. The non-optimized
function starts rising exponentially(in time), while the optimized version is more linear
when the N value is lower(e.g., ~800).

Let's first analyze the cache performance for the optimized variant:

| Metric               | Value                  | Details                                 |
|----------------------|------------------------|------------------------------------------|
| **Instruction Cache**|                        |                                          |
| I refs               | 5,449,525,222          | Total instruction fetches               |
| I1 misses            | 1,696                  | L1 instruction cache misses             |
| LLi misses           | 1,615                  | Last-level instruction cache misses     |
| I1 miss rate         | 0.00%                  | Excellent locality                      |
| LLi miss rate        | 0.00%                  |                                          |
|                      |                        |                                          |
| **Data Cache**       |                        |                                          |
| D refs               | 745,261,586            | 736.7M reads + 8.5M writes               |
| D1 misses            | 78,116,430             | 77.8M read + 281K write misses          |
| LLd misses           | 82,982                 | 2,179 read + 80,803 write misses        |
| D1 miss rate         | 10.5%                  | High L1 data cache miss rate            |
| LLd miss rate        | ~0.0%                  | Good overall locality in L2/L3          |
|                      |                        |                                          |
| **LL Cache**         |                        |                                          |
| LL refs              | 78,118,126             | Total references to last-level cache    |
| LL misses            | 84,597                 | Only ~0.1% miss rate                    |
| LL miss rate         | ~0.0%                  | Excellent overall cache behavior        |
|                      |                        |                                          |
| **Branch Prediction**|                        |                                          |
| Branches             | 301,995,136            | 301.6M conditional + 320.8K indirect    |
| Mispredicts          | 20,670,552             | 6.9% cond. + 0.1% indirect              |
| Mispredict rate      | 6.8%                   | Acceptable

These results indicate:

- **Instruction cache** is very efficient, with almost no misses.

- **Data cache misses at L1 are high (~10.5%)**, which is expected due to the large matrix operations with high memory bandwidth demands(cause: A[j * dim + bk] or C^T * x or D * x loops I think).

- **Last-level cache (LL) misses are very low (~0.1%)**, indicating the cache hierarchy is effective.

- **Branch misprediction rate is low (6.8%)**, showing efficient control flow and few pipeline stalls.

**Now onto the fun part! Why did I choose to use that `register` keyword to damn many times and why `BLOCK_SIZE` is set to 32?**

Let's start with the `register` keyword. In it's definition, it says that the compiler should try to keep the variable in a register. But this is not a guarantee. The compiler can choose to ignore this keyword and put the variable in memory.
Modern compilers can aggressively optimize the code and decide for themselves which variables should be kept in registers(in GCC 5+ register is deprecated).

Truthfully speaking i observed a performance degrade(not by much, maybe the faculty nodes where crowded) when I removed the `register` keyword from the loop counters and pointers. Maybe it's just a coincidence.
I think that what really helps is **explicit** variable naming because:

- sets clear boundaries for the compiler to optimize

- no aliasing issues

- easy to track values

Now, onto the `BLOCK_SIZE` comrades, but first let's look at the graph below:

![Block size](./graphs/opt_block_comparison.png)

To give more context I will add what cache `lscpu` shows me:

| Cache Level | Size     |
|-------------|----------|
| L1d Cache   | 32 KB    |
| L1i Cache   | 32 KB    |
| L2 Cache    | 1 MB     |
| L3 Cache    | 22.5 MB  |

Based on the cache size, I chose 3 different block sizes: 16, 32 and 1024.
The 16 and 32 block sizes are small enough to fit in the L1 cache, while the 1024 block size is too large and will cause cache misses.
The 16 block size is too small and will cause a lot of cache misses, while the 32 block size is just right and will fit in the L1 cache.
I specifically chose 1024 to see how L2 -> L1 cache misses are handled.

On smaller matrices(e.g., 600), the difference between the BLOCK_SIZES is negligible.
The first noticeable difference in the time taken to resolve the required equation is
between 600 and 1000. The 1024 block size is the lowest in performance, but by the time
N reaches 1000 it is the fastest. The 16 block size is boring(it stays in the middle).

As expected, the number 32 is the sweet spot. Being the same size as the L1 cache,
it is the fastest, outperforming the other two values.

Forgot to mention that I chose **CHUNK_SIZE = 8** because it is a divisor of 32 and
it is a power of 2.

## Limitations

In modern day computers(from servers to mobile devices), it is hard to accurately
measure the performance of a program. This is attributed to the fact that each of this
devices has an operating system that is responsible for managing the resources of the device. In addition to this, each device has a different architecture and different cache sizes. That means all the tests must be performed on the same machine, with the same OS and the same architecture(even then, the OS is the problem - non-deterministic behavior).

## Conclusion

This assignment gave me a great chance to really dig into the challenges of making matrix computations run faster. It helped me understand how low-level optimizations and memory hierarchies work, and showed me just how powerful libraries like BLAS can be. I tried out three different approaches — a simple straightforward one, a version I optimized by hand, and the super-efficient BLAS-based solution — and looked at how each affected cache usage and overall speed. Each method had its strengths, but comparing them really highlighted how much of a difference using optimized libraries and thinking about cache can make.

Lastly, I would like to thank the ASC (Arhitectura Sistemelor de Calcul) team from the Faculty of Automatic Control and Computers, University Politehnica of Bucharest, for designing such an hands-on assignment.

## Resources

- [BLAS](http://www.netlib.org/blas/)

- [OpenBlas Repository](https://github.com/OpenMathLib/OpenBLAS/)

- [BLAS Wiki](https://en.wikipedia.org/wiki/Basic_Linear_Algebra_Subprograms)

- [ASC Lab](https://ocw.cs.pub.ro/courses/asc)
