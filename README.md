# cpu-matmul

Step-by-step CPU matrix multiplication optimization on Apple Silicon (M5 Pro).
Part of a systems-engineering learning roadmap; each step gets measured and logged.

## Build

```
clang++ -std=c++23 -O2 main.cpp -o matmul_naive
```

Debug/development build (slow, checked):

```
clang++ -std=c++23 -Wall -Wextra -Wpedantic -g -fsanitize=address,undefined main.cpp -o matmul_naive_dbg
```

## Method

N = 512, single-threaded, all-ones inputs. Each kernel gets one untimed
warm-up run (cold caches and first-touch page faults are not properties of
the kernel), the result matrix is re-zeroed outside the timed region, and
results are verified against C[i][j] = N before timings are reported.

## Results

| Kernel            | Loop order (summation index = j) | ms    | GFLOP/s | % of peak |
|-------------------|----------------------------------|-------|---------|-----------|
| matmul_naive_ijk  | j middle, k innermost (stride-1) | 12.0  | 22.4    | ~16%      |
| matmul_naive_ikj  | j innermost (stride-N on b)      | 87.2  | 3.1     | ~2%       |

Single-core fp32 peak estimated at ~144 GFLOP/s (4.5 GHz x 4 NEON lanes x
4 FMA pipes x 2 FLOPs/FMA). Treat as an order-of-magnitude anchor, not gospel.

Key findings so far:

- ~7.3x from loop order alone. The inner loop's stride decides how much of
  each 128-byte cache line is actually used — identical arithmetic,
  different memory walk.
- Warm-up run raised measured throughput ~30% (17.1 -> 22.4 GFLOP/s):
  the first-ever run was paying one-time OS costs, not kernel costs.

## Next

- [x] Print milliseconds alongside GFLOP/s
- [x] Warm-up run before timing
- [ ] Tiling / blocking: reuse sub-blocks while cache-resident
- [ ] NEON intrinsics
- [ ] Multithreading
- [ ] Compare against Accelerate BLAS