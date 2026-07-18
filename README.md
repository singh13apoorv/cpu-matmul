# cpu-matmul

Step-by-step CPU matrix multiplication optimization on Apple Silicon (M5 Pro).
Part of a systems-engineering learning roadmap; each step gets measured and logged.

## Build
clang++ -std=c++23 -O2 main.cpp -o matmul_naive

## Results (N=512, single-threaded, all-ones inputs, verified)

| Kernel            | Loop order (summation index = j) | GFLOP/s |
|-------------------|----------------------------------|---------|
| matmul_naive_ijk  | j middle, k innermost (stride-1) | 17.1    |
| matmul_naive_ikj  | j innermost (stride-N on b)      | 2.6     |

~6.7x difference from loop order alone: the inner loop's stride decides
how much of each 128-byte cache line is actually used.

## Next
- Understand GFLOP/s vs machine peak; roofline intuition
- Milliseconds in output; warm-up run before timing
- Tiling / blocking