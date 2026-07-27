#include <vector>
#include <iostream>
#include <chrono>
#include <algorithm>
#include <array>

void fill(std::vector<float>& mat_arr, float value) {
    for (std::size_t i = 0; i < mat_arr.size(); ++i) {
        mat_arr.at(i) = value;
    }
}

void matmul_naive_ijk(const std::vector<float>& inp_arr1, const std::vector<float>& inp_arr2, std::vector<float>& res_arr, int n) {
    for (int idx = 0; idx < n; ++idx) {
        for (int jdx = 0; jdx < n; ++jdx) {
            for (int kdx = 0; kdx < n; ++kdx) {
                res_arr[idx * n + kdx] += (inp_arr1[idx * n + jdx] * inp_arr2[jdx * n + kdx]);
            }
        }
    }
}

void matmul_naive_ikj(const std::vector<float>& inp_arr1, const std::vector<float>& inp_arr2, std::vector<float>& res_arr, int n) {
    for (int idx = 0; idx < n; ++idx) {
        for (int kdx = 0; kdx < n; ++kdx) {
            for (int jdx = 0; jdx < n; ++jdx) {
                res_arr[idx * n + kdx] += (inp_arr1[idx * n + jdx] * inp_arr2[jdx * n + kdx]);
            }
        }
    }
}

void matmul_tiled_c_stat(
    const std::vector<float>& inp_a,
    const std::vector<float>& inp_b,
    std::vector<float>& res,
    int n,
    const int TILE
) {
    for (int ii = 0; ii < n; ii += TILE) {
        for (int kk = 0; kk < n; kk += TILE) {
            for (int jj = 0; jj < n; jj += TILE) {
                for (int i = ii; i < std::min(ii + TILE, n); ++i) {
                    for (int j = jj; j < std::min(jj + TILE, n); ++j) {
                        for (int k = kk; k < std::min(kk + TILE, n); ++k) {
                            res[i * n + k] += (inp_a[i * n + j] * inp_b[j * n + k]);
                        }
                    }
                }
            }
        }
    }
}

void matmul_tiled_a_stat(
    const std::vector<float>& inp_a,
    const std::vector<float>& inp_b,
    std::vector<float>& res,
    int n,
    const int TILE
) {
    for (int ii = 0; ii < n; ii += TILE) {
        for (int jj = 0; jj < n; jj += TILE) {
            for (int kk = 0; kk < n; kk += TILE) {
                for (int i = ii; i < std::min(ii + TILE, n); ++i) {
                    for (int j = jj; j < std::min(jj + TILE, n); ++j) {
                        for (int k = kk; k < std::min(kk + TILE, n); ++k) {
                            res[i * n + k] += (inp_a[i * n + j] * inp_b[j * n + k]);
                        }
                    }
                }
            }
        }
    }
}

bool check(const std::vector<float>& res_arr, float value) {
    for (std::size_t idx = 0; idx < res_arr.size(); ++idx) {
        if (res_arr[idx] != value) {
            std::cerr << "FAIL at index: " << idx << " got " << res_arr[idx] << '\n';
            return false;
        }
    }

    return true;
}

void print_matrix(const std::vector<float>& mat, int rows, int cols) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            std::cout << mat.at(i * cols + j) << " ";
        }
        std::cout << '\n';
    }
}

int main() {
    int n = 512;
    std::vector<float> inp_arr1(n * n);
    std::vector<float> inp_arr2(n * n);
    std::vector<float> res_arr_ijk(n * n);
    std::vector<float> res_arr_ikj(n * n);

    fill(inp_arr1, 1.0);
    fill(inp_arr2, 1.0);
    fill(res_arr_ijk, 0.0);
    fill(res_arr_ikj, 0.0);

    // warmup run for matmul_naive_ijk
    matmul_naive_ijk(inp_arr1, inp_arr2, res_arr_ijk, n);
    fill(res_arr_ijk, 0.0);

    auto start_ijk = std::chrono::steady_clock::now();
    matmul_naive_ijk(inp_arr1, inp_arr2, res_arr_ijk, n);
    auto end_ijk = std::chrono::steady_clock::now();
    double ms_ijk = std::chrono::duration<double, std::milli>(end_ijk - start_ijk).count();

    if (check(res_arr_ijk, float(n))) {
        double gflop_per_sec_ijk = 2.0 * n * n * n / (ms_ijk / 1000.0) / 1e9;

        std::cout << "GFLOP/s for matmul_naive_ijk is " << gflop_per_sec_ijk << '\n';
        std::cout << "matmul_naive_ijk took " << ms_ijk << "ms to complete the run." << '\n';
    } else { std::cerr << "ijk check FAILED — timing discarded\n"; }

    // warmup run for matmul_naive_ikj
    matmul_naive_ikj(inp_arr1, inp_arr2, res_arr_ikj, n);
    fill(res_arr_ikj, 0.0);

    auto start_ikj = std::chrono::steady_clock::now();
    matmul_naive_ikj(inp_arr1, inp_arr2, res_arr_ikj, n);
    auto end_ikj = std::chrono::steady_clock::now();
    double ms_ikj = std::chrono::duration<double, std::milli>(end_ikj - start_ikj).count();

    if (check(res_arr_ikj, float(n))) {
        double gflop_per_sec_ikj = 2.0 * n * n * n / (ms_ikj / 1000.0) / 1e9;

        std::cout << "GFLOP/s for matmul_naive_ikj is " << gflop_per_sec_ikj << '\n';
        std::cout << "matmul_naive_ikj took " << ms_ikj << "ms to complete the run." << '\n';
    } else { std::cerr << "ikj check FAILED — timing discarded\n"; }

    const std::array<int, 4> TILE {16, 32, 64, 128};

    std::vector<float> inp_a(n * n);
    std::vector<float> inp_b(n * n);
    std::vector<float> res_c_stat(n * n);

    fill(inp_a, 1.0);
    fill(inp_b, 1.0);
    fill(res_c_stat, 0.0);

    // warmup run for matmul_tiled_c_stat
    matmul_tiled_c_stat(inp_a, inp_b, res_c_stat, n, TILE[2]);

    for (int tile: TILE) {
        fill(res_c_stat, 0.0);

        std::cout << "Starting time measurement for C static with TILE: " << tile << '\n';
        auto start_c_stat = std::chrono::steady_clock::now();
        matmul_tiled_c_stat(inp_a, inp_b, res_c_stat, n, tile);
        auto end_c_stat = std::chrono::steady_clock::now();
        double ms_c_stat = std::chrono::duration<double, std::milli>(end_c_stat - start_c_stat).count();

        if (check(res_c_stat, float(n))) {
            double gflop_per_sec_c_stat = 2.0 * n * n * n / (ms_c_stat / 1000.0) / 1e9;

            std::cout << "GFLOP/s for matmul_tiled_c_stat with TILE " << tile << " is " << gflop_per_sec_c_stat << '\n';
            std::cout << "matmul_tiled_c_stat with TILE " << tile << " took " << ms_c_stat << "ms to complete the run." << '\n';
        } else { std::cerr << "c_stat check FAILED — timing discarded\n"; }
    }

    std::vector<float> res_a_stat(n * n);

    fill(inp_a, 1.0);
    fill(inp_b, 1.0);
    fill(res_a_stat, 0.0);

    // warmup run for matmul_tiled_c_stat
    matmul_tiled_a_stat(inp_a, inp_b, res_a_stat, n, TILE[2]);

    for (int tile: TILE) {
        fill(res_a_stat, 0.0);

        std::cout << "Starting time measurement for A static with TILE: " << tile << '\n';
        auto start_a_stat = std::chrono::steady_clock::now();
        matmul_tiled_a_stat(inp_a, inp_b, res_a_stat, n, tile);
        auto end_a_stat = std::chrono::steady_clock::now();
        double ms_a_stat = std::chrono::duration<double, std::milli>(end_a_stat - start_a_stat).count();

        if (check(res_a_stat, float(n))) {
            double gflop_per_sec_a_stat = 2.0 * n * n * n / (ms_a_stat / 1000.0) / 1e9;

            std::cout << "GFLOP/s for matmul_tiled_a_stat with TILE " << tile << " is " << gflop_per_sec_a_stat << '\n';
            std::cout << "matmul_tiled_a_stat with TILE " << tile << " took " << ms_a_stat << "ms to complete the run." << '\n';
        } else { std::cerr << "a_stat check FAILED — timing discarded\n"; }
    }

    return 0;
}