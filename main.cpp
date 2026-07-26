#include <vector>
#include <iostream>
#include <chrono>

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

    return 0;

}