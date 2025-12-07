#include "mac_op.h"

std::vector<float> mac_op(const std::vector<float>& A, const std::vector<float>& B, const std::vector<float>& C, size_t b, size_t n, size_t m, size_t k) {
    /*
    Makes MAC operation A * B + C
    Shape of A: (b, n, m)
    Shape of B: (b, m, k)
    Shape of C: (b, n, k)

    Shape of result: (b, n, k)
    */
    const auto& get_index_A = [b, n, m](size_t i, size_t row, size_t col) {
        return i * n * m + row * m + col;
    };
    const auto& get_index_B = [b, m, k](size_t i, size_t row, size_t col) {
        return i * m * k + row * k + col;
    };
    const auto& get_index_C = [b, n, k](size_t i, size_t row, size_t col) {
        return i * n * k + row * k + col;
    };
    std::vector<float> result(b * n * k, 0.0f);
    for (size_t l = 0; l < b; ++l) {
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < k; ++j) {
                for (size_t q = 0; q < m; ++q) {
                    result[get_index_C(l, i, j)] += A[get_index_A(l, i, q)] * B[get_index_B(l, q, j)];
                }
                result[get_index_C(l, i, j)] += C[get_index_C(l, i, j)];
            }
        }
    }
    return result;
}