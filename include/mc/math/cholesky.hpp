#pragma once                                     // include once

#include <cmath>        // std::sqrt
#include <cstddef>      // std::size_t
#include <stdexcept>    // exception on non-PD input
#include <vector>       // matrices as vector-of-vector

namespace mc {

// Cholesky factorisation: given a symmetric positive-definite matrix A, return
// the lower-triangular L with L * L^T = A. Throws if A is not positive definite
// (which is exactly how a bogus correlation matrix reveals itself).
//
// A matrix here is a std::vector<std::vector<double>> (row-major). Fine for the
// small d we use; not cache-friendly for large d, but that's not our regime.
inline std::vector<std::vector<double>>
cholesky(const std::vector<std::vector<double>>& A) {
    const std::size_t n = A.size();                                // matrix dimension
    std::vector<std::vector<double>> L(n, std::vector<double>(n, 0.0));  // result, zero-filled

    for (std::size_t i = 0; i < n; ++i) {                         // row i
        for (std::size_t j = 0; j <= i; ++j) {                    // column j (lower triangle only)
            double sum = A[i][j];                                 // start from A_ij
            for (std::size_t k = 0; k < j; ++k)                   // subtract the dot product of...
                sum -= L[i][k] * L[j][k];                         // ...rows i and j so far
            if (i == j) {                                         // diagonal entry
                if (sum <= 0.0)                                   // non-positive => not positive definite
                    throw std::domain_error("cholesky: matrix is not positive definite");
                L[i][j] = std::sqrt(sum);                         // L_ii = sqrt(...)
            } else {                                              // off-diagonal
                L[i][j] = sum / L[j][j];                          // L_ij
            }
        }
    }
    return L;                                                     // lower-triangular factor
}

}  // namespace mc