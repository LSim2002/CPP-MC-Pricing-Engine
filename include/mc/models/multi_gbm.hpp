#pragma once                                     // include once

#include <cmath>        // std::exp, std::sqrt
#include <cstddef>      // std::size_t
#include <span>         // std::span
#include <vector>       // per-asset parameters

#include "mc/math/cholesky.hpp"                  // correlate the assets


// For the basket there's no path, just t=0 and t=T. 
// MultiGBM jumps straight from the spots to the terminal prices
// in one exact GBM step; there are no intermediate dates.

// This works only because a basket is a European payoff: it looks at terminal prices alone

namespace mc {

// d correlated GBMs, terminal values only (a basket is a European payoff, so the
// "path" is the d terminal prices). Satisfies the Model concept: n_steps() = d,
// simulate() writes S_T^k into path[k].
class MultiGBM {
public:
    MultiGBM(std::vector<double> spots, std::vector<double> vols,
             double rate, double maturity,
             const std::vector<std::vector<double>>& correlation)
        : spots_(std::move(spots)), vols_(std::move(vols)),
          rate_(rate), maturity_(maturity),
          chol_(cholesky(correlation)),                            // factor the correlation ONCE (at init)
          d_(spots_.size()) {}

    std::size_t n_steps() const { return d_; }                    // "steps" = number of assets
    double rate() const { return rate_; }
    double maturity() const { return maturity_; }

    void simulate(std::span<const double> normals, std::span<double> path) const { // "path" actually holds the d terminal prices (one per asset), not one asset over time.
                                                                                    // see note at line 11
        const double sqrtT = std::sqrt(maturity_);                // sqrt of maturity
        for (std::size_t k = 0; k < d_; ++k) {                    // asset k
            double w = 0.0;                                       // correlated Brownian value = (L z)_k
            for (std::size_t l = 0; l <= k; ++l)                  // L is lower-triangular...
                w += chol_[k][l] * normals[l];                    // ...so only l <= k contribute
            path[k] = spots_[k] * std::exp(                       // terminal price of asset k
                (rate_ - 0.5 * vols_[k] * vols_[k]) * maturity_   // drift
                + vols_[k] * sqrtT * w);                          // diffusion
        }
    }

private:
    std::vector<double> spots_, vols_;                            // per-asset spot and vol
    double rate_, maturity_;                                      // shared rate and maturity
    std::vector<std::vector<double>> chol_;                       // Cholesky factor of the correlation
    std::size_t d_;                                               // number of assets
};

}  // namespace mc