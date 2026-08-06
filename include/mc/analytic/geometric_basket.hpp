#pragma once                                     // include once

#include <algorithm>    // std::max
#include <cmath>        // std::log, std::exp, std::sqrt
#include <cstddef>      // std::size_t
#include <vector>       // per-asset data + correlation

#include "mc/math/normal_cdf.hpp"                // normal_cdf

namespace mc {

// Everything needed to price the geometric basket in closed form.
struct BasketParams {
    std::vector<double> spots;                                   // S_0^k
    std::vector<double> vols;                                    // sigma_k
    std::vector<double> weights;                                 // w_k
    double rate;                                                 // r
    double maturity;                                             // T
    double strike;                                               // K
    std::vector<std::vector<double>> correlation;                // rho_{kl}
};

// Exact price of the geometric-basket CALL. The geometric basket is lognormal,
// so this is the lognormal-call formula with mu and sigma^2 of log G below.
inline double geometric_basket_call_price(const BasketParams& p) {
    const std::size_t d = p.spots.size();                        // number of assets

    double mu = 0.0;                                             // mean of log G
    for (std::size_t k = 0; k < d; ++k)
        mu += p.weights[k] * (std::log(p.spots[k])
              + (p.rate - 0.5 * p.vols[k] * p.vols[k]) * p.maturity);

    double var = 0.0;                                            // variance of log G
    for (std::size_t k = 0; k < d; ++k)
        for (std::size_t l = 0; l < d; ++l)
            var += p.weights[k] * p.weights[l]
                 * p.vols[k] * p.vols[l] * p.correlation[k][l];
    var *= p.maturity;                                          // scale by T

    const double s = std::sqrt(var);                           // std dev of log G (sigma_G)
    const double disc = std::exp(-p.rate * p.maturity);        // discount factor
    if (s <= 0.0) {                                            // degenerate guard
        const double g = std::exp(mu);
        return disc * std::max(g - p.strike, 0.0);
    }

    const double expected_g = std::exp(mu + 0.5 * var);        // E[G]
    const double d1 = (mu - std::log(p.strike) + var) / s;     // lognormal-call d1
    const double d2 = d1 - s;                                  // d2
    return disc * (expected_g * normal_cdf(d1) - p.strike * normal_cdf(d2));
}

}  // namespace mc