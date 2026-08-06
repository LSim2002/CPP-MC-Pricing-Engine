#pragma once                                     // include guard

#include <algorithm>   // std::max               // degenerate-case intrinsic
#include <cmath>       // std::log, std::exp, std::sqrt
#include <cstddef>     // std::size_t

#include "mc/math/normal_cdf.hpp"                // normal_cdf, Phi

namespace mc {

// Parameters for a discretely-monitored geometric Asian call.
// n_steps = m equally spaced monitoring dates t_i = i*T/m, i = 1..m.
struct GeometricAsianParams {
    double spot;         // S_0
    double strike;       // K
    double rate;         // r
    double vol;          // sigma
    double maturity;     // T
    std::size_t n_steps; // m
};

// Mean of log G. Derivation: log G = (1/m) sum log S_{t_i}, and averaging the
// drift term (r - sigma^2/2) t_i over t_i = iT/m gives T(m+1)/(2m).
inline double geo_asian_log_mean(const GeometricAsianParams& p) {
    const double m = static_cast<double>(p.n_steps);                       // m as a double for the arithmetic
    return std::log(p.spot)                                                // log S_0
         + (p.rate - 0.5 * p.vol * p.vol) * p.maturity * (m + 1.0) / (2.0 * m);  // averaged drift
}

// Variance of log G. Comes from Var[(sigma/m) sum W_{t_i}] with
// sum_{i,j} min(i,j) = m(m+1)(2m+1)/6, giving sigma^2 T (m+1)(2m+1)/(6 m^2).
inline double geo_asian_log_var(const GeometricAsianParams& p) {
    const double m = static_cast<double>(p.n_steps);                       // m as a double
    return p.vol * p.vol * p.maturity * (m + 1.0) * (2.0 * m + 1.0) / (6.0 * m * m);  // Var[log G]
}

// Exact price of the discretely-monitored geometric Asian CALL under GBM.
// G is lognormal with log G ~ N(mu, s^2), so this is the standard lognormal-call
// formula applied to that effective distribution.
inline double geometric_asian_call_price(const GeometricAsianParams& p) {
    const double mu = geo_asian_log_mean(p);                               // mean of log G
    const double var = geo_asian_log_var(p);                               // variance of log G
    const double s = std::sqrt(var);                                       // std dev of log G (this is sigma_G)

    if (s <= 0.0) {                                                        // guard: zero vol / zero maturity
        const double g = std::exp(mu);                                     // G is then deterministic
        return std::exp(-p.rate * p.maturity) * std::max(g - p.strike, 0.0);  // discounted intrinsic
    }

    const double expected_g = std::exp(mu + 0.5 * var);                    // E[G] = exp(mu + s^2/2)
    const double d1 = (mu - std::log(p.strike) + var) / s;                 // d1 for the lognormal-call formula
    const double d2 = d1 - s;                                              // d2 = d1 - s
    return std::exp(-p.rate * p.maturity)                                  // discount factor
         * (expected_g * normal_cdf(d1) - p.strike * normal_cdf(d2));      // lognormal call price
}

// Geometric Asian PUT via put-call parity: C - P = e^{-rT}(E[G] - K).
// Cheap, and lets us test parity as an independent check.
inline double geometric_asian_put_price(const GeometricAsianParams& p) {
    const double expected_g = std::exp(geo_asian_log_mean(p) + 0.5 * geo_asian_log_var(p));  // E[G]
    return geometric_asian_call_price(p)                                   // C ...
         - std::exp(-p.rate * p.maturity) * (expected_g - p.strike);       // ... minus the parity gap
}




// Delta of the geometric Asian call. Because G is proportional to S0, the
// pathwise identity gives delta = e^{-rT} * E[G] * N(d1) / S0.
inline double geometric_asian_call_delta(const GeometricAsianParams& p) {
    const double mu = geo_asian_log_mean(p);                    // mean of log G
    const double var = geo_asian_log_var(p);                    // var of log G
    const double s = std::sqrt(var);                            // sigma_G
    if (s <= 0.0) return (std::exp(mu) > p.strike)              // degenerate guard
        ? std::exp(-p.rate * p.maturity) * std::exp(mu) / p.spot : 0.0;
    const double d1 = (mu - std::log(p.strike) + var) / s;      // same d1 as the price formula
    return std::exp(-p.rate * p.maturity) * std::exp(mu + 0.5 * var)
           * normal_cdf(d1) / p.spot;
}






}  // namespace mc