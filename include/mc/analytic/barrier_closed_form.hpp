#pragma once                                     // include once

#include <array>        // std::array<double,4> for the A,B,C,D terms
#include <cmath>        // std::log, std::exp, std::pow, std::sqrt

#include "mc/math/normal_cdf.hpp"                // normal_cdf



// An up-and-out call is a vanilla call minus the value of the scenarios where the price hits the barrier B and knocks you out.

// The formula computes it as A − B + C − D. A is the plain Black–Scholes call. B is the same expression measured at the barrier.
// C and D are A and B reflected across the barrier using the reflection principle (which is why the (H/S)^{2μ} weights appear) — 
// they subtract off the knocked-out paths exactly.


namespace mc {

// Reiner-Rubinstein continuous-barrier CALL price under GBM (no dividends).
// up == true  -> up-and-out call (barrier H above spot)
// up == false -> down-and-out call (barrier H below spot)
inline double barrier_out_call(double S, double K, double H,
                               double r, double sigma, double T, bool up) {
    const double sqrtT = std::sqrt(T);                              // sqrt of maturity
    const double sst = sigma * sqrtT;                              // sigma * sqrt(T)
    const double mu = (r - 0.5 * sigma * sigma) / (sigma * sigma);  // drift parameter of the formula
    const double disc = std::exp(-r * T);                          // discount factor

    // The standard A,B,C,D terms, parameterised by eta (phi is +1 for calls).
    auto abcd = [&](double eta) -> std::array<double, 4> {
        const double x1 = std::log(S / K) / sst + (1.0 + mu) * sst;         // term arguments
        const double x2 = std::log(S / H) / sst + (1.0 + mu) * sst;
        const double y1 = std::log(H * H / (S * K)) / sst + (1.0 + mu) * sst;
        const double y2 = std::log(H / S) / sst + (1.0 + mu) * sst;
        const double p1 = std::pow(H / S, 2.0 * (mu + 1.0));               // (H/S)^{2(mu+1)}
        const double p2 = std::pow(H / S, 2.0 * mu);                       // (H/S)^{2mu}
        const double A = S * normal_cdf(x1) - K * disc * normal_cdf(x1 - sst);
        const double B = S * normal_cdf(x2) - K * disc * normal_cdf(x2 - sst);
        const double C = S * p1 * normal_cdf(eta * y1) - K * disc * p2 * normal_cdf(eta * y1 - eta * sst);
        const double D = S * p1 * normal_cdf(eta * y2) - K * disc * p2 * normal_cdf(eta * y2 - eta * sst);
        return {A, B, C, D};                                               // [0]=A [1]=B [2]=C [3]=D
    };

    if (up) {                                                      // up-and-out call
        if (K >= H) return 0.0;                                    // payoff region entirely knocked out
        const auto t = abcd(-1.0);                                 // eta = -1
        return t[0] - t[1] + t[2] - t[3];                         // A - B + C - D
    } else {                                                      // down-and-out call
        const auto t = abcd(1.0);                                 // eta = +1
        return (K >= H) ? (t[0] - t[2])                           // K>=H: A - C
                        : (t[1] - t[3]);                          // K<H:  B - D
    }
}

// Broadie-Glasserman-Kou continuity correction: approximate the DISCRETELY
// monitored price by shifting the barrier outward (up) or inward (down) by
// exp(+/- 0.5826 * sigma * sqrt(dt)), where dt = T/m, then using the continuous
// formula. Cheap, and lands close to the discrete Monte Carlo price.
inline double bgk_discrete_barrier_out_call(double S, double K, double H,
                                            double r, double sigma, double T,
                                            bool up, std::size_t m) {
    constexpr double beta = 0.5826;                               // the BGK constant
    const double dt = T / static_cast<double>(m);                // monitoring step
    const double shift = std::exp((up ? 1.0 : -1.0) * beta * sigma * std::sqrt(dt));
    return barrier_out_call(S, K, H * shift, r, sigma, T, up);    // continuous formula, shifted barrier
}

}  // namespace mc