#pragma once                                     // include once

#include <algorithm>    // std::max
#include <cmath>        // std::log, std::exp
#include <cstddef>      // std::size_t
#include <span>         // std::span
#include <vector>       // weights

namespace mc {

// Arithmetic basket call: max( sum_k w_k S_T^k - K, 0 ). No closed form.
class ArithmeticBasketCall {
public:
    ArithmeticBasketCall(std::vector<double> weights, double strike)
        : weights_(std::move(weights)), strike_(strike) {}

    double operator()(std::span<const double> terminal) const {   // terminal[k] = S_T^k
        double basket = 0.0;                                      // weighted sum of asset prices
        for (std::size_t k = 0; k < weights_.size(); ++k)
            basket += weights_[k] * terminal[k];
        return std::max(basket - strike_, 0.0);                  // call payoff
    }

private:
    std::vector<double> weights_;                                // basket weights
    double strike_;                                              // strike K
};

// Geometric basket call: max( prod_k (S_T^k)^{w_k} - K, 0 ). Lognormal -> closed
// form exists (used as a test and a control variate).
class GeometricBasketCall {
public:
    GeometricBasketCall(std::vector<double> weights, double strike)
        : weights_(std::move(weights)), strike_(strike) {}

    double operator()(std::span<const double> terminal) const {
        double log_sum = 0.0;                                    // sum of w_k * log S_T^k...
        for (std::size_t k = 0; k < weights_.size(); ++k)        // ...for numerical stability
            log_sum += weights_[k] * std::log(terminal[k]);
        return std::max(std::exp(log_sum) - strike_, 0.0);      // geometric mean, then call payoff
    }

private:
    std::vector<double> weights_;
    double strike_;
};

}  // namespace mc