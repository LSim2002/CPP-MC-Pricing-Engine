#pragma once                                    // include guard: paste me at most once per TU

#include <algorithm>   // std::max                // for the (avg - K)+ clamp
#include <cmath>       // std::log, std::exp      // geometric mean via logs
#include <cstddef>     // std::size_t             // path.size() type
#include <span>        // std::span               // read-only view of the path

namespace mc {                                   // keep our names out of the global namespace

// Arithmetic-average Asian call. Payoff = max( mean(S_{t_i}) - K, 0 ).
// This is the option that actually trades and has NO closed form -> needs MC.
class ArithmeticAsianCall {
public:
    explicit ArithmeticAsianCall(double strike) : strike_(strike) {}   // store the strike; explicit blocks silent conversion

    double operator()(std::span<const double> path) const {            // make instances callable on a path
        double sum = 0.0;                                              // running total of the monitored prices
        for (double s : path) sum += s;                                // range-for: add each S_{t_i}
        const double avg = sum / static_cast<double>(path.size());     // arithmetic mean over the m dates
        return std::max(avg - strike_, 0.0);                           // call payoff, floored at zero
    }

private:
    double strike_;                                                    // the fixed strike K
};

// Geometric-average Asian call. Payoff = max( (prod S_{t_i})^{1/m} - K, 0 ).
// Priced in closed form elsewhere; here it's the payoff we validate + use as a control.
class GeometricAsianCall {
public:
    explicit GeometricAsianCall(double strike) : strike_(strike) {}    // store the strike

    double operator()(std::span<const double> path) const {            // callable on a path
        double log_sum = 0.0;                                          // sum of logs, NOT a raw product...
        for (double s : path) log_sum += std::log(s);                  // ...because a product of m prices overflows/underflows
        const double geo = std::exp(log_sum / static_cast<double>(path.size()));  // geometric mean = exp(mean of logs)
        return std::max(geo - strike_, 0.0);                           // call payoff, floored at zero
    }

private:
    double strike_;                                                    // the fixed strike K
};

}  // namespace mc