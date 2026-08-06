#pragma once                                     // include once

#include <cmath>        // std::log, std::exp
#include <cstddef>      // std::size_t
#include <span>         // std::span

namespace mc {

// Pathwise delta functors. Each returns the UNDISCOUNTED per-path delta
// contribution; the driver applies e^{-rT} and averages. Pathwise = differentiate
// the payoff along the path. Requires a Lipschitz payoff (so it FAILS on the
// digital below, which is exactly the point).

// European call: d/dS0 of (S_T - K)^+ = 1{S_T>K} * dS_T/dS0 = 1{S_T>K} * S_T/S0.
class PathwiseDeltaEuropeanCall {
public:
    PathwiseDeltaEuropeanCall(double strike, double spot) : strike_(strike), spot_(spot) {}
    double operator()(std::span<const double> path) const {
        const double sT = path.back();                          // terminal price
        return sT > strike_ ? sT / spot_ : 0.0;                 // indicator times S_T/S0
        

        //same as:
        //if (sT > strike_) {                                     // in the money: payoff is differentiable here
        //            return sT / spot_;                                  // dS_T/dS0 = S_T/S0 for GBM
        //        } else {                                                // out of the money
        //            return 0.0;                                         // payoff is flat, derivative is zero
        //        }


    }
private:
    double strike_, spot_;
};

// Geometric Asian: G is proportional to S0: Every S_{t_i} carries exactly one factor of S₀
// so dG/dS0 = G/S0 and the pathwise
// delta is 1{G>K} * G/S0.
class PathwiseDeltaGeometricAsian {
public:
    PathwiseDeltaGeometricAsian(double strike, double spot) : strike_(strike), spot_(spot) {}
    double operator()(std::span<const double> path) const {
        double log_sum = 0.0;                                   // sum of logs...
        for (double s : path) log_sum += std::log(s);           // ...for the geometric mean
        const double g = std::exp(log_sum / static_cast<double>(path.size()));
        return g > strike_ ? g / spot_ : 0.0;                   // indicator times G/S0
    }
private:
    double strike_, spot_;
};

// Digital: payoff is a STEP function, derivative zero almost everywhere, so the
// pathwise estimator returns exactly 0.0. This is not a bug; it is the failure
// the whole section demonstrates. The true digital delta is nonzero.
class PathwiseDeltaDigital {
public:
    double operator()(std::span<const double> /*path*/) const {
        return 0.0;                                             // confidently, exactly wrong
    }
};

}  // namespace mc