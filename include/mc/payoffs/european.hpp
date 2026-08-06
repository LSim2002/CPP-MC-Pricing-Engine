#pragma once

#include <algorithm>   // std::max
#include <span>

namespace mc {

// Each payoff is a small object holding its parameters (here, the strike) with an
// operator() that evaluates it on a path. Defining operator() makes instances
// CALLABLE: if `payoff` is a EuropeanCall, you write `payoff(path)`. This is the
// C++ equivalent of Python's __call__. Such objects are called "functors".
//
// The payoff returns the UNDISCOUNTED value; the engine applies e^{-rT}.

class EuropeanCall {
public:
    explicit EuropeanCall(double strike) : strike_(strike) {} // explicit blocks the compiler from silently using this constructor to convert a double into a EuropeanCall

    // `const` method (promises not to modify the object) taking a read-only view
    // of the path. path.back() is S_T, the terminal value.
    double operator()(std::span<const double> path) const {
        return std::max(path.back() - strike_, 0.0);
    }

private:
    double strike_;
};

class EuropeanPut {
public:
    explicit EuropeanPut(double strike) : strike_(strike) {}
    double operator()(std::span<const double> path) const {
        return std::max(strike_ - path.back(), 0.0);
    }
private:
    double strike_;
};

// Cash-or-nothing digital call: pays 1 if S_T > K, else 0.
// Its payoff is a step function — that discontinuity is exactly what breaks the
// pathwise Greek estimator in Milestone 5. Here now so it's ready then.
class DigitalCall {
public:
    explicit DigitalCall(double strike) : strike_(strike) {}
    double operator()(std::span<const double> path) const {
        return path.back() > strike_ ? 1.0 : 0.0;
    }
private:
    double strike_;
};

}  // namespace mc