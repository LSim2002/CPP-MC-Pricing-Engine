#pragma once                                     // include once

#include <cmath>        // std::log, std::sqrt
#include <cstddef>      // std::size_t
#include <span>         // std::span

namespace mc {

// Likelihood-ratio delta. Differentiates the DENSITY, never the payoff, so it
// survives discontinuous payoffs (the digital). Returns the UNDISCOUNTED per-path
// contribution payoff * (score); the driver discounts and averages.

// Terminal form: uses the aggregate terminal return Z. Independent of the number
// of steps m. This is the "good" LR delta.
template <class Payoff>
class LRDeltaTerminal {
public:
    LRDeltaTerminal(Payoff payoff, double spot, double rate, double sigma, double T)
        : payoff_(std::move(payoff)), spot_(spot), rate_(rate), sigma_(sigma), T_(T) {}

    double operator()(std::span<const double> path) const {
        const double sT = path.back();                          // terminal price
        const double z = (std::log(sT / spot_)                  // standardized terminal return
                          - (rate_ - 0.5 * sigma_ * sigma_) * T_)
                         / (sigma_ * std::sqrt(T_));
        const double weight = z / (spot_ * sigma_ * std::sqrt(T_));  // the LR score for delta
        return payoff_(path) * weight;                          // payoff value times score
    }
private:
    Payoff payoff_;
    double spot_, rate_, sigma_, T_;
};

// First-step form: routes the whole sensitivity through the FIRST increment. Also
// unbiased, but its weight scales like sqrt(m), so its variance grows like m. This
// is the "naive multi-step" LR that degrades as you refine the grid.
template <class Payoff>
class LRDeltaFirstStep {
public:
    LRDeltaFirstStep(Payoff payoff, double spot, double rate, double sigma, double T)
        : payoff_(std::move(payoff)), spot_(spot), rate_(rate), sigma_(sigma), T_(T) {}

    double operator()(std::span<const double> path) const {
        const double dt = T_ / static_cast<double>(path.size());  // one time step
        const double s1 = path.front();                         // first monitored price
        const double xi1 = (std::log(s1 / spot_)                // first increment, standardized
                            - (rate_ - 0.5 * sigma_ * sigma_) * dt)
                           / (sigma_ * std::sqrt(dt));
        const double weight = xi1 / (spot_ * sigma_ * std::sqrt(dt));  // score ~ sqrt(m)/(S0 sigma sqrt(T))
        return payoff_(path) * weight;
    }
private:
    Payoff payoff_;
    double spot_, rate_, sigma_, T_;
};

}  // namespace mc