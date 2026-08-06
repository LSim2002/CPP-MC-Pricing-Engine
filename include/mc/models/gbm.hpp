#pragma once

#include <cmath>
#include <cstddef>
#include <span>

namespace mc {

// Geometric Brownian motion, simulated with the EXACT stepper:
//   S_{t+dt} = S_t * exp((r - sigma^2/2) dt + sigma sqrt(dt) Z)
// This is the true SDE solution sampled on the grid, not an Euler approximation,
// so the terminal value is exactly lognormal for ANY number of steps. No
// discretisation bias — which is what lets the convergence plot come out clean.
class GBM {
public:
    GBM(double spot, double rate, double vol, double maturity, std::size_t n_steps)
        : spot_(spot), rate_(rate), vol_(vol),
          maturity_(maturity), n_steps_(n_steps) {}

    std::size_t n_steps() const { return n_steps_; }
    double rate() const { return rate_; }
    double maturity() const { return maturity_; }

    // Fill `path` with S at each of the n_steps monitoring dates (sequential
    // construction: increment step by step). `path` must have room for n_steps.
    void simulate(std::span<const double> normals, std::span<double> path) const {
        const double dt = maturity_ / static_cast<double>(n_steps_);
        // Hoist the per-step constants out of the loop — they don't change.
        const double drift = (rate_ - 0.5 * vol_ * vol_) * dt;
        const double diffusion = vol_ * std::sqrt(dt);

        double s = spot_;
        for (std::size_t i = 0; i < n_steps_; ++i) {
            s *= std::exp(drift + diffusion * normals[i]);
            path[i] = s;
        }
    }

private:
    double spot_, rate_, vol_, maturity_;
    std::size_t n_steps_;
};

}  // namespace mc