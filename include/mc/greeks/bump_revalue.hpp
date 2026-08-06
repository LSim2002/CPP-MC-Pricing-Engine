#pragma once                                     // include once

#include <cmath>        // std::exp, std::sqrt
#include <cstddef>      // std::size_t
#include <cstdint>      // std::uint64_t
#include <vector>       // buffers

#include "mc/engine/mc_engine.hpp"               // make_engine (for the no-CRN version)
#include "mc/math/welford.hpp"                   // stable accumulation
#include "mc/models/gbm.hpp"                     // GBM
#include "mc/rng/pseudo_random.hpp"              // sampler

namespace mc {

// A Greek estimate: value, its standard error, and the time taken.
struct GreekResult {
    double value;                                                 // the estimated Greek
    double std_error;                                            // its standard error
    double wall_clock_s;                                         // seconds spent
};

// Central-difference delta with COMMON RANDOM NUMBERS: both legs use the SAME
// normals, so their difference is stable. Per path we form (payoff_up - payoff_down)
// / (2h) and average, giving the delta AND an honest SE.
template <class Payoff>
GreekResult bump_delta_crn(double S0, double r, double vol, double T, std::size_t m,
                           Payoff payoff, double h, std::uint64_t seed, std::size_t N) {
    const GBM up(S0 + h, r, vol, T, m);                          // model bumped up
    const GBM down(S0 - h, r, vol, T, m);                        // model bumped down
    PseudoRandom sampler(m, seed);                              // one shared normal stream
    std::vector<double> z(m), pu(m), pd(m);                     // normals + two paths (up and down)
    const double disc = std::exp(-r * T);                       // discount factor
    Welford acc;                                               // accumulates per-path finite differences

    const auto t0 = std::chrono::steady_clock::now();          // start timer
    for (std::size_t i = 0; i < N; ++i) {
        sampler.next_normals(z);                               // draw normals ONCE
        up.simulate(z, pu);                                    // path at S0+h (same normals)
        down.simulate(z, pd);                                  // path at S0-h (same normals)
        acc.add(disc * (payoff(pu) - payoff(pd)) / (2.0 * h)); // central difference sample
    }
    const auto t1 = std::chrono::steady_clock::now();          // stop timer

    return {acc.mean(), acc.std_error(),
            std::chrono::duration<double>(t1 - t0).count()};
}

// Central-difference delta WITHOUT common random numbers: the two legs use
// INDEPENDENT normals. The SE of the difference is sqrt(se_up^2 + se_down^2)/(2h),
// which blows up like 1/h as h -> 0. This is the estimator that motivates CRN.
template <class Payoff>
GreekResult bump_delta_nocrn(double S0, double r, double vol, double T, std::size_t m,
                             Payoff payoff, double h,
                             std::uint64_t seed_up, std::uint64_t seed_down, std::size_t N) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto up = make_engine(GBM(S0 + h, r, vol, T, m), payoff,
                                PseudoRandom(m, seed_up)).run(N);      // independent up run
    const auto down = make_engine(GBM(S0 - h, r, vol, T, m), payoff,
                                  PseudoRandom(m, seed_down)).run(N);  // independent down run
    const auto t1 = std::chrono::steady_clock::now();

    const double delta = (up.price - down.price) / (2.0 * h);          // finite difference of means
    const double se = std::sqrt(up.std_error * up.std_error
                                + down.std_error * down.std_error) / (2.0 * h);  // propagated SE
    return {delta, se, std::chrono::duration<double>(t1 - t0).count()};
}

}  // namespace mc