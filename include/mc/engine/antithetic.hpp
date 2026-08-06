#pragma once                                     // include once per translation unit

#include <chrono>      // wall-clock timing
#include <cstddef>     // std::size_t
#include <utility>     // std::move
#include <vector>      // work buffers


#include "mc/engine/concepts.hpp"                // Model, Payoff, Sampler constraints
#include "mc/math/welford.hpp"                   // stable mean/variance accumulator

namespace mc {

// Antithetic engine: for each draw Z, also simulate -Z, and average the two
// discounted payoffs into ONE Welford sample. Averaging into a single sample is
// what makes the reported standard error correct (it accounts for the negative
// correlation between the paired paths).
template <Model M, Payoff P, Sampler S>
class AntitheticEngine {
public:
    AntitheticEngine(M model, P payoff, S sampler)                 // take the three components...
        : model_(std::move(model)),                                // ...move the model into place
          payoff_(std::move(payoff)),                              // ...move the payoff
          sampler_(std::move(sampler)) {}                          // ...move the sampler

    struct Result {                                                // what run() returns
        double price;                                              // the estimated price
        double std_error;                                          // its standard error (pairs, not paths)
        std::size_t n_pairs;                                       // number of antithetic pairs used
        double wall_clock_s;                                       // seconds spent in the loop
    };

    // n_pairs antithetic pairs => 2 * n_pairs simulated paths total.
    Result run(std::size_t n_pairs) {
        const std::size_t m = model_.n_steps();                    // number of monitoring dates
        std::vector<double> normals(sampler_.dimension());         // buffer for Z, allocated ONCE
        std::vector<double> neg(sampler_.dimension());             // buffer for -Z
        std::vector<double> path(m);                               // buffer for the price path
        const double discount = std::exp(-model_.rate() * model_.maturity());  // e^{-rT}

        Welford acc;                                               // accumulates pair-averages
        const auto t0 = std::chrono::steady_clock::now();          // start timing

        for (std::size_t i = 0; i < n_pairs; ++i) {                // one iteration = one pair
            sampler_.next_normals(normals);                        // draw Z
            model_.simulate(normals, path);                        // build the path from Z
            const double p1 = payoff_(path);                       // payoff on the Z-path

            for (std::size_t j = 0; j < neg.size(); ++j)           // build -Z...
                neg[j] = -normals[j];                              // ...by negating each component
            model_.simulate(neg, path);                           // build the path from -Z (reuses buffer)
            const double p2 = payoff_(path);                       // payoff on the -Z-path

            acc.add(discount * 0.5 * (p1 + p2));                   // ONE sample = discounted pair average
        }

        const auto t1 = std::chrono::steady_clock::now();          // stop timing

        return Result{                                             // package the result
            acc.mean(),                                            // price
            acc.std_error(),                                       // SE over n_pairs samples
            n_pairs,                                               // pair count
            std::chrono::duration<double>(t1 - t0).count()         // elapsed seconds
        };
    }

private:
    M model_;                                                      // the model (e.g. GBM)
    P payoff_;                                                     // the payoff (e.g. ArithmeticAsianCall)
    S sampler_;                                                    // the sampler (e.g. PseudoRandom)
};

// Deduction helper, same idea as make_engine: infer M, P, S from the arguments.
template <Model M, Payoff P, Sampler S>
AntitheticEngine<M, P, S> make_antithetic_engine(M model, P payoff, S sampler) {
    return AntitheticEngine<M, P, S>(std::move(model), std::move(payoff), std::move(sampler));
}

}  // namespace mc