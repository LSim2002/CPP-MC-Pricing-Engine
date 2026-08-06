#pragma once  // include guard: skip if already pasted into this translation unit

#include <chrono>     // std::chrono clock and duration, for timing the run
#include <cstddef>    // std::size_t (standard type for sizes and counts)
#include <stdexcept>  // std::invalid_argument (the exception we throw on bad input)
#include <utility>    // std::move (the cast that enables move semantics)
#include <vector>     // std::vector (the resizable buffer for normals and path)

#include "mc/engine/concepts.hpp"  // the Model / Payoff / Sampler concepts
#include "mc/math/welford.hpp"     // the stable online mean/variance accumulator

namespace mc {  // everything under mc:: to avoid name collisions

// The engine, constrained so M/P/S must satisfy their respective concepts.
template <Model M, Payoff P, Sampler S>  // three template parameters, each concept-constrained
class MCEngine {  // owns a model, a payoff, and a sampler, and runs the loop
public:  // public interface below

    // Take each piece by value, then move it into the member (standard idiom).
    MCEngine(M model, P payoff, S sampler)  // constructor: receives the three boxes
        : model_(std::move(model)),         // move the model into model_ (steal its guts, no copy)
          payoff_(std::move(payoff)),       // move the payoff into payoff_
          sampler_(std::move(sampler)) {}   // move the sampler into sampler_ (carries RNG state)

    // Plain data bundle returned by run().
    struct Result {          // a small struct grouping the four outputs
        double price;        // the estimated option price (Welford mean)
        double std_error;    // its standard error (Welford SE)
        std::size_t n_paths; // how many paths were run
        double wall_clock_s; // how long the loop took, in seconds
    };  // semicolon required after a struct definition

    Result run(std::size_t n_paths) {  // run n_paths simulations and return the estimate
        const std::size_t m = model_.n_steps();  // number of monitoring dates / steps
        if (sampler_.dimension() < m) {          // guard: sampler must supply >= m normals - the sampler gives me at least enough numbers to fill a path
            throw std::invalid_argument(         // otherwise the model would read out of bounds
                "sampler dimension is smaller than the model's step count");  // clear message
        }  // end of the guard

        std::vector<double> normals(sampler_.dimension());  // creates a vector named normals holding sampler_.dimension() doubles, each initialized to 0.0. 
        //buffer for the normals, allocated ONCE
        std::vector<double> path(m);                        // buffer for the price path, allocated ONCE

        const double discount = std::exp(-model_.rate() * model_.maturity());  // e^{-rT}, computed once

        Welford acc;  // accumulator for the discounted payoffs
        const auto t0 = std::chrono::steady_clock::now();  // timestamp before the loop

        for (std::size_t i = 0; i < n_paths; ++i) {  // one iteration per Monte Carlo path
            sampler_.next_normals(normals);          // box 1: draw a fresh vector of normals
            model_.simulate(normals, path);          // box 2: use normals to turn path into a new price path
            const double payoff = payoff_(path);     // box 3: evaluate the payoff on the new path
            acc.add(discount * payoff);              // box 4: accumulate the discounted payoff to our welford
        }  // end of the path loop

        const auto t1 = std::chrono::steady_clock::now();  // timestamp after the loop

        return Result{                                        // build and return the result bundle
            acc.mean(),                                       // price = mean of discounted payoffs
            acc.std_error(),                                  // std error of that mean
            acc.count(),                                      // number of paths actually accumulated
            std::chrono::duration<double>(t1 - t0).count()    // elapsed seconds as a double
        };  // end of the returned Result
    }  // end of run

private:  // hidden state below
    M model_;    // the model (e.g. GBM)
    P payoff_;   // the payoff (e.g. EuropeanCall)
    S sampler_;  // the sampler (e.g. PseudoRandom), holding its own RNG state
};  // end of class MCEngine (semicolon required)

// Helper that deduces M, P, S from its arguments, so callers skip the angle brackets.
template <Model M, Payoff P, Sampler S>  // same three concept-constrained parameters
MCEngine<M, P, S> make_engine(M model, P payoff, S sampler) {  // returns a ready-built engine
    return MCEngine<M, P, S>(std::move(model), std::move(payoff), std::move(sampler));  // move the pieces in
}  // end of make_engine

}  // namespace mc  // close the namespace