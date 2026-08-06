#include <chrono>       // timing the sweep
#include <cmath>        // std::sqrt
#include <cstddef>      // std::size_t
#include <cstdint>      // std::uint64_t
#include <filesystem>   // create the results/ directory
#include <fstream>      // std::ofstream, writing the CSV
#include <iomanip>      // std::setprecision
#include <iostream>     // std::cout progress printing

#include "mc/analytic/black_scholes.hpp"   // bs_call_price, the reference
#include "mc/engine/mc_engine.hpp"         // make_engine
#include "mc/models/gbm.hpp"               // GBM
#include "mc/payoffs/european.hpp"         // EuropeanCall
#include "mc/rng/pseudo_random.hpp"        // PseudoRandom

// main() is the program's entry point — the OS starts execution here. Its return
// type is int: 0 means success, non-zero means failure. Every executable needs
// exactly one main(). (Your test .exe is the exception: Catch2 supplies its main.)
int main() {
    const double S0 = 100.0;                 // spot
    const double K = 100.0;                  // strike (at the money)
    const double r = 0.05;                   // risk-free rate
    const double vol = 0.20;                 // volatility
    const double T = 1.0;                     // maturity in years
    const std::size_t n_steps = 1;           // one exact GBM jump: no bias, minimal dim

    const mc::BSParams p{.spot = S0, .strike = K, .rate = r,
                         .vol = vol, .maturity = T};   // bundle for the analytic price
    const double bs = mc::bs_call_price(p);  // the ground-truth value we (should) converge to

    const int k_min = 10;                    // smallest N is 2^10 = 1024
    const int k_max = 20;                    // largest N is 2^20 ~ 1.05M
    const int n_reps = 200;                   // replications per N, to estimate the RMSE

    std::filesystem::create_directories("results");   // make results/ if it doesn't exist

    std::ofstream out("results/convergence_european.csv");  // open the CSV for writing
    out << std::setprecision(12);            // write ~12 significant digits, not the default 6
    out << "n_paths,bs_price,mean_price,rmse,mean_std_error,n_reps,wall_clock_s\n";  // header row

    std::uint64_t seed = 1;                  // running seed counter -> fully deterministic run

    for (int k = k_min; k <= k_max; ++k) {   // sweep N over powers of two
        const std::size_t N = std::size_t(1) << k;   // N = 2^k (bit-shift is exact for powers of 2)

        double sum_price = 0.0;              // accumulator: sum of the R replicate prices
        double sum_sq_err = 0.0;             // accumulator: sum of (price - bs)^2 over replicates
        double sum_se = 0.0;                 // accumulator: sum of the R reported std errors

        const auto t0 = std::chrono::steady_clock::now();   // start the wall clock for this N

        for (int rep = 0; rep < n_reps; ++rep) {            // R independent replications
            auto engine = mc::make_engine(                  // build a fresh engine...
                mc::GBM(S0, r, vol, T, n_steps),            // ...GBM model
                mc::EuropeanCall(K),                        // ...European call payoff
                mc::PseudoRandom(n_steps, seed++));         // ...sampler with a fresh seed (post-increment)
                // post increment: means seed gets +1 AFTER pseudorandom is called, so the first call uses the seed 1 (init seed)

            const auto res = engine.run(N);                 // run N paths -> {price, std_error, ...}
            const double err = res.price - bs;              // this replicate's signed error vs BS

            sum_price += res.price;                         // accumulate for the mean price
            sum_sq_err += err * err;                        // accumulate squared error for the RMSE
            sum_se += res.std_error;                        // accumulate the reported SE
        }

        const auto t1 = std::chrono::steady_clock::now();   // stop the wall clock

        const double mean_price = sum_price / n_reps;                    // average MC price
        const double rmse = std::sqrt(sum_sq_err / n_reps);             // root-mean-square error
        const double mean_se = sum_se / n_reps;                        // average reported SE
        const double wall = std::chrono::duration<double>(t1 - t0).count();  // seconds for this N

        out << N << ',' << bs << ',' << mean_price << ',' << rmse       // write one CSV row
            << ',' << mean_se << ',' << n_reps << ',' << wall << '\n';

        std::cout << "N=" << N << "  rmse=" << rmse                     // progress to the console
                  << "  mean_se=" << mean_se << '\n';
    }

    std::cout << "wrote results/convergence_european.csv\n";            // tell the user we're done
    return 0;                                                          // success
}