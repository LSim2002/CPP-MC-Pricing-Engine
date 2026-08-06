#include <cmath>        // std::sqrt
#include <cstddef>      // std::size_t
#include <filesystem>   // create results/
#include <fstream>      // CSV
#include <iomanip>      // setprecision
#include <iostream>     // console

#include "mc/analytic/barrier_closed_form.hpp"   // continuous + BGK closed forms
#include "mc/engine/mc_engine.hpp"               // plain MC pricing
#include "mc/models/gbm.hpp"                     // GBM
#include "mc/payoffs/barrier.hpp"                // BarrierOutCall
#include "mc/rng/pseudo_random.hpp"              // sampler

int main() {
    const double S0 = 100.0, K = 100.0, H = 130.0;               // up-and-out call, barrier above spot
    const double r = 0.05, vol = 0.20, T = 1.0;                  // market
    const bool up = true;                                        // up-and-out
    const std::size_t n_paths = 1u << 19;                        // ~500k paths per run

    const double continuous = mc::barrier_out_call(S0, K, H, r, vol, T, up);  // m-independent truth

    std::filesystem::create_directories("results");             // ensure output dir
    std::ofstream out("results/barrier_bias.csv");              // open CSV
    out << std::setprecision(10);                              // enough digits
    out << "n_steps,discrete_mc,discrete_mc_se,bridge_mc,bridge_mc_se,continuous_cf,bgk_cf\n";

    for (std::size_t m : {4u, 8u, 16u, 32u, 64u, 128u, 256u}) {  // finer and finer monitoring
        const mc::GBM gbm(S0, r, vol, T, m);                     // model with m grid points
        const double step_var = vol * vol * T / static_cast<double>(m);  // sigma^2 * dt for the bridge

        // Discrete monitoring (biased): indicator over the m grid points.
        const auto disc = mc::make_engine(gbm,
                             mc::BarrierOutCall(K, H, mc::BarrierType::UpAndOut),
                             mc::PseudoRandom(m, 111)).run(n_paths);

        // Bridge correction (unbiased for continuous monitoring).
        const auto brdg = mc::make_engine(gbm,
                             mc::BarrierOutCall(K, H, mc::BarrierType::UpAndOut, S0, step_var),
                             mc::PseudoRandom(m, 111)).run(n_paths);

        const double bgk = mc::bgk_discrete_barrier_out_call(S0, K, H, r, vol, T, up, m);  // analytic approx of discrete

        out << m << ',' << disc.price << ',' << disc.std_error << ','      // write the row
            << brdg.price << ',' << brdg.std_error << ','
            << continuous << ',' << bgk << '\n';

        std::cout << "m=" << m
                  << "  discrete=" << disc.price
                  << "  bridge=" << brdg.price
                  << "  continuous=" << continuous
                  << "  bgk=" << bgk << '\n';
    }

    std::cout << "wrote results/barrier_bias.csv\n";
    return 0;
}