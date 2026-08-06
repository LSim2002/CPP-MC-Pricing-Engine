#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>

#include "mc/analytic/barrier_closed_form.hpp"
#include "mc/analytic/black_scholes.hpp"
#include "mc/engine/mc_engine.hpp"
#include "mc/models/gbm.hpp"
#include "mc/payoffs/barrier.hpp"
#include "mc/rng/pseudo_random.hpp"

using Catch::Matchers::WithinRel;
using Catch::Matchers::WithinAbs;

TEST_CASE("A far barrier makes the up-and-out call equal the vanilla call") {
    // With H = 1000, knock-out is essentially impossible, so the closed-form
    // up-and-out call must collapse to Black-Scholes.
    const double S = 100, K = 100, r = 0.05, vol = 0.2, T = 1.0;
    const mc::BSParams bp{.spot = S, .strike = K, .rate = r, .vol = vol, .maturity = T};
    CHECK_THAT(mc::barrier_out_call(S, K, 1000.0, r, vol, T, true),
               WithinRel(mc::bs_call_price(bp), 1e-6));
}

TEST_CASE("Bridge-corrected barrier MC matches the continuous closed form") {
    const double S = 100, K = 100, H = 130, r = 0.05, vol = 0.2, T = 1.0;
    const std::size_t m = 50;
    const double step_var = vol * vol * T / static_cast<double>(m);
    const auto res = mc::make_engine(mc::GBM(S, r, vol, T, m),
                        mc::BarrierOutCall(K, H, mc::BarrierType::UpAndOut, S, step_var),
                        mc::PseudoRandom(m, 424242)).run(1u << 20);
    CHECK_THAT(res.price, WithinAbs(mc::barrier_out_call(S, K, H, r, vol, T, true),
                                    4.0 * res.std_error));
}

TEST_CASE("Discrete monitoring overprices the knock-out versus the bridge") {
    // Same paths (same seed). Pathwise, discrete survival (0/1) >= bridge survival
    // (a probability <= 1), so the discrete price must be at least the bridge price.
    const double S = 100, K = 100, H = 130, r = 0.05, vol = 0.2, T = 1.0;
    const std::size_t m = 20;
    const double step_var = vol * vol * T / static_cast<double>(m);
    const auto disc = mc::make_engine(mc::GBM(S, r, vol, T, m),
                        mc::BarrierOutCall(K, H, mc::BarrierType::UpAndOut),
                        mc::PseudoRandom(m, 55)).run(1u << 20);
    const auto brdg = mc::make_engine(mc::GBM(S, r, vol, T, m),
                        mc::BarrierOutCall(K, H, mc::BarrierType::UpAndOut, S, step_var),
                        mc::PseudoRandom(m, 55)).run(1u << 20);
    CHECK(disc.price >= brdg.price);
}