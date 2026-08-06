#include <catch2/catch_test_macros.hpp>                        // TEST_CASE, CHECK
#include <catch2/matchers/catch_matchers_floating_point.hpp>   // WithinAbs, WithinRel

#include <cmath>        // std::exp, std::log
#include <cstdint>      // std::uint64_t
#include <random>       // mt19937_64 for random test paths (TEST only)
#include <vector>       // std::vector for hand-built paths

#include "mc/analytic/black_scholes.hpp"       // bs_call_price, the m=1 reference
#include "mc/analytic/geometric_asian.hpp"     // the closed form under test
#include "mc/engine/mc_engine.hpp"             // make_engine
#include "mc/models/gbm.hpp"                   // GBM
#include "mc/payoffs/asian.hpp"                // the Asian payoffs
#include "mc/rng/pseudo_random.hpp"            // PseudoRandom sampler

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

TEST_CASE("Geometric Asian with one date collapses to Black-Scholes") {
    // With m = 1, G = S_T exactly, so the closed form must equal the BS call.
    // Closed form vs closed form => no MC noise => tight tolerance.
    const mc::GeometricAsianParams gp{.spot = 100.0, .strike = 100.0, .rate = 0.05,
                                      .vol = 0.20, .maturity = 1.0, .n_steps = 1};
    const mc::BSParams bp{.spot = 100.0, .strike = 100.0, .rate = 0.05,
                          .vol = 0.20, .maturity = 1.0};
    CHECK_THAT(mc::geometric_asian_call_price(gp),
               WithinRel(mc::bs_call_price(bp), 1e-12));
}

TEST_CASE("MC geometric Asian matches the closed form") {
    // Independent check: price by Monte Carlo, compare to the formula within 4 SE.
    // 4 sigma (not 3) because this loop makes several simultaneous checks.
    const double S0 = 100.0, K = 100.0, r = 0.05, vol = 0.30, T = 1.0;
    for (std::size_t m : {4u, 12u, 50u, 252u}) {
        auto engine = mc::make_engine(mc::GBM(S0, r, vol, T, m),
                                      mc::GeometricAsianCall(K),
                                      mc::PseudoRandom(m, 2024));
        const auto res = engine.run(1u << 20);
        const mc::GeometricAsianParams gp{.spot = S0, .strike = K, .rate = r,
                                          .vol = vol, .maturity = T, .n_steps = m};
        CHECK_THAT(res.price, WithinAbs(mc::geometric_asian_call_price(gp),
                                        4.0 * res.std_error));
    }
}

TEST_CASE("Geometric Asian put-call parity holds") {
    const mc::GeometricAsianParams gp{.spot = 100.0, .strike = 95.0, .rate = 0.04,
                                      .vol = 0.25, .maturity = 2.0, .n_steps = 12};
    const double expected_g =
        std::exp(mc::geo_asian_log_mean(gp) + 0.5 * mc::geo_asian_log_var(gp));  // E[G]
    const double lhs = mc::geometric_asian_call_price(gp) - mc::geometric_asian_put_price(gp);
    const double rhs = std::exp(-gp.rate * gp.maturity) * (expected_g - gp.strike);
    CHECK_THAT(lhs, WithinAbs(rhs, 1e-12));
}

TEST_CASE("Arithmetic average dominates geometric average (AM >= GM)") {
    // Strike 0 makes each payoff equal to the average itself. Then AM >= GM must
    // hold on EVERY and ANY path. We reuse the payoff functors on random positive paths.
    mc::ArithmeticAsianCall arith(0.0); // declares an arithmetic asian call object with strike 0
    mc::GeometricAsianCall geo(0.0); // geo

    std::mt19937_64 rng(123);                                 // deterministic test RNG
    std::lognormal_distribution<double> dist(0.0, 0.5);       // positive, spread-out prices - its a generator that returns exp(N(0, 0.5)) (random prices)

    for (int trial = 0; trial < 1000; ++trial) {              // many random paths
        std::vector<double> path(20);                          // 20 monitoring dates
        for (double& s : path) s = dist(rng);                  // fill path with random positive prices
        CHECK(arith(path) >= geo(path) - 1e-12);               // arithmetic mean >= geometric mean
    }
}

TEST_CASE("Arithmetic Asian is at least as expensive as geometric Asian") {
    // Same seed => same paths. Since (A-K)+ >= (G-K)+ pathwise (because A >= G),
    // the arithmetic price must be >= the geometric price. Deterministic.
    const double S0 = 100.0, K = 100.0, r = 0.05, vol = 0.30, T = 1.0;
    const std::size_t m = 50;
    const auto arith = mc::make_engine(mc::GBM(S0, r, vol, T, m),
                                       mc::ArithmeticAsianCall(K),
                                       mc::PseudoRandom(m, 55)).run(1u << 20);
    const auto geo = mc::make_engine(mc::GBM(S0, r, vol, T, m),
                                     mc::GeometricAsianCall(K),
                                     mc::PseudoRandom(m, 55)).run(1u << 20);
    CHECK(arith.price >= geo.price);
}