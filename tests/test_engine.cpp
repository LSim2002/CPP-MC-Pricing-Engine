#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>

#include "mc/analytic/black_scholes.hpp"
#include "mc/engine/mc_engine.hpp"
#include "mc/models/gbm.hpp"
#include "mc/payoffs/european.hpp"
#include "mc/rng/pseudo_random.hpp"

using Catch::Matchers::WithinAbs;

TEST_CASE("MC European call is within a few sigma of Black-Scholes, on a grid") {
    constexpr std::uint64_t seed = 12345;
    constexpr std::size_t n_paths = 1u << 20;   // ~1.05M Shifting 1u's (1 in unsigned 32 bits) bits left by n positions. Using this instead of 1500000 to keep a power of two
    constexpr std::size_t n_steps = 1;          // one exact jump: no bias, minimal dim

    // 4 sigma, not 3, ON PURPOSE: this loop makes 27 checks. A single
    // 3-sigma check flukes ~0.3% of the time; 27 of them fluke ~7% of the time,
    // which would make the suite look broken. 4 sigma keeps it reliably green
    // while still being a real test. The headline "within 3 sigma" claim refers
    // to a single price, which any one of these comfortably satisfies.
    for (double spot : {90.0, 100.0, 110.0}) {
        for (double vol : {0.10, 0.20, 0.40}) {
            for (double mat : {0.25, 1.0, 2.0}) {
                const mc::BSParams p{.spot = spot, .strike = 100.0, .rate = 0.05,
                                     .vol = vol, .maturity = mat};

                auto engine = mc::make_engine(
                    mc::GBM(spot, 0.05, vol, mat, n_steps),
                    mc::EuropeanCall(100.0),
                    mc::PseudoRandom(n_steps, seed));

                const auto r = engine.run(n_paths);
                const double bs = mc::bs_call_price(p);

                CHECK_THAT(r.price, WithinAbs(bs, 4.0 * r.std_error));
            }
        }
    }
}

TEST_CASE("Engine reports an honestly-sized standard error") {
    // If we run twice with different seeds, the two prices should differ by an
    // amount consistent with the reported SE. This checks the ERROR BAR, not the
    // price. |price1 - price2| has standard deviation sqrt(2)*SE, so 5*SE is a
    // very safe bound.
    const auto a = mc::make_engine(mc::GBM(100.0, 0.05, 0.2, 1.0, 1),
                                   mc::EuropeanCall(100.0),
                                   mc::PseudoRandom(1, 1)).run(1u << 20);   // seed 1
    const auto b = mc::make_engine(mc::GBM(100.0, 0.05, 0.2, 1.0, 1),
                                   mc::EuropeanCall(100.0),
                                   mc::PseudoRandom(1, 2)).run(1u << 20);   // seed 2

    CHECK(std::abs(a.price - b.price) < 5.0 * a.std_error);
}

TEST_CASE("Discounted terminal value is a martingale: E[e^{-rT} S_T] = S_0") { 
    // Under the risk-neutral measure, a non-dividend stock earns the risk-free rate on average: E[S_T] = S₀·e^{rT}. 
    // Equivalently, discounting back removes the drift entirely: E[S_T * e^{-rT}] = S₀. 
    // Price a call and a put on the SAME paths (same seed => same normals).
    // Pathwise, call - put = S_T - K exactly, so C_mc - P_mc = e^{-rT}(mean(S_T)-K).
    // Put-call parity says that should equal S_0 - K e^{-rT}, i.e. it tests that
    // the simulated S_T has the correct mean S_0 e^{rT}.
    constexpr std::uint64_t seed = 999;
    constexpr std::size_t n_paths = 1u << 20;
    const double S0 = 100.0, K = 100.0, r = 0.05, vol = 0.2, T = 1.0;

    const auto call = mc::make_engine(mc::GBM(S0, r, vol, T, 1),
                                      mc::EuropeanCall(K),
                                      mc::PseudoRandom(1, seed)).run(n_paths);
    const auto put  = mc::make_engine(mc::GBM(S0, r, vol, T, 1),
                                      mc::EuropeanPut(K),
                                      mc::PseudoRandom(1, seed)).run(n_paths);

                                      
    const double lhs = call.price - put.price;
    const double rhs = S0 - K * std::exp(-r * T);
    // lhs and rhs each carry MC error from their own S_T sample. A combined 5-SE
    // bound is safe. (Tolerances must scale with the reported SE
    const double se = std::sqrt(call.std_error * call.std_error
                                + put.std_error * put.std_error);
    CHECK_THAT(lhs, WithinAbs(rhs, 5.0 * se));
}

TEST_CASE("Multi-step GBM prices the same as single-step (exactness check)") {
    // Because the stepper is exact, using 50 steps must give the same European
    // price (up to MC noise) as using 1 step. If this fails, the stepper isn't
    // actually exact and a bias has crept in.
    const double S0 = 100.0, K = 100.0, r = 0.05, vol = 0.3, T = 1.0;

    const auto one = mc::make_engine(mc::GBM(S0, r, vol, T, 1),
                                     mc::EuropeanCall(K),
                                     mc::PseudoRandom(1, 7)).run(1u << 20);
    const auto many = mc::make_engine(mc::GBM(S0, r, vol, T, 50),
                                      mc::EuropeanCall(K),
                                      mc::PseudoRandom(50, 7)).run(1u << 20);

    // Different seeds' worth of randomness are consumed, so compare within a
    // combined error bar.
    const double se = std::sqrt(one.std_error * one.std_error
                                + many.std_error * many.std_error);
    CHECK_THAT(one.price, WithinAbs(many.price, 5.0 * se));
}