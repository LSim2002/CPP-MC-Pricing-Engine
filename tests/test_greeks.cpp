#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

#include "mc/analytic/black_scholes.hpp"
#include "mc/greeks/bump_revalue.hpp"
#include "mc/greeks/likelihood_ratio.hpp"
#include "mc/greeks/pathwise.hpp"
#include "mc/math/welford.hpp"
#include "mc/models/gbm.hpp"
#include "mc/payoffs/european.hpp"
#include "mc/rng/pseudo_random.hpp"

using Catch::Matchers::WithinAbs;

// Small local helper mirroring the driver's per-path Greek loop.
template <class Est>
static mc::GreekResult run_greek(double S0, double r, double vol, double T,
                                 std::size_t m, Est est, std::uint64_t seed, std::size_t N) {
    const mc::GBM gbm(S0, r, vol, T, m);
    mc::PseudoRandom sampler(m, seed);
    std::vector<double> z(m), path(m);
    const double disc = std::exp(-r * T);
    mc::Welford acc;
    for (std::size_t i = 0; i < N; ++i) {
        sampler.next_normals(z);
        gbm.simulate(z, path);
        acc.add(disc * est(path));
    }
    return {acc.mean(), acc.std_error(), 0.0};
}

TEST_CASE("Pathwise and LR delta match the Black-Scholes call delta") {
    const double S0 = 100, r = 0.05, vol = 0.2, T = 1.0, K = 100;
    const mc::BSParams bp{.spot = S0, .strike = K, .rate = r, .vol = vol, .maturity = T};
    const double truth = mc::bs_call_delta(bp);

    const auto pw = run_greek(S0, r, vol, T, 1, mc::PathwiseDeltaEuropeanCall(K, S0), 1, 1u << 20);
    const auto lr = run_greek(S0, r, vol, T, 1,
                     mc::LRDeltaTerminal<mc::EuropeanCall>(mc::EuropeanCall(K), S0, r, vol, T), 2, 1u << 20);

    CHECK_THAT(pw.value, WithinAbs(truth, 4.0 * pw.std_error));
    CHECK_THAT(lr.value, WithinAbs(truth, 4.0 * lr.std_error));
}

TEST_CASE("Bump-with-CRN delta matches Black-Scholes") {
    const double S0 = 100, r = 0.05, vol = 0.2, T = 1.0, K = 100;
    const mc::BSParams bp{.spot = S0, .strike = K, .rate = r, .vol = vol, .maturity = T};
    const auto b = mc::bump_delta_crn(S0, r, vol, T, 1, mc::EuropeanCall(K), 1e-2, 3, 1u << 20);
    CHECK_THAT(b.value, WithinAbs(mc::bs_call_delta(bp), 4.0 * b.std_error));
}

TEST_CASE("Pathwise delta on a digital is exactly zero (the failure)") {
    // Mechanically differentiating a step function gives 0. This asserts the
    // failure is real and reproducible, so the plot in the README is honest.
    const double S0 = 100, r = 0.05, vol = 0.2, T = 1.0;
    const auto pw = run_greek(S0, r, vol, T, 1, mc::PathwiseDeltaDigital(), 4, 1u << 16);
    CHECK(pw.value == 0.0);
}

TEST_CASE("LR delta on a digital matches the closed-form digital delta") {
    // The estimator that survives the discontinuity. Its expectation is correct.
    const double S0 = 100, r = 0.05, vol = 0.2, T = 1.0, K = 100;
    const mc::BSParams bp{.spot = S0, .strike = K, .rate = r, .vol = vol, .maturity = T};
    const auto lr = run_greek(S0, r, vol, T, 1,
                     mc::LRDeltaTerminal<mc::DigitalCall>(mc::DigitalCall(K), S0, r, vol, T), 5, 1u << 22);
    CHECK_THAT(lr.value, WithinAbs(mc::bs_digital_delta(bp), 4.0 * lr.std_error));
}