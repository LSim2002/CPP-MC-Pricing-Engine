#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <vector>

#include "mc/analytic/geometric_asian.hpp"      // control's known mean
#include "mc/engine/antithetic.hpp"             // AntitheticEngine
#include "mc/engine/control_variate.hpp"        // ControlVariateEngine
#include "mc/engine/mc_engine.hpp"              // plain baseline
#include "mc/models/gbm.hpp"
#include "mc/payoffs/asian.hpp"
#include "mc/rng/pseudo_random.hpp"

using Catch::Matchers::WithinAbs;

TEST_CASE("Antithetic geometric Asian matches the closed form") {
    const double S0 = 100.0, K = 100.0, r = 0.05, vol = 0.30, T = 1.0;
    const std::size_t m = 50;
    auto eng = mc::make_antithetic_engine(mc::GBM(S0, r, vol, T, m),
                                          mc::GeometricAsianCall(K),
                                          mc::PseudoRandom(m, 314));
    const auto res = eng.run(1u << 19);                     // 2^19 pairs = 2^20 paths
    const mc::GeometricAsianParams gp{.spot = S0, .strike = K, .rate = r,
                                      .vol = vol, .maturity = T, .n_steps = m};
    CHECK_THAT(res.price, WithinAbs(mc::geometric_asian_call_price(gp),
                                    4.0 * res.std_error));
}



TEST_CASE("Adjusted and plain prices agree on the same paths") {
    // The control-variate engine computes the adjusted and the plain price from
    // the SAME draws. They must agree: the adjustment removes variance, not bias.
    // Their difference is a random variable with standard deviation of order
    // plain_std_error, so a few times that is a safe bound.
    const double S0 = 100.0, K = 100.0, r = 0.05, vol = 0.30, T = 1.0;
    const std::size_t m = 50;
    const mc::GeometricAsianParams gp{.spot = S0, .strike = K, .rate = r,
                                      .vol = vol, .maturity = T, .n_steps = m};

    std::vector<mc::ControlFn> controls = { mc::GeometricAsianCall(K) };
    std::vector<double> means = { mc::geometric_asian_call_price(gp) };

    mc::ControlVariateEngine cv(mc::GBM(S0, r, vol, T, m),
                                mc::ArithmeticAsianCall(K),
                                mc::PseudoRandom(m, 1234),
                                controls, means, /*antithetic=*/false);
    const auto res = cv.run(1u << 14, 1u << 18);

    // Same paths => the two estimates differ only by the control adjustment,
    // whose expectation is zero. Bound by the plain estimator's own error bar.
    CHECK_THAT(res.price, WithinAbs(res.plain_price, 4.0 * res.plain_std_error));
}



TEST_CASE("Geometric control slashes the variance of the arithmetic Asian") {
    const double S0 = 100.0, K = 100.0, r = 0.05, vol = 0.30, T = 1.0;
    const std::size_t m = 50;
    const mc::GeometricAsianParams gp{.spot = S0, .strike = K, .rate = r,
                                      .vol = vol, .maturity = T, .n_steps = m};

    // One control: the geometric Asian, whose known mean is its closed-form price.
    std::vector<mc::ControlFn> controls = { mc::GeometricAsianCall(K) };
    std::vector<double> means = { mc::geometric_asian_call_price(gp) };

    mc::ControlVariateEngine cv(mc::GBM(S0, r, vol, T, m),
                                mc::ArithmeticAsianCall(K),
                                mc::PseudoRandom(m, 2718),
                                controls, means, /*antithetic=*/false);
    const auto res = cv.run(1u << 14, 1u << 18);           // pilot, then main

    // Big reduction expected: rho ~ 0.99 => ratio ~ 0.02. Assert a safe bound.
    CHECK(res.variance_ratio < 0.1);

    //WARN("variance ratio = " << res.variance_ratio
     //<< ", beta = " << res.betas[0]
     //<< ", plain SE = " << res.plain_std_error
     //<< ", CV SE = " << res.std_error); //warning (not an actual warning, we just use this because catch2 cant use cout)


    // Beta should land near 1 (arithmetic ~ geometric + a small spread).
    CHECK(res.betas.size() == 1);
    CHECK_THAT(res.betas[0], WithinAbs(1.0, 0.3));

    // Unbiasedness: the adjusted price must agree with a plain estimator on different paths.
    const auto plain = mc::make_engine(mc::GBM(S0, r, vol, T, m),
                                       mc::ArithmeticAsianCall(K),
                                       mc::PseudoRandom(m, 999)).run(1u << 20);
    const double se = std::sqrt(res.std_error * res.std_error
                                + plain.std_error * plain.std_error);
    CHECK_THAT(res.price, WithinAbs(plain.price, 4.0 * se));
}



TEST_CASE("Antithetic + control variate composes and reduces further") {
    const double S0 = 100.0, K = 100.0, r = 0.05, vol = 0.30, T = 1.0;
    const std::size_t m = 50;
    const mc::GeometricAsianParams gp{.spot = S0, .strike = K, .rate = r,
                                      .vol = vol, .maturity = T, .n_steps = m};
    std::vector<mc::ControlFn> controls = { mc::GeometricAsianCall(K) };
    std::vector<double> means = { mc::geometric_asian_call_price(gp) };

    mc::ControlVariateEngine cv(mc::GBM(S0, r, vol, T, m),
                                mc::ArithmeticAsianCall(K),
                                mc::PseudoRandom(m, 4242),
                                controls, means, /*antithetic=*/true);
    const auto res = cv.run(1u << 14, 1u << 18);
    CHECK(res.variance_ratio < 0.1);                       // still a big cut, now composed
}

// NOTE: we deliberately do NOT assert that antithetic + CV beats CV alone.
// Two reasons. First, variance_ratio is measured against each engine's own plain
// baseline, and the antithetic engine's baseline is itself the antithetic-averaged
// target, so the two ratios don't share a denominator and aren't directly
// comparable. Second, and more fundamentally, once the geometric control has
// removed ~99.8% of the variance, the residual A - G is tiny and no longer
// monotone in the driving Brownian, so mirroring Z -> -Z produces no useful
// negative correlation. Antithetic then just costs a second path per sample for
// no gain. Whether composition helps is an empirical, option-specific question;
// we measure it in the efficiency table (at fixed compute) rather than asserting
// it as a law here.