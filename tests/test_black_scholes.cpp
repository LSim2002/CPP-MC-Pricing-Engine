#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>

#include "mc/analytic/black_scholes.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

TEST_CASE("Black-Scholes call price matches a known value") {
    // S=100, K=100, r=5%, sigma=20%, T=1. The canonical textbook figure.
    // Designated initialisers (C++20) — the field names are checked at compile time.
    const mc::BSParams p{.spot = 100.0, .strike = 100.0, .rate = 0.05,
                         .vol = 0.20, .maturity = 1.0};

    CHECK_THAT(mc::bs_call_price(p), WithinRel(10.450583572185565, 1e-12));
    CHECK_THAT(mc::bs_put_price(p),  WithinRel(5.573526022256971,  1e-12));
}

TEST_CASE("Put-call parity holds") {
    // C - P = S - K*exp(-rT). Model-free: it follows from a static arbitrage,
    // not from Black-Scholes. That makes it a genuinely independent check.
    for (double s : {80.0, 100.0, 120.0}) {
        for (double vol : {0.1, 0.3, 0.6}) {
            for (double t : {0.25, 1.0, 3.0}) {
                const mc::BSParams p{.spot = s, .strike = 100.0, .rate = 0.05,
                                     .vol = vol, .maturity = t};
                const double lhs = mc::bs_call_price(p) - mc::bs_put_price(p);
                const double rhs = s - 100.0 * std::exp(-0.05 * t);
                CHECK_THAT(lhs, WithinAbs(rhs, 1e-12));
            }
        }
    }
}

TEST_CASE("Black-Scholes Greeks match known values") {
    const mc::BSParams p{.spot = 100.0, .strike = 100.0, .rate = 0.05,
                         .vol = 0.20, .maturity = 1.0};

    CHECK_THAT(mc::bs_call_delta(p), WithinRel(0.6368306511756191, 1e-12));
    CHECK_THAT(mc::bs_put_delta(p),  WithinRel(-0.3631693488243809, 1e-12));
    CHECK_THAT(mc::bs_gamma(p),      WithinRel(0.018762017345846895, 1e-12));
    CHECK_THAT(mc::bs_vega(p),       WithinRel(37.52403469169379, 1e-12));
}

TEST_CASE("Greeks agree with finite differences of the price") {
    // A property test: differentiate the price numerically and check it against
    // the analytic Greek. This catches sign errors and misplaced factors without
    // needing any reference values.
    //
    // This is also a preview of Milestone 5's bump-and-revalue estimator —
    // except here the price is EXACT, so there's no Monte Carlo noise and we can
    // take h tiny. That is precisely the luxury we lose with a stochastic pricer.
    const mc::BSParams base{.spot = 100.0, .strike = 105.0, .rate = 0.03,
                            .vol = 0.25, .maturity = 0.75};
    const double h = 1e-5;

    mc::BSParams up = base, down = base; // same as mc::BSParams up = base \n mc::BSParams down = base
    up.spot += h;
    down.spot -= h;

    const double fd_delta = (mc::bs_call_price(up) - mc::bs_call_price(down)) / (2.0 * h);
    CHECK_THAT(mc::bs_call_delta(base), WithinRel(fd_delta, 1e-6));

    const double fd_gamma = (mc::bs_call_delta(up) - mc::bs_call_delta(down)) / (2.0 * h);
    CHECK_THAT(mc::bs_gamma(base), WithinRel(fd_gamma, 1e-6));

    mc::BSParams vup = base, vdown = base;
    vup.vol += h;
    vdown.vol -= h;
    const double fd_vega = (mc::bs_call_price(vup) - mc::bs_call_price(vdown)) / (2.0 * h);
    CHECK_THAT(mc::bs_vega(base), WithinRel(fd_vega, 1e-6));
}

TEST_CASE("Digital delta agrees with a finite difference of the digital price") {
    const mc::BSParams base{.spot = 100.0, .strike = 100.0, .rate = 0.05,
                            .vol = 0.20, .maturity = 1.0};
    const double h = 1e-5;

    mc::BSParams up = base, down = base;
    up.spot += h;
    down.spot -= h;

    const double fd = (mc::bs_digital_price(up) - mc::bs_digital_price(down)) / (2.0 * h);
    CHECK_THAT(mc::bs_digital_delta(base), WithinRel(fd, 1e-6));
}

TEST_CASE("Degenerate cases do not produce NaN") {
    mc::BSParams p{.spot = 110.0, .strike = 100.0, .rate = 0.05, .vol = 0.20, .maturity = 0.0};
    CHECK_THAT(mc::bs_call_price(p), WithinAbs(10.0, 1e-12));   // intrinsic
    CHECK(!std::isnan(mc::bs_call_delta(p)));
    CHECK(!std::isnan(mc::bs_gamma(p)));
}