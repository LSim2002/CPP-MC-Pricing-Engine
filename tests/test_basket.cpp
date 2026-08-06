#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <vector>

#include "mc/analytic/black_scholes.hpp"
#include "mc/analytic/geometric_basket.hpp"
#include "mc/engine/mc_engine.hpp"
#include "mc/math/cholesky.hpp"
#include "mc/models/multi_gbm.hpp"
#include "mc/payoffs/basket.hpp"
#include "mc/rng/pseudo_random.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

TEST_CASE("Cholesky reconstructs the correlation matrix") {
    const std::vector<std::vector<double>> R = {{1.0, 0.5, 0.3},
                                                {0.5, 1.0, 0.2},
                                                {0.3, 0.2, 1.0}};
    const auto L = mc::cholesky(R);
    for (std::size_t i = 0; i < 3; ++i)                          // check L L^T == R
        for (std::size_t j = 0; j < 3; ++j) {
            double s = 0.0;
            for (std::size_t k = 0; k < 3; ++k) s += L[i][k] * L[j][k];
            CHECK_THAT(s, WithinAbs(R[i][j], 1e-12));
        }
}

TEST_CASE("Cholesky rejects a non-positive-definite matrix") {
    const std::vector<std::vector<double>> bad = {{1.0, 2.0}, {2.0, 1.0}};  // correlation 2 is impossible
    CHECK_THROWS(mc::cholesky(bad));
}

TEST_CASE("Single-asset geometric basket equals Black-Scholes") {
    // d=1, weight 1: the geometric basket is just S_T, so its price is the BS call.
    mc::BasketParams p{.spots = {100.0}, .vols = {0.2}, .weights = {1.0},
                       .rate = 0.05, .maturity = 1.0, .strike = 100.0,
                       .correlation = {{1.0}}};
    const mc::BSParams bp{.spot = 100.0, .strike = 100.0, .rate = 0.05,
                          .vol = 0.2, .maturity = 1.0};
    CHECK_THAT(mc::geometric_basket_call_price(p),
               WithinRel(mc::bs_call_price(bp), 1e-12));
}

TEST_CASE("MC geometric basket matches the closed form") {
    const std::vector<double> spots = {100.0, 95.0, 105.0};
    const std::vector<double> vols = {0.20, 0.25, 0.18};
    const std::vector<double> weights = {1.0 / 3, 1.0 / 3, 1.0 / 3};
    const std::vector<std::vector<double>> R = {{1.0, 0.4, 0.3},
                                                {0.4, 1.0, 0.5},
                                                {0.3, 0.5, 1.0}};
    const double r = 0.05, T = 1.0, K = 100.0;

    mc::BasketParams p{.spots = spots, .vols = vols, .weights = weights,
                       .rate = r, .maturity = T, .strike = K, .correlation = R};

    const auto res = mc::make_engine(mc::MultiGBM(spots, vols, r, T, R),
                        mc::GeometricBasketCall(weights, K),
                        mc::PseudoRandom(spots.size(), 909)).run(1u << 20);

    CHECK_THAT(res.price, WithinAbs(mc::geometric_basket_call_price(p),
                                    4.0 * res.std_error));
}

TEST_CASE("Arithmetic basket is at least as expensive as geometric") {
    // Same paths => AM >= GM pathwise => arithmetic price >= geometric price.
    const std::vector<double> spots = {100.0, 100.0, 100.0};
    const std::vector<double> vols = {0.2, 0.2, 0.2};
    const std::vector<double> weights = {1.0 / 3, 1.0 / 3, 1.0 / 3};
    const std::vector<std::vector<double>> R = {{1.0, 0.3, 0.3},
                                                {0.3, 1.0, 0.3},
                                                {0.3, 0.3, 1.0}};
    const double r = 0.05, T = 1.0, K = 100.0;

    const auto arith = mc::make_engine(mc::MultiGBM(spots, vols, r, T, R),
                        mc::ArithmeticBasketCall(weights, K),
                        mc::PseudoRandom(3, 77)).run(1u << 20);
    const auto geo = mc::make_engine(mc::MultiGBM(spots, vols, r, T, R),
                        mc::GeometricBasketCall(weights, K),
                        mc::PseudoRandom(3, 77)).run(1u << 20);
    CHECK(arith.price >= geo.price);
}