#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

#include "mc/analytic/geometric_asian.hpp"
#include "mc/math/welford.hpp"
#include "mc/models/gbm.hpp"
#include "mc/paths/brownian_bridge.hpp"
#include "mc/payoffs/asian.hpp"
#include "mc/rng/digital_shift.hpp"
#include "mc/rng/pseudo_random.hpp"
#include "mc/rng/sobol.hpp"

using Catch::Matchers::WithinAbs;

static const std::string DIR_FILE = "data/joe_kuo_directions.txt";   // tests need the table too




// Black-box test: I skipped the theory behind how Sobol points are constructed,
// but a correct sequence must land one point per box over a 2^k block. Verify it.
TEST_CASE("Sobol first dimension is fully equidistributed over a 2^k block") {

    // Split [0,1) into N equal boxes. Across all N points, coordinate 0 hits
    // each box exactly once — perfectly even coverage, no clumps or gaps.

    const std::size_t k = 10, N = std::size_t(1) << k; // N = 2^10 = 1024 points, 1024 bins
    mc::Sobol sobol(4, DIR_FILE);
    std::vector<double> u(4); //using dim=4 here
    std::vector<int> count(N, 0); // Exactly right. count starts as 1024 zeros. 
    //Each of the 1024 points lands in some bin and bumps that bin's counter by one.
    // If Sobol spreads perfectly, every bin gets hit exactly once, so at the end count is 1024 ones

    // The production generator skips index 0 (the origin), because its uniform is
    // 0 and Phi^{-1}(0) = -inf. To test the FULL (0,k)-net we count it by hand.
    count[0] += 1;                                        // origin -> bin 0

    for (std::size_t i = 1; i < N; ++i) {
        sobol.next_uniforms(u); // get new sobol point of 4 uniforms 
        const std::size_t bin = static_cast<std::size_t>(u[0] * static_cast<double>(N)); 
        //static_cast<std::size_t>(float) to get the floor of the product of u[0] (float) and n (transformed to float with static_cast<double>)
        REQUIRE(bin < N);
        count[bin] += 1;
    }
    for (std::size_t b = 0; b < N; ++b) CHECK(count[b] == 1);          // each bin hit exactly once
}

TEST_CASE("Brownian bridge on non sobol pseudo random still matches closed form") {
    const double S0 = 100.0, K = 100.0, r = 0.05, vol = 0.30, T = 1.0;
    const std::size_t m = 32; // size 32 paths
    const mc::GBM gbm(S0, r, vol, T, m);
    const mc::GeometricAsianCall payoff(K);
    const mc::GeometricAsianParams gp{.spot = S0, .strike = K, .rate = r,
                                      .vol = vol, .maturity = T, .n_steps = m};

    mc::PseudoRandom pr(m, 20240);
    mc::BrownianBridge bridge(m);
    std::vector<double> raw(m), eff(m), path(m);
    const double disc = std::exp(-r * T);
    mc::Welford acc;
    for (std::size_t i = 0; i < (1u << 20); ++i) { // iterate over paths (2^20)
        pr.next_normals(raw);  // get pseudo randoms the classic, non sobol way
        bridge.build(raw, eff);  // brownian bridge on them to get effective normals
        gbm.simulate(eff, path);  // simulate price path using effective normals
        acc.add(disc * payoff(path));  // get payoff on path, multiply by disc, then add to accumulator
    }
    CHECK_THAT(acc.mean(), WithinAbs(mc::geometric_asian_call_price(gp),   // check 
                                     4.0 * acc.std_error()));
}

TEST_CASE("Randomized QMC is unbiased for the geometric Asian") {
    const double S0 = 100.0, K = 100.0, r = 0.05, vol = 0.30, T = 1.0;
    const std::size_t m = 16, R = 48, N = 1u << 12;
    const mc::GBM gbm(S0, r, vol, T, m);
    const mc::GeometricAsianCall payoff(K);
    const mc::GeometricAsianParams gp{.spot = S0, .strike = K, .rate = r,
                                      .vol = vol, .maturity = T, .n_steps = m};
    const double truth = mc::geometric_asian_call_price(gp);

    mc::Sobol sobol(m, DIR_FILE);
    mc::DigitalShiftedSobol dss(std::move(sobol));
    const double disc = std::exp(-r * T);

    mc::Welford across;                                              // over R randomizations
    std::vector<double> raw(m), path(m), eff(m);
    for (std::size_t rep = 0; rep < R; ++rep) {
        dss.randomize(500 + rep); //seed is 500 + curr rep index
        mc::Welford inner;
        for (std::size_t i = 0; i < N; ++i) {
            dss.next_normals(raw);                                  // sequential: eff = raw
            gbm.simulate(raw, path);
            inner.add(disc * payoff(path));
        }
        across.add(inner.mean());                                   // one RQMC estimate
    }
    CHECK_THAT(across.mean(), WithinAbs(truth, 4.0 * across.std_error()));
}