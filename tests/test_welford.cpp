#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <random>
#include <vector>

#include "mc/math/welford.hpp"

using Catch::Matchers::WithinRel;

TEST_CASE("Welford matches a naive two-pass variance") {
    const std::vector<double> data = {2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0};

    mc::Welford w;
    for (double x : data) w.add(x);

    // Two-pass reference: compute the mean, THEN the deviations. Accurate but
    // needs the data stored, which is exactly what we can't do for 1e8 paths.
    double sum = 0.0;
    for (double x : data) sum += x;
    const double mean = sum / static_cast<double>(data.size());

    double ss = 0.0;
    for (double x : data) ss += (x - mean) * (x - mean);
    const double var = ss / static_cast<double>(data.size() - 1);

    CHECK(w.count() == data.size());
    CHECK_THAT(w.mean(),     WithinRel(mean, 1e-14));
    CHECK_THAT(w.variance(), WithinRel(var,  1e-14));
    CHECK_THAT(w.std_error(),
               WithinRel(std::sqrt(var / static_cast<double>(data.size())), 1e-14));
}

TEST_CASE("Welford survives a large mean with a small spread") {
    // THE test. Values ~1e8 with a spread of ~1. The naive
    // sum(x^2)/n - (sum(x)/n)^2 formula loses every significant digit here and
    // can return a negative variance. Welford must not.
    std::mt19937_64 rng(42);
    std::normal_distribution<double> dist(1.0e8, 1.0);   // fine in a TEST; never
                                                          // in the engine (see the
                                                          // inverse_normal_cdf note)

    mc::Welford w;
    for (int i = 0; i < 100000; ++i) w.add(dist(rng));

    CHECK(w.variance() > 0.0);                    // the bare minimum
    CHECK_THAT(w.variance(), WithinRel(1.0, 0.02));  // true variance is 1.0
    CHECK_THAT(w.mean(),     WithinRel(1.0e8, 1e-9));
}



TEST_CASE("Welford throws with fewer than two samples") {
    mc::Welford w;
    CHECK_THROWS(w.variance());
    w.add(1.0);
    CHECK_THROWS(w.variance());
}