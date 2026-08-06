#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
// Catch2's headers. The first gives TEST_CASE, CHECK, REQUIRE. The second gives the floating-point matchers.

#include <cmath>

#include "mc/math/normal_cdf.hpp"
#include "mc/math/inverse_normal_cdf.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
// A using-declaration: pulls one specific name into scope so you can write WithinAbs instead of 
// Catch::Matchers::WithinAbs every time. Roughly from catch2.matchers import WithinAbs.


//CHECK vs REQUIRE: CHECK records a failure and keeps going. REQUIRE aborts the test case immediately. 
// Use CHECK when you want to see all failures at once; REQUIRE when continuing would be pointless or 
// crash (e.g. after a null pointer).
TEST_CASE("normal_cdf matches known values") {
    CHECK_THAT(mc::normal_cdf(0.0),  WithinAbs(0.5, 1e-15)); // CHECK_THAT(value, matcher) is the matcher form. WithinAbs(0.5, 1e-15)
    CHECK_THAT(mc::normal_cdf(1.0),  WithinAbs(0.8413447460685429, 1e-14)); // = "within 1e-15 in absolute terms of 0.5."
    CHECK_THAT(mc::normal_cdf(-1.0), WithinAbs(0.1586552539314571, 1e-14));
    CHECK_THAT(mc::normal_cdf(1.96), WithinAbs(0.9750021048517795, 1e-14));
}

// WithinAbs vs WithinRel:
// WithinAbs(target, eps) — |actual − target| < eps. Right when the target is O(1).
// WithinRel(target, eps) — |actual − target| / |target| < eps. Right when the target's magnitude varies.
// Rule: relative tolerance whenever the quantity can be tiny. You'll use this constantly for prices and Greeks.


TEST_CASE("normal_cdf is symmetric: Phi(x) + Phi(-x) == 1") {
    for (double x = -6.0; x <= 6.0; x += 0.25) {
        CHECK_THAT(mc::normal_cdf(x) + mc::normal_cdf(-x), WithinAbs(1.0, 1e-14));
    }
}

TEST_CASE("normal_cdf keeps precision deep in the tail") {
    // Phi(-10) ~ 7.62e-24. A naive 0.5*(1+erf(...)) implementation returns 0 here.
    CHECK(mc::normal_cdf(-10.0) > 0.0);
    CHECK_THAT(mc::normal_cdf(-10.0), WithinRel(7.619853024160526e-24, 1e-10));
}

TEST_CASE("normal_pdf matches known values") {
    CHECK_THAT(mc::normal_pdf(0.0), WithinAbs(0.3989422804014327, 1e-15));
    CHECK_THAT(mc::normal_pdf(1.0), WithinAbs(0.2419707245191434, 1e-15));
}

TEST_CASE("inverse_normal_cdf matches known values") {
    CHECK_THAT(mc::inverse_normal_cdf(0.5),   WithinAbs(0.0, 1e-14));
    CHECK_THAT(mc::inverse_normal_cdf(0.975), WithinAbs(1.959963984540054, 1e-12));
    CHECK_THAT(mc::inverse_normal_cdf(0.025), WithinAbs(-1.959963984540054, 1e-12));
    CHECK_THAT(mc::inverse_normal_cdf(0.95),  WithinAbs(1.644853626951472, 1e-12));
}

TEST_CASE("inverse_normal_cdf round-trips: Phi(Phi^-1(u)) == u") {
    // This is the real test. It must hold across the full range, including the
    // tails, because Sobol will hand us u values very close to 0 and 1.
    const double points[] = {1e-10, 1e-6, 0.001, 0.02, 0.1, 0.3, 0.5,
                             0.7, 0.9, 0.98, 0.999, 1.0 - 1e-6};
    for (double u : points) {
        const double x = mc::inverse_normal_cdf(u);
        CHECK_THAT(mc::normal_cdf(x), WithinRel(u, 1e-12));
    }
}

TEST_CASE("inverse_normal_cdf rejects invalid input") {
    CHECK_THROWS(mc::inverse_normal_cdf(0.0));
    CHECK_THROWS(mc::inverse_normal_cdf(1.0));
    CHECK_THROWS(mc::inverse_normal_cdf(-0.5));
}