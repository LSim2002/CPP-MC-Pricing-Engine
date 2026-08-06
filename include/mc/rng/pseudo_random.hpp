#pragma once  // include guard: if already pasted into this translation unit, skip

#include <cstddef>   // std::size_t (the standard type for sizes and counts)
#include <cstdint>   // std::uint64_t (a fixed-width 64-bit unsigned integer)
#include <random>    // std::mt19937_64 (the Mersenne Twister engine)
#include <span>      // std::span (a non-owning view over a contiguous block)

#include "mc/math/inverse_normal_cdf.hpp"  // our inverse_normal_cdf, used below

namespace mc {  // put everything under mc:: so names don't collide with others

// Baseline sampler: Mersenne Twister -> uniforms -> normals via inverse transform.
class PseudoRandom {  // a class bundling the RNG state with its dimension
public:  // everything below is accessible from outside the class

    // 'explicit' blocks silent conversion of a lone number into a PseudoRandom.
    PseudoRandom(std::size_t dimension, std::uint64_t seed)  // constructor: dim + seed
        : dimension_(dimension), rng_(seed) {}  // init members before the body runs

    std::size_t dimension() const { return dimension_; }  // read-only accessor for the dimension

    // Not const: calling the RNG advances its internal state.
    void next_normals(std::span<double> out) {  // fill `out` with standard normals
        constexpr double inv_2_64 = 1.0 / 18446744073709551616.0;  // 2^-64, computed at compile time

        for (double& z : out) {  // reference (&) so writing z writes into the span's element itself!
            const double u = (static_cast<double>(rng_()) + 0.5) * inv_2_64;  // raw 64-bit int -> u in (0,1) (REPRODUCIBLE)
            z = inverse_normal_cdf(u);  // map the uniform to a standard normal
        }  // end of the per-element loop
    }  // end of next_normals

private:  // everything below is hidden from outside the class
    std::size_t dimension_;   // how many normals one path needs (= number of steps)
    std::mt19937_64 rng_;     // 64-bit Mersenne Twister; deterministic given its seed
};  // end of class PseudoRandom (semicolon is required after a class)

}  // namespace mc  // close the namespace opened above