#pragma once                                     // include once

#include <cstddef>      // std::size_t
#include <cstdint>      // std::uint32_t, std::uint64_t
#include <random>       // mt19937_64 to draw the random shift
#include <span>         // std::span
#include <utility>      // std::move
#include <vector>       // buffers

#include "mc/math/inverse_normal_cdf.hpp"        // uniforms -> normals
#include "mc/rng/sobol.hpp"                      // the underlying sequence

namespace mc {

// Randomized QMC: a Sobol sequence with a random digital shift XORed into every
// coordinate. Each shift gives an unbiased estimator; averaging over several
// independent shifts recovers a valid standard error from a deterministic set.
// Satisfies the Sampler concept (dimension + next_normals), so it drops into any
// loop that expects a sampler.
class DigitalShiftedSobol {
public:
    explicit DigitalShiftedSobol(Sobol sobol)                          // takes ownership of a Sobol
        : sobol_(std::move(sobol)),                                    // move it in (declared first)
          dim_(sobol_.dimension()),  // the number of coordinates per point (equal to the number of time steps m). Cached once so dimension() and the loops don't keep re-asking sobol_.
          shift_(dim_, 0),                                             // one 32-bit shift per coordinate
          xbuf_(dim_) {}                                               // buffer for raw Sobol coordinates It exists so next_normals doesn't allocate a fresh vector on every call 
                                                                       // (allocation in a hot loop is the classic performance killer).

    std::size_t dimension() const { return dim_; }                     // number of coordinates

    // randomize edits self.shift_ (a vector of dim_ values)
    // That same vector is then XORed into every point the sequence produces until you call randomize again
    // It also resets sobol (optional, we could do it here or when doing the pricing logic, but in here is fine)
    void randomize(std::uint64_t seed) {
        std::mt19937_64 rng(seed);                                     // deterministic generator for the shift
        for (auto& s : shift_) s = static_cast<std::uint32_t>(rng() >> 32);  // top 32 bits of each draw
        sobol_.reset();                                                // restart the point set
    }

    // Fill out[] with the next point's shifted normals.
    // we don't use sobol.next_uniforms because we need the raw integer for the XOR Shift 
    void next_normals(std::span<double> out) {
        sobol_.next_point(xbuf_);                                      // need ti get  raw coordinates
        constexpr double inv_2_32 = 1.0 / 4294967296.0;               // 2^-32
        for (std::size_t j = 0; j < dim_; ++j) {
            const std::uint32_t xs = xbuf_[j] ^ shift_[j];             // apply the digital (XOR) shift
            out[j] = inverse_normal_cdf((static_cast<double>(xs) + 0.5) * inv_2_32);  // -> normal
        }
    }

private:
    Sobol sobol_;                                                      // the sequence (declared first: init order)
    std::size_t dim_;                                                  // dimension
    std::vector<std::uint32_t> shift_;                                 // the per-coordinate random shift
    std::vector<std::uint32_t> xbuf_;                                  // scratch for one point's raw coords
};

}  // namespace mc