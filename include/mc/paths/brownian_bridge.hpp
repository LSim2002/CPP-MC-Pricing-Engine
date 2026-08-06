#pragma once                                     // include once

#include <cmath>        // std::sqrt
#include <cstddef>      // std::size_t
#include <span>         // std::span
#include <vector>       // schedule + scratch

namespace mc {

// Brownian bridge construction on a uniform grid of n steps (times t_i = i).
// Maps n raw normals to n "effective normals" (standardized increments) such
// that the FIRST normals control the coarsest features of the path (endpoint,
// then midpoint, ...). This front-loads the payoff's variance into Sobol's
// best-distributed early dimensions. 
class BrownianBridge {
public:
    explicit BrownianBridge(std::size_t n)
        : n_(n), bi_(n), li_(n), ri_(n), lw_(n), rw_(n), sd_(n), levels_(n) {
        std::vector<double> t(n);                                     // grid times t_i = i+1
        for (std::size_t i = 0; i < n; ++i) t[i] = static_cast<double>(i + 1);

        std::vector<int> filled(n, 0);                                // which points are set yet
        filled[n - 1] = 1;                                            // the endpoint is set first...
        bi_[0] = n - 1;                                               // ...by the first normal
        sd_[0] = std::sqrt(t[n - 1]);                                 // its std dev = sqrt(T)
        lw_[0] = rw_[0] = 0.0; li_[0] = ri_[0] = 0;                   // endpoint has no interpolation

        std::size_t j = 0;                                           // sliding cursor over unset points
        for (std::size_t i = 1; i < n; ++i) {                        // schedule the remaining n-1 points
            while (filled[j]) ++j;                                    // j = first unset index
            std::size_t k = j;                                       // k = next set index after j
            while (!filled[k]) ++k;
            const std::size_t l = j + ((k - 1 - j) >> 1);            // l = midpoint of the gap
            filled[l] = 1;                                           // mark it set
            bi_[i] = l; li_[i] = j; ri_[i] = k;                      // record the interpolation triple
            if (j != 0) {                                            // interior gap: left neighbour is point j-1
                lw_[i] = (t[k] - t[l]) / (t[k] - t[j - 1]);          // weight on the left value
                rw_[i] = (t[l] - t[j - 1]) / (t[k] - t[j - 1]);      // weight on the right value
                sd_[i] = std::sqrt((t[l] - t[j - 1]) * (t[k] - t[l]) / (t[k] - t[j - 1]));  // conditional std
            } else {                                                // gap touches time 0 (W=0 boundary)
                lw_[i] = (t[k] - t[l]) / t[k];
                rw_[i] = t[l] / t[k];
                sd_[i] = std::sqrt(t[l] * (t[k] - t[l]) / t[k]);
            }
            j = k + 1;                                              // advance past the filled right end
            if (j >= n) j = 0;                                       // wrap around
        }
    }

    // raw -> eff. Builds Brownian LEVELS via the bridge, then differences them
    // into standardized increments (the effective normals GBM consumes).
    void build(std::span<const double> raw, std::span<double> eff) {
        levels_[n_ - 1] = sd_[0] * raw[0];                           // place the endpoint from the first normal
        for (std::size_t i = 1; i < n_; ++i) {                       // fill the rest in bridge order
            const std::size_t jj = li_[i], kk = ri_[i], ll = bi_[i]; // the interpolation triple
            if (jj != 0)                                             // interior: blend both neighbours
                levels_[ll] = lw_[i] * levels_[jj - 1] + rw_[i] * levels_[kk] + sd_[i] * raw[i];
            else                                                    // boundary: left value is 0
                levels_[ll] = rw_[i] * levels_[kk] + sd_[i] * raw[i];
        }
        eff[0] = levels_[0];                                        // first increment = W_1 - 0
        for (std::size_t i = 1; i < n_; ++i)                        // remaining increments
            eff[i] = levels_[i] - levels_[i - 1];
    }

private:
    std::size_t n_;                                                 // number of steps
    std::vector<std::size_t> bi_, li_, ri_;                         // bridge/left/right indices per step
    std::vector<double> lw_, rw_, sd_;                             // left weight, right weight, conditional std
    std::vector<double> levels_;                                   // scratch: the Brownian levels
};

}  // namespace mc