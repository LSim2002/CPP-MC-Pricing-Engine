#pragma once                                     // include once

#include <span>         // std::span
#include <algorithm>    // std::copy




// THIS FILE ONLY EXISTS SO SEQUENTIAL AND BRIDGE PRESENT THE SAME INTERFACE FOR CLEAR ABLATION


namespace mc {

// Sequential path construction. The effective normals ARE the raw normals: the
// engine's GBM already cumulative-sums them into a Brownian path step by step.
// A no-op, included so sequential and bridge share one interface in the ablation.
struct SequentialConstruction {
    void build(std::span<const double> raw, std::span<double> eff) const {
        std::copy(raw.begin(), raw.end(), eff.begin());               // Copy every element of raw into eff. std::copy(first, last, dest) 
        //reads the range [first, last) and writes it starting at dest
    }
};

}  // namespace mc