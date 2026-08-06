#pragma once                                     // include once per translation unit

#include <array>        // std::array for the 32 direction numbers per dimension
#include <bit>          // std::countr_zero (C++20): count trailing zero bits
#include <cstddef>      // std::size_t
#include <cstdint>      // std::uint32_t, std::uint64_t
#include <fstream>      // read the Joe-Kuo direction-number file
#include <span>         // std::span views
#include <stdexcept>    // exceptions on bad input
#include <string>       // file path
#include <vector>       // per-dimension storage


//XOR shows up in three distinct places in this file:

// 1. Direction-number generation (constructor, Joe–Kuo recurrence) — builds v_ once.
// 2. Point generation (advance) — builds each Sobol point from v_.
// 3. Digital shift (DigitalShiftedSobol) — randomizes the finished points.

//this file's job is to generate, one at a time on demand, the successive points (each point will be transformed into a path) of a Sobol sequence in m dimensions.


// Steps: 
//1. Allocate state (constructor init list): dim_, v_ (will hold the direction numbers, 32 per dimension, each a 32-bit integer), 
// x_ (the running raw point, starts all-zero), index_ (point counter, starts 0). 

//2. Fill v_ (constructor body): dimension 1 gets the trivial 1<<31, 1<<30, …; dimensions 2… are read from the file (s, a, seed integers) 
// and expanded via the Joe–Kuo recurrence. After this, v_ is fixed forever. 

// steps 1–2 happen once. Everything below happens once per point, in a loop, driven from outside.

// 3. Caller asks for the next point. The driver calls either next_point(buf) (wants raw integers) or next_uniforms(buf) (wants doubles in (0,1)). 
// Both give the same number, but rescaled 
// integers for when we need to XOR a shift into them, uniforms for when we're about to turn them into normals
// These are the public entry points. Each one's first action is to call advance().

//4. advance() moves the state forward by one point. This is the actual point creation: it uses the current point and the directions to create the next point.









namespace mc {

// Raw Sobol low-discrepancy sequence in base 2, with Joe-Kuo direction numbers.
// Produces the 32-bit integer coordinates of successive points; a separate layer
// turns those into uniforms/normals (and optionally applies a digital shift).
class Sobol {
public:



    // STEP 1: CONSTRUCTOR. FILLS DIRECTION NUMBERS ONCE

    // dimension = number of coordinates (= number of time steps m here).
    // dir_file = path to the Joe-Kuo direction-number table.
    Sobol(std::size_t dimension, const std::string& dir_file)
        : dim_(dimension), v_(dimension), x_(dimension, 0), index_(0) {  // allocate per-dim state
        // Dimension 1 (index 0) is trivial: v[k] = 1 << (32 - k).
        for (unsigned k = 1; k <= 32; ++k)                              // fill its 32 direction numbers
            v_[0][k] = std::uint32_t(1) << (32 - k);

        if (dim_ <= 1) return;                                          // nothing more to read
        // BUILD PSEUDO RANDOM SOBOL SEQUENCE
        std::ifstream f(dir_file);                                      // open the table
        if (!f) throw std::runtime_error("Sobol: cannot open " + dir_file);  // fail loudly if missing
        std::string header;                                            // the file's first line is a header...
        std::getline(f, header);                                        // ...skip it

        for (std::size_t j = 1; j < dim_; ++j) {                        // dimensions 2..dim_ come from the file
            unsigned d, s, a;                                          // d=dim, s=poly degree, a=poly coeffs
            f >> d >> s >> a;                                          // read the three leading fields
            std::vector<std::uint32_t> mval(s + 1);                    // initial direction integers m_1..m_s
            for (unsigned i = 1; i <= s; ++i) f >> mval[i];            // read them
            if (!f) throw std::runtime_error("Sobol: direction file too short for requested dimension");

            auto& v = v_[j];                                           // this dimension's direction numbers
            for (unsigned k = 1; k <= s; ++k)                          // seed the first s directly...
                v[k] = mval[k] << (32 - k);                            // ...shifted to the top bits
            for (unsigned k = s + 1; k <= 32; ++k) {                   // generate the rest by recurrence
                v[k] = v[k - s] ^ (v[k - s] >> s);                     // Joe-Kuo recurrence, part 1
                for (unsigned i = 1; i <= s - 1; ++i)                  // ...part 2: mix in poly coefficients
                    v[k] ^= (((a >> (s - 1 - i)) & 1u) * v[k - i]);
            }
        }
    }







    
    std::size_t dimension() const { return dim_; }                     // number of coordinates

    void reset() {                                                     // restart the sequence
        index_ = 0;                                                    // back to point 0...
        std::fill(x_.begin(), x_.end(), std::uint32_t(0));             // ...clear the running state
    }






    // This is what is called to get the next point (points will be constructed sequentially)
    // returned as a 32 bit integer, we will call this if we wanna digital shift
    void next_point(std::span<std::uint32_t> out) { 
        advance();                                                     // move to the next Gray-code point
        for (std::size_t j = 0; j < dim_; ++j) out[j] = x_[j];         // copy out the coordinates
    }

    // Same, but as uniforms in (0,1). (x + 0.5)/2^32 keeps us off the endpoints.
    // returned as a double, we will call this if we wanna get normals
    void next_uniforms(std::span<double> out) {
        advance();
        constexpr double inv_2_32 = 1.0 / 4294967296.0;               // 2^-32
        for (std::size_t j = 0; j < dim_; ++j)
            out[j] = (static_cast<double>(x_[j]) + 0.5) * inv_2_32;
    }







private:
    // the logic for getting the next point is in here, it uses the current point and the directions
    void advance() {                                                   // step Gray-code state forward one point
        ++index_;                                                      // point index 1,2,3,...
        const unsigned c = std::countr_zero(index_) + 1;               // 1-based index of the direction number to XOR
        for (std::size_t j = 0; j < dim_; ++j) x_[j] ^= v_[j][c];      // single XOR per dimension (Gray code)
    }

    std::size_t dim_;                                                  // number of dimensions (how many coordinates per point)
    std::vector<std::array<std::uint32_t, 33>> v_;                     // v_[dim][1..32] direction numbers ([0] unused); 32 direction numbers, each encoded as uint32
    std::vector<std::uint32_t> x_;                                     // current point's raw coordinates
    std::uint64_t index_;                                              // current point index
};





}  // namespace mc