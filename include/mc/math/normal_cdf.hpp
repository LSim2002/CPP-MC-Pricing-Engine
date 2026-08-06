#pragma once
// Include guard. Remember #include is a literal text paste. 
// If test_math.cpp includes both normal_cdf.hpp and inverse_normal_cdf.hpp, and the 
// latter also includes normal_cdf.hpp, its contents get pasted in twice → 
// "redefinition of normal_pdf" → error. #pragma once tells the preprocessor:
// if you've already pasted me into this translation unit, skip.

// it's a historical accident, not a design choice.
// nobody chose "no guard by default." They chose a dumb text-paster in 1972, 
// and everything since has been a workaround.





#include <cmath>        // <cmath> — yes, part of the C++ Standard Library. Ships with the compiler, nothing to install. 
// <cmath> gives std::exp, std::erfc, std::sqrt
#include <numbers> // <numbers> gives std::numbers::pi (C++20).

// std = standard. It's the namespace the entire standard library lives in. std::exp, std::vector, std::sqrt. 
// The :: is C++'s namespace separator, equivalent to Python's . in math.exp.

// Angle brackets vs quotes: <cmath> = system/library header. "mc/math/normal_cdf.hpp" = your header. Different search paths.



namespace mc { // mc::normal_cdf = "the normal_cdf from the mc library" — mc being the namespace (surname/prefix) you chose for your own code.
// Hard rule: #include always goes at the top of the file, at global scope, outside every namespace. No exceptions in practice.
// if not wed get mc::std::exp instead of just std::exp , would cuase problems


// Standard normal PDF.
//   phi(x) = exp(-x^2/2) / sqrt(2*pi)
//
//  - 'constexpr' on the local means the compiler computes it at compile time.
//  - std::numbers::pi is C++20's pi. No more 3.14159...
inline double normal_pdf(double x) {
    constexpr double inv_sqrt_2pi  = std::numbers::inv_sqrtpi / std::numbers::sqrt2;
    return inv_sqrt_2pi * std::exp(-0.5 * x * x);
}

// Standard normal CDF.
//   Phi(x) = 0.5 * erfc(-x / sqrt(2))
//
// We use erfc (the *complementary* error function) rather than 0.5*(1+erf(...)).
// For large negative x, erf(...) -> -1 and 1 + (-1) loses all precision to
// cancellation. erfc goes straight to a tiny positive number and keeps its
// significant digits. This matters: deep-OTM options live in exactly that tail.
inline double normal_cdf(double x) {
    constexpr double inv_sqrt_2 = 1.0 / std::numbers::sqrt2;
    return 0.5 * std::erfc(-x * inv_sqrt_2);
}

}  // namespace mc