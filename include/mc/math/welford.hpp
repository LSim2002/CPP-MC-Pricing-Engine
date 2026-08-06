#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>

//Note there's no inline here. Member functions defined inside the class body are implicitly inline. 
// The rule you learned ("every free function in a header needs inline") applies only to free functions.

//std::size_t is the standard unsigned integer type for counts and sizes. static_cast<double>(n_) converts
// explicitly — mixing signed and unsigned arithmetic in C++ produces genuinely surprising results, so convert deliberately.


namespace mc {

// Online (single-pass) mean and variance, numerically stable.
//
// See the maths note: the textbook formula sum(x^2)/n - (sum(x)/n)^2 subtracts
// two large, nearly-equal numbers and can return a NEGATIVE variance. Welford's
// recurrence never forms that difference.
//
// C++ note: 'struct' vs 'class' — identical in C++ except for the default access
// level (struct = public, class = private). Convention: 'struct' for simple data
// holders, 'class' when you're enforcing an invariant. This is borderline; I use
// class here because the members must stay mutually consistent.

class Welford {

private:
    // Trailing underscore on members is a common convention: it stops a parameter
    // named 'mean' from shadowing the member 'mean_'.
    // These initialisers run automatically when a Welford is constructed —
    // no need for a constructor.
    std::size_t n_ = 0;
    double mean_ = 0.0;
    double m2_ = 0.0;



public:
    // Add one sample.
    void add(double x) {
        ++n_;                                  // ++n_ (pre-increment), not n_++.
                                               // For plain ints they're identical;
                                               // for heavy types pre- avoids a copy,
                                               // so pre- is the C++ habit.
                                               
        const double delta = x - mean_;        // deviation from the OLD mean
        mean_ += delta / static_cast<double>(n_);
        const double delta2 = x - mean_;       // deviation from the NEW mean
        m2_ += delta * delta2;                 // <-- the trick: old * new.
                                               // Using the same mean twice is THE bug.
    }



    // The trailing 'const' means: this method does not modify the object.
    // It's a compiler-enforced promise. Get in the habit — a non-const getter
    // cannot be called on a const object, which will bite you constantly.
    std::size_t count() const { 
        return n_; 
    }

    double mean() const { 
        return mean_; 
    }

    // Sample variance, with Bessel's correction (n-1, not n).
    double variance() const {
        if (n_ < 2) throw std::logic_error("Welford::variance needs >= 2 samples");
        return m2_ / static_cast<double>(n_ - 1);
    }

    // Standard error of the MEAN: sqrt(s^2 / n).
    // This is the number that appears in every CSV and every CV claim.
    double std_error() const {
        return std::sqrt(variance() / static_cast<double>(n_));
    }

};

}  // namespace mc