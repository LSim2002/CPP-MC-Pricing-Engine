#pragma once                                     // include once

#include <algorithm>    // std::max
#include <cmath>        // std::log, std::exp
#include <span>         // std::span

namespace mc {

// 'enum class' is a scoped enumeration: you write BarrierType::UpAndOut, and the
// values don't leak into the surrounding namespace or implicitly convert to int.
// Safer than a plain C enum.
// With enum class, the names live inside BarrierType, so you must write BarrierType::UpAndOut
// were enumerating the possible values for the argument "BarrierType" of BarrierOutCall
enum class BarrierType { UpAndOut, DownAndOut };


//up-and-out means there's a barrier B above the current price, 
//and if the price ever touches or crosses B, the option is knocked out (dies, pays nothing).

// Not specific to calls, but it's most natural with them: a call buyer wants the price to rise, 
// and the up-and-out barrier caps how far that rise can help — go too high and you lose everything. 
// That tension is the point. (Puts more commonly pair with down-and-out.)

//the barrier is usually above the strike (B > K). If B ≤ K the option is nearly pointless: 
//you'd only be in-the-money (S_T > K) in a region at or above the barrier, where you've already knocked out. 
//That's exactly the if (K >= H) return 0.0; line in the closed form — it's encoding that degenerate case.

// So the typical setup is S₀ < K < B: you need the price to climb above K to profit, 
// but not so far as to hit B. It's a cheaper call for someone who thinks the price will drift up moderately but not spike.




// Knock-out call. Two modes, chosen by which constructor you use:
//   - discrete monitoring (biased): pays intrinsic unless a grid point breaches B.
//   - Brownian-bridge correction (unbiased for CONTINUOUS monitoring): weights the
//     payoff by the probability of surviving every interval between grid points.
class BarrierOutCall {
public:
    // Discrete-monitoring constructor.
    BarrierOutCall(double strike, double barrier, BarrierType type)
        : strike_(strike), barrier_(barrier), type_(type),
          use_bridge_(false), spot_(0.0), step_var_(0.0) {}

    // Bridge-corrected constructor: needs the spot (for the first interval) and
    // the per-step log-variance sigma^2 * dt.
    // spot is price at t=0 (so same for all paths, the rest of path prices are in )
    BarrierOutCall(double strike, double barrier, BarrierType type,
                   double spot, double step_var)
        : strike_(strike), barrier_(barrier), type_(type),
          use_bridge_(true), spot_(spot), step_var_(step_var) {}

    // These are two overloaded constructors — same name, different parameter lists. The compiler picks based on how many arguments you pass:

    // 3 args → first constructor runs → hardcodes use_bridge_(false).
    //5 args → second constructor runs → hardcodes use_bridge_(true).


    double operator()(std::span<const double> path) const { // // functor — the fixed parameters live inside the object: we use barrier(path); not barrier(path, K, B, type, S0, step_var)
        const double terminal = path.back();                          // S_T
        const double intrinsic = std::max(terminal - strike_, 0.0);   // vanilla call value
        if (intrinsic == 0.0) return 0.0;                             // no payoff, barrier irrelevant

        if (!use_bridge_) {                                           // ---- discrete monitoring ----
            for (double s : path)                                     // check every grid point
                if (breached(s)) return 0.0;                          // any breach => knocked out
            return intrinsic;                                         // survived all grid points
        }

        // ---- Brownian-bridge continuity correction ----
        const double log_b = std::log(barrier_);                     // ln B
        double d_prev = log_b - std::log(spot_);                     // ln B - ln S at the left end
        double survival = 1.0;                                       // running survival probability
        for (double s : path) {                                      // walk the intervals
            if (breached(s)) return 0.0;                             // a grid point on the barrier => dead
            const double d_cur = log_b - std::log(s);               // ln B - ln S at this grid point
            const double p_cross = std::exp(-2.0 * d_prev * d_cur / step_var_);  // bridge crossing prob
            survival *= (1.0 - p_cross);                            // survive this interval
            d_prev = d_cur;                                         // slide the left end forward
        }
        return survival * intrinsic;                                // expected payoff under continuous monitoring
    }

private:
    bool breached(double s) const {                                 // is this price on the wrong side of B?
        return type_ == BarrierType::UpAndOut ? (s >= barrier_) : (s <= barrier_); //same as:
        // if (type_ == BarrierType::UpAndOut)
            // return s >= barrier_;
        // else
            //return s <= barrier_;
    }

    double strike_, barrier_;                                       // K and B
    BarrierType type_;                                             // up-and-out or down-and-out
    bool use_bridge_;                                              // correction mode?
    double spot_, step_var_;                                       // needed only for the bridge mode
};

}  // namespace mc