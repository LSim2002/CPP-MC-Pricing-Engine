#pragma once                                     // include once

#include <chrono>       // timing
#include <cmath>        // std::exp, std::abs
#include <cstddef>      // std::size_t
#include <functional>   // std::function (type-erased control payoffs)
#include <span>         // std::span, the control signature
#include <utility>      // std::move
#include <vector>       // buffers, sums, matrices

#include "mc/engine/concepts.hpp"                // Model, Payoff, Sampler
#include "mc/math/welford.hpp"                   // stable accumulators

namespace mc {

// whenever we write ControlFn, it means a std::function that returns a double when given a path (the span<const double>) (the different payoff functions)
// this enables us to store a list of different payoff functions by doing std::vector<ControlFn> controls = { GeometricAsianCall(K), WeirdCall(K) };
// because we cant hold these diff functions in a regular vector, unless we do what we did
// ControlFn is my nickname for "a box holding any path → double function"
using ControlFn = std::function<double(std::span<const double>)>;
//We use it for the controls, rather than making each control a template parameter, because we may pass several controls 
// of different types in one vector, and a template parameter locks you to a single type. Calling through the box costs
//  one extra pointer hop, but that's a couple of nanoseconds against the hundreds the control spends looping over the path, 
// so it's negligible; and control variates cut the path count by tens of times anyway, which dwarfs it
// The target payoff stays templated because it's the hot path; the controls take the box for flexibility at no real cost.







// Solve the small dense system A x = c by Gaussian elimination with partial
// pivoting. A is K-by-K (K = number of controls, typically 1-3), passed by value
// because we overwrite it. This is the beta = Cov(X,X)^{-1} Cov(X,Y) step.
inline std::vector<double> cv_solve_linear(std::vector<std::vector<double>> A,
                                           std::vector<double> c) {
    const std::size_t K = c.size();                                // system size
    for (std::size_t col = 0; col < K; ++col) {                    // forward elimination, column by column
        std::size_t piv = col;                                     // find the largest pivot in this column...
        for (std::size_t r = col + 1; r < K; ++r)                  // ...scan rows below
            if (std::abs(A[r][col]) > std::abs(A[piv][col])) piv = r;  // track the biggest magnitude
        std::swap(A[col], A[piv]);                                 // swap rows for numerical stability
        std::swap(c[col], c[piv]);                                 // keep the RHS in sync
        const double diag = A[col][col];                           // the pivot value
        for (std::size_t r = col + 1; r < K; ++r) {                // eliminate entries below the pivot
            const double f = A[r][col] / diag;                     // multiplier for this row
            for (std::size_t cc = col; cc < K; ++cc)               // subtract f * pivot-row from row r
                A[r][cc] -= f * A[col][cc];
            c[r] -= f * c[col];                                    // apply to the RHS too
        }
    }
    std::vector<double> x(K, 0.0);                                 // solution vector
    for (std::size_t i = K; i-- > 0; ) {                          // back-substitution; the "i-- > 0" idiom...
        double s = c[i];                                           // ...loops i = K-1 down to 0 safely for UNSIGNED
        for (std::size_t cc = i + 1; cc < K; ++cc) s -= A[i][cc] * x[cc];  // subtract known terms
        x[i] = s / A[i][i];                                        // solve for x[i]
    }
    return x;                                                      // the beta vector
}







// Control-variate engine. Prices a target payoff, using one or more controls with
// KNOWN discounted expectations to cut variance. Optionally antithetic.

// NOTE: the Z / -Z pairing here duplicates AntitheticEngine's logic. Kept
// separate on purpose: the two average different quantities (one payoff there,
// the target plus every control here), the pairing is ~5 fixed lines that will
// never change, and factoring it into a shared higher-order helper isn't worth
// the added complexity. Deliberate, not an oversight.



template <Model M, Payoff P, Sampler S>
class ControlVariateEngine {
public:
    // known_means[k] = the analytic discounted price of control k (i.e. E[e^{-rT} control_k]).
    ControlVariateEngine(M model, P payoff, S sampler,
                         std::vector<ControlFn> controls,
                         std::vector<double> known_means,
                         bool antithetic = false)
        : model_(std::move(model)),
          payoff_(std::move(payoff)),
          sampler_(std::move(sampler)),
          controls_(std::move(controls)),
          known_means_(std::move(known_means)),
          antithetic_(antithetic) {}

    struct Result {
        double price;                                              // control-variate-adjusted price
        double std_error;                                          // its (reduced) standard error
        std::size_t n_main;                                        // main-run sample count
        double wall_clock_s;                                       // total seconds (pilot + main)
        std::vector<double> betas;                                 // the estimated regression coefficients
        double plain_price;                                        // unadjusted price (control variates off)
        double plain_std_error;                                    // SE of the UNADJUSTED estimator (for comparison)
        double variance_ratio;                                     // var(adjusted)/var(plain) ~ 1 - R^2
    };

    // Pilot estimates beta on independent draws; main run prices with beta frozen.
    Result run(std::size_t n_pilot, std::size_t n_main) {


        const std::size_t m = model_.n_steps();                    // monitoring dates
        const std::size_t K = controls_.size();                    // number of controls
        const double discount = std::exp(-model_.rate() * model_.maturity());  // e^{-rT}

        std::vector<double> normals(sampler_.dimension());         // Z buffer (allocated once)
        std::vector<double> neg(sampler_.dimension());             // -Z buffer
        std::vector<double> path(m);                               // path buffer
        std::vector<double> x(K);                                  // one sample's control values // holds the discounted control payoffs

        // Lambda function to fill x in place with the controls' payoffs
        //and return the target's payoff y. Handles antithetic for target and controls
        // Defined once, used in both the pilot and the main loop.
        auto draw_sample = [&](std::vector<double>& xout) -> double {
            sampler_.next_normals(normals);                        // draw Z
            model_.simulate(normals, path);                        // path from Z
            double y = discount * payoff_(path);                   // discounted target payoff
            for (std::size_t k = 0; k < K; ++k)                    // and each control...
                xout[k] = discount * controls_[k](path);           // ...discounted, on the same path
            if (antithetic_) {                                     // composition: also do -Z
                for (std::size_t j = 0; j < neg.size(); ++j)       // build -Z
                    neg[j] = -normals[j];
                model_.simulate(neg, path);                        // path from -Z
                y = 0.5 * (y + discount * payoff_(path));          // average target over the pair
                for (std::size_t k = 0; k < K; ++k)                // average each control over the pair
                    xout[k] = 0.5 * (xout[k] + discount * controls_[k](path));
            }
            return y;                                              // the (possibly paired) target value
        };
        // on lambda syntax:
        // auto: the type of draw_sample. a lambda's type is unspellable, all lambdas are auto. 
        // auto works for any variable — auto n = 5; deduces int — but for lambdas it's mandatory, not just convenient.
        // draw_sample - the name we give it 
        // [&] — the capture list. "capture everything I reference by reference." So when the lambda writes to
        // normals, path, neg, sampler_, it touches the actual outer variables, not copies. That's exactly what we want: 
        // the lambda reuses the buffers allocated once in run(), and its writes to the RNG state persist.

        // [] — No access to outside variables; only its arguments. If it references one, compile error.

        // [&] — Accesses the variables captured at creation by reference, so it can read and modify them in place, and it sees changes made after the lambda was created (since it's a reference to the live variable).

        // [=] copies each captured variable into the lambda at creation.  It can't affect the originals and they're frozen at creation time. Note that the lambda's own copy is read-only by default. 



        // (std::vector<double>& xout) — the parameters, same as any function. . One parameter, xout, a std::vector<double> passed by reference (the &).
        // -> double — the return type, written after the parameters (lambdas put it here rather than in front)


        const auto t0 = std::chrono::steady_clock::now();          // start timing (pilot + main)

        // ---------- PILOT: estimate beta by regressing Y on the controls ----------

        // PART  1: GET COVARIANCE MATRIXES (controls/controls and control/target)
        std::vector<double> beta(K, 0.0);                          // defaults to 0 (=> plain) if no controls
        if (K > 0 && n_pilot >= 2) {                               // need controls and >= 2 points
            
            // Covariances from the running sums via the identity
            //   sum_i (a_i - abar)(b_i - bbar) = sum_i a_i b_i - (sum_i a_i)(sum_i b_i)/n.
            // The left side needs the means first, i.e. a SECOND pass over the data; the
            // right side is built entirely from one-pass running sums. We deliberately skip
            // Welford here: beta is only a nuisance parameter (the price is unbiased for ANY
            // beta), so a little cancellation in beta costs at most a hair of variance
            // reduction, never accuracy. The price and its SE come from a stable Welford below.
            // A Welford-style covariance recurrence would avoid this cancellation entirely,
            // but it's extra state and code for no practical gain: beta is a nuisance parameter.            
            
            double sy = 0.0;                                       // sum of y
            std::vector<double> sx(K, 0.0);                        // sum of each x_k
            std::vector<double> sxy(K, 0.0);                       // sum of x_k * y
            std::vector<std::vector<double>> sxx(K, std::vector<double>(K, 0.0));  // sum of x_k * x_l

            for (std::size_t i = 0; i < n_pilot; ++i) {            // pilot loop (independent draws)
                const double y = draw_sample(x);                   // one sample (this modified x - the control values)
                sy += y;                                           // accumulate for covariances
                for (std::size_t k = 0; k < K; ++k) {
                    sx[k]  += x[k];
                    sxy[k] += x[k] * y;
                    for (std::size_t l = 0; l < K; ++l) sxx[k][l] += x[k] * x[l];
                }
            }
            const double n = static_cast<double>(n_pilot);        // sample count as double
            std::vector<std::vector<double>> covXX(K, std::vector<double>(K));  // init Cov matrix of controls
            std::vector<double> covXY(K);                         // init Cov of controls with target
            for (std::size_t k = 0; k < K; ++k) {                 // build the covariances (naive formula is
                covXY[k] = (sxy[k] - (sx[k] * sy) / n) / (n - 1.0); // fine here: beta is only a nuisance param;
                for (std::size_t l = 0; l < K; ++l)               // the PRICE comes from a stable Welford below)
                    covXX[k][l] = (sxx[k][l] - sx[k] * sx[l] / n) / (n - 1.0);
            }
            // PART 2: SOLVE FOR BETA 
            beta = cv_solve_linear(covXX, covXY);                 // beta = covXX^{-1} covXY
        }

        // PART 3: PRICE TARGET WITH CONTROL VARIATES USING FROZEN BETA
        // ---------- MAIN: price with beta frozen, on FRESH draws ----------
        Welford adjusted;                                          // accumulates the CV-adjusted value
        Welford plain;                                             // accumulates the raw target (for the ratio)
        for (std::size_t i = 0; i < n_main; ++i) {                 // main loop
            const double y = draw_sample(x);                       // one sample (independent of the pilot)
            double adj = y;                                        // start from the raw value (allocates a fresh double in memory)
            for (std::size_t k = 0; k < K; ++k)                   // subtract each control's known error
                adj -= beta[k] * (x[k] - known_means_[k]);         // Y - sum beta_k (X_k - E[X_k])
            adjusted.add(adj);                                     // feed the adjusted value
            plain.add(y);                                          // feed the raw value (comparison baseline)
        }

        const auto t1 = std::chrono::steady_clock::now();          // stop timing

        Result r;                                                  // assemble the result
        r.price = adjusted.mean();                                 // adjusted price (unbiased)
        r.std_error = adjusted.std_error();                        // reduced SE
        r.n_main = n_main;
        r.wall_clock_s = std::chrono::duration<double>(t1 - t0).count();
        r.betas = beta;                                            // report the fitted coefficients
        r.plain_price = plain.mean();                              // the raw estimator's price
        r.plain_std_error = plain.std_error();                     // SE without variance reduction
        r.variance_ratio = adjusted.variance() / plain.variance(); // realised ratio ~ 1 - R^2
        return r;
    }

private:
    M model_;
    P payoff_;
    S sampler_;
    std::vector<ControlFn> controls_;                             // the control payoffs
    std::vector<double> known_means_;                             // their known discounted expectations
    bool antithetic_;                                             // compose with antithetic sampling?
};

}  // namespace mc