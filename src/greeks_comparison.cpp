#include <chrono>       // timing
#include <cmath>        // std::exp, std::log, std::sqrt
#include <cstddef>      // std::size_t
#include <cstdint>      // std::uint64_t
#include <filesystem>   // create results/
#include <fstream>      // CSV
#include <iomanip>      // setprecision
#include <iostream>     // console
#include <span>         // std::span
#include <string>       // labels
#include <vector>       // buffers

#include "mc/analytic/black_scholes.hpp"         // closed-form deltas
#include "mc/analytic/geometric_asian.hpp"       // geo asian log-mean/var for its delta
#include "mc/greeks/bump_revalue.hpp"            // bump estimators + GreekResult
#include "mc/greeks/likelihood_ratio.hpp"        // LR estimators
#include "mc/greeks/pathwise.hpp"                // pathwise estimators
#include "mc/math/welford.hpp"                   // accumulation
#include "mc/models/gbm.hpp"                     // GBM
#include "mc/payoffs/asian.hpp"                  // GeometricAsianCall
#include "mc/payoffs/european.hpp"               // EuropeanCall, DigitalCall
#include "mc/rng/pseudo_random.hpp"              // sampler

// Run a per-path Greek estimator (pathwise or LR) over N paths -> {value, se, time}.
template <class Est> // template over the estimator (pathwise or lr)
mc::GreekResult run_greek(double S0, double r, double vol, double T, std::size_t m,
                          Est est, std::uint64_t seed, std::size_t N) {
    const mc::GBM gbm(S0, r, vol, T, m);                        // model
    mc::PseudoRandom sampler(m, seed);                         // sampler
    std::vector<double> z(m), path(m);                        // buffers
    const double disc = std::exp(-r * T);                     // discount
    mc::Welford acc;                                          // accumulator
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < N; ++i) {                    // one path per iteration
        sampler.next_normals(z);                             // draw normals
        gbm.simulate(z, path);                               // build the path
        acc.add(disc * est(path));                           // discounted per-path Greek
    }
    const auto t1 = std::chrono::steady_clock::now();
    return {acc.mean(), acc.std_error(),
            std::chrono::duration<double>(t1 - t0).count()};
}

int main() {
    const double S0 = 100.0, r = 0.05, vol = 0.20, T = 1.0;    // market
    const double K = 100.0;                                   // strike
    const std::size_t N = 1u << 20;                           // paths for the table

    std::filesystem::create_directories("results");          // output dir

    // ---------------- Table 1: estimator comparison ----------------
    {
        std::ofstream out("results/greeks.csv");
        out << std::setprecision(10);
        out << "payoff,estimator,delta,std_error,bias_vs_closed,wall_clock_s\n";

        // Write four estimator rows for one payoff, given its pathwise functor,
        // the payoff functor (for bump + LR), and the closed-form delta.

        //pw and lr are both passed in because the correct estimator is payoff-specific — terminal-score LR for terminal payoffs, 
        //first-step LR for path-dependent ones, and pathwise has no generic auto-derivative.
        auto write_delta_rows = [&](const std::string& name, auto payoff, auto pw, auto lr_est, double closed, std::size_t m) {  // name=CSV label; payoff=option functor; pw=pathwise-delta functor; closed=closed-form delta
            const auto b_crn = mc::bump_delta_crn(S0, r, vol, T, m, payoff, 1e-2, 11, N);   // b_crn = bump delta WITH common random numbers (h=0.01, seed 11)
            const auto b_no  = mc::bump_delta_nocrn(S0, r, vol, T, m, payoff, 1e-2, 21, 31, N);  // b_no = bump delta WITHOUT CRN (independent seeds 21/31; the noisy one)
            const auto pathw     = run_greek(S0, r, vol, T, m, pw, 41, N);   // p = pathwise delta result (value, SE, time), seed 41
            const auto lr = run_greek(S0, r, vol, T, m, lr_est, 51, N);               // l = likelihood-ratio delta result...


            auto row = [&](const std::string& est, const mc::GreekResult& g) {   // row = helper writing one CSV line; est=estimator label, g=its result
                out << name << ',' << est << ',' << g.value << ',' << g.std_error   // payoff, estimator, delta value, standard error
                    << ',' << (g.value - closed) << ',' << g.wall_clock_s << '\n';  // ...bias (value minus closed form), and wall-clock time
            };
            row("bump_crn_central", b_crn);       // write the CRN-bump row
            row("bump_nocrn_central", b_no);      // write the no-CRN-bump row
            row("pathwise", pathw);                   // write the pathwise row
            row("likelihood_ratio", lr);           // write the LR row
            std::cout << name << ": closed=" << closed        // console summary: the analytic delta...
                    << "  pathwise=" << pathw.value << "  lr=" << lr.value << '\n';  // ...next to the pathwise and LR estimates (the eyeball check)
        };




        // European call: closed-form delta is Phi(d1).
        const mc::BSParams bp{.spot = S0, .strike = K, .rate = r, .vol = vol, .maturity = T};
        write_delta_rows("european_call", mc::EuropeanCall(K),
                  mc::PathwiseDeltaEuropeanCall(K, S0), 
                  mc::LRDeltaTerminal<mc::EuropeanCall>(mc::EuropeanCall(K), S0, r, vol, T),
                  mc::bs_call_delta(bp), 1);


        // Digital: closed-form delta is nonzero, but pathwise will return 0 (the failure).
        write_delta_rows("digital_call", mc::DigitalCall(K),
                  mc::PathwiseDeltaDigital(), 
                  mc::LRDeltaTerminal<mc::DigitalCall>(mc::DigitalCall(K), S0, r, vol, T),
                  mc::bs_digital_delta(bp), 1);



        // Geometric Asian: closed-form delta = disc * E[G] * N(d1) / S0.
        const std::size_t m_asian = 50;
        const mc::GeometricAsianParams gp{.spot = S0, .strike = K, .rate = r,
                                          .vol = vol, .maturity = T, .n_steps = m_asian};


        write_delta_rows("geometric_asian", mc::GeometricAsianCall(K),
                mc::PathwiseDeltaGeometricAsian(K, S0), 
                mc::LRDeltaFirstStep<mc::GeometricAsianCall>(mc::GeometricAsianCall(K), S0, r, vol, T),
                mc::geometric_asian_call_delta(gp), m_asian);
        

        std::cout << "wrote results/greeks.csv\n";
    }








    // ---------------- Plot 1: bump SE versus h ----------------
    {
        std::ofstream out("results/bump_h_sweep.csv");
        out << std::setprecision(10);
        out << "payoff,mode,h,delta,std_error\n";
        const std::size_t Nh = 1u << 18;                       // fixed budget while h varies
        for (double h : {1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5}) {
            // Smooth payoff: CRN stays flat, no-CRN blows up like 1/h.
            const auto e_crn = mc::bump_delta_crn(S0, r, vol, T, 1, mc::EuropeanCall(K), h, 101, Nh);
            const auto e_no  = mc::bump_delta_nocrn(S0, r, vol, T, 1, mc::EuropeanCall(K), h, 201, 301, Nh);
            out << "european_call,crn," << h << ',' << e_crn.value << ',' << e_crn.std_error << '\n';
            out << "european_call,nocrn," << h << ',' << e_no.value << ',' << e_no.std_error << '\n';
            // Digital: even CRN blows up (like 1/sqrt(h)); no-CRN worse.
            const auto d_crn = mc::bump_delta_crn(S0, r, vol, T, 1, mc::DigitalCall(K), h, 401, Nh);
            const auto d_no  = mc::bump_delta_nocrn(S0, r, vol, T, 1, mc::DigitalCall(K), h, 501, 601, Nh);
            out << "digital_call,crn," << h << ',' << d_crn.value << ',' << d_crn.std_error << '\n';
            out << "digital_call,nocrn," << h << ',' << d_no.value << ',' << d_no.std_error << '\n';
        }
        std::cout << "wrote results/bump_h_sweep.csv\n";
    }












    // ---------------- Plot 2: LR SE versus number of steps m ----------------
    {
        std::ofstream out("results/lr_steps.csv");
        out << std::setprecision(10);
        out << "variant,n_steps,delta,std_error\n";
        const std::size_t Nm = 1u << 18;                       // fixed budget while m varies
        for (std::size_t m : {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u}) {
            const auto term = run_greek(S0, r, vol, T, m,
                                mc::LRDeltaTerminal<mc::EuropeanCall>(mc::EuropeanCall(K), S0, r, vol, T),
                                700, Nm);
            const auto first = run_greek(S0, r, vol, T, m,
                                mc::LRDeltaFirstStep<mc::EuropeanCall>(mc::EuropeanCall(K), S0, r, vol, T),
                                800, Nm);
            out << "terminal," << m << ',' << term.value << ',' << term.std_error << '\n';
            out << "first_step," << m << ',' << first.value << ',' << first.std_error << '\n';
        }
        std::cout << "wrote results/lr_steps.csv\n";
    }

    return 0;
}