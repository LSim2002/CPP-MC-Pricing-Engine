#include <cmath>        // std::sqrt, std::exp
#include <cstddef>      // std::size_t
#include <filesystem>   // create results/
#include <fstream>      // CSV output
#include <iomanip>      // std::setprecision
#include <iostream>     // console progress
#include <string>       // file paths
#include <vector>       // buffers

#include "mc/analytic/geometric_asian.hpp"       // exact truth for the geometric Asian
#include "mc/math/welford.hpp"                   // stable averaging
#include "mc/models/gbm.hpp"                     // GBM
#include "mc/paths/sequential.hpp"               // sequential construction (doesnt do anything really, just used to compare with brownian bridge)
#include "mc/paths/brownian_bridge.hpp"          // bridge construction
#include "mc/payoffs/asian.hpp"                  // GeometricAsianCall
#include "mc/rng/digital_shift.hpp"              // DigitalShiftedSobol
#include "mc/rng/pseudo_random.hpp"              // PseudoRandom (MC baseline)
#include "mc/rng/sobol.hpp"                      // Sobol

const std::string DIR_FILE = "data/joe_kuo_directions.txt";          // where you saved the Joe-Kuo table

// ---------------------------------------------------------------------------
// Three explicit RMSE functions, one per configuration. They share the same
// shape (R replications, each averaging N points, squared error vs the known
// truth) but are written out in full so each reads top to bottom with no
// indirection. A little copy-paste, bought for a lot of legibility.
// ---------------------------------------------------------------------------

// Design note: these RMSE functions are deliberately NOT templated. The reusable,
// templated component is MCEngine (and other engines) (see include/mc/engine/); it is generic because
// it must price any payoff/model/sampler in its hot loop. These functions are the
// opposite case: throwaway experiment drivers that price exactly one payoff a few
// dozen times to produce a CSV. Templating them would add complexity with no
// genericity to justify it. Note also that Sobol pricing can't reuse MCEngine's
// Welford-based standard error (a deterministic sequence has no valid SE), so the
// randomized-QMC loop is written out here by hand.

// Experiment 1: Sobol has an advantage over plain MC. Seen in sequential sobol vs plain MC. 
// even a naive construction lets Sobol's low discrepancy do some work. 
// Furthermore, the gap between bridge sobol and sequential sobol shows that Bridge beats sequential (front-loading variance into Sobol's good early dimensions)

// Experiment 2: the bridge concentrates the path's variance in the first few dimensions, which are exactly Sobol's best-equidistributed ones, 
// so its advantage over sequential grows with the number of monitoring dates m.



// Plain Monte Carlo: iid normals, sequential path (implicit in GBM).
double rmse_mc(const mc::GBM& gbm, const mc::GeometricAsianCall& payoff,
               std::size_t N, std::size_t R, double truth) {
    const std::size_t m = gbm.n_steps();                             // path length
    const double disc = std::exp(-gbm.rate() * gbm.maturity());      // discount factor
    std::vector<double> z(m), path(m);                              // reused buffers
    double sq = 0.0;                                                // sum of squared errors

    for (std::size_t rep = 0; rep < R; ++rep) {                    // R independent replications
        mc::PseudoRandom pr(m, 7919 * (rep + 1));                  // fresh random stream per rep
        mc::Welford acc;                                          // averages this rep's N points
        for (std::size_t i = 0; i < N; ++i) {                     // N Monte Carlo points
            pr.next_normals(z);                                   // draw iid normals
            gbm.simulate(z, path);                                // sequential path
            acc.add(disc * payoff(path));                         // accumulate discounted payoff
        }
        const double e = acc.mean();                             // this rep's estimate
        sq += (e - truth) * (e - truth);                         // its squared error vs truth
    }
    return std::sqrt(sq / static_cast<double>(R));                // root-mean-square error
}




// Sobol + sequential path. Uses SequentialConstruction explicitly, mirroring the
// bridge version below. Sequential is a no-op transform (eff = raw), but routing
// through it makes the two configs structurally identical and the ablation honest.
double rmse_sobol_sequential(const mc::GBM& gbm, const mc::GeometricAsianCall& payoff,
                             std::size_t N, std::size_t R, double truth,
                             std::uint64_t seed_base) {
    const std::size_t m = gbm.n_steps();
    const double disc = std::exp(-gbm.rate() * gbm.maturity());
    mc::Sobol sobol(m, DIR_FILE);                                  // Sobol of dimension m
    mc::DigitalShiftedSobol dss(std::move(sobol));                 // wrap for randomized QMC
    mc::SequentialConstruction seq;                               // sequential construction (raw -> eff, a copy)
    std::vector<double> raw(m), eff(m), path(m);                  // raw -> eff -> path
    double sq = 0.0;

    for (std::size_t rep = 0; rep < R; ++rep) {                   // R independent digital shifts
        dss.randomize(seed_base + rep);                          // fresh shift + rewind sequence
        mc::Welford acc;
        for (std::size_t i = 0; i < N; ++i) {                    // N Sobol points
            dss.next_normals(raw);                               // shifted Sobol normals
            seq.build(raw, eff);                                 // sequential construction (eff = raw)
            gbm.simulate(eff, path);                             // effective normals -> path
            acc.add(disc * payoff(path));
        }
        const double e = acc.mean();
        sq += (e - truth) * (e - truth);
    }
    return std::sqrt(sq / static_cast<double>(R));
}







// Sobol + Brownian bridge. Bridge remixes the raw normals into effective normals
// before GBM cumulative-sums them into a path.
double rmse_sobol_bridge(const mc::GBM& gbm, const mc::GeometricAsianCall& payoff,
                         std::size_t N, std::size_t R, double truth,
                         std::uint64_t seed_base) {
    const std::size_t m = gbm.n_steps();
    const double disc = std::exp(-gbm.rate() * gbm.maturity());
    mc::Sobol sobol(m, DIR_FILE);
    mc::DigitalShiftedSobol dss(std::move(sobol));
    mc::BrownianBridge bridge(m);                                  // bridge construction for m steps
    std::vector<double> raw(m), eff(m), path(m);                  // raw -> eff -> path
    double sq = 0.0;

    for (std::size_t rep = 0; rep < R; ++rep) {
        dss.randomize(seed_base + rep);
        mc::Welford acc;
        for (std::size_t i = 0; i < N; ++i) {
            dss.next_normals(raw);                               // raw Sobol normals
            bridge.build(raw, eff);                             // remix into bridge increments
            gbm.simulate(eff, path);                            // cumulative-sum into a path
            acc.add(disc * payoff(path));
        }
        const double e = acc.mean();
        sq += (e - truth) * (e - truth);
    }
    return std::sqrt(sq / static_cast<double>(R));
}

int main() {
    const double S0 = 100.0, K = 100.0, r = 0.05, vol = 0.30, T = 1.0;  // market + option
    const std::size_t R = 32;                                        // RQMC randomizations / MC replications - were digital shifting 32 times

    std::filesystem::create_directories("results");                  // ensure output dir exists

    // ---------------- Experiment 1: convergence (RMSE vs N) ----------------
    {
        const std::size_t m = 64;                                    // fixed number of monitoring dates
        const mc::GBM gbm(S0, r, vol, T, m);                          // the model
        const mc::GeometricAsianCall payoff(K);                      // payoff with a KNOWN price
        const mc::GeometricAsianParams gp{.spot = S0, .strike = K, .rate = r,
                                          .vol = vol, .maturity = T, .n_steps = m};
        const double truth = mc::geometric_asian_call_price(gp);     // exact reference

        std::ofstream out("results/qmc_convergence.csv");            // open CSV
        out << std::setprecision(12) << "config,n_paths,rmse\n";     // header

        for (int k = 8; k <= 18; ++k) {                              // sweep number of paths N = 2^k
            const std::size_t N = std::size_t(1) << k;
            const double e_mc = rmse_mc(gbm, payoff, N, R, truth);
            const double e_ss = rmse_sobol_sequential(gbm, payoff, N, R, truth, 101);
            const double e_sb = rmse_sobol_bridge(gbm, payoff, N, R, truth, 202);

            out << "mc," << N << ',' << e_mc << '\n';                // write three rows
            out << "sobol_sequential," << N << ',' << e_ss << '\n';
            out << "sobol_bridge," << N << ',' << e_sb << '\n';
            std::cout << "N=" << N << "  mc=" << e_mc
                      << "  sobol_seq=" << e_ss << "  sobol_bridge=" << e_sb << '\n';
        }
        std::cout << "wrote results/qmc_convergence.csv\n";
    }

    // ---------------- Experiment 2: ablation (RMSE vs m) ----------------
    {
        const std::size_t N = std::size_t(1) << 14;                  // fixed sample budget
        std::ofstream out("results/effective_dimension.csv");        // open CSV
        out << std::setprecision(12) << "config,n_steps,rmse\n";     // header

        for (std::size_t m : {8u, 16u, 32u, 64u, 128u, 256u}) {      // sweep the number of dates
            const mc::GBM gbm(S0, r, vol, T, m);                     // model at this m
            const mc::GeometricAsianCall payoff(K);                 // payoff
            const mc::GeometricAsianParams gp{.spot = S0, .strike = K, .rate = r,
                                              .vol = vol, .maturity = T, .n_steps = m};
            const double truth = mc::geometric_asian_call_price(gp); // exact price at this m

            const double e_ss = rmse_sobol_sequential(gbm, payoff, N, R, truth, 303);
            const double e_sb = rmse_sobol_bridge(gbm, payoff, N, R, truth, 404);

            out << "sobol_sequential," << m << ',' << e_ss << '\n';
            out << "sobol_bridge," << m << ',' << e_sb << '\n';
            std::cout << "m=" << m << "  sobol_seq=" << e_ss
                      << "  sobol_bridge=" << e_sb << '\n';
        }
        std::cout << "wrote results/effective_dimension.csv\n";
    }

    return 0;
}