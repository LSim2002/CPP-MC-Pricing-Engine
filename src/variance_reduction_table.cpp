#include <chrono>       // (engines time themselves; included for completeness)
#include <cmath>        // std::sqrt
#include <cstddef>      // std::size_t
#include <filesystem>   // create results/ directory
#include <fstream>      // std::ofstream, the CSV
#include <iomanip>      // std::setw, std::setprecision, std::fixed
#include <iostream>     // std::cout console table
#include <string>       // std::string config names
#include <vector>       // control lists

#include "mc/analytic/geometric_asian.hpp"     // known mean of the control
#include "mc/engine/antithetic.hpp"            // AntitheticEngine
#include "mc/engine/control_variate.hpp"       // ControlVariateEngine, ControlFn
#include "mc/engine/mc_engine.hpp"             // plain MCEngine
#include "mc/models/gbm.hpp"                   // GBM
#include "mc/payoffs/asian.hpp"                // ArithmeticAsianCall, GeometricAsianCall
#include "mc/rng/pseudo_random.hpp"            // PseudoRandom

int main() {
    const double S0 = 100.0;                              // spot
    const double K = 100.0;                               // strike
    const double r = 0.05;                                // rate
    const double vol = 0.30;                              // volatility
    const double T = 1.0;                                 // maturity
    const std::size_t m = 50;                             // monitoring dates (path is path-dependent)

    // The control's KNOWN discounted mean: the geometric Asian's closed-form price.
    const mc::GeometricAsianParams gp{.spot = S0, .strike = K, .rate = r,
                                      .vol = vol, .maturity = T, .n_steps = m};
    const double geo_price = mc::geometric_asian_call_price(gp);   // analytic control mean

    std::vector<mc::ControlFn> controls = { mc::GeometricAsianCall(K) };  // one control
    std::vector<double> means = { geo_price };                    // its known discounted mean

    const std::size_t budget = 1u << 20;                  // ~1M base paths per config (tweak for tighter numbers)

    std::filesystem::create_directories("results");       // ensure results/ exists

    std::ofstream out("results/variance_reduction.csv");  // open the CSV
    out << std::setprecision(10);                         // enough digits for prices and ratios
    out << "payoff,config,n_paths,price,std_error,wall_clock_s,efficiency_ratio\n";  // header

    double se_ref = 0.0;                                  // plain std_error, the efficiency baseline
    double t_ref = 0.0;                                   // plain wall-clock, the efficiency baseline

    // Console table header.
    std::cout << std::left << std::setw(28) << "config"   // left-justified 28-wide name column
              << std::right << std::setw(12) << "n_paths"  // right-justified numeric columns
              << std::setw(12) << "price"
              << std::setw(13) << "std_error"
              << std::setw(11) << "time_s"
              << std::setw(12) << "efficiency" << '\n';

    // Helper: write one CSV row and one console row, computing efficiency vs plain.
    // Captures se_ref/t_ref/out by reference. '[&]' = capture everything by reference.
    auto emit = [&](const std::string& cfg, std::size_t n_paths, double price, double se, double t) {
        const double eff = (se_ref * se_ref * t_ref) / (se * se * t);  // (SE^2 t)_plain / (SE^2 t)_config
        out << "arithmetic_asian," << cfg << ',' << n_paths << ','      // CSV row
            << price << ',' << se << ',' << t << ',' << eff << '\n';
        std::cout << std::left << std::setw(28) << cfg                  // console row: name
                  << std::right << std::fixed
                  << std::setw(12) << n_paths                           // paths
                  << std::setprecision(5) << std::setw(12) << price     // price
                  << std::setw(13) << se                                // std error
                  << std::setprecision(3) << std::setw(11) << t         // seconds
                  << std::setprecision(2) << std::setw(11) << eff << "x" << '\n';  // efficiency
    };

    // ---- PLAIN: the baseline. Efficiency is 1.0 by construction. ----
    {
        auto e = mc::make_engine(mc::GBM(S0, r, vol, T, m),            // GBM model
                                 mc::ArithmeticAsianCall(K),           // target payoff
                                 mc::PseudoRandom(m, 100));            // sampler, seed 100
        const auto res = e.run(budget);                                // run `budget` paths
        se_ref = res.std_error;                                        // record the baseline SE...
        t_ref = res.wall_clock_s;                                      // ...and baseline time
        emit("plain", res.n_paths, res.price, res.std_error, res.wall_clock_s);
    }

    // ---- ANTITHETIC: budget/2 pairs = budget paths. ----
    {
        auto e = mc::make_antithetic_engine(mc::GBM(S0, r, vol, T, m),
                                            mc::ArithmeticAsianCall(K),
                                            mc::PseudoRandom(m, 200));
        const auto res = e.run(budget / 2);                            // budget/2 pairs
        emit("antithetic", 2 * res.n_pairs, res.price, res.std_error, res.wall_clock_s);
    }

    // ---- CONTROL VARIATE: small pilot + main, totalling ~budget paths. ----
    {
        const std::size_t pilot = budget / 16;                         // pilot: estimate beta
        const std::size_t main = budget - pilot;                       // main: price with beta frozen
        mc::ControlVariateEngine cv(mc::GBM(S0, r, vol, T, m),
                                    mc::ArithmeticAsianCall(K),
                                    mc::PseudoRandom(m, 300),
                                    controls, means, /*antithetic=*/false);
        const auto res = cv.run(pilot, main);
        emit("control_variate", pilot + main, res.price, res.std_error, res.wall_clock_s);
        std::cout << "    beta=" << res.betas[0]                        // report the fitted coefficient
                  << "  variance_ratio=" << res.variance_ratio << '\n'; // and the deterministic ratio
    }

    // ---- COMPOSED: antithetic + control variate.s Each sample is a pair. ----
    {
        const std::size_t pilot = budget / 32;                         // in PAIRS now (each = 2 paths)
        const std::size_t main = budget / 2 - pilot;                   // so total paths ~ budget
        mc::ControlVariateEngine cv(mc::GBM(S0, r, vol, T, m),
                                    mc::ArithmeticAsianCall(K),
                                    mc::PseudoRandom(m, 400),
                                    controls, means, /*antithetic=*/true);
        const auto res = cv.run(pilot, main);
        emit("antithetic+control_variate", 2 * (pilot + main),
             res.price, res.std_error, res.wall_clock_s);
        std::cout << "    beta=" << res.betas[0]
                  << "  variance_ratio=" << res.variance_ratio << '\n';
    }

    std::cout << "\nwrote results/variance_reduction.csv\n";            // done
    return 0;                                                          // success
}