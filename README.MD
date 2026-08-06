# Monte Carlo Pricing Engine (C++)

A templated, single-threaded Monte Carlo engine for pricing options under geometric Brownian motion, written from scratch in modern C++20. The sampler, model, path construction, and payoff are independent compile-time components, so variance-reduction techniques and Greek estimators can be swapped and measured against each other rather than asserted. Every numerical component is validated against a closed-form benchmark, and every price and every Greek is reported with a standard error.

The engine prices vanilla, Asian, barrier, and basket options, and computes Greeks four different ways. Rather than list features, the results below each isolate one claim and measure it against a known answer.

**What's here**
* **Convergence**. Plain Monte Carlo recovers the theoretical `-1/2` error rate, and the reported standard error is shown to track the true error, not just shrink.
* **Variance reduction**. Antithetic variates and a geometric-Asian control variate, measured at fixed compute. The control variate cuts variance by ~560x.
* **Quasi-Monte Carlo**. Sobol sequences with randomized digital shifts, and Brownian-bridge path construction that improves the convergence rate itself by keeping the effective dimension low.
* **Barrier discretisation bias**. The `O(m^{-1/2})` bias of discrete monitoring, removed by a Brownian-bridge correction and approximated by the Broadie-Glasserman-Kou shift, both validated against the Reiner-Rubinstein formula.
* **Greeks**. Delta by pathwise, likelihood-ratio, and bump-and-revalue estimators, benchmarked against closed-form deltas, including the cases where each one breaks.

Each section states parameters, gives the numbers, and reports fitted slopes or standard errors so the claims are reproducible.

Testing. Every component is covered by unit tests that assert Monte Carlo estimates fall within a few standard errors of a closed-form benchmark, so a test fails if either the price or its error bar is wrong.

For example, unit tests include:
* put-call parity is verified to hold on prices computed from the same paths;
* the geometric-Asian formula is checked to collapse exactly to Black-Scholes when the averaging window is a single date (closed form against closed form, no simulation);  
* the pathwise delta of a digital is asserted to return exactly zero, pinning down the discontinuity failure as a reproducible fact rather than an anecdote.



# Result 1: convergence rate

![Convergence: RMSE vs N, slope -0.5](results/convergence_european.png)

The engine's error should fall as `1/sqrt(N)`, a slope of -0.5 on log-log axes. Measured by running 200 independent replications at each sample size and taking the root-mean-square error against the Black-Scholes price (ATM call, S=K=100, r=5%, sigma=20%, T=1):

| Paths N | RMSE | Mean reported SE |
|--------:|---------:|---------:|
| 1,024 | 0.4591 | 0.4598 |
| 4,096 | 0.2311 | 0.2303 |
| 16,384 | 0.1185 | 0.1148 |
| 65,536 | 0.0559 | 0.0575 |
| 262,144 | 0.0286 | 0.0288 |
| 1,048,576 | 0.01356 | 0.01438 |

Fitted log-log slope: **-0.505**, matching the theoretical -0.5.

The second column is the actual error against the known price; the third is the standard error the engine reports about itself. They agree to within a few percent at every sample size. This is the more important result: it confirms the reported error bars are honest, not just that the price converges. A reported SE that did not track the realised RMSE would signal a variance-estimation bug, which is one of the most common and most silent failures in home-grown Monte Carlo code.


# Result 2: variance reduction at fixed compute

![Efficiency table: variance reduction at fixed compute](results/variance_reduction.png)

Pricing an arithmetic-average Asian call (S=K=100, r=5%, sigma=30%, T=1, 50 monitoring dates), which has no closed form. Each configuration ran the same number of paths. The geometric Asian, which does have a closed form, is the control variate.

| Config | Std error | Variance reduction | Efficiency (fixed compute) |
|---|---:|---:|---:|
| Plain | 0.01196 | 1.0x | 1.0x |
| Antithetic | 0.00897 | 1.8x | 3.2x |
| Control variate | 0.000505 | 561x | 457x |
| Antithetic + control variate | 0.000512 | 546x | 776x |

All four prices agree to within one plain standard error, so the reduction is unbiased.

The control variate carries the result: the two Asians are correlated at rho > 0.999, giving a 561x variance cut and, after charging for the control evaluation and pilot, 457x efficiency. Antithetic is modest (1.8x variance) but cheap, since it reuses one random draw across both mirrored paths. Adding it on top of the control variate does not lower variance further (546x vs 561x); the efficiency gain there is the shared-draw speedup, not statistics (two paths of compute, only one random draw).

Efficiency is (variance x cost) normalized to plain, so it is the honest fixed-compute measure. It is wall-clock based and moves a few percent between runs; the variance reduction column is deterministic.




# Result 3: quasi-Monte Carlo and effective dimension

## Result 3.1: Convergence rate

![QMC convergence: MC vs Sobol sequential vs Sobol bridge](results/qmc_convergence.png)

Sobol quasi-random sequences replace pseudo-random sampling with a deterministic low-discrepancy point set, which can improve the convergence rate itself rather than just the constant. Because a deterministic sequence has no valid error bar, pricing uses randomized QMC: 32 independent digital shifts of the Sobol set, each an unbiased estimator, giving both a point estimate and a standard error. The reference is the geometric Asian, whose exact price is known in closed form.


Root-mean-square error against the exact price, for a geometric Asian with 64 monitoring dates (S=K=100, r=5%, sigma=30%, T=1):

| Paths N | Plain MC | Sobol + sequential | Sobol + bridge |
|--------:|---------:|-------------------:|---------------:|
| 1,024 | 0.3576 | 0.0763 | 0.0241 |
| 8,192 | 0.1151 | 0.0176 | 0.00439 |
| 65,536 | 0.0426 | 0.00596 | 0.000770 |
| 262,144 | 0.0248 | 0.00229 | 0.000281 |

Fitted log-log slopes:

| Method | Slope |
|---|---:|
| Plain MC | -0.50 |
| Sobol + sequential | -0.63 |
| Sobol + bridge | -0.83 |

Plain Monte Carlo recovers the theoretical -0.5. Sobol improves it, and Brownian-bridge path construction improves it substantially further, approaching the near-1/N regime that quasi-Monte Carlo can reach on low-effective-dimension problems. At 262,144 paths the bridge estimator's RMSE is about 88 times smaller than plain Monte Carlo, a variance reduction near four orders of magnitude. Because the rate itself improved, this factor grows with N rather than being a fixed multiplier.

The two Sobol curves use identical sequence code and differ only in how the m normals are mapped onto the Brownian path. Sequential construction spreads the payoff's variance evenly across all m dimensions, wasting Sobol's well-distributed early coordinates; the bridge front-loads that variance into the first few coordinates, where Sobol is strongest.

## Result 3.2:  Effective dimension

![Effective dimension: RMSE vs steps, sequential vs bridge](results/effective_dimension.png)

The same comparison at a fixed budget of 16,384 paths, sweeping the number of monitoring dates:

| Monitoring dates m | Sobol + sequential | Sobol + bridge |
|-------------------:|-------------------:|---------------:|
| 8 | 0.00605 | 0.00317 |
| 32 | 0.01269 | 0.00308 |
| 64 | 0.01448 | 0.00300 |
| 128 | 0.01414 | 0.00301 |
| 256 | 0.01220 | 0.00302 |

The bridge error is essentially flat in m: its accuracy is nearly independent of dimension. Sequential construction degrades as m grows, drifting toward the pseudo-random error level. This is the effective-dimension effect directly: the bridge keeps the problem's effective dimension low regardless of its nominal dimension, so Sobol's advantage survives on long paths where naive construction loses it.

Together with the control-variate efficiency table, these results substantiate the claim of cutting estimator variance by an order of magnitude at fixed compute: the control variate contributes a fixed multiplicative reduction, and Sobol with Brownian-bridge construction contributes an improved convergence rate on top of it.




## Result 3.3: Barrier options and discretisation bias

![Barrier bias: discrete vs bridge-corrected vs closed form](results/barrier_discrete_monitoring_bias.png)

Discretely-monitored knock-out options are biased: checking the barrier only at grid points misses between-grid crossings, so too many paths survive and the price comes out too high. The bias decays as `O(m^{-1/2})` in the number of monitoring dates `m`.

Two corrections are implemented and validated against the Reiner-Rubinstein continuous formula (up-and-out call, S=K=100, B=130, r=5%, σ=20%, T=1; continuous price 3.3329):

| m | Discrete MC | Bridge MC | BGK approx |
|---:|---:|---:|---:|
| 4 | 4.747 | 3.331 | 5.213 |
| 16 | 4.140 | 3.320 | 4.271 |
| 64 | 3.766 | 3.332 | 3.798 |
| 256 | 3.554 | 3.331 | 3.564 |

The **Brownian-bridge correction** weights each path by its probability of surviving every interval; it sits on the continuous price at every `m` (unbiased). The **Broadie-Glasserman-Kou** barrier shift approximates the discrete price analytically and converges to it as `m` grows. The raw discrete bias fits a slope of about `-0.45` on log-log axes, consistent with the theoretical `-1/2`.











# Result 4: Greeks: four estimators, one delta

## Result 4.1: One delta, four estimators

![Greeks comparison across four estimators](results/greeks.png)

Delta (`∂V/∂S₀`) computed four ways and benchmarked against the closed form, for three payoffs. Standard errors from 2^20 paths.

| Payoff | Estimator | Delta | Std error | Bias vs closed form |
|---|---|---:|---:|---:|
| European call (Φ(d₁) = 0.6368) | pathwise | 0.63697 | 0.00056 | +0.00014 |
| | bump, CRN | 0.63665 | 0.00056 | −0.00018 |
| | likelihood ratio | 0.63437 | 0.00142 | −0.00246 |
| | bump, no CRN | −0.09030 | 1.01717 | −0.72713 |
| Digital call (truth 0.01876) | likelihood ratio | 0.018735 | 0.000027 | −0.000027 |
| | bump, CRN | 0.02046 | 0.00096 | +0.00169 |
| | bump, no CRN | 0.00476 | 0.03260 | −0.01400 |
| | pathwise | 0.00000 | 0.00000 | −0.01876 |
| Geometric Asian (truth 0.5814) | pathwise | 0.58205 | 0.00051 | +0.00063 |
| | bump, CRN | 0.58110 | 0.00051 | −0.00032 |
| | likelihood ratio (first-step) | 0.57823 | 0.00347 | −0.00319 |
| | bump, no CRN | −0.05535 | 0.54018 | −0.63678 |


Three results, each a point the choice of estimator is supposed to make.

For the smooth payoffs (European call, geometric Asian), pathwise and bump-with-CRN are effectively tied and both nail the closed form with the tightest error bars. Likelihood ratio is unbiased but noisier, a roughly 3-to-6 times larger standard error, which is the known cost of differentiating the density instead of the payoff (for the geometric Asian the first-step LR form is used rather than the terminal one, since the geometric average depends on the whole path, not just S_T.). Bump without common random numbers is a disaster: the delta estimate is not just noisy but wildly wrong, because at the fixed bump size the two independent legs disagree by far more than the true difference. That single row is the argument for common random numbers.

The digital is where the ordering inverts. Its payoff is a step function, so the pathwise estimator differentiates it, gets zero almost everywhere, and returns exactly 0.00000 with a standard error of exactly zero, confidently and precisely wrong. The likelihood-ratio estimator, which never touches the payoff, is the most accurate of all four here, with a standard error two orders of magnitude below the bump. This is the whole reason likelihood ratio exists, shown in one line: the estimator that is worst on smooth payoffs is the only correct one on a discontinuity.

The lesson is that there is no single best Greek estimator. Pathwise for smooth payoffs, likelihood ratio for discontinuous ones, bump only with common random numbers and only as a benchmark.





## Result 4.2: Why bump-and-revalue needs common random numbers

![Bump delta SE vs h, CRN vs no-CRN](results/bump_h_sweep.png)

Sweeping the bump size `h` and plotting the standard error of the delta on log-log axes makes the failure quantitative. The fitted slopes match the theory exactly.

Without common random numbers, the two repricing legs use independent randomness, so their difference has variance proportional to `1/h²` and the standard error grows like `1/h`. The European-call no-CRN line fits a slope of −1.00 across five orders of magnitude in `h`. Common random numbers remove this entirely. The European-call CRN line is flat, standard error pinned near 0.0011 regardless of `h`, because the shared normals make the two legs move together and the difference stays stable as `h` shrinks.

The digital shows that common random numbers help but cannot rescue a discontinuity. Bumping flips the payoff indicator on an `O(h)` fraction of paths, each contributing an `O(1)` jump, so even with CRN the standard error grows like `1/√h`, a fitted slope of −0.48. The no-CRN digital line is worse still, at −1.00. So CRN is necessary but not sufficient: it fixes the smooth case completely and only softens the discontinuous one, which is exactly why finite differences are a benchmark rather than a production estimator.

The practical reading of the plot: there is no good `h`. Too large and you have discretisation bias; too small and, without CRN, variance explodes. The pathwise and likelihood-ratio estimators sidestep the tradeoff entirely by having no `h` at all.


## Result 4.3: The likelihood-ratio estimator degrades with the time grid

![LR delta SE vs steps: first-step grows, terminal flat](results/lr_steps.png)

Both forms of the likelihood-ratio delta are unbiased, but they scale differently with the number of time steps `m` at fixed sample size. The plot shows standard error against `m` on log-log axes.

The terminal form uses the aggregate terminal return, so it is grid-independent: standard error stays flat near 0.0029 from `m = 1` to `m = 256`, a fitted slope of essentially zero. The first-step form routes the whole sensitivity through the first increment, whose score scales like `√m`; its standard error climbs from 0.0029 to 0.028, a slope of +0.42 against the theoretical +0.5. Refining the grid 256-fold leaves the terminal estimator untouched and inflates the naive one roughly tenfold.

This is the honest cost story behind likelihood ratio. The textbook warning that its variance grows as the time step shrinks holds only for the naive per-step construction; aggregating the score to the terminal return fixes it. Pathwise has bounded variance as the grid refines, and so does a carefully written LR estimator, but a careless one does not. Knowing which you are writing is the difference between a method that scales and one that quietly falls apart on a fine grid.




## Limitations and scope

This is a focused engine, not a production library. What it deliberately does not do:

- **Geometric Brownian motion only.** No local or stochastic volatility (Heston, SABR), no jumps. The exact GBM stepper is what gives the clean, bias-free convergence measurements above; adding a discretised model like Heston would introduce discretisation bias as a second error source, which is a natural next extension but a different project.
- **European exercise only.** No American or Bermudan options, so no Longstaff-Schwartz regression or other early-exercise machinery.
- **Single asset for path-dependent payoffs.** Asians and barriers are single-underlying; only the basket is multi-asset, and it is a European payoff on the terminal prices.
- **Flat, constant parameters.** Constant rate, volatility, and correlation; no term structures, no dividends, no calendar.
- **Greeks are first-order in the payoff.** Delta and vega are covered by all three estimators; second-order Greeks like gamma are available closed-form but not built out across the pathwise and likelihood-ratio estimators, where they need extra care (the naive pathwise gamma of a call involves a Dirac).

None of these are hidden by the design; each is a deliberate boundary that kept the scope tight enough to back every claim against a known answer.



## Building

Requires a C++20 compiler and CMake. Catch2 should be fetched automatically.

```
cmake -S . -B build
cmake --build build --config Release
./build/Release/tests            # run the test suite
./build/Release/convergence_european   # regenerate the convergence CSV
```


## Reference for Sobol direction numbers

Sobol direction numbers: S. Joe and F. Y. Kuo, "Constructing Sobol sequences
with better two-dimensional projections," *SIAM J. Sci. Comput.* 30 (2008),
2635–2654. Table `new-joe-kuo-6.21201` from
<https://web.maths.unsw.edu.au/~fkuo/sobol/>.