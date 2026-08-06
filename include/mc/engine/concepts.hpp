#pragma once  // include guard: paste this file's contents at most once per translation unit

#include <concepts>  // std::convertible_to, the machinery behind `concept`
#include <cstddef>   // std::size_t (the standard type for sizes and counts)
#include <span>      // std::span, a non-owning view over a contiguous block

namespace mc {  // everything here becomes mc::Sampler, mc::Model, mc::Payoff



//A sampler is an object that produces the raw randomness the engine feeds into the model. Each call hands back one path's worth of standard normals.

//For our PseudoRandom, the structure is:

//Attributes (the data it holds):

//dimension_ — how many normals to produce per call (equal to the model's n_steps, since GBM needs one normal per step)
//rng_ — the Mersenne Twister engine (std::mt19937_64). This is the crucial one: it carries mutable state that advances every time you draw from it.
// dimension_ is fixed at construction. rng_ changes constantly — that's the whole point of a random stream.

//Functions (what it can do):

//dimension() → returns how many normals each call produces, so the engine can size its buffer. Read-only.
//next_normals(out) → the real work: fills the buffer out with dimension() standard-normal draws, in place. It does this by pulling raw 64-bit integers from rng_, turning each into a uniform in (0,1), and mapping that through inverse_normal_cdf. Advances rng_ as a side effect — so calling it twice gives two different draws, which is exactly what you want.
template <class S>  // define this concept for an arbitrary type called S
concept Sampler = requires(S s, std::span<double> out) {  // suppose we have an S 's', and an out (empty initially) vector alongside it of doubles
                                                          // the two following conditions must compile. Also, dimension doesnt change the sampler (doesnt change rng or dim)
                                                          // but next_normals does change the rng - hence no const before S s
    { s.dimension() } -> std::convertible_to<std::size_t>;  // must have dimension(), returning something size_t-like
    s.next_normals(out);  // must have a next_normals(out) to fill "out" with normals (it doesnt check whether it fills correctly, just checks that next_normals is callable)
    // we use the term "next" because we will be calling this multiple times on the same 'out' object to advance the stream which mutates the sampler by changing its rng
};









//A model is an object that knows the dynamics of the underlying asset and can turn a vector of random normals into a realised price path.

//For our GBM, the structure is:

//Attributes (the data it holds):

//spot_ — S₀, the starting price
//rate_ — r, the risk-free rate
//vol_ — σ, the volatility
//maturity_ — T, time to expiry
//n_steps_ — m, the number of monitoring dates on the path

//These are set once at construction and never change afterward.

//Functions (what it can do):

//n_steps() → returns m, so the engine knows how many normals to draw and how big to size the path buffer
//rate() → returns r, so the engine can compute the discount factor e^{−rT}
//maturity() → returns T, likewise
//simulate(normals, path) → the real work: reads the m normals, applies the GBM stepper S_{t+dt} = S_t·exp((r−σ²/2)dt + σ√dt·Z) step by step, and writes S at each date into path

//So a "model" is: a bundle of market parameters plus a simulate function that maps randomness → price path.

template <class M>  // define this concept for an arbitrary type M
concept Model = requires(const M m,               // The Model concept requires four things of any candidate type M (listed below), 
                                                  // tested through a const M — meaning every operation must work without modifying the model hence the const keyword
                         std::span<const double> z,   // for the tests, we suppose we have alongside the model an vector of doubles called z which isnt gonna change in the requirements
                         std::span<double> path) {    // we also suppose we have a writable (empty before calling simulate) view for the output path
    { m.n_steps() }  -> std::convertible_to<std::size_t>;  // we can call n_steps() on the model, it must return something convertible to std::size_t
    { m.rate() }     -> std::convertible_to<double>;       // we can call m.rate() on the model, it must return something convertible to a double
    { m.maturity() } -> std::convertible_to<double>;       // we can call m.maturity() on the model, it must return something convertible to a double
    m.simulate(z, path);  // must be callable as simulate(normals, path), path is non-const precisely because simulate writes into it in place
};





//What a Payoff actually is

//A payoff is a small object that knows how to compute what the option pays, given a realised price path.

//For our EuropeanCall, the structure is:

//Attributes (the data it holds):

//strike_ — K, the strike price. That's the entire state for a vanilla. Other payoffs hold a little more: a barrier level B for UpAndOutCall, weights w for a Basket, but the pattern is the same — just the contract's fixed terms.

//Functions (what it can do):

//operator()(path) → the one operation. Takes a read-only view of the price path and returns the undiscounted payoff as a double.
// operator() is what makes the object callable, we write payoff(path), as if payoff were a function. It's C++'s version of Python's __call__. Objects that do this are called functors: they look like functions at the call site but can carry state (here, the strike).
template <class P>  
concept Payoff = requires(const P p, std::span<const double> path) {  // a read-only P and a read-only path
    { p(path) } -> std::convertible_to<double>;  // must be callable on a path, returning something double-like
};







}  // namespace mc  // close the namespace opened above