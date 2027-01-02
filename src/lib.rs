//! # u-numflow
//!
//! Foundational mathematical primitives.
//!
//! This crate provides foundational mathematical, statistical, and probabilistic
//! building blocks that are domain-agnostic. It knows nothing about scheduling,
//! nesting, geometry, or any consumer domain.
//!
//! ## Modules
//!
//! - [`stats`] — Descriptive statistics with numerical stability guarantees
//! - [`distributions`] — Probability distributions (Uniform, Triangular, PERT, Normal, LogNormal, Weibull)
//! - [`special`] — Special mathematical functions (normal CDF, inverse normal CDF)
//! - [`matrix`] — Dense matrix operations (multiply, determinant, inverse, Cholesky)
//! - [`random`] — Random number generation, shuffling, and weighted sampling
//! - [`collections`] — Specialized data structures (Union-Find)
//! - [`transforms`] — Box-Cox power transformation
//! - [`fourier`] — Discrete Fourier transform of any length (radix-2 / Bluestein)
//! - [`optimize`] — Derivative-free local minimisation (Nelder–Mead)
//!
//! ## Design Philosophy
//!
//! - **Numerical stability first**: Welford's algorithm for variance,
//!   Neumaier summation for accumulation
//! - **Reproducibility**: Seeded RNG support for deterministic experiments
//! - **Property-based testing**: Mathematical invariants verified via proptest

/// This crate's version, as published (`CARGO_PKG_VERSION`) — for a consumer
/// that reports what it was built against without reading a lock file.
///
/// ```
/// assert!(!u_numflow::VERSION.is_empty());
/// ```
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod collections;
pub mod distributions;
pub mod fourier;
pub mod matrix;
pub mod optimize;
pub mod random;
pub mod special;
pub mod stats;
pub mod transforms;
pub mod units;

#[cfg(feature = "ffi")]
pub mod ffi;
#[cfg(all(test, feature = "ffi"))]
mod finite_out;
#[cfg(any(feature = "wasm", feature = "ffi"))]
mod objects_only;
#[cfg(feature = "wasm")]
pub mod wasm;

#[cfg(all(test, feature = "wasm"))]
mod engine_card;
#[cfg(any(feature = "wasm", feature = "ffi"))]
mod wire;

// The README's Rust examples are the first code most users copy, so they are
// compiled and run with the doc-tests. Without this they were checked by
// nothing.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
