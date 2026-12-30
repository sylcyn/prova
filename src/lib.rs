//! Zero-dependency deterministic verification, capability injection, and finite-state model
//! checking for Rust.
//!
//! `prova` combines four tools in pure `std` with no external dependencies:
//!
//! - **Explicit capabilities** ([`Clock`], [`Entropy`], [`Fs`], [`Faults`]) implemented by
//!   [`RealEnv`] for production and [`SimEnv`] for deterministic tests, plus an optional
//!   thread-local [`scoped::provide`] layer.
//! - **Crash-simulating virtual filesystem** ([`SimFs`]) separating buffered writes from durable
//!   `sync_all` state so crash recovery can be verified deterministically.
//! - **Choice-tape verification** ([`check()`], [`check_tape`]) with automatic small-domain
//!   exhaustive search, universal shrinking, and a `cfg(kani)` symbolic bridge.
//! - **Finite-state model checking** ([`Model`], [`explore`]) using breadth-first search to find
//!   shortest counterexample traces.

pub mod cap;
pub mod check;
pub mod domain;
pub mod model;
pub mod sim_fs;
pub mod tape;

pub use cap::{Clock, Entropy, Faults, Fs, RealEnv, SimEnv, scoped};
pub use check::{Config, Failure, Pass, check, check_fault_points, check_tape};
pub use domain::Checkable;
pub use model::{Model, ModelReport, ModelViolation, explore};
pub use sim_fs::SimFs;
pub use tape::{Rng64, Tape, shrink_choices};
