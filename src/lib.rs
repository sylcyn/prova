//! Zero-dependency deterministic verification, capability injection, and finite-state model
//! checking for Rust.
//!
//! `prova` combines five tools in pure `std` with no external dependencies:
//!
//! - **Explicit capabilities** ([`Clock`], [`Entropy`], [`Fs`], [`Faults`]) implemented by
//!   [`RealEnv`] for production and [`SimEnv`] for deterministic tests, plus an optional
//!   thread-local [`scoped::provide`] layer.
//! - **Crash-simulating virtual filesystem** ([`SimFs`]) separating buffered writes and renames
//!   from durable `sync_file` state, with both clean (`crash`) and torn-write (`crash_with_tape`)
//!   power-loss simulation.
//! - **Choice-tape verification** ([`check()`], [`check_tape`]) with automatic small-domain
//!   exhaustive search, universal shrinking, and a `cfg(kani)` symbolic bridge.
//! - **Stateful oracle testing** ([`Stateful`], [`check_stateful`]) that shrinks failing action
//!   sequences through the choice tape.
//! - **Finite-state model checking** ([`Model`], [`explore`]) using breadth-first search to find
//!   shortest counterexample traces.

pub mod cap;
pub mod check;
pub mod domain;
pub mod model;
mod panics;
#[cfg(kani)]
mod proofs;
pub mod sim_fs;
pub mod stateful;
pub mod tape;

pub use cap::{Clock, Entropy, Faults, Fs, RealEnv, SimEnv, scoped};
pub use check::{Config, Failure, Pass, check, check_fault_points, check_tape};
pub use domain::Checkable;
pub use model::{Model, ModelReport, ModelViolation, explore};
pub use sim_fs::SimFs;
pub use stateful::{Stateful, StatefulFailure, check_stateful};
pub use tape::{Rng64, Tape, shrink_choices};

/// Returns `Err(String)` when `$cond` is false, keeping invariants concise inside [`check()`],
/// [`check_tape`], [`Stateful`], and [`Model`].
///
/// ```
/// use prova::{Config, check, ensure};
///
/// let res = check(Config::default(), |x: u8| {
///     ensure!(x.wrapping_add(1).wrapping_sub(1) == x, "round-trip failed for {x}");
///     Ok(())
/// });
/// assert!(res.is_ok());
/// ```
#[macro_export]
macro_rules! ensure {
    ($cond:expr $(,)?) => {
        if !($cond) {
            return ::core::result::Result::Err(
                ::std::string::ToString::to_string(concat!("condition failed: ", stringify!($cond))),
            );
        }
    };
    ($cond:expr, $($arg:tt)+) => {
        if !($cond) {
            return ::core::result::Result::Err(::std::format!($($arg)+));
        }
    };
}

/// Implements [`Checkable`] (including [`Checkable::exhaustive`]) for a finite enum or set of
/// constant values.
///
/// ```
/// use prova::{Config, check, check_enum};
///
/// #[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// enum Mode {
///     Read,
///     Write,
///     Sync,
/// }
///
/// check_enum!(Mode => Mode::Read, Mode::Write, Mode::Sync);
///
/// let pass = check(Config::default(), |_m: Mode| Ok(())).ok();
/// assert_eq!(pass.map(|p| (p.exhaustive, p.cases_run)), Some((true, 3)));
/// ```
#[macro_export]
macro_rules! check_enum {
    ($ty:ty => $($variant:expr),+ $(,)?) => {
        impl $crate::Checkable for $ty {
            fn from_tape(tape: &mut $crate::Tape) -> ::core::option::Option<Self> {
                const ALL: &[$ty] = &[$($variant),+];
                tape.draw_one_of(ALL).copied()
            }

            fn exhaustive() -> ::core::option::Option<::std::vec::Vec<Self>> {
                ::core::option::Option::Some(::std::vec![$($variant),+])
            }
        }
    };
}
