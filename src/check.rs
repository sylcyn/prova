//! Verification runners: small-domain exhaustive search, choice-tape property checking with
//! shrinking, fault-point sweeps, and `cfg(kani)` symbolic delegation.

use core::fmt;

use crate::cap::SimEnv;
use crate::domain::Checkable;
use crate::tape::{Rng64, Tape, shrink_choices};

/// Configuration for [`check`] and [`check_tape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    /// Number of randomized cases to run when exhaustive search does not apply.
    pub cases: usize,
    /// Root seed for deterministic case generation.
    pub seed: u64,
    /// Maximum shrink attempts after a failing case is found.
    pub max_shrink_steps: usize,
    /// Maximum domain size eligible for automatic exhaustive checking in [`check`].
    pub exhaustive_limit: usize,
    /// Maximum choices one tape may draw.
    pub max_choices: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            cases: 200,
            seed: 0x7072_6f76_6100_0001,
            max_shrink_steps: 500,
            exhaustive_limit: 1_024,
            max_choices: Tape::DEFAULT_MAX_CHOICES,
        }
    }
}

impl Config {
    /// Sets the number of randomized cases.
    #[must_use]
    pub const fn cases(mut self, cases: usize) -> Self {
        self.cases = cases;
        self
    }

    /// Sets the deterministic root seed.
    #[must_use]
    pub const fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the maximum shrinking budget.
    #[must_use]
    pub const fn max_shrink_steps(mut self, steps: usize) -> Self {
        self.max_shrink_steps = steps;
        self
    }

    /// Sets the threshold for switching [`check`] to exhaustive enumeration.
    #[must_use]
    pub const fn exhaustive_limit(mut self, limit: usize) -> Self {
        self.exhaustive_limit = limit;
        self
    }

    /// Sets the maximum number of choices one tape may draw.
    #[must_use]
    pub const fn max_choices(mut self, limit: usize) -> Self {
        self.max_choices = limit;
        self
    }
}

/// Outcome of a passing verification run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pass {
    /// Number of cases checked.
    pub cases_run: usize,
    /// `true` when the entire finite domain was checked exhaustively.
    pub exhaustive: bool,
}

/// Minimal reproducible failure returned by [`check`], [`check_tape`], or [`check_fault_points`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Failure {
    /// Seed that triggered the failure (`0` for exhaustive or fault-sweep runs).
    pub seed: u64,
    /// Minimal choice tape reproducing the failure (replay with [`Tape::replay`]).
    pub choices: Vec<u64>,
    /// Number of cases evaluated before failing.
    pub cases_run: usize,
    /// Human-readable description of the violated invariant.
    pub message: String,
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "prova failure after {} case(s) (seed=0x{:016x}, choices={:?}): {}",
            self.cases_run, self.seed, self.choices, self.message
        )
    }
}

impl std::error::Error for Failure {}

/// Verifies `prop` over values of `T`.
///
/// When `T::exhaustive()` returns a domain within `config.exhaustive_limit`, every value is tested
/// exhaustively. Otherwise, `config.cases` seeded runs execute and any failure is shrunk to a
/// minimal choice tape.
///
/// Under `cfg(kani)`, draws one symbolic value from `kani::any()` and checks `prop` once.
pub fn check<T: Checkable>(
    config: Config,
    mut prop: impl FnMut(T) -> Result<(), String>,
) -> Result<Pass, Failure> {
    #[cfg(kani)]
    {
        let mut tape = Tape::symbolic().with_max_choices(config.max_choices);
        if let Some(value) = T::from_tape(&mut tape) {
            prop(value).map_err(|message| Failure {
                seed: 0,
                choices: tape.into_recorded(),
                cases_run: 1,
                message,
            })?;
        }
        return Ok(Pass {
            cases_run: 1,
            exhaustive: true,
        });
    }

    #[cfg(not(kani))]
    {
        if let Some(all) = T::exhaustive()
            && all.len() <= config.exhaustive_limit
        {
            let total = all.len();
            for (idx, value) in all.into_iter().enumerate() {
                if let Err(message) = prop(value) {
                    return Err(Failure {
                        seed: 0,
                        choices: vec![u64::try_from(idx).unwrap_or(u64::MAX)],
                        cases_run: idx + 1,
                        message,
                    });
                }
            }
            return Ok(Pass {
                cases_run: total,
                exhaustive: true,
            });
        }

        check_tape(config, |tape| {
            let Some(value) = T::from_tape(tape) else {
                return Ok(());
            };
            prop(value)
        })
    }
}

/// Verifies `prop` driven directly by a [`Tape`], shrinking any failing choice sequence.
///
/// Under `cfg(kani)`, runs once with a symbolic [`Tape`] backed by `kani::any()`.
pub fn check_tape(
    config: Config,
    mut prop: impl FnMut(&mut Tape) -> Result<(), String>,
) -> Result<Pass, Failure> {
    #[cfg(kani)]
    {
        let mut tape = Tape::symbolic().with_max_choices(config.max_choices);
        prop(&mut tape).map_err(|message| Failure {
            seed: 0,
            choices: tape.into_recorded(),
            cases_run: 1,
            message,
        })?;
        return Ok(Pass {
            cases_run: 1,
            exhaustive: true,
        });
    }

    #[cfg(not(kani))]
    {
        let mut root = Rng64::seeded(config.seed);
        for case in 0..config.cases {
            let case_seed = root.next_u64();
            let mut tape = Tape::random(case_seed).with_max_choices(config.max_choices);
            if let Err(initial_msg) = prop(&mut tape) {
                let shrunk =
                    shrink_choices(tape.into_recorded(), config.max_shrink_steps, |candidate| {
                        prop(candidate).is_err()
                    });
                let mut replay = Tape::replay(shrunk.clone());
                let message = prop(&mut replay).err().unwrap_or(initial_msg);
                return Err(Failure {
                    seed: case_seed,
                    choices: shrunk,
                    cases_run: case + 1,
                    message,
                });
            }
        }
        Ok(Pass {
            cases_run: config.cases,
            exhaustive: false,
        })
    }
}

/// Runs `scenario` once cleanly and once with each named fault point failing, returning the first
/// invariant violation.
pub fn check_fault_points(
    seed: u64,
    points: &[&'static str],
    mut scenario: impl FnMut(&SimEnv) -> Result<(), String>,
) -> Result<Pass, Failure> {
    let baseline = SimEnv::seeded(seed);
    if let Err(message) = scenario(&baseline) {
        return Err(Failure {
            seed,
            choices: Vec::new(),
            cases_run: 1,
            message: format!("baseline (no faults): {message}"),
        });
    }
    for (idx, &point) in points.iter().enumerate() {
        let env = SimEnv::seeded(seed);
        env.fail_on(point);
        if let Err(message) = scenario(&env) {
            return Err(Failure {
                seed,
                choices: vec![u64::try_from(idx).unwrap_or(u64::MAX)],
                cases_run: idx + 2,
                message: format!("fault point `{point}`: {message}"),
            });
        }
    }
    Ok(Pass {
        cases_run: points.len() + 1,
        exhaustive: true,
    })
}
