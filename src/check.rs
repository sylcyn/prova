//! Verification runners: small-domain exhaustive search, choice-tape property checking with
//! shrinking, fault-point sweeps, and `cfg(kani)` symbolic delegation.

use core::fmt;

use crate::cap::SimEnv;
use crate::domain::Checkable;
use crate::panics::caught;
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
    /// Maximum domain size eligible for automatic exhaustive checking in [`check`]. Tuples are sampled
    /// above 1,024 values, whatever this says.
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
    /// Number of cases checked. Does not count those that [`check`] had to skip because no value
    /// could be drawn.
    pub cases_run: usize,
    /// `true` when the entire finite domain was checked exhaustively.
    pub exhaustive: bool,
}

/// Minimal reproducible failure returned by [`check`], [`check_tape`], or [`check_fault_points`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Failure {
    /// Seed of the failing case for [`Tape::random`], before it was shrunk (`0` for exhaustive or
    /// fault-sweep runs). It is not the one in [`Config`].
    pub seed: u64,
    /// Minimal choice tape reproducing the failure (replay with [`Tape::replay`]).
    ///
    /// If [`check`] tried every value, it is the position of the failing one in
    /// [`Checkable::exhaustive`] instead, and does not replay.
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
/// minimal choice tape. A panic, such as from `assert!`, is a failure too. Create state inside `prop`,
/// so that a panic cannot leave it half changed for the next case.
///
/// It fails if no value could be drawn at all, for example because `config.max_choices` is too low.
///
/// Under `cfg(kani)`, draws one symbolic value from `kani::any()` and checks `prop` once.
pub fn check<T: Checkable>(
    config: Config,
    mut prop: impl FnMut(T) -> Result<(), String>,
) -> Result<Pass, Failure> {
    #[cfg(kani)]
    {
        let mut tape = Tape::symbolic().with_max_choices(config.max_choices);
        let result = T::from_tape(&mut tape).map_or_else(|| Err(NOTHING.to_owned()), prop);
        result.map_err(|message| Failure {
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
        if let Some(all) = T::exhaustive()
            && all.len() <= config.exhaustive_limit
        {
            let total = all.len();
            if total == 0 {
                return Err(Failure {
                    seed: 0,
                    choices: Vec::new(),
                    cases_run: 0,
                    message: NOTHING.to_owned(),
                });
            }
            for (idx, value) in all.into_iter().enumerate() {
                if let Err(message) = caught(|| prop(value)) {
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

        run_cases(config, |tape| {
            T::from_tape(tape).map_or(Ok(false), |value| prop(value).map(|()| true))
        })
    }
}

const NOTHING: &str = "nothing was checked: no case ran, or `max_choices` is too low";

/// Runs seeded cases. `prop` returns false for one that had nothing to check.
#[cfg(not(kani))]
fn run_cases(
    config: Config,
    mut prop: impl FnMut(&mut Tape) -> Result<bool, String>,
) -> Result<Pass, Failure> {
    let mut root = Rng64::seeded(config.seed);
    let mut cases_run = 0;
    for _ in 0..config.cases {
        let seed = root.next_u64();
        let mut tape = Tape::random(seed).with_max_choices(config.max_choices);
        match caught(|| prop(&mut tape)) {
            Ok(checked) => cases_run += usize::from(checked),
            Err(first) => {
                let choices =
                    shrink_choices(tape.into_recorded(), config.max_shrink_steps, |candidate| {
                        caught(|| prop(candidate))
                            .is_err_and(|message| candidate.still_fails(&first, &message))
                    });
                let mut replay = Tape::replay(choices.clone());
                let message = caught(|| prop(&mut replay)).err().unwrap_or(first);
                return Err(Failure {
                    seed,
                    choices,
                    cases_run: cases_run + 1,
                    message,
                });
            }
        }
    }
    if cases_run == 0 {
        return Err(Failure {
            seed: config.seed,
            choices: Vec::new(),
            cases_run,
            message: NOTHING.to_owned(),
        });
    }
    Ok(Pass {
        cases_run,
        exhaustive: false,
    })
}

/// Verifies `prop` driven directly by a [`Tape`], shrinking any failing choice sequence.
///
/// A panic, such as from `assert!`, is a failure too. Create state inside `prop`, so that a panic cannot
/// leave it half changed for the next case.
///
/// A draw returns `None` once the tape has given `config.max_choices`. A case that then returns
/// `Ok` without checking anything still counts, so leave enough room.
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
        run_cases(config, |tape| prop(tape).map(|()| true))
    }
}

/// Runs `scenario` once cleanly and once with each named fault point failing, returning the first
/// invariant violation. A panic, such as from `assert!`, is one too.
///
/// It fails if `scenario` never reaches a point, for example because its name is misspelt.
pub fn check_fault_points(
    seed: u64,
    points: &[&'static str],
    mut scenario: impl FnMut(&SimEnv) -> Result<(), String>,
) -> Result<Pass, Failure> {
    let baseline = SimEnv::seeded(seed);
    if let Err(message) = caught(|| scenario(&baseline)) {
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
        let result = caught(|| scenario(&env)).and_then(|()| {
            if env.fault_hits(point) == 0 {
                return Err("was never reached".to_owned());
            }
            Ok(())
        });
        if let Err(message) = result {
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
