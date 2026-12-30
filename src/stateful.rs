//! Stateful action-sequence property testing (reference-oracle testing with choice-tape
//! shrinking).
//!
//! When a system's state space is too large for exhaustive breadth-first [`crate::explore`],
//! implement [`Stateful`] to run randomized sequences of actions against a real implementation
//! alongside a simple reference model. Any failing sequence is automatically shrunk through the
//! choice tape to a minimal failing trace of actions.

use core::fmt;

use crate::check::{Config, Pass};
use crate::tape::{Tape, shrink_choices};

/// Stateful system under test paired with a reference oracle.
pub trait Stateful {
    /// System under test (for example a cache, store, or protocol state).
    type Sut;
    /// Simple reference model tracking expected state.
    type Reference;
    /// Discrete action applied to both [`Self::Sut`] and [`Self::Reference`].
    type Action: Clone + fmt::Debug;

    /// Creates a fresh `(sut, reference)` pair for one run.
    fn init(&self) -> (Self::Sut, Self::Reference);

    /// Draws the next valid action given the current reference state, returning `None` if no
    /// action can be drawn or `tape` is exhausted.
    fn draw_action(&self, reference: &Self::Reference, tape: &mut Tape) -> Option<Self::Action>;

    /// Applies `action` to `sut` and `reference`, returning `Err(...)` if their outputs diverge.
    fn step(
        &self,
        sut: &mut Self::Sut,
        reference: &mut Self::Reference,
        action: &Self::Action,
    ) -> Result<(), String>;

    /// Optional invariant checked after initialization and after every action.
    fn check_invariant(
        &self,
        _sut: &Self::Sut,
        _reference: &Self::Reference,
    ) -> Result<(), String> {
        Ok(())
    }
}

/// Minimal failing action sequence returned by [`check_stateful`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatefulFailure<A> {
    /// Seed that originally triggered the failure (`0` under `cfg(kani)`).
    pub seed: u64,
    /// Minimal choice tape reproducing the failure.
    pub choices: Vec<u64>,
    /// Minimal action sequence reproduced by replaying [`Self::choices`].
    pub actions: Vec<A>,
    /// Number of runs evaluated before failing.
    pub cases_run: usize,
    /// Human-readable description of the violated invariant or mismatch.
    pub message: String,
}

impl<A: fmt::Debug> fmt::Display for StatefulFailure<A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "stateful failure after {} case(s) (seed=0x{:016x}, {} step(s)): {}\n  actions: {:?}\n  choices: {:?}",
            self.cases_run,
            self.seed,
            self.actions.len(),
            self.message,
            self.actions,
            self.choices
        )
    }
}

impl<A: fmt::Debug> std::error::Error for StatefulFailure<A> {}

fn run_once<S: Stateful>(
    suite: &S,
    max_steps: usize,
    tape: &mut Tape,
) -> Result<(), (Vec<S::Action>, String)> {
    let (mut sut, mut reference) = suite.init();
    if let Err(msg) = suite.check_invariant(&sut, &reference) {
        return Err((Vec::new(), msg));
    }
    let max_u64 = u64::try_from(max_steps).unwrap_or(u64::MAX);
    let Some(step_count) = tape.draw_u64(max_u64).and_then(|n| usize::try_from(n).ok()) else {
        return Ok(());
    };

    let mut applied = Vec::with_capacity(step_count);
    for _ in 0..step_count {
        let Some(action) = suite.draw_action(&reference, tape) else {
            break;
        };
        applied.push(action.clone());
        if let Err(msg) = suite.step(&mut sut, &mut reference, &action) {
            return Err((applied, msg));
        }
        if let Err(msg) = suite.check_invariant(&sut, &reference) {
            return Err((applied, msg));
        }
    }
    Ok(())
}

/// Runs `config.cases` randomized action sequences of up to `max_steps` actions against `suite`,
/// shrinking any failure to a minimal reproducible action sequence.
///
/// Under `cfg(kani)`, executes once symbolically with a symbolic [`Tape`].
pub fn check_stateful<S: Stateful>(
    config: Config,
    max_steps: usize,
    suite: &S,
) -> Result<Pass, StatefulFailure<S::Action>> {
    #[cfg(kani)]
    {
        let mut tape = Tape::symbolic().with_max_choices(config.max_choices);
        if let Err((actions, message)) = run_once(suite, max_steps, &mut tape) {
            return Err(StatefulFailure {
                seed: 0,
                choices: tape.into_recorded(),
                actions,
                cases_run: 1,
                message,
            });
        }
        return Ok(Pass {
            cases_run: 1,
            exhaustive: true,
        });
    }

    #[cfg(not(kani))]
    {
        use crate::tape::Rng64;

        let mut root = Rng64::seeded(config.seed);
        for case in 0..config.cases {
            let case_seed = root.next_u64();
            let mut tape = Tape::random(case_seed).with_max_choices(config.max_choices);
            if let Err((initial_actions, initial_msg)) = run_once(suite, max_steps, &mut tape) {
                let mut best_actions = initial_actions;
                let mut best_msg = initial_msg;
                let shrunk =
                    shrink_choices(tape.into_recorded(), config.max_shrink_steps, |candidate| {
                        match run_once(suite, max_steps, candidate) {
                            Ok(()) => false,
                            Err((actions, msg)) => {
                                best_actions = actions;
                                best_msg = msg;
                                true
                            }
                        }
                    });
                return Err(StatefulFailure {
                    seed: case_seed,
                    choices: shrunk,
                    actions: best_actions,
                    cases_run: case + 1,
                    message: best_msg,
                });
            }
        }
        Ok(Pass {
            cases_run: config.cases,
            exhaustive: false,
        })
    }
}
