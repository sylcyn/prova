//! Pure-`std` breadth-first finite-state model checker.
//!
//! Implement [`Model`] for a state machine and call [`explore`] to verify invariants across all
//! reachable states up to a bound, returning the shortest action trace that violates an invariant.

use core::fmt;
use std::collections::{BTreeSet, VecDeque};

use crate::panics::caught;

/// Finite-state transition system to verify with [`explore`].
pub trait Model {
    /// Complete state of the system under verification.
    type State: Clone + Ord + fmt::Debug;
    /// Single discrete transition step.
    type Action: Clone + fmt::Debug;

    /// Initial states from which exploration begins.
    fn init(&self) -> Vec<Self::State>;

    /// Enabled actions from `state`.
    fn actions(&self, state: &Self::State) -> Vec<Self::Action>;

    /// Applies `action` to `state` and returns the next state.
    fn step(&self, state: &Self::State, action: &Self::Action) -> Self::State;

    /// Checks whether `state` satisfies all invariants. A panic, such as from `assert!`, means no.
    fn invariant(&self, state: &Self::State) -> Result<(), String>;
}

/// Summary returned when [`explore`] finishes without finding an invariant violation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelReport {
    /// Distinct reachable states checked.
    pub explored_states: usize,
    /// State transitions evaluated.
    pub transitions: usize,
    /// `true` if exploration stopped at `max_states` before exhausting the state space, or if the model
    /// has no initial state, so that nothing was checked.
    pub truncated: bool,
}

/// Shortest counterexample trace discovered by [`explore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelViolation<S, A> {
    /// Initial state where the failing trace began.
    pub initial: S,
    /// Shortest sequence of actions leading to [`Self::final_state`].
    pub trace: Vec<A>,
    /// Reachable state that violated [`Model::invariant`].
    pub final_state: S,
    /// Failure description returned by [`Model::invariant`].
    pub message: String,
    /// Distinct states checked before finding the violation.
    pub explored_states: usize,
}

impl<S: fmt::Debug, A: fmt::Debug> fmt::Display for ModelViolation<S, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "invariant violated after {} step(s) ({} states explored): {}\n  initial: {:?}\n  trace: {:?}\n  final: {:?}",
            self.trace.len(),
            self.explored_states,
            self.message,
            self.initial,
            self.trace,
            self.final_state
        )
    }
}

impl<S: fmt::Debug, A: fmt::Debug> std::error::Error for ModelViolation<S, A> {}

struct Node<S, A> {
    state: S,
    parent: Option<usize>,
    action: Option<A>,
}

fn reconstruct<S: Clone, A: Clone>(nodes: &[Node<S, A>], mut index: usize) -> (S, Vec<A>) {
    let mut trace = Vec::new();
    while let Some(parent) = nodes[index].parent {
        if let Some(action) = &nodes[index].action {
            trace.push(action.clone());
        }
        index = parent;
    }
    trace.reverse();
    (nodes[index].state.clone(), trace)
}

/// Explores reachable states of `model` in breadth-first order, stopping after `max_states`
/// distinct states or on the first invariant violation.
///
/// Breadth-first order guarantees that any returned [`ModelViolation::trace`] has minimum length.
pub fn explore<M: Model>(
    model: &M,
    max_states: usize,
) -> Result<ModelReport, ModelViolation<M::State, M::Action>> {
    let mut visited: BTreeSet<M::State> = BTreeSet::new();
    let mut nodes: Vec<Node<M::State, M::Action>> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut transitions = 0usize;
    let mut truncated = false;

    for initial in model.init() {
        if visited.len() >= max_states {
            truncated = true;
            break;
        }
        if !visited.insert(initial.clone()) {
            continue;
        }
        if let Err(message) = caught(|| model.invariant(&initial)) {
            return Err(ModelViolation {
                initial: initial.clone(),
                trace: Vec::new(),
                final_state: initial,
                message,
                explored_states: visited.len(),
            });
        }
        let idx = nodes.len();
        nodes.push(Node {
            state: initial,
            parent: None,
            action: None,
        });
        queue.push_back(idx);
    }

    truncated |= nodes.is_empty();

    while let Some(current_idx) = queue.pop_front() {
        let current_state = nodes[current_idx].state.clone();
        for action in model.actions(&current_state) {
            transitions += 1;
            let next = model.step(&current_state, &action);
            if !visited.insert(next.clone()) {
                continue;
            }
            let next_idx = nodes.len();
            nodes.push(Node {
                state: next.clone(),
                parent: Some(current_idx),
                action: Some(action),
            });
            if let Err(message) = caught(|| model.invariant(&next)) {
                let (initial, trace) = reconstruct(&nodes, next_idx);
                return Err(ModelViolation {
                    initial,
                    trace,
                    final_state: next,
                    message,
                    explored_states: visited.len(),
                });
            }
            if visited.len() >= max_states {
                truncated = true;
                break;
            }
            queue.push_back(next_idx);
        }
        if truncated {
            break;
        }
    }

    Ok(ModelReport {
        explored_states: visited.len(),
        transitions,
        truncated,
    })
}
