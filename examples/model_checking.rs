//! Finite-state BFS model checking (`Model` + `explore`) and stateful oracle testing
//! (`Stateful` + `check_stateful`).
//!
//! Run with `cargo run --example model_checking`.

use std::collections::BTreeMap;

use prova::{Config, Model, Stateful, Tape, check_stateful, ensure, explore};

// --- Part 1: Exhaustive BFS finite-state model ---

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct LockState {
    holders: u8,
    waiting: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LockAction {
    Acquire,
    Release,
    Wait,
}

struct MutexModel;

impl Model for MutexModel {
    type State = LockState;
    type Action = LockAction;

    fn init(&self) -> Vec<LockState> {
        vec![LockState {
            holders: 0,
            waiting: 0,
        }]
    }

    fn actions(&self, state: &LockState) -> Vec<LockAction> {
        let mut out = Vec::new();
        if state.holders == 0 {
            out.push(LockAction::Acquire);
        }
        if state.holders > 0 {
            out.push(LockAction::Release);
            if state.waiting < 2 {
                out.push(LockAction::Wait);
            }
        }
        out
    }

    fn step(&self, state: &LockState, action: &LockAction) -> LockState {
        match action {
            LockAction::Acquire => LockState {
                holders: state.holders + 1,
                waiting: state.waiting.saturating_sub(1),
            },
            LockAction::Release => LockState {
                holders: state.holders - 1,
                waiting: state.waiting,
            },
            LockAction::Wait => LockState {
                holders: state.holders,
                waiting: state.waiting + 1,
            },
        }
    }

    fn invariant(&self, state: &LockState) -> Result<(), String> {
        ensure!(state.holders <= 1, "mutual exclusion violated");
        Ok(())
    }
}

// --- Part 2: Stateful oracle testing against a reference BTreeMap ---

#[derive(Debug, Clone, PartialEq, Eq)]
enum CacheOp {
    Put(u8, u8),
    Get(u8),
    Delete(u8),
}

struct BuggyCache {
    data: BTreeMap<u8, u8>,
}

impl BuggyCache {
    fn new() -> Self {
        Self {
            data: BTreeMap::new(),
        }
    }

    fn put(&mut self, k: u8, v: u8) {
        // Deliberate bug: silently drops writes when key == 3 and value == 7.
        if !(k == 3 && v == 7) {
            self.data.insert(k, v);
        }
    }

    fn get(&self, k: u8) -> Option<u8> {
        self.data.get(&k).copied()
    }

    fn delete(&mut self, k: u8) {
        self.data.remove(&k);
    }
}

struct CacheOracle;

impl Stateful for CacheOracle {
    type Sut = BuggyCache;
    type Reference = BTreeMap<u8, u8>;
    type Action = CacheOp;

    fn init(&self) -> Result<(BuggyCache, BTreeMap<u8, u8>), String> {
        Ok((BuggyCache::new(), BTreeMap::new()))
    }

    fn draw_action(&self, _reference: &BTreeMap<u8, u8>, tape: &mut Tape) -> Option<CacheOp> {
        let key = u8::try_from(tape.draw_range(0, 5)?).ok()?;
        match tape.draw_u64(2)? {
            0 => Some(CacheOp::Put(
                key,
                u8::try_from(tape.draw_range(0, 9)?).ok()?,
            )),
            1 => Some(CacheOp::Get(key)),
            _ => Some(CacheOp::Delete(key)),
        }
    }

    fn step(
        &self,
        sut: &mut BuggyCache,
        reference: &mut BTreeMap<u8, u8>,
        action: &CacheOp,
    ) -> Result<(), String> {
        match *action {
            CacheOp::Put(k, v) => {
                sut.put(k, v);
                reference.insert(k, v);
            }
            CacheOp::Get(k) => {
                let got = sut.get(k);
                let want = reference.get(&k).copied();
                ensure!(got == want, "get({k}) returned {got:?}, expected {want:?}");
            }
            CacheOp::Delete(k) => {
                sut.delete(k);
                reference.remove(&k);
            }
        }
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let report = explore(&MutexModel, 1_000)?;
    println!(
        "BFS model check passed: {} states, {} transitions, truncated={}",
        report.explored_states, report.transitions, report.truncated
    );

    if let Err(failure) = check_stateful(Config::default().cases(500).seed(42), 20, &CacheOracle) {
        println!("Stateful oracle found and shrunk bug:\n{failure}");
    }
    Ok(())
}
