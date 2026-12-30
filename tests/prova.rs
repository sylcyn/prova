//! Integration tests for `prova`.

use prova::{
    Clock, Config, Entropy, Faults, Fs, Model, SimEnv, Tape, check, check_fault_points, check_tape,
    explore, scoped,
};

#[test]
fn small_domains_are_checked_exhaustively() -> Result<(), String> {
    let mut seen = Vec::new();
    let pass = check(Config::default(), |b: bool| {
        seen.push(b);
        Ok(())
    })
    .map_err(|e| e.to_string())?;
    assert!(pass.exhaustive);
    assert_eq!(pass.cases_run, 2);
    assert_eq!(seen, vec![false, true]);

    let pass = check(Config::default(), |x: u8| {
        if x.wrapping_add(1).wrapping_sub(1) == x {
            Ok(())
        } else {
            Err("wrapping arithmetic broke".to_owned())
        }
    })
    .map_err(|e| e.to_string())?;
    assert!(pass.exhaustive);
    assert_eq!(pass.cases_run, 256);
    Ok(())
}

#[test]
fn choice_tape_shrinks_failures_to_minimal_counterexample() -> Result<(), String> {
    let result = check(Config::default().cases(500).seed(42), |xs: Vec<u16>| {
        if xs.iter().any(|&v| v >= 100) {
            Err("found value >= 100".to_owned())
        } else {
            Ok(())
        }
    });
    let failure = result
        .err()
        .ok_or_else(|| "expected shrinking failure".to_owned())?;
    // Minimal Vec containing a value >= 100 has length 1 and single element 100.
    assert_eq!(failure.choices, vec![1, 100]);

    // Replaying the shrunk tape deterministically reproduces the exact failure.
    let mut replay = Tape::replay(failure.choices);
    let len = replay.draw_u64(32);
    let elem = replay.draw_u64(u64::from(u16::MAX));
    assert_eq!((len, elem), (Some(1), Some(100)));
    Ok(())
}

#[test]
fn explicit_capabilities_and_crash_simulation_catch_unsynced_writes() -> Result<(), String> {
    fn save_unbuffered(env: &(impl Clock + Fs), value: &str) -> Result<(), String> {
        let payload = format!("{}:{value}", env.now_ms());
        env.write("state.txt", payload.as_bytes())
            .map_err(|e| e.to_string())
    }

    fn save_durable(env: &(impl Clock + Fs), value: &str) -> Result<(), String> {
        let payload = format!("{}:{value}", env.now_ms());
        env.write_atomic("state.txt", payload.as_bytes())
            .map_err(|e| e.to_string())
    }

    let env = SimEnv::at(1_000, 7);
    save_durable(&env, "v1")?;
    env.advance_ms(500);
    save_unbuffered(&env, "v2")?;
    assert_eq!(
        env.read("state.txt").map_err(|e| e.to_string())?,
        b"1500:v2"
    );

    // Sudden power loss drops the unsynced v2 write and preserves durable v1.
    env.fs().crash();
    assert_eq!(
        env.read("state.txt").map_err(|e| e.to_string())?,
        b"1000:v1"
    );
    Ok(())
}

#[test]
fn scoped_provide_stacks_and_restores_previous_environment() {
    let outer = SimEnv::at(100, 1);
    let inner = SimEnv::at(999, 2);
    inner.fail_on("disk.write");

    scoped::provide(outer, || {
        assert_eq!(scoped::now_ms(), 100);
        assert!(!scoped::should_fail("disk.write"));
        scoped::provide(inner, || {
            assert_eq!(scoped::now_ms(), 999);
            assert!(scoped::should_fail("disk.write"));
        });
        assert_eq!(scoped::now_ms(), 100);
        assert!(!scoped::should_fail("disk.write"));
    });
    assert!(scoped::current().is_none());
}

#[test]
fn fault_point_sweep_checks_every_failure_path() -> Result<(), String> {
    fn commit(env: &(impl Fs + Faults)) -> Result<(), String> {
        env.write_atomic("data.bin", b"ok")
            .map_err(|e| e.to_string())?;
        if env.should_fail("after_write") {
            return Err("simulated error after write".to_owned());
        }
        Ok(())
    }

    let err = check_fault_points(99, &["before_write", "after_write"], commit);
    let failure = err
        .err()
        .ok_or_else(|| "expected fault point failure".to_owned())?;
    assert!(failure.message.contains("after_write"));
    assert_eq!(failure.cases_run, 3);
    Ok(())
}

#[test]
fn tape_driven_simulation_finds_and_shrinks_fault_schedule() -> Result<(), String> {
    let res = check_tape(Config::default().cases(200).seed(1234), |tape| {
        let env = SimEnv::seeded(tape.draw_u64(1_000).unwrap_or(0));
        let steps = tape.draw_u64(10).unwrap_or(0);
        let mut written = 0u64;
        for _ in 0..steps {
            let sync = tape.draw_bool().unwrap_or(false);
            let name = format!("f{written}");
            if sync {
                let _ = env.write_atomic(&name, b"x");
            } else {
                let _ = env.write(&name, b"x");
            }
            written += 1;
            if tape.draw_bool().unwrap_or(false) {
                env.fs().crash();
                if env.list_dir("").map_or(0, |files| files.len())
                    != usize::try_from(written).unwrap_or(usize::MAX)
                {
                    return Err("lost unsynced file on crash".to_owned());
                }
            }
        }
        Ok(())
    });
    let failure = res.err().ok_or_else(|| "expected crash bug".to_owned())?;
    // Shrinks to: seed=0, steps=1, sync=false (0), crash=true (1).
    assert_eq!(failure.choices, vec![0, 1, 0, 1]);
    Ok(())
}

#[test]
fn deterministic_entropy_is_reproducible() {
    let a = SimEnv::seeded(42);
    let b = SimEnv::seeded(42);
    let mut buf_a = [0u8; 24];
    let mut buf_b = [0u8; 24];
    a.fill_bytes(&mut buf_a);
    b.fill_bytes(&mut buf_b);
    assert_eq!(buf_a, buf_b);
}

struct CounterModel;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    Inc,
    Double,
}

impl Model for CounterModel {
    type State = u8;
    type Action = Action;

    fn init(&self) -> Vec<u8> {
        vec![0]
    }

    fn actions(&self, _state: &u8) -> Vec<Action> {
        vec![Action::Inc, Action::Double]
    }

    fn step(&self, state: &u8, action: &Action) -> u8 {
        match action {
            Action::Inc => state.saturating_add(1),
            Action::Double => state.saturating_mul(2),
        }
    }

    fn invariant(&self, state: &u8) -> Result<(), String> {
        if *state == 5 {
            Err("reached forbidden state 5".to_owned())
        } else {
            Ok(())
        }
    }
}

#[test]
fn model_checker_finds_shortest_counterexample_trace() -> Result<(), String> {
    let res = explore(&CounterModel, 100);
    let violation = res
        .err()
        .ok_or_else(|| "expected violation at state 5".to_owned())?;
    assert_eq!(violation.initial, 0);
    assert_eq!(violation.final_state, 5);
    // Shortest path 0 -> 1 -> 2 -> 4 -> 5 has length 4 (vs Inc*5 of length 5).
    assert_eq!(violation.trace.len(), 4);
    assert_eq!(
        violation.trace,
        vec![Action::Inc, Action::Inc, Action::Double, Action::Inc]
    );
    Ok(())
}
