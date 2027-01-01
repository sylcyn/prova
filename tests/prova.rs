//! Integration tests for `prova`.

use std::collections::{BTreeMap, BTreeSet};

use prova::{
    Checkable, Clock, Config, Entropy, Faults, Fs, Model, RealEnv, Rng64, SimEnv, Stateful, Tape,
    check, check_enum, check_fault_points, check_stateful, check_tape, ensure, explore, scoped,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Color {
    Red,
    Green,
    Blue,
}

check_enum!(Color => Color::Red, Color::Green, Color::Blue);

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
        ensure!(x.wrapping_add(1).wrapping_sub(1) == x, "wrapping broke");
        Ok(())
    })
    .map_err(|e| e.to_string())?;
    assert!(pass.exhaustive);
    assert_eq!(pass.cases_run, 256);

    let pass = check(Config::default(), |_c: Color| Ok(())).map_err(|e| e.to_string())?;
    assert!(pass.exhaustive);
    assert_eq!(pass.cases_run, 3);

    let pass =
        check(Config::default(), |_r: Result<bool, Color>| Ok(())).map_err(|e| e.to_string())?;
    assert!(pass.exhaustive);
    assert_eq!(pass.cases_run, 5);

    let pass =
        check(Config::default(), |_pair: (Color, bool)| Ok(())).map_err(|e| e.to_string())?;
    assert!(pass.exhaustive);
    assert_eq!(pass.cases_run, 6);

    let pass = check(Config::default(), |_triple: (bool, bool, bool)| Ok(()))
        .map_err(|e| e.to_string())?;
    assert!(pass.exhaustive);
    assert_eq!(pass.cases_run, 8);

    // Larger tuple products exceed the exhaustive cap and fall back cleanly to sampling.
    let pass =
        check(Config::default().cases(25), |_pair: (u8, u8)| Ok(())).map_err(|e| e.to_string())?;
    assert!(!pass.exhaustive);
    assert_eq!(pass.cases_run, 25);
    Ok(())
}

#[test]
fn boundary_bias_catches_extreme_integer_edge_cases() -> Result<(), String> {
    let overflow = check(Config::default().cases(250).seed(1), |n: u64| {
        ensure!(n != u64::MAX, "hit u64::MAX");
        Ok(())
    });
    assert!(overflow.is_err());

    let signed_edge = check(Config::default().cases(250).seed(1), |n: i64| {
        ensure!(n != i64::MIN, "hit i64::MIN");
        Ok(())
    });
    assert!(signed_edge.is_err());

    let sqlite_boundary = check(Config::default().cases(250).seed(1), |n: u64| {
        ensure!(i64::try_from(n).is_ok(), "exceeded i64::MAX");
        Ok(())
    });
    let failure = sqlite_boundary
        .err()
        .ok_or_else(|| "expected i64::MAX + 1 failure".to_owned())?;
    // Shrinks all the way down to the exact boundary value i64::MAX + 1.
    assert_eq!(failure.choices, vec![i64::MAX.cast_unsigned() + 1]);
    Ok(())
}

#[test]
fn richer_generators_and_tape_helpers_respect_bounds() -> Result<(), String> {
    let pass = check_tape(Config::default().cases(100).seed(19), |tape| {
        let u = tape.draw_range(10, 25).ok_or("exhausted")?;
        ensure!((10..=25).contains(&u), "u out of range: {u}");

        let i = tape.draw_i64_range(-5, 5).ok_or("exhausted")?;
        ensure!((-5..=5).contains(&i), "i out of range: {i}");

        let pick = tape.draw_one_of(&["a", "b", "c"]).ok_or("exhausted")?;
        ensure!(["a", "b", "c"].contains(pick), "unexpected pick: {pick}");

        let bytes = tape.draw_bytes(8).ok_or("exhausted")?;
        ensure!(bytes.len() <= 8, "bytes too long");

        let ascii = tape.draw_ascii(8).ok_or("exhausted")?;
        ensure!(ascii.len() <= 8 && ascii.is_ascii(), "invalid ascii");

        let fixed = <[u8; 4]>::from_tape(tape).ok_or("exhausted")?;
        ensure!(fixed.len() == 4, "wrong array len");

        let set = BTreeSet::<u8>::from_tape(tape).ok_or("exhausted")?;
        ensure!(set.len() <= 32, "set too large");

        let big = i128::from_tape(tape).ok_or("exhausted")?;
        ensure!(big.wrapping_add(1).wrapping_sub(1) == big, "i128 check");

        let map = BTreeMap::<u8, bool>::from_tape(tape).ok_or("exhausted")?;
        ensure!(map.len() <= 32, "map too large");
        Ok(())
    })
    .map_err(|e| e.to_string())?;
    assert_eq!(pass.cases_run, 100);
    Ok(())
}

#[test]
fn choice_tape_shrinks_failures_to_minimal_counterexample() -> Result<(), String> {
    let result = check(Config::default().cases(500).seed(42), |xs: Vec<u16>| {
        ensure!(xs.iter().all(|&v| v < 100), "found value >= 100");
        Ok(())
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
fn sim_fs_supports_rename_sync_file_multi_faults_and_torn_writes() -> Result<(), String> {
    let env = SimEnv::seeded(1);
    env.write("a.tmp", b"hello-world")
        .map_err(|e| e.to_string())?;
    env.sync_file("a.tmp").map_err(|e| e.to_string())?;
    env.rename("a.tmp", "a.bin").map_err(|e| e.to_string())?;
    // Rename was not synced yet, so a clean crash reverts to `a.tmp`.
    env.fs().crash();
    assert!(env.exists("a.tmp"));
    assert!(!env.exists("a.bin"));

    env.rename("a.tmp", "a.bin").map_err(|e| e.to_string())?;
    env.sync_file("a.bin").map_err(|e| e.to_string())?;
    env.fs().crash();
    assert!(env.exists("a.tmp"), "the old name was not synced");
    env.remove("a.tmp").map_err(|e| e.to_string())?;
    env.sync_file("a.tmp").map_err(|e| e.to_string())?;
    env.fs().crash();
    assert!(!env.exists("a.tmp"));
    assert_eq!(
        env.read("a.bin").map_err(|e| e.to_string())?,
        b"hello-world"
    );

    // Torn-write crash via tape: choice 1 = torn prefix, choice 3 = cut to 3 bytes.
    env.write("torn.bin", b"abcdef")
        .map_err(|e| e.to_string())?;
    let mut tape = Tape::replay(vec![1, 3]);
    env.fs().crash_with_tape(&mut tape);
    assert_eq!(env.read("torn.bin").map_err(|e| e.to_string())?, b"abc");

    // Multi-op fault injection.
    let next_op = env.fs().op_count();
    env.fs().add_fail_op(next_op);
    assert!(env.write("fail.bin", b"x").is_err());
    env.fs().clear_faults();
    env.write("ok.bin", b"x").map_err(|e| e.to_string())?;
    Ok(())
}

#[test]
fn sim_env_clock_steps_forward_and_backward_from_tape() {
    let env = SimEnv::at(100, 1);
    let mut forward = Tape::replay(vec![0, 50]);
    env.step_clock_from_tape(&mut forward, 20, 100);
    assert_eq!(env.now_ms(), 150);

    let mut backward = Tape::replay(vec![1, 20]);
    env.step_clock_from_tape(&mut backward, 50, 100);
    assert_eq!(env.now_ms(), 130);
}

#[test]
fn real_env_supports_clock_entropy_fs_and_no_faults() -> Result<(), String> {
    assert!(RealEnv.now_ms() > 0);
    assert!(!RealEnv.should_fail("anything"));

    let mut buf = [0u8; 16];
    RealEnv.fill_bytes(&mut buf);

    let dir = std::env::temp_dir().join(format!("prova-real-env-{}", std::process::id()));
    let a = dir.join("a.txt").to_string_lossy().into_owned();
    let b = dir.join("b.txt").to_string_lossy().into_owned();
    let dir_str = dir.to_string_lossy().into_owned();

    RealEnv.write(&a, b"first").map_err(|e| e.to_string())?;
    RealEnv.sync_file(&a).map_err(|e| e.to_string())?;
    assert!(RealEnv.exists(&a));
    assert_eq!(RealEnv.read(&a).map_err(|e| e.to_string())?, b"first");

    RealEnv
        .write_atomic(&a, b"second")
        .map_err(|e| e.to_string())?;
    assert_eq!(RealEnv.read(&a).map_err(|e| e.to_string())?, b"second");

    RealEnv.rename(&a, &b).map_err(|e| e.to_string())?;
    assert!(!RealEnv.exists(&a));
    assert!(RealEnv.exists(&b));
    assert_eq!(
        RealEnv.list_dir(&dir_str).map_err(|e| e.to_string())?.len(),
        1
    );

    RealEnv.sync_file(&b).map_err(|e| e.to_string())?;
    RealEnv.remove(&b).map_err(|e| e.to_string())?;
    // Makes the removal durable, as in the simulation.
    RealEnv.sync_file(&b).map_err(|e| e.to_string())?;
    assert!(!RealEnv.exists(&b));

    let deep = dir.join("x/y/z.txt").to_string_lossy().into_owned();
    RealEnv
        .write_atomic(&deep, b"deep")
        .map_err(|e| e.to_string())?;
    assert_eq!(RealEnv.read(&deep).map_err(|e| e.to_string())?, b"deep");
    let _ = std::fs::remove_dir_all(dir);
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
        if env.should_fail("before_write") {
            return Ok(());
        }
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

    let failure = check_fault_points(99, &["befroe_write"], commit)
        .err()
        .ok_or_else(|| "a misspelt point passed".to_owned())?;
    assert_eq!(
        failure.message,
        "fault point `befroe_write`: was never reached"
    );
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
        ensure!(*state != 5, "reached forbidden state 5");
        Ok(())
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

#[derive(Debug, Clone, PartialEq, Eq)]
enum MapOp {
    Set(u8, u8),
    Get(u8),
}

struct BuggyMapOracle;

impl Stateful for BuggyMapOracle {
    type Sut = BTreeMap<u8, u8>;
    type Reference = BTreeMap<u8, u8>;
    type Action = MapOp;

    fn init(&self) -> Result<(BTreeMap<u8, u8>, BTreeMap<u8, u8>), String> {
        Ok((BTreeMap::new(), BTreeMap::new()))
    }

    fn draw_action(&self, _reference: &BTreeMap<u8, u8>, tape: &mut Tape) -> Option<MapOp> {
        let key = u8::try_from(tape.draw_range(0, 3)?).ok()?;
        if tape.draw_bool()? {
            Some(MapOp::Get(key))
        } else {
            Some(MapOp::Set(key, u8::try_from(tape.draw_range(0, 3)?).ok()?))
        }
    }

    fn step(
        &self,
        sut: &mut BTreeMap<u8, u8>,
        reference: &mut BTreeMap<u8, u8>,
        action: &MapOp,
    ) -> Result<(), String> {
        match *action {
            MapOp::Set(k, v) => {
                // Deliberate bug: drops write when key == 2 and value == 2.
                if !(k == 2 && v == 2) {
                    sut.insert(k, v);
                }
                reference.insert(k, v);
            }
            MapOp::Get(k) => {
                ensure!(
                    sut.get(&k) == reference.get(&k),
                    "mismatch for key {k}: sut={:?}, ref={:?}",
                    sut.get(&k),
                    reference.get(&k)
                );
            }
        }
        Ok(())
    }
}

#[test]
fn stateful_runner_shrinks_oracle_divergence_to_minimal_actions() -> Result<(), String> {
    let res = check_stateful(Config::default().cases(500).seed(7), 16, &BuggyMapOracle);
    let failure = res
        .err()
        .ok_or_else(|| "expected stateful oracle failure".to_owned())?;
    assert_eq!(failure.actions, vec![MapOp::Set(2, 2), MapOp::Get(2)]);
    Ok(())
}

#[test]
fn stateful_init_error_surfaces_cleanly_without_panicking() -> Result<(), String> {
    struct FailingInit;
    impl Stateful for FailingInit {
        type Sut = ();
        type Reference = ();
        type Action = ();

        fn init(&self) -> Result<((), ()), String> {
            Err("setup failed".to_owned())
        }

        fn draw_action(&self, _reference: &(), _tape: &mut Tape) -> Option<()> {
            None
        }

        fn step(&self, _sut: &mut (), _reference: &mut (), _action: &()) -> Result<(), String> {
            Ok(())
        }
    }

    let failure = check_stateful(Config::default().cases(5), 4, &FailingInit)
        .err()
        .ok_or_else(|| "expected init failure".to_owned())?;
    assert_eq!(failure.actions.len(), 0);
    assert_eq!(failure.message, "setup failed");
    Ok(())
}

#[test]
fn shrunk_failure_message_matches_replayed_choices() -> Result<(), String> {
    let prop = |tape: &mut Tape| -> Result<(), String> {
        let Some(first) = tape.draw_u64(10) else {
            return Ok(());
        };
        if first >= 2 {
            return Err(format!("bad-value:{first}"));
        }
        Ok(())
    };

    let res = check_tape(Config::default().cases(100).seed(1), prop);
    let failure = res.err().ok_or_else(|| "expected failure".to_owned())?;
    assert_eq!(failure.choices, vec![2]);
    assert_eq!(failure.message, "bad-value:2");

    let mut replay = Tape::replay(failure.choices);
    assert_eq!(prop(&mut replay).err().as_deref(), Some("bad-value:2"));
    Ok(())
}

#[test]
fn synced_then_renamed_file_is_never_torn_on_crash() -> Result<(), String> {
    let pass = check_tape(Config::default().cases(200).seed(77), |tape| {
        let env = SimEnv::seeded(1);
        env.write_atomic("state.bin", b"old-complete")
            .map_err(|e| e.to_string())?;
        env.write("state.tmp", b"new-complete")
            .map_err(|e| e.to_string())?;
        env.fs().sync_file("state.tmp").map_err(|e| e.to_string())?;
        env.rename("state.tmp", "state.bin")
            .map_err(|e| e.to_string())?;
        env.fs().crash_with_tape(tape);
        let bytes = env.read("state.bin").map_err(|e| e.to_string())?;
        ensure!(
            bytes == b"old-complete" || bytes == b"new-complete",
            "synced rename was torn: {bytes:?}"
        );
        Ok(())
    })
    .map_err(|e| e.to_string())?;
    assert_eq!(pass.cases_run, 200);
    Ok(())
}

#[test]
fn real_env_write_atomic_is_safe_under_concurrent_threads() -> Result<(), String> {
    let dir = std::env::temp_dir().join(format!("prova-atomic-{}", std::process::id()));
    let path = dir.join("shared.txt").to_string_lossy().into_owned();
    let results: Vec<Result<(), String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|id| {
                let target = path.clone();
                scope.spawn(move || {
                    for iter in 0..10 {
                        let body = format!("t{id}-{iter}");
                        // On Windows, concurrent renames into the same target can transiently fail
                        // with PermissionDenied while another rename commits; temp file creation
                        // itself must never collide.
                        if let Err(err) = RealEnv.write_atomic(&target, body.as_bytes())
                            && err.kind() != std::io::ErrorKind::PermissionDenied
                        {
                            return Err(err.to_string());
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err("thread panicked".to_owned()))
            })
            .collect()
    });
    for res in results {
        res?;
    }
    assert!(RealEnv.exists(&path));
    let _ = std::fs::remove_dir_all(dir);
    Ok(())
}

#[test]
fn a_panic_is_shrunk_like_any_other_failure() -> Result<(), String> {
    let config = Config::default();
    let failure = check(config, |x: u32| {
        assert!(x < 1_000, "{x} is too large");
        Ok(())
    })
    .err()
    .ok_or_else(|| "expected a failure".to_owned())?;
    assert_eq!(failure.choices, vec![1_000]);
    assert!(failure.message.contains("prova.rs:"), "{failure}");
    assert!(failure.message.ends_with("1000 is too large"), "{failure}");

    // Also in an exhaustive check, on a tape, at a fault point and passed on from another thread.
    let small = check(config, |x: u8| {
        assert!(x != 7);
        Ok(())
    });
    assert_eq!(small.err().map(|f| f.choices), Some(vec![7]));
    let tape = check_tape(config, |tape| {
        assert!(tape.draw_u64(100) < Some(5));
        Ok(())
    });
    assert_eq!(tape.err().map(|f| f.choices), Some(vec![5]));
    let fault = check_fault_points(1, &["disk"], |env| {
        assert!(!env.should_fail("disk"), "disk failed");
        Ok(())
    });
    assert!(fault.is_err_and(|f| f.message.ends_with("disk failed")));
    let other = check(config, |(): ()| std::panic::resume_unwind(Box::new(5)));
    assert_eq!(other.err().map(|f| f.message).as_deref(), Some("panicked"));
    Ok(())
}

struct PanickingCounter;

impl Stateful for PanickingCounter {
    type Sut = u8;
    type Reference = ();
    type Action = bool;

    fn init(&self) -> Result<(u8, ()), String> {
        Ok((0, ()))
    }

    fn draw_action(&self, _reference: &(), tape: &mut Tape) -> Option<bool> {
        tape.draw_bool()
    }

    fn step(&self, sut: &mut u8, _reference: &mut (), up: &bool) -> Result<(), String> {
        *sut += u8::from(*up);
        assert!(*sut < 3, "counted to 3");
        Ok(())
    }
}

impl Model for PanickingCounter {
    type State = u8;
    type Action = bool;

    fn init(&self) -> Vec<u8> {
        vec![0]
    }

    fn actions(&self, _state: &u8) -> Vec<bool> {
        vec![false, true]
    }

    fn step(&self, state: &u8, up: &bool) -> u8 {
        state + u8::from(*up)
    }

    fn invariant(&self, state: &u8) -> Result<(), String> {
        assert!(*state < 3, "counted to 3");
        Ok(())
    }
}

#[test]
fn a_check_while_a_panic_unwinds_does_not_hide_its_place() {
    struct Checks;
    impl Drop for Checks {
        fn drop(&mut self) {
            drop(check(Config::default(), |_: bool| Ok(())));
        }
    }
    let result = check_tape(Config::default(), |tape| {
        let _checks = Checks;
        assert!(tape.recorded().len() > 1, "boom");
        Ok(())
    });
    let message = result.map_or_else(|failure| failure.message, |_| String::new());
    assert!(message.starts_with("panicked at "), "{message}");
}

/// A set that forgets 7, with what it contains in the message.
struct Forgetful;

impl Stateful for Forgetful {
    type Sut = Vec<u64>;
    type Reference = Vec<u64>;
    type Action = u64;

    fn init(&self) -> Result<(Vec<u64>, Vec<u64>), String> {
        Ok((vec![], vec![]))
    }

    fn draw_action(&self, _: &Vec<u64>, tape: &mut Tape) -> Option<u64> {
        tape.draw_u64(9)
    }

    fn step(&self, sut: &mut Vec<u64>, all: &mut Vec<u64>, action: &u64) -> Result<(), String> {
        all.push(*action);
        if *action != 7 {
            sut.push(*action);
        }
        ensure!(sut == all, "got {sut:?}, expected {all:?}");
        Ok(())
    }
}

#[test]
fn values_in_a_message_do_not_stop_shrinking() {
    for seed in 0..50 {
        let result = check_stateful(Config::default().seed(seed), 30, &Forgetful);
        let actions = result.map_or_else(|failure| failure.actions, |_| vec![]);
        assert_eq!(actions, [7], "seed {seed}");
    }
}

#[test]
fn a_panic_keeps_the_actions_that_led_to_it() -> Result<(), String> {
    let failure = check_stateful(Config::default(), 20, &PanickingCounter)
        .err()
        .ok_or_else(|| "expected a failure".to_owned())?;
    assert_eq!(failure.actions, vec![true; 3]);
    assert!(failure.message.ends_with("counted to 3"), "{failure}");

    let violation = explore(&PanickingCounter, 100)
        .err()
        .ok_or_else(|| "expected a violation".to_owned())?;
    assert_eq!(violation.trace, vec![true; 3]);
    Ok(())
}

#[test]
fn a_check_that_checked_nothing_does_not_pass() -> Result<(), String> {
    // Eight choices are needed, but there are only three.
    let mut reached = 0;
    let result = check(Config::default().max_choices(3), |_: [u8; 8]| {
        reached += 1;
        Ok(())
    });
    assert_eq!(reached, 0);
    assert!(result.is_err_and(|f| f.message.contains("nothing was checked")));
    assert!(check_tape(Config::default().cases(0), |_| Ok(())).is_err());
    assert!(check_stateful(Config::default().max_choices(1), 5, &PanickingCounter).is_err());

    // Only cases that were checked count.
    let mut reached = 0;
    let pass = check(Config::default().max_choices(8), |_: Vec<u16>| {
        reached += 1;
        Ok(())
    })
    .map_err(|e| e.to_string())?;
    assert_eq!(pass.cases_run, reached);
    assert!((1..200).contains(&reached), "{reached}");
    Ok(())
}

/// What a crash can leave of `paths` after `run`, on every tape that matters.
fn after_crash(paths: &[&str], run: impl Fn(&SimEnv) -> std::io::Result<()>) -> CrashStates {
    let mut found = BTreeSet::new();
    // Three choices of at most 3 for each of up to four changes.
    for number in 0..4_u64.pow(6) {
        let env = SimEnv::seeded(1);
        assert!(run(&env).is_ok());
        let tape = (0..6).map(|at| number / 4_u64.pow(at) % 4).collect();
        env.fs().crash_with_tape(&mut Tape::replay(tape));
        found.insert(paths.iter().map(|path| env.read(path).ok()).collect());
    }
    found
}

type CrashStates = BTreeSet<Vec<Option<Vec<u8>>>>;

fn left(bytes: &[u8]) -> Vec<Option<Vec<u8>>> {
    vec![Some(bytes.to_vec())]
}

#[test]
fn a_crash_can_leave_whatever_a_disk_can() {
    // The old name still leads to the file that was being changed.
    let renamed = after_crash(&["a"], |fs| {
        fs.write_atomic("a", b"old")?;
        fs.write("a", b"new")?;
        fs.rename("a", "b")
    });
    let replaced = after_crash(&["a"], |fs| {
        fs.write_atomic("a", b"old")?;
        fs.write("a", b"new")?;
        fs.write_atomic("tmp", b"next")?;
        fs.rename("tmp", "a")
    });
    let removed = after_crash(&["a"], |fs| {
        fs.write_atomic("a", b"old")?;
        fs.write("a", b"new")?;
        fs.remove("a")
    });
    for states in [&renamed, &replaced, &removed] {
        for bytes in [&b"old"[..], b"ne", b"new"] {
            assert!(states.contains(&left(bytes)), "{bytes:?} in {states:?}");
        }
    }
    assert!(replaced.contains(&left(b"next")) && !replaced.contains(&vec![None]));

    let recreated = after_crash(&["a"], |fs| {
        fs.write_atomic("a", b"old")?;
        fs.remove("a")?;
        fs.write("a", b"new")
    });
    assert!(recreated.contains(&vec![None]) && recreated.contains(&left(b"old")));
    let twice = after_crash(&["a"], |fs| {
        fs.write("a", b"one")?;
        fs.write("a", b"two")
    });
    assert!(twice.contains(&left(b"one")) && twice.contains(&left(b"tw")));

    // A synced file is somewhere, and only in one place.
    let moved = after_crash(&["a", "b", "c"], |fs| {
        fs.write_atomic("a", b"x")?;
        fs.rename("a", "b")?;
        fs.rename("b", "c")
    });
    let once = |state: &Vec<Option<Vec<u8>>>| state.iter().flatten().count() == 1;
    assert!(moved.len() == 3 && moved.iter().all(once), "{moved:?}");

    // After syncing only the new name, the old one may be left, with the bytes from then.
    let halfway = after_crash(&["a", "b"], |fs| {
        fs.write_atomic("a", b"x")?;
        fs.rename("a", "b")?;
        fs.sync_file("b")?;
        fs.write_atomic("b", b"y")
    });
    let old = |bytes: Option<&[u8]>| vec![bytes.map(<[u8]>::to_vec), Some(b"y".to_vec())];
    assert_eq!(halfway, BTreeSet::from([old(None), old(Some(b"x"))]));

    // Also if it had another name in between.
    let chain = after_crash(&["a", "b", "c"], |fs| {
        fs.write("a", b"x")?;
        fs.rename("a", "b")?;
        fs.rename("b", "c")?;
        fs.sync_file("c")
    });
    assert!(
        chain.iter().all(|state| state[2].as_deref() == Some(b"x")),
        "{chain:?}"
    );

    // Whatever was synced stays.
    let synced = after_crash(&["a", "b"], |fs| {
        fs.write("tmp", b"x")?;
        fs.rename("tmp", "a")?;
        fs.write("b", b"y")?;
        fs.sync_file("a")?;
        fs.write("b", b"z")?;
        fs.sync_all()
    });
    let all = vec![Some(b"x".to_vec()), Some(b"z".to_vec())];
    assert_eq!(synced, BTreeSet::from([all]));
}

#[test]
fn both_names_left_by_a_crash_are_files_of_their_own() -> std::io::Result<()> {
    let halfway = || {
        let env = SimEnv::seeded(1);
        env.write_atomic("tmp", b"good")?;
        env.rename("tmp", "final")?;
        env.sync_file("final")?;
        Ok::<_, std::io::Error>(env)
    };
    for torn in [false, true] {
        let env = halfway()?;
        if torn {
            env.fs().crash_with_tape(&mut Tape::replay(vec![0]));
        } else {
            env.fs().crash();
        }
        env.write("tmp", b"zz")?;
        assert_eq!(env.read("final")?, b"good");
        env.rename("tmp", "bad")?;
        env.fs().crash_with_tape(&mut Tape::replay(vec![2, 1]));
        assert_eq!(env.read("final")?, b"good");
    }
    Ok(())
}

#[test]
fn the_simulated_files_behave_like_real_ones() -> Result<(), String> {
    fn run(fs: &impl Fs, dir: &str) -> Result<Vec<String>, String> {
        let at = |name: &str| format!("{dir}/{name}");
        let mut seen = Vec::new();
        let mut see = |what: &str, result: std::io::Result<Vec<String>>| {
            let names = result.map(|paths| {
                let names = paths.iter().map(|path| path.rsplit('/').next());
                names
                    .map(|name| name.map(str::to_owned))
                    .collect::<Vec<_>>()
            });
            seen.push(format!("{what}: {:?}", names.map_err(|_| "error")));
        };
        let none = |result: std::io::Result<()>| result.map(|()| Vec::new());
        see("missing folder", fs.list_dir(&at("data")));
        see("write", none(fs.write(&at("data/b"), b"b")));
        see(
            "write below",
            none(fs.write_atomic(&at("data/deep/c"), b"c")),
        );
        see("write", none(fs.write(&at("data/a"), b"a")));
        see("list", fs.list_dir(&at("data")));
        see("list a file", fs.list_dir(&at("data/a")));
        see("write to a folder", none(fs.write(&at("data/deep"), b"")));
        see("write below a file", none(fs.write(&at("data/a/x"), b"")));
        see("rename", none(fs.rename(&at("data/a"), &at("new/a"))));
        see(
            "rename nothing",
            none(fs.rename(&at("data/a"), &at("other/a"))),
        );
        see("nothing was created", fs.list_dir(&at("other")));
        see("list", fs.list_dir(&at("new")));
        see("remove", none(fs.remove(&at("new/a"))));
        see("remove nothing", none(fs.remove(&at("new/a"))));
        see("empty folder", fs.list_dir(&at("new")));
        let exists =
            ["new", "data/deep", "data/deep/c", "data/a", "other"].map(|p| fs.exists(&at(p)));
        fs.sync_all().map_err(|e| e.to_string())?;
        seen.push(format!("{exists:?}"));
        Ok(seen)
    }
    let folder = std::env::temp_dir().join(format!("prova-same-{}", std::process::id()));
    drop(std::fs::remove_dir_all(&folder));
    std::fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
    let real = run(&RealEnv, &folder.to_string_lossy());
    drop(std::fs::remove_dir_all(&folder));
    assert_eq!(run(&SimEnv::seeded(1), "folder")?, real?);
    Ok(())
}

#[test]
fn a_failed_write_can_destroy_the_old_contents() -> Result<(), String> {
    let env = SimEnv::seeded(1);
    env.write_atomic("a", b"old").map_err(|e| e.to_string())?;
    env.fs().add_fail_op(env.fs().op_count());
    assert!(env.write("a", b"new").is_err());
    assert_eq!(env.read("a").ok().as_deref(), Some(&b""[..]));
    env.fs().add_fail_op(env.fs().op_count());
    assert!(env.write_atomic("a", b"new").is_err());
    env.fs().crash();
    assert_eq!(env.read("a").ok().as_deref(), Some(&b"old"[..]));
    Ok(())
}

#[cfg(unix)]
#[test]
fn an_atomic_write_keeps_the_permissions() -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("prova-mode-{}", std::process::id()));
    let path = dir.join("secret");
    let name = path.to_string_lossy();
    RealEnv.write_atomic(&name, b"one")?;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
    RealEnv.write_atomic(&name, b"two")?;
    let mode = std::fs::metadata(&path)?.permissions().mode();
    std::fs::remove_dir_all(&dir)?;
    assert_eq!(mode & 0o777, 0o600);
    Ok(())
}

#[test]
fn shrinking_does_not_hide_the_failure_behind_a_tape_that_is_too_short() -> Result<(), String> {
    let sum = |a: u64, b: u64| {
        ensure!(a + b < 150, "the sum of {a} and {b} is too large");
        Ok(())
    };
    let words = check_tape(Config::default(), |tape| {
        let a = tape.draw_u64(100).ok_or("the tape is empty")?;
        sum(a, tape.draw_u64(100).ok_or("the tape is empty")?)
    });
    #[allow(clippy::unwrap_used)]
    let panics = check_tape(Config::default(), |tape| {
        let a = tape.draw_u64(100).unwrap();
        sum(a, tape.draw_u64(100).unwrap())
    });
    for result in [words, panics] {
        let failure = result.err().ok_or("expected a failure")?;
        assert_eq!(failure.choices.len(), 2, "{failure}");
        assert_eq!(failure.choices.iter().sum::<u64>(), 150, "{failure}");
        assert!(failure.message.contains("the sum of"));
    }

    // A run may still end where its tape does, which is what makes it short.
    let steps = check_tape(Config::default(), |tape| {
        let mut sum = 0;
        for _ in 0..70 {
            sum += tape.draw_u64(9).unwrap_or(0);
        }
        ensure!(sum < 18, "reached {sum}");
        Ok(())
    });
    let choices = steps.err().ok_or("expected a failure")?.choices;
    assert!(choices.len() < 7, "{choices:?}");
    Ok(())
}

#[test]
fn a_property_that_changes_its_mind_does_not_break_shrinking() {
    for seed in 0..200 {
        let mut mood = Rng64::seeded(seed);
        drop(check_tape(Config::default().seed(seed), |tape| {
            for _ in 0..4 {
                let large = tape.draw_u64(1_000).unwrap_or(0) > 100;
                ensure!(!large || mood.range_inclusive(2) > 0, "sometimes");
            }
            Ok(())
        }));
    }
}

struct Nothing;

impl Checkable for Nothing {
    fn from_tape(_tape: &mut Tape) -> Option<Self> {
        None
    }

    fn exhaustive() -> Option<Vec<Self>> {
        Some(Vec::new())
    }
}

impl Model for Nothing {
    type State = u8;
    type Action = ();

    fn init(&self) -> Vec<u8> {
        Vec::new()
    }

    fn actions(&self, _state: &u8) -> Vec<()> {
        Vec::new()
    }

    fn step(&self, state: &u8, (): &()) -> u8 {
        *state
    }

    fn invariant(&self, _state: &u8) -> Result<(), String> {
        Err("never reached".to_owned())
    }
}

#[test]
fn an_empty_domain_does_not_pass() {
    assert!(check(Config::default(), |_: Nothing| Ok(())).is_err());
    assert!(explore(&Nothing, 10).is_ok_and(|report| report.truncated));
}

struct Leaky;

struct Leak(u8);

impl Drop for Leak {
    fn drop(&mut self) {
        assert!(std::thread::panicking() || self.0 < 2, "leaked");
    }
}

impl Stateful for Leaky {
    type Sut = Leak;
    type Reference = ();
    type Action = bool;

    fn init(&self) -> Result<(Leak, ()), String> {
        Ok((Leak(0), ()))
    }

    fn draw_action(&self, _reference: &(), tape: &mut Tape) -> Option<bool> {
        tape.draw_bool()
    }

    fn step(&self, sut: &mut Leak, _reference: &mut (), up: &bool) -> Result<(), String> {
        sut.0 = sut.0.saturating_add(u8::from(*up));
        Ok(())
    }
}

#[test]
fn a_panic_while_dropping_keeps_the_actions() -> Result<(), String> {
    // The largest number of steps must not be allocated at once.
    let failure = check_stateful(Config::default(), usize::MAX, &Leaky)
        .err()
        .ok_or("expected a failure")?;
    assert_eq!(failure.actions, [true, true]);
    assert!(failure.message.ends_with("leaked"), "{failure}");
    Ok(())
}
