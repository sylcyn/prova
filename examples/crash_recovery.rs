//! Verifying crash safety under torn writes (`crash_with_tape`) and injected I/O faults.
//!
//! Run with `cargo run --example crash_recovery`.

use std::io;

use prova::{Config, Faults, Fs, SimEnv, check_fault_points, check_tape, ensure};

/// Stores a framed record `[len: u8][payload...]` using atomic replacement.
fn save_framed_atomic(env: &(impl Fs + Faults), payload: &[u8]) -> io::Result<()> {
    let mut framed = Vec::with_capacity(1 + payload.len());
    let len = u8::try_from(payload.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "payload too long"))?;
    framed.push(len);
    framed.extend_from_slice(payload);

    if env.should_fail("before_atomic_write") {
        return Err(io::Error::other("injected failure before atomic write"));
    }
    env.write_atomic("state.bin", &framed)
}

/// Validates that `state.bin`, if present, is a complete framed record (never torn).
fn verify_framed(env: &impl Fs) -> Result<Option<Vec<u8>>, String> {
    if !env.exists("state.bin") {
        return Ok(None);
    }
    let raw = env.read("state.bin").map_err(|e| e.to_string())?;
    ensure!(!raw.is_empty(), "torn empty file on disk");
    let expected = usize::from(raw[0]);
    ensure!(
        raw.len() == 1 + expected,
        "torn record: header says {expected} byte(s), found {}",
        raw.len() - 1
    );
    Ok(Some(raw[1..].to_vec()))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Atomic updates survive arbitrary torn-write crashes across a choice-tape simulation.
    let pass = check_tape(Config::default().cases(200).seed(11), |tape| {
        let env = SimEnv::seeded(1);
        let ops = tape.draw_range(1, 12).unwrap_or(1);
        for _ in 0..ops {
            let payload = tape.draw_bytes(16).unwrap_or_default();
            let _ = save_framed_atomic(&env, &payload);
            if tape.draw_bool().unwrap_or(false) {
                env.fs().crash_with_tape(tape);
                let _ = verify_framed(&env)?;
            }
        }
        Ok(())
    })?;
    println!(
        "Atomic framed store survived {} torn-crash simulations",
        pass.cases_run
    );

    // 2. Sweep every named fault point during an update and confirm the stored file stays valid.
    let pass = check_fault_points(5, &["before_atomic_write"], |env| {
        env.write_atomic("state.bin", b"\x07initial")
            .map_err(|e| e.to_string())?;
        let _ = save_framed_atomic(env, b"second");
        let persisted = verify_framed(env)?;
        ensure!(
            persisted.as_deref() == Some(b"initial") || persisted.as_deref() == Some(b"second"),
            "unexpected state after fault: {persisted:?}"
        );
        Ok(())
    })?;
    println!("Fault sweep passed across {} scenario(s)", pass.cases_run);

    // 3. Contrast: an unbuffered overwrite is caught immediately by `crash_with_tape`.
    let caught = check_tape(Config::default().cases(200).seed(3), |tape| {
        let env = SimEnv::seeded(1);
        env.write("state.bin", b"\x04good")
            .map_err(|e| e.to_string())?;
        env.fs().crash_with_tape(tape);
        let _ = verify_framed(&env)?;
        Ok(())
    });
    if let Err(failure) = caught {
        println!("Torn unbuffered write caught and shrunk: {failure}");
    }
    Ok(())
}
