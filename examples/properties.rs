//! Exhaustive finite-domain checks, choice-tape property shrinking, and deterministic replay.
//!
//! Run with `cargo run --example properties`.

use prova::{Checkable, Config, Tape, check, check_enum, ensure};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Level {
    Debug,
    Info,
    Warn,
    Error,
}

check_enum!(Level => Level::Debug, Level::Info, Level::Warn, Level::Error);

const fn rank(level: Level) -> u8 {
    match level {
        Level::Debug => 1,
        Level::Info => 2,
        Level::Warn => 3,
        Level::Error => 4,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Small finite domains are checked exhaustively without sampling.
    let pass = check(Config::default(), |level: Level| {
        ensure!(rank(level) >= 1 && rank(level) <= 4, "rank out of range");
        Ok(())
    })?;
    println!(
        "Checked Level exhaustively: {} case(s), exhaustive={}",
        pass.cases_run, pass.exhaustive
    );

    // 2. Larger domains sample from a seeded choice tape and shrink any failure automatically.
    let pass = check(Config::default().cases(300).seed(99), |xs: Vec<i16>| {
        let mut sorted = xs.clone();
        sorted.sort_unstable();
        ensure!(sorted.len() == xs.len(), "sort changed length");
        ensure!(
            sorted.windows(2).all(|w| w[0] <= w[1]),
            "output is not sorted"
        );
        Ok(())
    })?;
    println!("Checked Vec<i16> sorting across {} cases", pass.cases_run);

    // 3. Demonstrate shrinking a deliberate bug and replaying the minimal choice tape.
    let result = check(Config::default().cases(500).seed(7), |xs: Vec<u16>| {
        ensure!(xs.iter().all(|&v| v < 50), "found element >= 50");
        Ok(())
    });
    if let Err(failure) = result {
        println!("Shrunk counterexample: {failure}");
        let mut replay = Tape::replay(failure.choices);
        let minimal = Vec::<u16>::from_tape(&mut replay);
        println!("Replayed minimal input: {minimal:?}");
    }
    Ok(())
}
