//! Explicit capabilities (`Clock`, `Fs`, `Entropy`) with `SimEnv`, plus optional `scoped::provide`.
//!
//! Run with `cargo run --example capabilities`.

use std::io;

use prova::{Clock, Entropy, Fs, SimEnv, scoped};

/// Business logic declares its capabilities explicitly in the signature.
fn record_snapshot(env: &(impl Clock + Entropy + Fs), label: &str) -> io::Result<String> {
    let ts = env.now_ms();
    let tag = env.next_u64() & 0xffff;
    let path = format!("snapshots/{ts}-{tag:04x}.txt");
    let body = format!("{ts}:{label}");
    env.write_atomic(&path, body.as_bytes())?;
    Ok(path)
}

/// Code that cannot thread an `env` parameter can read from `scoped` (falling back to `RealEnv`).
fn stamped_label(label: &str) -> String {
    format!("{}:{label}", scoped::now_ms())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Explicit capabilities: deterministic clock, entropy, and virtual filesystem.
    let sim = SimEnv::at(1_700_000_000_000, 7);
    let first = record_snapshot(&sim, "boot")?;
    sim.advance_ms(250);
    let second = record_snapshot(&sim, "ready")?;

    // Unsynced buffered write disappears on crash; atomic snapshots survive.
    sim.write("snapshots/scratch.tmp", b"in-flight")?;
    sim.fs().crash();

    assert!(sim.exists(&first));
    assert!(sim.exists(&second));
    assert!(!sim.exists("snapshots/scratch.tmp"));
    println!(
        "Durable snapshots after crash: {:?}",
        sim.list_dir("snapshots")?
    );

    // 2. Scoped fallback when passing `env` directly is impractical.
    let stamped = scoped::provide(sim, || stamped_label("scoped-event"));
    println!("Scoped event: {stamped}");
    Ok(())
}
