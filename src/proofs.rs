//! Machine-checked Kani proofs verifying `prova`'s own core primitives and symbolic bridge.
//!
//! Run with `cargo kani`. Excluded from ordinary builds.

use crate::check::{Config, check, check_tape};
use crate::tape::Rng64;

#[kani::proof]
fn rng_range_never_exceeds_bound() {
    let seed: u64 = kani::any();
    let max: u64 = kani::any();
    // Avoid rejecting modulo bias loop on huge spans in bounded Kani unwinding.
    kani::assume(max <= 1024);
    let mut rng = Rng64::seeded(seed);
    let value = rng.range_inclusive(max);
    assert!(value <= max);
}

#[kani::proof]
fn check_symbolic_bridge_covers_bool() {
    let result = check(Config::default(), |b: bool| {
        if b || !b {
            Ok(())
        } else {
            Err("unreachable".to_owned())
        }
    });
    assert!(result.is_ok());
}

#[kani::proof]
fn tape_draw_range_stays_within_bounds() {
    let low: u64 = kani::any();
    let span: u64 = kani::any();
    kani::assume(low <= 1_000 && span <= 1_000);
    let high = low + span;
    let result = check_tape(Config::default(), |tape| {
        if let Some(value) = tape.draw_range(low, high) {
            assert!(value >= low && value <= high);
        }
        Ok(())
    });
    assert!(result.is_ok());
}
