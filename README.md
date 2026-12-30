<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sylcyn/prova/main/.github/prova-white.svg">
    <img src="https://raw.githubusercontent.com/sylcyn/prova/main/.github/prova-black.svg" alt="" width="160">
  </picture>
  <br>
  Prova
</h1>

Prova is a zero-dependency deterministic verification, capability injection, and finite-state model
checking library for Rust.

- **Zero dependencies.** Pure `std`, fast builds, reproducible across targets.
- **Explicit capabilities.** Pass `Clock`, `Entropy`, `Fs` and `Faults` in signatures, or install a
  scoped simulation with `scoped::provide`.
- **Crash-aware simulation.** `SimFs` separates buffered writes and renames from durable `sync_file`
  state, with clean (`crash`) and torn-write (`crash_with_tape`) power-loss simulation.
- **Choice-tape shrinking.** One universal shrinker minimizes generated inputs, schedules, clock
  jumps and injected faults together. It also shrinks failures of `assert!` and other panics.
- **Stateful & finite-state checking.** `check_stateful` shrinks failing action sequences against a
  reference oracle, and `explore` runs breadth-first search over a `Model` to find the shortest
  counterexample trace.
- **Kani bridge.** Under `cfg(kani)`, `check`, `check_tape` and `check_stateful` draw symbolically
  from `kani::any()`.

## Install

```sh
cargo add prova
```

Or as a dev-dependency when you only use it in tests:

```sh
cargo add --dev prova
```

It needs Rust 1.95 or later.

## Capabilities

Prefer passing capabilities explicitly so side effects stay visible in function signatures:

```rust
use prova::{Clock, Fs, RealEnv, SimEnv};

fn save_record(env: &(impl Clock + Fs), body: &[u8]) -> std::io::Result<()> {
    let path = format!("record-{}.bin", env.now_ms());
    env.write_atomic(&path, body)
}

// Production
save_record(&RealEnv, b"data")?;

// Deterministic test
let sim = SimEnv::at(1_000, 42);
save_record(&sim, b"data")?;
sim.fs().crash();
assert!(sim.exists("record-1000.bin"));
```

A write, rename or removal survives a crash once you call `sync_file` for each name that it changed, or
`sync_all` for everything. `write_atomic` needs no further call.

When threading a capability parameter through a call stack is impractical, use `scoped::provide`:

```rust
use prova::{SimEnv, scoped};

let sim = SimEnv::at(5_000, 1);
scoped::provide(sim, || {
    assert_eq!(scoped::now_ms(), 5_000);
});
```

Copy [`clippy.toml`](clippy.toml) into your repository to forbid direct calls to
`std::time::SystemTime::now` and `std::fs::*` outside capability adapters.

## Property and state verification

```rust
use prova::{Config, check, ensure};

check(Config::default(), |xs: Vec<u16>| {
    let mut sorted = xs.clone();
    sorted.sort();
    ensure!(sorted.len() == xs.len(), "sort changed length");
    Ok(())
})?;
```

Small finite domains (`bool`, `u8`, `i8`, `Option<bool>`, enums via `check_enum!`, ...) are checked
exhaustively. Larger domains use a seeded choice tape and shrink any failure to a minimal
reproducible choice sequence. Tuples are sampled above 1,024 values. A check that never got to check
anything fails instead of passing.

For stateful protocols and crash recovery, implement `Model` and call `explore(&model, max_states)`
for breadth-first shortest traces, or implement `Stateful` and call `check_stateful` to shrink
failing action sequences against a reference oracle.

## Examples

Each example focuses on one pattern and runs directly with Cargo:

```sh
cargo run --example capabilities
cargo run --example properties
cargo run --example crash_recovery
cargo run --example model_checking
```
