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
- **Crash-aware simulation.** `SimFs` separates buffered writes from durable `sync_all` state and
  simulates power loss with `crash()`.
- **Choice-tape shrinking.** One universal shrinker minimizes generated inputs, schedules, clock
  jumps and injected faults together.
- **Finite-state model checking.** `explore` runs breadth-first search over a `Model` and returns
  the shortest counterexample trace.
- **Kani bridge.** Under `cfg(kani)`, `check` and `check_tape` draw symbolically from `kani::any()`.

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
use prova::{Config, check};

check(Config::default(), |xs: Vec<u16>| {
    let mut sorted = xs.clone();
    sorted.sort();
    assert_eq!(sorted.len(), xs.len());
    Ok(())
})?;
```

Small finite domains (`bool`, `u8`, `i8`, `Option<bool>`, ...) are checked exhaustively. Larger
domains use a seeded choice tape and shrink any failure to a minimal reproducible choice sequence.

For stateful protocols and crash recovery, implement `Model` and call `explore(&model, max_states)`
to check every reachable state up to the limit and get the shortest failing action sequence.
