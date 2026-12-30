# Prova

Prova is a zero-dependency deterministic verification, capability injection, and finite-state model
checking library for Rust.

This file is for agents. The first part is about helping a developer use Prova in their application.
The last part is about changing Prova itself. The [README](README.md) and [`examples/`](examples/)
show every feature, so read them instead of guessing an API.

## Help the developer learn

The developer should be able to explain and maintain their checks without you.

1. Start with the invariant that must never break, such as "an interrupted write never leaves a
   corrupt file". That decides what to check.
2. Read how the code uses clocks, files, randomness and state before suggesting a capability or
   model.
3. Make the smallest change that works: one capability boundary, one invariant and one failing-then-
   passing test. Then expand.
4. Say why, in a sentence or two, when you first introduce an idea: why explicit capabilities beat
   ambient globals, why `crash_with_tape` catches torn writes that `crash` misses, why a choice tape
   shrinks schedules and inputs together.
5. Show them a real failure first (or a minimal shrunk trace), so they see the check actually catch a
   bug.
6. Name what is left for them to do, such as copying [`clippy.toml`](clippy.toml) to guard against
   new ambient calls.

## Decisions that belong to the developer

Explain the choice, recommend one and ask. Do not decide these silently:

| Decision | What to tell them |
| --- | --- |
| Explicit capabilities vs. `scoped::provide` | Passing `env: &(impl Clock + Fs)` keeps side effects visible in signatures and works across threads. `scoped::provide` avoids signature changes on one thread. Recommend explicit by default. |
| Whether to enforce `clippy.toml` | Copying `disallowed-methods` catches accidental `SystemTime::now` or `std::fs` calls at lint time, but existing direct callers need adapting or `#[allow]`. |
| Crash durability guarantee | Clean `crash()` drops unsynced writes; `crash_with_tape()` also injects torn partial writes. Decide which failure modes the storage format must survive. |
| State-space bound vs. sampling | `explore` proves invariants exhaustively up to `max_states`; `check_stateful` samples and shrinks larger state spaces. |

## Pick the right part

| To | Use |
| --- | --- |
| Pass clock, files, entropy or fault hooks explicitly | `Clock`, `Fs`, `Entropy`, `Faults` with `RealEnv` / `SimEnv` |
| Swap capabilities on one thread without changing signatures | `scoped::provide` |
| Test power loss and torn writes without touching disk | `SimFs::crash` and `SimFs::crash_with_tape` |
| Check a small finite type exhaustively | `check` + `check_enum!` |
| Fuzz and shrink inputs or multi-step schedules | `check` or `check_tape` + `ensure!` |
| Verify every named error path | `check_fault_points` |
| Test a large stateful implementation against a reference | `Stateful` + `check_stateful` |
| Find the shortest counterexample in a finite protocol | `Model` + `explore` |

## Write good checks

- Express invariants with `ensure!`, returning clear failure messages that include the state values.
  `assert!` works too, also inside the code under test. Create state inside the closure, so that a panic
  cannot leave it half changed for the next case.
- After a `rename`, call `sync_file` for the new and the old name, and after a `remove` for the removed
  one. `sync_all` covers everything that was changed.
- Prefer explicit capabilities (`env: &(impl Clock + Fs)`) over `scoped::provide` for new code.
- Keep `Config::seed` fixed in tests so failures reproduce identically across machines and runs.
- When `check` or `check_stateful` fails, save the shrunk `choices` vector as a targeted regression
  test with `Tape::replay`. If `check` tried every value, as for `u8` or a small enum, test the failing
  value itself instead.

```rust
let pass = check_tape(Config::default().cases(200).seed(11), |tape| {
    let env = SimEnv::seeded(1);
    env.write_atomic("state.bin", b"v1").map_err(|e| e.to_string())?;
    env.fs().crash_with_tape(tape);
    ensure!(env.read("state.bin").ok().as_deref() == Some(b"v1"), "lost atomic write");
    Ok(())
})?;
```

## Rules to keep

- Never use `Entropy` for cryptographic keys, nonces or tokens. It is non-cryptographic; use the OS
  CSPRNG directly for secrets.
- Never change a seed, reduce `cases` or weaken an invariant just to make a failing check pass.
  Shrink the failure and fix the underlying bug.
- Never leave `unsafe`, `.unwrap()`, `.expect()` or `panic!()` in library code.
- Keep `prova` zero-dependency (`[dependencies]` empty, pure `std`).
- Do not claim more than Prova does. Sampled runs (`check_tape`, `check_stateful`) and bounded BFS
  (`explore`) find bugs quickly, but are not unbounded formal proofs; use `cfg(kani)` for symbolic
  proofs over small pure functions.

## Change Prova itself

- Keep `[dependencies]` empty. Do not add external crates without asking the maintainer.
- Add a test that fails without your change. Update the README or `examples/` if users will notice
  it.
- Start commit messages with a prefix such as `feat:`, `fix:` or `docs:`. Add `!` for a breaking
  change.
- Run these before a push:

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

Also run the examples (`cargo run --example capabilities`, `properties`, `crash_recovery`,
`model_checking`), and the tests with the `rust-version` in `Cargo.toml`. If you change `src/tape.rs`,
`src/check.rs` or `src/stateful.rs`, run `cargo kani` on `src/proofs.rs` as well.
