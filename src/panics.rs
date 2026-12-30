//! Turns panics of checked code into ordinary failures.

/// Runs `f` and returns a panic, such as one from `assert!`, as an error with its place.
///
/// Shrinking repeats a failure many times, so the panics of `f` are not printed.
#[cfg(not(kani))]
pub fn caught<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    use std::cell::{Cell, RefCell};
    use std::panic::{AssertUnwindSafe, catch_unwind, set_hook, take_hook};
    use std::sync::Once;

    static HOOK: Once = Once::new();
    thread_local! {
        static DEPTH: Cell<u32> = const { Cell::new(0) };
        static TEXT: RefCell<Option<String>> = const { RefCell::new(None) };
    }

    // The hook cannot be replaced during a panic. Such a run only prints more.
    if !std::thread::panicking() {
        HOOK.call_once(|| {
            let usual = take_hook();
            set_hook(Box::new(move |info| {
                if DEPTH.get() == 0 {
                    return usual(info);
                }
                let text = info.payload_as_str().unwrap_or("no message");
                let text = info.location().map_or_else(
                    || format!("panicked: {text}"),
                    |place| format!("panicked at {place}: {text}"),
                );
                TEXT.set(Some(text));
            }));
        });
    }
    TEXT.set(None);
    DEPTH.set(DEPTH.get() + 1);
    let result = catch_unwind(AssertUnwindSafe(f));
    DEPTH.set(DEPTH.get() - 1);
    result.unwrap_or_else(|_| Err(TEXT.take().unwrap_or_else(|| "panicked".to_owned())))
}

/// Kani reports panics itself.
#[cfg(kani)]
pub fn caught<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    f()
}
