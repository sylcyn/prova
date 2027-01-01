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
                // A second panic before the first was caught usually ends the program.
                if let Some(first) = TEXT.replace(Some(text)) {
                    eprintln!("{first}");
                    usual(info);
                }
            }));
        });
    }
    // Of a panic that is going on around this call, if it comes from a `Drop`.
    let outer = TEXT.take();
    DEPTH.set(DEPTH.get() + 1);
    let result = catch_unwind(AssertUnwindSafe(f));
    DEPTH.set(DEPTH.get() - 1);
    let own = TEXT.take();
    if std::thread::panicking() {
        TEXT.set(outer);
    }
    result.unwrap_or_else(|payload| {
        // Without a place, if someone else has replaced the hook.
        let text = payload.downcast_ref::<&str>().copied();
        let text = text.or_else(|| payload.downcast_ref::<String>().map(String::as_str));
        let text = text.map_or_else(|| "panicked".to_owned(), |text| format!("panicked: {text}"));
        Err(own.unwrap_or(text))
    })
}

/// Kani reports panics itself.
#[cfg(kani)]
pub fn caught<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    f()
}
