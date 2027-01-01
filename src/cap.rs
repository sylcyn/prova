//! Explicit capability traits (`Clock`, `Entropy`, `Fs`, `Faults`), production and simulated
//! environments, and an optional thread-local `scoped` layer.
//!
//! Prefer passing capabilities explicitly in function signatures (`env: &(impl Clock + Fs)`). Use
//! [`scoped::provide`] when threading a capability parameter through a call stack is impractical.

use std::collections::{BTreeMap, BTreeSet};
use std::hash::{BuildHasher, Hasher};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::sim_fs::SimFs;
use crate::tape::{Rng64, Tape};

/// Time source in Unix milliseconds.
pub trait Clock {
    /// Returns the current time in milliseconds since 1970-01-01T00:00:00Z.
    fn now_ms(&self) -> u64;
}

/// Non-cryptographic source of randomness for IDs, jitter, and simulations.
///
/// For cryptographic keys or nonces, use the operating system CSPRNG directly.
pub trait Entropy {
    /// Produces a 64-bit random value.
    fn next_u64(&self) -> u64;

    /// Fills `dst` with random bytes.
    fn fill_bytes(&self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let bytes = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
}

/// Minimal filesystem capability for testable persistence and crash recovery.
pub trait Fs {
    /// Reads the entire file at `path`.
    fn read(&self, path: &str) -> io::Result<Vec<u8>>;
    /// Writes `bytes` to `path` (may be buffered until [`Self::sync_file`]).
    fn write(&self, path: &str, bytes: &[u8]) -> io::Result<()>;
    /// Atomically replaces `path` with `bytes` and syncs it to durable storage.
    fn write_atomic(&self, path: &str, bytes: &[u8]) -> io::Result<()>;
    /// Renames `from` to `to`, replacing `to` if it already exists.
    ///
    /// A crash can undo this until both names are synced with [`Self::sync_file`].
    fn rename(&self, from: &str, to: &str) -> io::Result<()>;
    /// Removes the file at `path`. A crash can undo this until [`Self::sync_file`].
    fn remove(&self, path: &str) -> io::Result<()>;
    /// Returns `true` if `path` exists.
    fn exists(&self, path: &str) -> bool;
    /// Lists the files directly in `dir`, without those in directories below it, in sorted order. Fails
    /// if `dir` does not exist.
    fn list_dir(&self, dir: &str) -> io::Result<Vec<String>>;
    /// Makes the current state of `path` durable: its bytes and name, or that it is gone.
    fn sync_file(&self, path: &str) -> io::Result<()>;
    /// Does the same as [`Self::sync_file`] for everything that was changed through this capability.
    fn sync_all(&self) -> io::Result<()>;
}

/// Named fault-injection points checked by code under test.
pub trait Faults {
    /// Returns `true` if the named fault point should trigger an error right now.
    fn should_fail(&self, point: &'static str) -> bool;
}

/// The directory that holds `path`.
fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

/// Makes the name of `path` durable. Only Unix needs this and lets a directory be synced.
fn sync_name(path: &Path) -> io::Result<()> {
    if !cfg!(unix) {
        return Ok(());
    }
    match std::fs::File::open(parent(path)) {
        Ok(dir) => dir.sync_all(),
        // The name is gone together with its directory.
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

/// Makes the bytes and the name of `path` durable, or that it is gone.
fn sync_path(path: &Path) -> io::Result<()> {
    // Windows cannot sync a directory, and syncs a file only for someone who may write to it.
    if cfg!(windows) && path.is_dir() {
        return Ok(());
    }
    let mut options = std::fs::OpenOptions::new();
    match options.read(true).write(cfg!(windows)).open(path) {
        Ok(file) => file.sync_all()?,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err),
    }
    sync_name(path)
}

/// What [`RealEnv`] has changed and not synced yet, for [`Fs::sync_all`]. Locked during a sync, so that
/// nobody else reports success before it is done.
fn unsynced() -> MutexGuard<'static, Unsynced> {
    static UNSYNCED: Mutex<Unsynced> = Mutex::new(Unsynced {
        paths: BTreeSet::new(),
        failed: None,
    });
    UNSYNCED.lock().unwrap_or_else(PoisonError::into_inner)
}

struct Unsynced {
    paths: BTreeSet<PathBuf>,
    /// An error that nobody has heard of yet. The system may report it only once, and a second sync then
    /// succeeds although the data is lost.
    failed: Option<io::Error>,
}

/// How many names to remember before syncing them, for a program that never does.
const MAX_UNSYNCED: usize = 10_000;

/// Notes a change. Comes after it, or a sync in between would forget it.
fn note(path: &str) -> io::Result<()> {
    let path = std::path::absolute(path)?;
    unsynced().add(path);
    Ok(())
}

impl Unsynced {
    fn add(&mut self, path: PathBuf) {
        self.paths.insert(path);
        if self.paths.len() > MAX_UNSYNCED {
            let result = sync_each(&mut self.paths, sync_path);
            self.failed = self.failed.take().or(result.err());
        }
    }

    /// Notes a rename. What was changed in a directory is now below its new name.
    fn moved(&mut self, from: PathBuf, to: PathBuf) {
        let inside = |path: &PathBuf| path.starts_with(&from) && *path != from;
        let below: Vec<_> = self.paths.extract_if(.., |path| inside(path)).collect();
        for path in below {
            if let Ok(rest) = path.strip_prefix(&from) {
                self.add(to.join(rest));
            }
        }
        self.add(from);
        self.add(to);
    }
}

/// Syncs all `paths` and keeps those that fail. Returns the first error.
fn sync_each(
    paths: &mut BTreeSet<PathBuf>,
    sync: impl Fn(&Path) -> io::Result<()>,
) -> io::Result<()> {
    let mut result = Ok(());
    paths.retain(|path| {
        let synced = sync(path);
        let failed = synced.is_err();
        if result.is_ok() {
            result = synced;
        }
        failed
    });
    result
}

/// How the names of unfinished files of [`Fs::write_atomic`] start.
const TEMPORARY: &str = ".prova-tmp-";

/// Gives the new `file` the permissions of the one at `path`, if there is one.
#[cfg_attr(not(unix), allow(unused_variables, clippy::unnecessary_wraps))]
fn keep_permissions(path: &Path, file: &std::fs::File) -> io::Result<()> {
    #[cfg(unix)]
    match std::fs::metadata(path) {
        Ok(old) => file.set_permissions(old.permissions())?,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err),
    }
    Ok(())
}

/// Creates the directories above `path`, so that a crash cannot take a synced file's directory.
fn create_parents(path: &Path) -> io::Result<()> {
    let dir = parent(path);
    let missing: Vec<_> = dir
        .ancestors()
        .take_while(|dir| !dir.as_os_str().is_empty() && !dir.exists())
        .collect();
    std::fs::create_dir_all(dir)?;
    missing.into_iter().try_for_each(sync_name)
}

/// Production environment backed directly by `std::time` and `std::fs`.
///
/// It remembers the names of files that it changed until they are synced, for [`Fs::sync_all`]. After
/// 10,000 names it syncs them itself.
///
/// [`Fs::write_atomic`] replaces the file by a new one. On Unix that keeps the permissions, but not the
/// owner. On Windows the new file gets the permissions of its directory. A symbolic link is replaced too,
/// and not the file that it points to.
#[derive(Debug, Clone, Copy, Default)]
pub struct RealEnv;

impl Clock for RealEnv {
    #[allow(clippy::disallowed_methods)]
    fn now_ms(&self) -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()
            .and_then(|d| u64::try_from(d.as_millis()).ok())
            .unwrap_or(0)
    }
}

impl Entropy for RealEnv {
    fn next_u64(&self) -> u64 {
        std::collections::hash_map::RandomState::new()
            .build_hasher()
            .finish()
    }
}

impl Fs for RealEnv {
    #[allow(clippy::disallowed_methods)]
    fn read(&self, path: &str) -> io::Result<Vec<u8>> {
        std::fs::read(path)
    }

    #[allow(clippy::disallowed_methods)]
    fn write(&self, path: &str, bytes: &[u8]) -> io::Result<()> {
        use std::io::Write as _;

        create_parents(Path::new(path))?;
        let mut file = std::fs::File::create(path)?;
        let result = file.write_all(bytes);
        drop(file);
        // Also after an error, because the old contents are gone.
        note(path)?;
        result
    }

    #[allow(clippy::disallowed_methods)]
    fn write_atomic(&self, path: &str, bytes: &[u8]) -> io::Result<()> {
        use std::io::Write as _;

        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

        let dest = Path::new(path);
        create_parents(dest)?;

        let pid = std::process::id();
        let mut last_err = None;
        for attempt in 0..32u32 {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp = parent(dest).join(format!("{TEMPORARY}{pid}-{seq}-{attempt}"));
            let mut file = match std::fs::OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&tmp)
            {
                Ok(file) => file,
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                    last_err = Some(err);
                    continue;
                }
                Err(err) => return Err(err),
            };
            let res = keep_permissions(dest, &file)
                .and_then(|()| file.write_all(bytes))
                .and_then(|()| file.sync_all());
            drop(file);
            if let Err(err) = res {
                let _ = std::fs::remove_file(&tmp);
                return Err(err);
            }
            if let Err(err) = std::fs::rename(&tmp, dest) {
                let _ = std::fs::remove_file(&tmp);
                return Err(err);
            }
            // The bytes are safe, but the name may not be yet. If this fails, `sync_all` tries again.
            note(path)?;
            return self.sync_file(path);
        }
        Err(last_err.unwrap_or_else(|| io::Error::other("failed to allocate unique temp file")))
    }

    #[allow(clippy::disallowed_methods)]
    fn rename(&self, from: &str, to: &str) -> io::Result<()> {
        // As in the simulation, but a missing file is an error before anything is created.
        std::fs::symlink_metadata(from)?;
        create_parents(Path::new(to))?;
        let (old, new) = (std::path::absolute(from)?, std::path::absolute(to)?);
        // A sync between these two would miss what is in a renamed directory.
        let mut unsynced = unsynced();
        std::fs::rename(from, to)?;
        unsynced.moved(old, new);
        Ok(())
    }

    #[allow(clippy::disallowed_methods)]
    fn remove(&self, path: &str) -> io::Result<()> {
        std::fs::remove_file(path)?;
        note(path)
    }

    fn exists(&self, path: &str) -> bool {
        Path::new(path).exists()
    }

    #[allow(clippy::disallowed_methods)]
    fn list_dir(&self, dir: &str) -> io::Result<Vec<String>> {
        let mut entries = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            if entry.file_type()?.is_file()
                // Another thread's `write_atomic`, or one that was interrupted.
                && !entry.file_name().to_string_lossy().starts_with(TEMPORARY)
                && let Some(text) = entry.path().to_str()
            {
                entries.push(text.replace('\\', "/"));
            }
        }
        entries.sort();
        Ok(entries)
    }

    fn sync_file(&self, path: &str) -> io::Result<()> {
        let path = std::path::absolute(path)?;
        let mut unsynced = unsynced();
        sync_path(&path)?;
        unsynced.paths.remove(&path);
        Ok(())
    }

    fn sync_all(&self) -> io::Result<()> {
        let mut unsynced = unsynced();
        let result = sync_each(&mut unsynced.paths, sync_path);
        unsynced.failed.take().map_or(result, Err)
    }
}

impl Faults for RealEnv {
    fn should_fail(&self, _point: &'static str) -> bool {
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FaultRule {
    Always,
    OnHit(u64),
}

#[derive(Debug, Default)]
struct FaultState {
    rules: BTreeMap<&'static str, FaultRule>,
    hits: BTreeMap<&'static str, u64>,
}

/// Deterministic, cheap-to-clone simulation environment implementing [`Clock`], [`Entropy`],
/// [`Fs`], and [`Faults`].
///
/// Cloning shares the underlying clock, RNG, virtual filesystem, and fault table.
#[derive(Debug, Clone)]
pub struct SimEnv {
    now_ms: Arc<AtomicU64>,
    rng: Arc<Mutex<Rng64>>,
    fs: SimFs,
    faults: Arc<Mutex<FaultState>>,
}

impl SimEnv {
    /// Creates a deterministic simulation starting at `t = 0` with the given RNG `seed`.
    pub fn seeded(seed: u64) -> Self {
        Self::at(0, seed)
    }

    /// Creates a deterministic simulation starting at `start_ms` with the given RNG `seed`.
    pub fn at(start_ms: u64, seed: u64) -> Self {
        Self {
            now_ms: Arc::new(AtomicU64::new(start_ms)),
            rng: Arc::new(Mutex::new(Rng64::seeded(seed))),
            fs: SimFs::new(),
            faults: Arc::new(Mutex::new(FaultState::default())),
        }
    }

    /// Sets the simulated clock to `ms`.
    pub fn set_time_ms(&self, ms: u64) {
        self.now_ms.store(ms, Ordering::Relaxed);
    }

    /// Advances the simulated clock by `delta_ms` (saturating at `u64::MAX`).
    pub fn advance_ms(&self, delta_ms: u64) {
        let _ = self
            .now_ms
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |now| {
                Some(now.saturating_add(delta_ms))
            });
    }

    /// Steps the simulated clock by a signed offset drawn from `tape` within
    /// `-max_back_ms..=max_forward_ms` (saturating at `0` and `u64::MAX`).
    pub fn step_clock_from_tape(&self, tape: &mut Tape, max_back_ms: u64, max_forward_ms: u64) {
        if max_back_ms > 0 && tape.draw_bool().unwrap_or(false) {
            let back = tape.draw_u64(max_back_ms).unwrap_or(0);
            let _ = self
                .now_ms
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |now| {
                    Some(now.saturating_sub(back))
                });
        } else {
            let fwd = tape.draw_u64(max_forward_ms).unwrap_or(0);
            self.advance_ms(fwd);
        }
    }

    /// Returns a handle to the in-memory crash-simulating filesystem.
    pub const fn fs(&self) -> &SimFs {
        &self.fs
    }

    fn lock_faults(&self) -> MutexGuard<'_, FaultState> {
        self.faults.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Causes every check of `point` to fail until cleared.
    pub fn fail_on(&self, point: &'static str) {
        self.lock_faults().rules.insert(point, FaultRule::Always);
    }

    /// Causes only the `hit`-th check of `point` (0-based) to fail.
    pub fn fail_on_hit(&self, point: &'static str, hit: u64) {
        self.lock_faults()
            .rules
            .insert(point, FaultRule::OnHit(hit));
    }

    /// Clears all configured fault rules and hit counters.
    pub fn clear_faults(&self) {
        let mut state = self.lock_faults();
        state.rules.clear();
        state.hits.clear();
    }

    /// Returns how many times `point` has been checked so far.
    pub fn fault_hits(&self, point: &'static str) -> u64 {
        self.lock_faults().hits.get(point).copied().unwrap_or(0)
    }
}

impl Clock for SimEnv {
    fn now_ms(&self) -> u64 {
        self.now_ms.load(Ordering::Relaxed)
    }
}

impl Entropy for SimEnv {
    fn next_u64(&self) -> u64 {
        self.rng
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .next_u64()
    }
}

impl Fs for SimEnv {
    fn read(&self, path: &str) -> io::Result<Vec<u8>> {
        self.fs.read(path)
    }

    fn write(&self, path: &str, bytes: &[u8]) -> io::Result<()> {
        self.fs.write(path, bytes)
    }

    fn write_atomic(&self, path: &str, bytes: &[u8]) -> io::Result<()> {
        self.fs.write_atomic(path, bytes)
    }

    fn rename(&self, from: &str, to: &str) -> io::Result<()> {
        self.fs.rename(from, to)
    }

    fn remove(&self, path: &str) -> io::Result<()> {
        self.fs.remove(path)
    }

    fn exists(&self, path: &str) -> bool {
        self.fs.exists(path)
    }

    fn list_dir(&self, dir: &str) -> io::Result<Vec<String>> {
        self.fs.list_dir(dir)
    }

    fn sync_file(&self, path: &str) -> io::Result<()> {
        self.fs.sync_file(path)
    }

    fn sync_all(&self) -> io::Result<()> {
        self.fs.sync_all()
    }
}

impl Faults for SimEnv {
    fn should_fail(&self, point: &'static str) -> bool {
        let mut state = self.lock_faults();
        let entry = state.hits.entry(point).or_insert(0);
        let hit = *entry;
        *entry = hit.saturating_add(1);
        match state.rules.get(point).copied() {
            Some(FaultRule::Always) => true,
            Some(FaultRule::OnHit(target)) => hit == target,
            None => false,
        }
    }
}

/// Optional thread-local capability scope (`provide`), falling back to [`RealEnv`] when no
/// [`SimEnv`] is active on the current thread.
pub mod scoped {
    use std::cell::RefCell;

    use super::{Clock, Entropy, Faults, Fs, RealEnv, SimEnv};

    thread_local! {
        static STACK: RefCell<Vec<SimEnv>> = const { RefCell::new(Vec::new()) };
    }

    struct PopGuard;

    impl Drop for PopGuard {
        fn drop(&mut self) {
            STACK.with(|stack| {
                let _ = stack.borrow_mut().pop();
            });
        }
    }

    /// Runs `f` with `env` installed as the active capability environment on the current thread.
    ///
    /// Nested calls stack cleanly and restore the previous environment even if `f` panics.
    pub fn provide<R>(env: SimEnv, f: impl FnOnce() -> R) -> R {
        STACK.with(|stack| stack.borrow_mut().push(env));
        let _guard = PopGuard;
        f()
    }

    /// Returns a clone of the active [`SimEnv`] on this thread, if any.
    pub fn current() -> Option<SimEnv> {
        STACK.with(|stack| stack.borrow().last().cloned())
    }

    /// Reads the current time in milliseconds from the active [`SimEnv`], or [`RealEnv`].
    pub fn now_ms() -> u64 {
        current().map_or_else(|| RealEnv.now_ms(), |env| env.now_ms())
    }

    /// Checks a named fault point against the active [`SimEnv`], or returns `false`.
    pub fn should_fail(point: &'static str) -> bool {
        current().is_some_and(|env| env.should_fail(point))
    }

    /// Runs `f` with the active [`Fs`] capability (the scoped [`SimEnv`] or [`RealEnv`]).
    pub fn with_fs<R>(f: impl FnOnce(&dyn Fs) -> R) -> R {
        match current() {
            Some(env) => f(&env),
            None => f(&RealEnv),
        }
    }

    /// Runs `f` with the active [`Entropy`] capability (the scoped [`SimEnv`] or [`RealEnv`]).
    pub fn with_entropy<R>(f: impl FnOnce(&dyn Entropy) -> R) -> R {
        match current() {
            Some(env) => f(&env),
            None => f(&RealEnv),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Other tests in this program do not use [`RealEnv`].
    #[test]
    fn sync_all_syncs_what_was_changed_and_keeps_what_failed() -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!("prova-sync-{}", std::process::id()));
        // A run that failed may have left it behind.
        drop(std::fs::remove_dir_all(&dir));
        let path = |name: &str| dir.join(name).to_string_lossy().into_owned();
        let noted = || unsynced().paths.len();
        RealEnv.write(&path("a"), b"a")?;
        RealEnv.write(&path("b"), b"b")?;
        RealEnv.rename(&path("b"), &path("c"))?;
        assert_eq!(noted(), 3);
        RealEnv.sync_file(&path("a"))?;
        assert_eq!(noted(), 2);
        RealEnv.write_atomic(&path("d"), b"d")?;
        assert_eq!(noted(), 2, "already durable");
        RealEnv.sync_all()?;
        assert_eq!(noted(), 0);

        // What failed without changing anything is not in the way, and neither is a directory.
        std::fs::create_dir(dir.join("e"))?;
        assert!(RealEnv.write(&path(&"n".repeat(300)), b"").is_err());
        assert!(RealEnv.write(&path("e"), b"").is_err());
        assert!(RealEnv.remove(&path("f")).is_err());
        assert!(RealEnv.rename(&path("f"), &path("g/f")).is_err());
        assert!(!RealEnv.exists(&path("g")));
        assert_eq!(noted(), 0);
        RealEnv.rename(&path("e"), &path("h"))?;
        RealEnv.sync_all()?;

        // An atomic write is durable, whatever came before.
        RealEnv.write(&path("a"), b"a")?;
        RealEnv.write_atomic(&path("a"), b"b")?;
        assert_eq!(noted(), 0);

        // One that fails does not stop the others.
        let mut paths = BTreeSet::from(["a", "b", "c"].map(PathBuf::from));
        let fail = |path: &Path| match path.to_str() {
            Some("b") => Err(io::Error::other("b")),
            _ => Ok(()),
        };
        assert!(sync_each(&mut paths, fail).is_err());
        assert_eq!(paths, BTreeSet::from([PathBuf::from("b")]));

        // What is in a renamed directory is still synced.
        RealEnv.write(&path("old/deep/a"), b"a")?;
        RealEnv.sync_all()?;
        RealEnv.write(&path("old/deep/a"), b"b")?;
        RealEnv.rename(&path("old"), &path("new"))?;
        let inside = std::path::absolute(path("new/deep/a"))?;
        assert!(unsynced().paths.contains(&inside));
        assert_eq!(noted(), 3);
        RealEnv.sync_all()?;

        // An error that came up in between is reported once.
        unsynced().failed = Some(io::Error::other("no space"));
        assert!(RealEnv.sync_all().is_err());
        RealEnv.sync_all()?;

        // The list does not grow for ever.
        unsynced()
            .paths
            .extend((0..MAX_UNSYNCED).map(|n| dir.join(format!("gone/{n}"))));
        RealEnv.write(&path("a"), b"c")?;
        assert_eq!(noted(), 0);
        std::fs::remove_dir_all(&dir)
    }
}
