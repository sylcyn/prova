//! In-memory filesystem with buffered vs. synced durability and simulated power-loss crashes.
//!
//! Ordinary writes land in the volatile buffer until [`SimFs::sync_all`] or an atomic replace
//! commits them. Calling [`SimFs::crash`] drops everything that was not synced, letting tests
//! check crash recovery deterministically without touching disk.

use std::collections::BTreeMap;
use std::io;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Deterministic in-memory filesystem separating volatile writes from durable state.
///
/// Cloning shares the same underlying filesystem state, so a test can pass a clone to code under
/// test and inspect or crash the filesystem from outside.
#[derive(Debug, Clone, Default)]
pub struct SimFs {
    inner: Arc<Mutex<FsState>>,
}

#[derive(Debug, Default)]
struct FsState {
    /// Committed durable files surviving a crash.
    durable: BTreeMap<String, Vec<u8>>,
    /// Live visible files including uncommitted writes.
    visible: BTreeMap<String, Vec<u8>>,
    /// Next write operation index (for deterministic fault injection).
    ops: u64,
    /// Optional 0-based operation index at which the next mutating call fails with `io::Error`.
    fail_at_op: Option<u64>,
}

impl FsState {
    fn check_fault(&mut self, op_name: &str) -> io::Result<()> {
        let current = self.ops;
        self.ops = self.ops.saturating_add(1);
        if self.fail_at_op == Some(current) {
            return Err(io::Error::other(format!(
                "injected filesystem failure during {op_name} at op {current}"
            )));
        }
        Ok(())
    }
}

fn normalize(path: &str) -> String {
    let trimmed = path.trim().replace('\\', "/");
    let trimmed = trimmed.trim_start_matches("./").trim_end_matches('/');
    trimmed.to_owned()
}

impl SimFs {
    /// Creates an empty simulated filesystem.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, FsState> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Configures a deterministic I/O error on the `op_index`-th mutating filesystem operation.
    pub fn fail_at_op(&self, op_index: Option<u64>) {
        self.lock().fail_at_op = op_index;
    }

    /// Returns how many mutating filesystem operations have been attempted so far.
    pub fn op_count(&self) -> u64 {
        self.lock().ops
    }

    /// Reads the live contents of `path`.
    pub fn read(&self, path: &str) -> io::Result<Vec<u8>> {
        let key = normalize(path);
        self.lock()
            .visible
            .get(&key)
            .cloned()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("not found: {key}")))
    }

    /// Writes `bytes` into the volatile buffer at `path`.
    ///
    /// A subsequent [`Self::crash`] before [`Self::sync_all`] drops this write.
    pub fn write(&self, path: &str, bytes: &[u8]) -> io::Result<()> {
        let mut state = self.lock();
        state.check_fault("write")?;
        state.visible.insert(normalize(path), bytes.to_vec());
        Ok(())
    }

    /// Atomically writes and syncs `bytes` to `path` so it survives a subsequent [`Self::crash`].
    pub fn write_atomic(&self, path: &str, bytes: &[u8]) -> io::Result<()> {
        let mut state = self.lock();
        state.check_fault("write_atomic")?;
        let key = normalize(path);
        state.visible.insert(key.clone(), bytes.to_vec());
        state.durable.insert(key, bytes.to_vec());
        Ok(())
    }

    /// Removes `path` from the volatile buffer.
    pub fn remove(&self, path: &str) -> io::Result<()> {
        let mut state = self.lock();
        state.check_fault("remove")?;
        let key = normalize(path);
        state
            .visible
            .remove(&key)
            .map(drop)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("not found: {key}")))
    }

    /// Returns `true` if `path` exists in the live view.
    pub fn exists(&self, path: &str) -> bool {
        self.lock().visible.contains_key(&normalize(path))
    }

    /// Lists file paths whose prefix matches `dir` in deterministic sorted order.
    pub fn list_dir(&self, dir: &str) -> io::Result<Vec<String>> {
        let prefix = normalize(dir);
        let state = self.lock();
        let out = state
            .visible
            .keys()
            .filter(|path| {
                if prefix.is_empty() {
                    true
                } else {
                    path.strip_prefix(&prefix)
                        .is_some_and(|rest| rest.starts_with('/'))
                }
            })
            .cloned()
            .collect();
        Ok(out)
    }

    /// Commits all buffered writes and removals to durable storage.
    pub fn sync_all(&self) -> io::Result<()> {
        let mut state = self.lock();
        state.check_fault("sync_all")?;
        state.durable = state.visible.clone();
        Ok(())
    }

    /// Simulates an abrupt power loss: discards all un-synced writes and restores durable state.
    pub fn crash(&self) {
        let mut state = self.lock();
        state.visible = state.durable.clone();
    }

    /// Returns a snapshot of every live file in deterministic order.
    pub fn snapshot(&self) -> BTreeMap<String, Vec<u8>> {
        self.lock().visible.clone()
    }
}
