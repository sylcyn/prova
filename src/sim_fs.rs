//! In-memory filesystem with buffered vs. synced durability, renames, and simulated power-loss
//! crashes (including torn/partial writes driven by a [`Tape`]).
//!
//! Ordinary writes and renames land in the volatile buffer until [`SimFs::sync_file`],
//! [`SimFs::sync_all`], or [`SimFs::write_atomic`] commits them. Calling [`SimFs::crash`] drops
//! everything that was not synced, while [`SimFs::crash_with_tape`] explores partial/torn writes
//! and half-persisted metadata changes.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::tape::Tape;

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
    /// Paths whose data was written via [`SimFs::write`] and has not been synced yet.
    dirty: BTreeSet<String>,
    /// Next mutating operation index (for deterministic fault injection).
    ops: u64,
    /// Optional 0-based operation indices at which mutating calls fail with `io::Error`.
    fail_ops: BTreeSet<u64>,
}

impl FsState {
    fn check_fault(&mut self, op_name: &str) -> io::Result<()> {
        let current = self.ops;
        self.ops = self.ops.saturating_add(1);
        if self.fail_ops.contains(&current) {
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

    /// Configures a deterministic I/O error on the `op_index`-th mutating filesystem operation
    /// (replacing any previously configured fault ops).
    pub fn fail_at_op(&self, op_index: Option<u64>) {
        let mut state = self.lock();
        state.fail_ops.clear();
        if let Some(idx) = op_index {
            state.fail_ops.insert(idx);
        }
    }

    /// Adds a deterministic I/O error on mutating operation `op_index`.
    pub fn add_fail_op(&self, op_index: u64) {
        self.lock().fail_ops.insert(op_index);
    }

    /// Clears all scheduled filesystem I/O faults.
    pub fn clear_faults(&self) {
        self.lock().fail_ops.clear();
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
    /// A subsequent [`Self::crash`] before [`Self::sync_file`] or [`Self::sync_all`] drops this
    /// write. A [`Self::crash_with_tape`] may leave a truncated prefix on disk.
    pub fn write(&self, path: &str, bytes: &[u8]) -> io::Result<()> {
        let mut state = self.lock();
        state.check_fault("write")?;
        let key = normalize(path);
        state.visible.insert(key.clone(), bytes.to_vec());
        state.dirty.insert(key);
        Ok(())
    }

    /// Atomically writes and syncs `bytes` to `path` so it survives any subsequent crash.
    pub fn write_atomic(&self, path: &str, bytes: &[u8]) -> io::Result<()> {
        let mut state = self.lock();
        state.check_fault("write_atomic")?;
        let key = normalize(path);
        state.visible.insert(key.clone(), bytes.to_vec());
        state.durable.insert(key.clone(), bytes.to_vec());
        state.dirty.remove(&key);
        Ok(())
    }

    /// Renames `from` to `to` in the volatile buffer (replacing `to` if present).
    ///
    /// The rename becomes durable once both names are synced with [`Self::sync_file`]. If `from` was already synced via
    /// [`Self::sync_file`], its payload will not be torn by [`Self::crash_with_tape`].
    pub fn rename(&self, from: &str, to: &str) -> io::Result<()> {
        let mut state = self.lock();
        state.check_fault("rename")?;
        let src = normalize(from);
        let dst = normalize(to);
        let data = state
            .visible
            .remove(&src)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("not found: {src}")))?;
        let was_dirty = state.dirty.remove(&src);
        if was_dirty {
            state.dirty.insert(dst.clone());
        } else {
            state.dirty.remove(&dst);
        }
        state.visible.insert(dst, data);
        Ok(())
    }

    /// Removes `path` from the volatile buffer.
    pub fn remove(&self, path: &str) -> io::Result<()> {
        let mut state = self.lock();
        state.check_fault("remove")?;
        let key = normalize(path);
        state.dirty.remove(&key);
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

    /// Commits the current state of `path` to durable storage: its bytes, or that it is gone.
    pub fn sync_file(&self, path: &str) -> io::Result<()> {
        let mut state = self.lock();
        state.check_fault("sync_file")?;
        let key = normalize(path);
        state.dirty.remove(&key);
        match state.visible.get(&key).cloned() {
            Some(bytes) => {
                state.durable.insert(key, bytes);
            }
            None => {
                state.durable.remove(&key);
            }
        }
        Ok(())
    }

    /// Commits all buffered writes, renames, and removals to durable storage.
    pub fn sync_all(&self) -> io::Result<()> {
        let mut state = self.lock();
        state.check_fault("sync_all")?;
        state.durable = state.visible.clone();
        state.dirty.clear();
        Ok(())
    }

    /// Simulates a clean abrupt power loss: discards all un-synced changes and restores durable
    /// state.
    pub fn crash(&self) {
        let mut state = self.lock();
        state.visible = state.durable.clone();
        state.dirty.clear();
    }

    /// Simulates power loss with torn writes and partial persistence driven by `tape`.
    ///
    /// For every path whose volatile and durable contents differ:
    /// - A file with unsynced writes may revert to durable state, persist a truncated prefix of
    ///   its new bytes (`0..=len`), or persist completely.
    /// - An already-synced file moved by an unsynced rename either reverts or persists intact
    ///   (never torn).
    /// - An unsynced removal may either take effect or be lost.
    pub fn crash_with_tape(&self, tape: &mut Tape) {
        let mut state = self.lock();
        let paths: BTreeSet<String> = state
            .durable
            .keys()
            .chain(state.visible.keys())
            .cloned()
            .collect();

        let mut recovered = BTreeMap::new();
        for path in paths {
            let durable = state.durable.get(&path);
            let visible = state.visible.get(&path);
            if durable == visible {
                if let Some(bytes) = durable {
                    recovered.insert(path, bytes.clone());
                }
                continue;
            }
            match (durable, visible) {
                (Some(old), None) => {
                    // Unsynced deletion: either the unlink reached disk or it did not.
                    if !tape.draw_bool().unwrap_or(false) {
                        recovered.insert(path, old.clone());
                    }
                }
                (old, Some(new_bytes)) if state.dirty.contains(&path) => {
                    // Unsynced data write: 0 = revert, 1 = torn prefix, 2 = full new write.
                    match tape.draw_u64(2).unwrap_or(0) {
                        0 => {
                            if let Some(old) = old {
                                recovered.insert(path, old.clone());
                            }
                        }
                        1 => {
                            let max = u64::try_from(new_bytes.len()).unwrap_or(u64::MAX);
                            let cut = usize::try_from(tape.draw_u64(max).unwrap_or(0))
                                .unwrap_or(new_bytes.len());
                            recovered.insert(path, new_bytes[..cut].to_vec());
                        }
                        _ => {
                            recovered.insert(path, new_bytes.clone());
                        }
                    }
                }
                (old, Some(new_bytes)) => {
                    // Already-synced payload placed via unsynced rename: either persists or reverts.
                    if tape.draw_bool().unwrap_or(false) {
                        recovered.insert(path, new_bytes.clone());
                    } else if let Some(old) = old {
                        recovered.insert(path, old.clone());
                    }
                }
                (None, None) => {}
            }
        }
        state.dirty.clear();
        state.durable = recovered.clone();
        state.visible = recovered;
    }

    /// Returns a snapshot of every live file in deterministic order.
    pub fn snapshot(&self) -> BTreeMap<String, Vec<u8>> {
        self.lock().visible.clone()
    }
}
