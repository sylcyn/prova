//! In-memory filesystem with buffered vs. synced durability, renames, and simulated power-loss
//! crashes (including torn/partial writes driven by a [`Tape`]).
//!
//! Ordinary writes and renames land in the volatile buffer until [`SimFs::sync_file`],
//! [`SimFs::sync_all`], or [`SimFs::write_atomic`] commits them. Calling [`SimFs::crash`] drops
//! everything that was not synced, while [`SimFs::crash_with_tape`] explores every mix of changes that
//! could have reached the disk, including partial/torn writes.
//!
//! As with `RealEnv`, writing or renaming to a path creates the directories above it. They survive a
//! crash.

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

/// Files by number, so that a rename moves a file together with writes that are not on the disk yet.
#[derive(Debug, Clone, Default)]
struct Disk {
    names: BTreeMap<String, u64>,
    data: BTreeMap<u64, Vec<u8>>,
}

impl Disk {
    fn get(&self, path: &str) -> Option<&Vec<u8>> {
        self.data.get(self.names.get(path)?)
    }

    /// Gives each name a file of its own. After a crash, a renamed file can be there under both names, but
    /// a change to one must not show up in the other.
    fn split(&mut self, next: &mut u64) {
        let mut seen = BTreeSet::new();
        for file in self.names.values_mut() {
            if !seen.insert(*file) {
                *next += 1;
                let bytes = self.data.get(file).cloned().unwrap_or_default();
                self.data.insert(*next, bytes);
                *file = *next;
            }
        }
    }
}

/// A change that a crash can undo.
#[derive(Debug, Clone)]
enum Change {
    /// With the name of a new file, which appears only together with some of its bytes.
    Data(u64, Vec<u8>, Option<String>),
    Create(String, u64),
    Rename(String, String, u64),
    Remove(String),
}

#[derive(Debug, Default)]
struct FsState {
    /// What certainly survives a crash.
    durable: Disk,
    /// What the program sees.
    live: Disk,
    /// What led from `durable` to `live`, in order.
    pending: Vec<Change>,
    /// Directories that were created. The root always exists.
    dirs: BTreeSet<String>,
    /// The number of the next file.
    next: u64,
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

    /// Creates the directories above `path`, which must be able to name a file.
    fn make_parents(&mut self, path: &str) -> io::Result<()> {
        if path.is_empty() || self.dirs.contains(path) {
            let message = format!("is a directory: {path}");
            return Err(io::Error::new(io::ErrorKind::IsADirectory, message));
        }
        let above: Vec<_> = path.match_indices('/').map(|(at, _)| &path[..at]).collect();
        if let Some(file) = above.iter().find(|dir| self.live.names.contains_key(**dir)) {
            let message = format!("not a directory: {file}");
            return Err(io::Error::new(io::ErrorKind::NotADirectory, message));
        }
        self.dirs.extend(above.into_iter().map(str::to_owned));
        Ok(())
    }

    fn put(&mut self, key: String, bytes: Vec<u8>) {
        let (file, name) = if let Some(file) = self.live.names.get(&key) {
            (*file, None)
        } else {
            self.next += 1;
            self.live.names.insert(key.clone(), self.next);
            (self.next, Some(key))
        };
        self.live.data.insert(file, bytes.clone());
        self.pending.push(Change::Data(file, bytes, name));
    }

    /// Makes `path` durable. The other name of a renamed file stays as it was.
    fn sync(&mut self, path: &str) {
        let file = self.live.names.get(path).copied();
        if let Some(file) = file {
            let bytes = self.live.data.get(&file).cloned().unwrap_or_default();
            self.durable.data.insert(file, bytes);
            self.durable.names.insert(path.to_owned(), file);
        } else {
            self.durable.names.remove(path);
        }
        let pending = std::mem::take(&mut self.pending);
        self.pending = pending
            .into_iter()
            .filter_map(|change| match change {
                Change::Create(name, _) | Change::Remove(name) if name == path => None,
                Change::Data(data, ..) if Some(data) == file => None,
                Change::Data(data, bytes, name) => {
                    Some(Change::Data(data, bytes, name.filter(|name| name != path)))
                }
                // Also an earlier rename of the same file, which could otherwise take it away again.
                Change::Rename(from, to, moved)
                    if from != path && (to == path || Some(moved) == file) =>
                {
                    Some(Change::Remove(from))
                }
                Change::Rename(from, to, file) if from == path => Some(Change::Create(to, file)),
                other => Some(other),
            })
            .collect();
        self.forget();
    }

    /// Drops the bytes of files that nothing refers to any more.
    fn forget(&mut self) {
        let mut used: BTreeSet<u64> = self.live.names.values().copied().collect();
        used.extend(self.durable.names.values());
        used.extend(self.pending.iter().filter_map(|change| match change {
            Change::Data(file, ..) | Change::Create(_, file) | Change::Rename(_, _, file) => {
                Some(*file)
            }
            Change::Remove(_) => None,
        }));
        self.live.data.retain(|file, _| used.contains(file));
        self.durable.data.retain(|file, _| used.contains(file));
    }
}

fn normalize(path: &str) -> String {
    let path = path.replace('\\', "/");
    let path = path.trim_start_matches("./").trim_end_matches('/');
    if path == "." { "" } else { path }.to_owned()
}

fn not_found(path: &str) -> io::Error {
    io::Error::new(io::ErrorKind::NotFound, format!("not found: {path}"))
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
        let found = self.lock().live.get(&key).cloned();
        found.ok_or_else(|| not_found(&key))
    }

    /// Writes `bytes` into the volatile buffer at `path`.
    ///
    /// A subsequent [`Self::crash`] before [`Self::sync_file`] or [`Self::sync_all`] drops this
    /// write. A [`Self::crash_with_tape`] may leave a truncated prefix on disk.
    ///
    /// An injected failure leaves an empty file, because a real one can come after the old contents were
    /// dropped.
    pub fn write(&self, path: &str, bytes: &[u8]) -> io::Result<()> {
        let mut state = self.lock();
        let fault = state.check_fault("write");
        let key = normalize(path);
        state.make_parents(&key)?;
        state.put(key, if fault.is_ok() { bytes } else { &[] }.to_vec());
        fault
    }

    /// Atomically writes and syncs `bytes` to `path` so it survives any subsequent crash.
    pub fn write_atomic(&self, path: &str, bytes: &[u8]) -> io::Result<()> {
        let mut state = self.lock();
        state.check_fault("write_atomic")?;
        let key = normalize(path);
        state.make_parents(&key)?;
        // It takes the place of the old file, whose own changes may still be on their way.
        state.live.names.remove(&key);
        state.put(key.clone(), bytes.to_vec());
        state.sync(&key);
        Ok(())
    }

    /// Renames `from` to `to` in the volatile buffer (replacing `to` if present).
    ///
    /// The rename becomes durable once both names are synced with [`Self::sync_file`]. Sync the new one
    /// first: after syncing only the old one, a crash can leave neither. Until then, a file that was synced
    /// before the rename is left whole under one of the two names, unless something else took that name.
    pub fn rename(&self, from: &str, to: &str) -> io::Result<()> {
        let mut state = self.lock();
        state.check_fault("rename")?;
        let src = normalize(from);
        let dst = normalize(to);
        let file = *state.live.names.get(&src).ok_or_else(|| not_found(&src))?;
        if src == dst {
            return Ok(());
        }
        state.make_parents(&dst)?;
        state.live.names.remove(&src);
        state.live.names.insert(dst.clone(), file);
        state.pending.push(Change::Rename(src, dst, file));
        Ok(())
    }

    /// Removes `path` from the volatile buffer.
    pub fn remove(&self, path: &str) -> io::Result<()> {
        let mut state = self.lock();
        state.check_fault("remove")?;
        let key = normalize(path);
        if state.live.names.remove(&key).is_none() {
            return Err(not_found(&key));
        }
        state.pending.push(Change::Remove(key));
        Ok(())
    }

    /// Returns `true` if `path` exists in the live view, as a file or a directory.
    pub fn exists(&self, path: &str) -> bool {
        let (key, state) = (normalize(path), self.lock());
        let root = key.is_empty() && !path.is_empty();
        root || state.live.names.contains_key(&key) || state.dirs.contains(&key)
    }

    /// Lists the files directly in `dir`, without those in directories below it, in sorted order.
    ///
    /// Fails if nothing has created `dir`, as a real one that is missing does. `""` and `"."` always
    /// exist.
    pub fn list_dir(&self, dir: &str) -> io::Result<Vec<String>> {
        let (dir, state) = (normalize(dir), self.lock());
        if !dir.is_empty() && !state.dirs.contains(&dir) {
            return Err(not_found(&dir));
        }
        let parent = |path: &str| path.rfind('/').unwrap_or(0);
        let inside = |path: &&String| path[..parent(path)] == dir;
        Ok(state.live.names.keys().filter(inside).cloned().collect())
    }

    /// Commits the current state of `path` to durable storage: its bytes, or that it is gone.
    pub fn sync_file(&self, path: &str) -> io::Result<()> {
        let mut state = self.lock();
        state.check_fault("sync_file")?;
        state.sync(&normalize(path));
        Ok(())
    }

    /// Commits all buffered writes, renames, and removals to durable storage.
    pub fn sync_all(&self) -> io::Result<()> {
        let mut state = self.lock();
        state.check_fault("sync_all")?;
        state.durable = state.live.clone();
        state.pending.clear();
        Ok(())
    }

    /// Simulates a clean abrupt power loss: discards all un-synced changes and restores durable
    /// state.
    pub fn crash(&self) {
        let mut guard = self.lock();
        let state = &mut *guard;
        state.durable.split(&mut state.next);
        state.live = state.durable.clone();
        state.pending.clear();
    }

    /// Simulates power loss with torn writes and partial persistence driven by `tape`.
    ///
    /// Each change since the last sync may have reached the disk or not, whatever became of the others:
    /// - A write may be lost, leave a truncated prefix of its bytes (`0..=len`), or persist completely.
    /// - A renamed file has its old name or its new one. If it was synced before, it is never torn.
    /// - A new file or a removal may either take effect or be lost.
    pub fn crash_with_tape(&self, tape: &mut Tape) {
        let mut state = self.lock();
        let mut disk = state.durable.clone();
        for change in std::mem::take(&mut state.pending) {
            match change {
                Change::Data(file, mut bytes, name) => {
                    // 0 = lost, 1 = torn prefix, 2 = full write.
                    let kept = tape.draw_u64(2).unwrap_or(0);
                    if kept == 1 {
                        let max = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
                        let cut = tape.draw_u64(max).unwrap_or(0);
                        bytes.truncate(usize::try_from(cut).unwrap_or(usize::MAX));
                    }
                    if kept > 0 {
                        disk.data.insert(file, bytes);
                        disk.names.extend(name.map(|name| (name, file)));
                    }
                }
                _ if !tape.draw_bool().unwrap_or(false) => {}
                Change::Create(path, file) => {
                    disk.names.insert(path, file);
                }
                Change::Rename(_, to, file) => {
                    disk.names.retain(|_, other| *other != file);
                    disk.names.insert(to, file);
                }
                Change::Remove(path) => {
                    disk.names.remove(&path);
                }
            }
        }
        // A new file whose bytes were lost is empty.
        let Disk { names, data } = &mut disk;
        for file in names.values() {
            data.entry(*file).or_default();
        }
        disk.split(&mut state.next);
        state.live = disk.clone();
        state.durable = disk;
    }

    /// Returns a snapshot of every live file in deterministic order.
    pub fn snapshot(&self) -> BTreeMap<String, Vec<u8>> {
        let state = self.lock();
        let names = state.live.names.iter();
        names
            .filter_map(|(path, file)| Some((path.clone(), state.live.data.get(file)?.clone())))
            .collect()
    }
}
