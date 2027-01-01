//! Deterministic choice tape, seeded PRNG, and universal choice-tape shrinking.
//!
//! Every random or symbolic choice drawn during a verification run is recorded onto a flat
//! [`Tape`] of `u64` values. Shrinking operates purely on that tape, so inputs, schedules,
//! clock jumps, and injected faults all shrink uniformly without per-type shrinkers.

/// Deterministic 64-bit pseudorandom number generator (`SplitMix64`).
///
/// Portable and stable across targets and compiler versions. Anyone can work out what comes next, so never
/// use it for keys, tokens or other secrets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rng64 {
    state: u64,
}

impl Rng64 {
    /// Creates a generator initialized with `seed`.
    pub const fn seeded(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Produces the next pseudorandom `u64`.
    pub const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Produces a value uniformly in `0..=max`.
    pub const fn range_inclusive(&mut self, max: u64) -> u64 {
        if max == u64::MAX {
            return self.next_u64();
        }
        let span = max + 1;
        let zone = u64::MAX - (u64::MAX % span);
        loop {
            let candidate = self.next_u64();
            if candidate < zone {
                return candidate % span;
            }
        }
    }

    /// Produces a value in `0..=max`, biasing large spans toward common boundary values (`0`, `1`,
    /// `2`, midpoint, `max - 1`, `max`, and 32/64-bit signed/unsigned edges) roughly 1 in 8 draws.
    fn draw_biased(&mut self, max: u64) -> u64 {
        if max < 16 || (self.next_u64() & 7) != 0 {
            return self.range_inclusive(max);
        }
        let mut edges = [0u64; 11];
        let mut count = 0usize;
        let mut push = |v: u64| {
            if v <= max && !edges[..count].contains(&v) {
                edges[count] = v;
                count += 1;
            }
        };
        push(0);
        push(1);
        push(2);
        push(max / 2);
        push((max / 2).saturating_add(1));
        push(max - 1);
        push(max);
        push(u64::from(u32::MAX));
        push(u64::from(i32::MAX.cast_unsigned()));
        push(i64::MAX.cast_unsigned());
        push(i64::MAX.cast_unsigned().saturating_add(1));

        let idx = usize::try_from(self.range_inclusive((count - 1) as u64)).unwrap_or(0);
        edges[idx]
    }

    /// Fills `dst` with deterministic pseudorandom bytes.
    pub fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let bytes = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
}

/// Source backing a [`Tape`].
#[derive(Debug, Clone)]
enum Source {
    /// Generates fresh values from a seeded PRNG and records them.
    Random(Rng64),
    /// Replays a fixed sequence of choices. Exhausting the tape returns `None`.
    Replay { choices: Vec<u64>, cursor: usize },
    /// Draws symbolically from `kani::any()` under `cfg(kani)`.
    #[cfg(kani)]
    Symbolic,
}

/// Flat stream of bounded choices recorded during one verification run.
#[derive(Debug, Clone)]
pub struct Tape {
    source: Source,
    recorded: Vec<u64>,
    max_choices: usize,
    /// Whether a draw got nothing because a replayed tape was too short.
    ran_out: bool,
}

impl Tape {
    /// Default maximum number of choices one run may draw before stopping.
    pub const DEFAULT_MAX_CHOICES: usize = 4_096;

    /// Creates a recording tape backed by `Rng64::seeded(seed)`.
    pub const fn random(seed: u64) -> Self {
        Self {
            source: Source::Random(Rng64::seeded(seed)),
            recorded: Vec::new(),
            max_choices: Self::DEFAULT_MAX_CHOICES,
            ran_out: false,
        }
    }

    /// Creates a replay tape from previously recorded `choices`.
    pub fn replay(choices: Vec<u64>) -> Self {
        let len = choices.len();
        Self {
            source: Source::Replay { choices, cursor: 0 },
            recorded: Vec::with_capacity(len),
            max_choices: len.max(Self::DEFAULT_MAX_CHOICES),
            ran_out: false,
        }
    }

    /// Creates a symbolic tape backed by `kani::any()`.
    #[cfg(kani)]
    pub const fn symbolic() -> Self {
        Self {
            source: Source::Symbolic,
            recorded: Vec::new(),
            max_choices: Self::DEFAULT_MAX_CHOICES,
            ran_out: false,
        }
    }

    /// Caps how many choices this tape may yield.
    #[must_use]
    pub const fn with_max_choices(mut self, limit: usize) -> Self {
        self.max_choices = limit;
        self
    }

    /// Draws an integer in `0..=max`, returning `None` if the tape is exhausted.
    pub fn draw_u64(&mut self, max: u64) -> Option<u64> {
        if self.recorded.len() >= self.max_choices {
            return None;
        }
        let value = match &mut self.source {
            Source::Random(rng) => rng.draw_biased(max),
            Source::Replay { choices, cursor } => {
                let Some(&raw) = choices.get(*cursor) else {
                    self.ran_out = true;
                    return None;
                };
                *cursor += 1;
                raw.min(max)
            }
            #[cfg(kani)]
            Source::Symbolic => {
                let raw: u64 = kani::any();
                kani::assume(raw <= max);
                raw
            }
        };
        self.recorded.push(value);
        Some(value)
    }

    /// Draws a boolean choice (`false` is smaller for shrinking).
    pub fn draw_bool(&mut self) -> Option<bool> {
        self.draw_u64(1).map(|v| v == 1)
    }

    /// Draws an index in `0..len`, returning `None` when `len == 0` or the tape is exhausted.
    pub fn draw_index(&mut self, len: usize) -> Option<usize> {
        let max = u64::try_from(len.checked_sub(1)?).ok()?;
        usize::try_from(self.draw_u64(max)?).ok()
    }

    /// Draws a `u64` in `low..=high`, returning `None` if `low > high` or the tape is exhausted.
    pub fn draw_range(&mut self, low: u64, high: u64) -> Option<u64> {
        let span = high.checked_sub(low)?;
        Some(low + self.draw_u64(span)?)
    }

    /// Draws an `i64` in `low..=high`, returning `None` if `low > high` or the tape is exhausted.
    pub fn draw_i64_range(&mut self, low: i64, high: i64) -> Option<i64> {
        if low > high {
            return None;
        }
        let span = high.abs_diff(low);
        let offset = self.draw_u64(span)?;
        Some(low.wrapping_add_unsigned(offset))
    }

    /// Draws one element from `items`, returning `None` if `items` is empty or the tape ends.
    pub fn draw_one_of<'a, T>(&mut self, items: &'a [T]) -> Option<&'a T> {
        let idx = self.draw_index(items.len())?;
        items.get(idx)
    }

    /// Draws a byte vector of length `0..=max_len`.
    pub fn draw_bytes(&mut self, max_len: usize) -> Option<Vec<u8>> {
        let max = u64::try_from(max_len).ok()?;
        let len = usize::try_from(self.draw_u64(max)?).ok()?;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(u8::try_from(self.draw_u64(u64::from(u8::MAX))?).ok()?);
        }
        Some(out)
    }

    /// Draws a printable ASCII string of length `0..=max_len`.
    pub fn draw_ascii(&mut self, max_len: usize) -> Option<String> {
        let max = u64::try_from(max_len).ok()?;
        let len = usize::try_from(self.draw_u64(max)?).ok()?;
        let mut out = String::with_capacity(len);
        for _ in 0..len {
            let code = u8::try_from(self.draw_u64(94)? + 32).ok()?;
            out.push(char::from(code));
        }
        Some(out)
    }

    /// Whether `now`, which this tape led to, is the same failure as `first`. Without this check, a case
    /// that fails because its tape is too short would hide the failure that is being shrunk.
    #[cfg(not(kani))]
    pub(crate) fn still_fails(&self, first: &str, now: &str) -> bool {
        // The same place for a panic, and otherwise the same words before the first value.
        let value = |c: char| c.is_ascii_digit() || "\"'[{(-:".contains(c);
        let kind = |message: &str| match message.split_once(": ") {
            Some((place, _)) if place.starts_with("panicked at ") => place.to_owned(),
            _ => match message.split(value).next() {
                Some(words) if !words.trim().is_empty() => words.to_owned(),
                _ => message.replace(|c: char| c.is_ascii_digit(), ""),
            },
        };
        !self.ran_out || kind(first) == kind(now)
    }

    /// Returns the choices drawn so far.
    pub fn recorded(&self) -> &[u64] {
        &self.recorded
    }

    /// Consumes the tape and returns its recorded choices.
    pub fn into_recorded(self) -> Vec<u64> {
        self.recorded
    }
}

/// Shrinks a failing choice tape towards a shorter, numerically smaller tape that still triggers
/// `fails`.
///
/// `fails` receives a replay [`Tape`] and returns `true` when the candidate still reproduces the
/// failure.
pub fn shrink_choices(
    initial: Vec<u64>,
    max_steps: usize,
    mut fails: impl FnMut(&mut Tape) -> bool,
) -> Vec<u64> {
    let mut best = initial;
    let mut steps = 0usize;

    let mut try_candidate = |candidate: Vec<u64>, best: &mut Vec<u64>, steps: &mut usize| -> bool {
        if *steps >= max_steps {
            return false;
        }
        *steps += 1;
        let mut tape = Tape::replay(candidate);
        if fails(&mut tape) {
            let trimmed = tape.into_recorded();
            if is_smaller(&trimmed, best) {
                *best = trimmed;
                return true;
            }
        }
        false
    };

    loop {
        let mut improved = false;

        // 1. Delete progressively smaller slices from the tape. For small windows (<= 4 choices,
        //    such as one key-value pair or stateful action), slide by 1 so unaligned items shrink.
        let mut windows = Vec::new();
        let mut chunk = best.len().div_ceil(2);
        while chunk > 4 {
            windows.push(chunk);
            chunk /= 2;
        }
        for small in [4usize, 3, 2, 1] {
            if small < best.len() {
                windows.push(small);
            }
        }
        for win in windows {
            let step = if win <= 4 { 1 } else { win };
            let mut idx = 0usize;
            while idx < best.len() && steps < max_steps {
                let end = (idx + win).min(best.len());
                let mut candidate = Vec::with_capacity(best.len() - (end - idx));
                candidate.extend_from_slice(&best[..idx]);
                candidate.extend_from_slice(&best[end..]);
                if try_candidate(candidate, &mut best, &mut steps) {
                    improved = true;
                } else {
                    idx += step;
                }
            }
        }

        // 2. Minimize each remaining choice towards zero via binary search.
        let mut pos = 0usize;
        while pos < best.len() && steps < max_steps {
            let current = best[pos];
            if current > 0 {
                let mut zero = best.clone();
                zero[pos] = 0;
                if try_candidate(zero, &mut best, &mut steps) {
                    improved = true;
                } else {
                    let mut low = 0u64;
                    let mut high = current;
                    // A property that is not deterministic can leave a shorter tape.
                    while low + 1 < high && pos < best.len() && steps < max_steps {
                        let mid = low + (high - low) / 2;
                        let mut candidate = best.clone();
                        candidate[pos] = mid;
                        if try_candidate(candidate, &mut best, &mut steps) {
                            high = mid;
                            improved = true;
                        } else {
                            low = mid;
                        }
                    }
                }
            }
            pos += 1;
        }

        if !improved || steps >= max_steps {
            break;
        }
    }

    best
}

fn is_smaller(candidate: &[u64], current: &[u64]) -> bool {
    (candidate.len(), candidate) < (current.len(), current)
}
