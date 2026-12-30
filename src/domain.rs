//! Value generation from a [`Tape`] and optional exhaustive enumeration for small domains.

use std::collections::{BTreeMap, BTreeSet};

use crate::tape::Tape;

/// A type that can be drawn from a [`Tape`] and optionally enumerated exhaustively.
///
/// Types with a small finite domain can override [`Self::exhaustive`] so [`crate::check()`] checks
/// every value directly instead of sampling.
pub trait Checkable: Sized {
    /// Draws a value from `tape`, returning `None` if `tape` is exhausted.
    fn from_tape(tape: &mut Tape) -> Option<Self>;

    /// Returns every value in this type's domain when it is small enough to enumerate.
    fn exhaustive() -> Option<Vec<Self>> {
        None
    }
}

impl Checkable for () {
    fn from_tape(_tape: &mut Tape) -> Option<Self> {
        Some(())
    }

    fn exhaustive() -> Option<Vec<Self>> {
        Some(vec![()])
    }
}

impl Checkable for bool {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        tape.draw_bool()
    }

    fn exhaustive() -> Option<Vec<Self>> {
        Some(vec![false, true])
    }
}

impl Checkable for u8 {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        Self::try_from(tape.draw_u64(u64::from(Self::MAX))?).ok()
    }

    fn exhaustive() -> Option<Vec<Self>> {
        Some((0..=Self::MAX).collect())
    }
}

impl Checkable for u16 {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        Self::try_from(tape.draw_u64(u64::from(Self::MAX))?).ok()
    }
}

impl Checkable for u32 {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        Self::try_from(tape.draw_u64(u64::from(Self::MAX))?).ok()
    }
}

impl Checkable for u64 {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        tape.draw_u64(Self::MAX)
    }
}

impl Checkable for u128 {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        let low = Self::from(tape.draw_u64(u64::MAX)?);
        let high = Self::from(tape.draw_u64(u64::MAX)?);
        Some((high << 64) | low)
    }
}

impl Checkable for i128 {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        let raw = u128::from_tape(tape)?;
        let half = (raw >> 1).cast_signed();
        let sign = -((raw & 1).cast_signed());
        Some(half ^ sign)
    }
}

impl Checkable for usize {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        let max = u64::try_from(Self::MAX).unwrap_or(u64::MAX);
        Self::try_from(tape.draw_u64(max)?).ok()
    }
}

/// Decodes a zigzag-encoded unsigned integer so values close to zero are small on the tape.
const fn unzigzag(n: u64) -> i64 {
    let half = (n >> 1).cast_signed();
    let sign = -((n & 1).cast_signed());
    half ^ sign
}

impl Checkable for i8 {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        let raw = tape.draw_u64(u64::from(u8::MAX))?;
        Self::try_from(unzigzag(raw)).ok()
    }

    fn exhaustive() -> Option<Vec<Self>> {
        Some((Self::MIN..=Self::MAX).collect())
    }
}

impl Checkable for i16 {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        let raw = tape.draw_u64(u64::from(u16::MAX))?;
        Self::try_from(unzigzag(raw)).ok()
    }
}

impl Checkable for i32 {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        let raw = tape.draw_u64(u64::from(u32::MAX))?;
        Self::try_from(unzigzag(raw)).ok()
    }
}

impl Checkable for i64 {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        Some(unzigzag(tape.draw_u64(u64::MAX)?))
    }
}

impl<const N: usize> Checkable for [u8; N] {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        let mut out = [0u8; N];
        for slot in &mut out {
            *slot = u8::from_tape(tape)?;
        }
        Some(out)
    }
}

impl<T: Checkable> Checkable for Option<T> {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        if tape.draw_bool()? {
            Some(Some(T::from_tape(tape)?))
        } else {
            Some(None)
        }
    }

    fn exhaustive() -> Option<Vec<Self>> {
        let inner = T::exhaustive()?;
        let mut out = Vec::with_capacity(inner.len() + 1);
        out.push(None);
        out.extend(inner.into_iter().map(Some));
        Some(out)
    }
}

impl<T: Checkable, E: Checkable> Checkable for Result<T, E> {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        if tape.draw_bool()? {
            Some(Err(E::from_tape(tape)?))
        } else {
            Some(Ok(T::from_tape(tape)?))
        }
    }

    fn exhaustive() -> Option<Vec<Self>> {
        let oks = T::exhaustive()?;
        let errs = E::exhaustive()?;
        let mut out = Vec::with_capacity(oks.len().saturating_add(errs.len()));
        out.extend(oks.into_iter().map(Ok));
        out.extend(errs.into_iter().map(Err));
        Some(out)
    }
}

/// Default cap on generated collection lengths so runs stay fast.
const DEFAULT_MAX_LEN: usize = 32;

impl<T: Checkable> Checkable for Vec<T> {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        let max = u64::try_from(DEFAULT_MAX_LEN).ok()?;
        let len = usize::try_from(tape.draw_u64(max)?).ok()?;
        let mut out = Self::with_capacity(len);
        for _ in 0..len {
            out.push(T::from_tape(tape)?);
        }
        Some(out)
    }
}

impl<T: Checkable + Ord> Checkable for BTreeSet<T> {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        let max = u64::try_from(DEFAULT_MAX_LEN).ok()?;
        let len = usize::try_from(tape.draw_u64(max)?).ok()?;
        let mut out = Self::new();
        for _ in 0..len {
            out.insert(T::from_tape(tape)?);
        }
        Some(out)
    }
}

impl<K: Checkable + Ord, V: Checkable> Checkable for BTreeMap<K, V> {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        let max = u64::try_from(DEFAULT_MAX_LEN).ok()?;
        let len = usize::try_from(tape.draw_u64(max)?).ok()?;
        let mut out = Self::new();
        for _ in 0..len {
            let k = K::from_tape(tape)?;
            let v = V::from_tape(tape)?;
            out.insert(k, v);
        }
        Some(out)
    }
}

/// Only printable ASCII, up to 32 characters. Draw others from a [`Tape`].
impl Checkable for String {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        tape.draw_ascii(DEFAULT_MAX_LEN)
    }
}

/// Upper bound on cartesian-product sizes for automatic exhaustive tuple checking.
const MAX_EXHAUSTIVE_PRODUCT: usize = 1_024;

impl<A: Checkable + Clone, B: Checkable + Clone> Checkable for (A, B) {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        Some((A::from_tape(tape)?, B::from_tape(tape)?))
    }

    fn exhaustive() -> Option<Vec<Self>> {
        let xs = A::exhaustive()?;
        let ys = B::exhaustive()?;
        let total = xs.len().checked_mul(ys.len())?;
        if total > MAX_EXHAUSTIVE_PRODUCT {
            return None;
        }
        let mut out = Vec::with_capacity(total);
        for x in &xs {
            for y in &ys {
                out.push((x.clone(), y.clone()));
            }
        }
        Some(out)
    }
}

impl<A: Checkable + Clone, B: Checkable + Clone, C: Checkable + Clone> Checkable for (A, B, C) {
    fn from_tape(tape: &mut Tape) -> Option<Self> {
        Some((
            A::from_tape(tape)?,
            B::from_tape(tape)?,
            C::from_tape(tape)?,
        ))
    }

    fn exhaustive() -> Option<Vec<Self>> {
        let xs = A::exhaustive()?;
        let ys = B::exhaustive()?;
        let zs = C::exhaustive()?;
        let total = xs.len().checked_mul(ys.len())?.checked_mul(zs.len())?;
        if total > MAX_EXHAUSTIVE_PRODUCT {
            return None;
        }
        let mut out = Vec::with_capacity(total);
        for x in &xs {
            for y in &ys {
                for z in &zs {
                    out.push((x.clone(), y.clone(), z.clone()));
                }
            }
        }
        Some(out)
    }
}
