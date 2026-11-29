//! Instants and spans as distinct types.
//!
//! Every timestamp, window and gap in gtvdb is an `i64` count of nanoseconds.
//! That is a good storage decision and a bad API decision: nothing stops
//! `window = 7` — a policy that says "seven days" — from reaching a query that
//! interprets it as seven *nanoseconds*, and the failure mode is silence. The
//! window becomes empty, the rule finds nothing, and an empty result is
//! indistinguishable from compliance.
//!
//! [`Timestamp`] and [`Duration`] are `#[repr(transparent)]` newtypes over the
//! same `i64`, so they cost nothing at the ABI and can be handed to the
//! existing `i64` entry points through explicit conversion. The point is not
//! to hide the integer; it is to make the *unit* part of the type, so the two
//! mistakes that actually happen — passing a duration where an instant is
//! expected, and constructing a duration from a bare number — stop compiling.
//!
//! Deliberately absent: `impl From<i64> for Duration`. That single impl is the
//! hole the whole module exists to close, because `Duration::from(7)` reads
//! exactly like "seven of something".

use std::fmt;
use std::ops::{Add, Sub};

use crate::error::{GtvError, Result};

/// One nanosecond, the storage unit.
pub const NANOS_PER_SECOND: i64 = 1_000_000_000;
/// One second.
pub const SECONDS: Duration = Duration::from_nanos(NANOS_PER_SECOND);
/// One minute.
pub const MINUTES: Duration = Duration::from_nanos(60 * NANOS_PER_SECOND);
/// One hour.
pub const HOURS: Duration = Duration::from_nanos(3_600 * NANOS_PER_SECOND);
/// One day (24 hours; gtvdb has no calendar, so a day is never 23 or 25 hours).
pub const DAYS: Duration = Duration::from_nanos(86_400 * NANOS_PER_SECOND);

/// A point in time, in nanoseconds since the Unix epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct Timestamp(i64);

impl Timestamp {
    /// The epoch itself.
    pub const EPOCH: Self = Self(0);
    /// The latest representable instant; also the "no upper bound" sentinel in
    /// several call sites.
    pub const MAX: Self = Self(i64::MAX);
    /// The earliest representable instant.
    pub const MIN: Self = Self(i64::MIN);

    /// Wrap a raw nanosecond count.
    ///
    /// Named `from_nanos` rather than `from` on purpose: a caller that reaches
    /// for this has to have decided that the number is nanoseconds.
    #[inline]
    pub const fn from_nanos(nanos: i64) -> Self {
        Self(nanos)
    }

    /// Seconds since the epoch, rounded down.
    #[inline]
    pub const fn from_secs(secs: i64) -> Self {
        Self(secs.saturating_mul(NANOS_PER_SECOND))
    }

    /// Raw nanoseconds, for the `i64` entry points in `csr.rs`.
    #[inline]
    pub const fn nanos(self) -> i64 {
        self.0
    }

    /// `self - span`, saturating at [`Timestamp::MIN`].
    ///
    /// Saturating rather than wrapping: a window that reaches before the epoch
    /// should clamp, because wrapping would turn "the last 30 days" into "the
    /// next 292 years".
    #[inline]
    pub const fn saturating_sub(self, span: Duration) -> Self {
        Self(self.0.saturating_sub(span.0))
    }

    /// `self + span`, saturating at [`Timestamp::MAX`].
    #[inline]
    pub const fn saturating_add(self, span: Duration) -> Self {
        Self(self.0.saturating_add(span.0))
    }

    /// The span from `self` to `later`, or `None` when `later` is earlier.
    #[inline]
    pub const fn span_to(self, later: Self) -> Option<Duration> {
        match later.0.checked_sub(self.0) {
            Some(d) if d >= 0 => Some(Duration::from_nanos(d)),
            _ => None,
        }
    }
}

impl fmt::Display for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Nanoseconds are unreadable and the exact value rarely matters in a
        // message; seconds with a fractional part identify the instant.
        write!(
            f,
            "{}.{:09}s",
            self.0.div_euclid(NANOS_PER_SECOND),
            self.0.rem_euclid(NANOS_PER_SECOND)
        )
    }
}

/// A span of time, in nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct Duration(i64);

impl Duration {
    /// Zero span.
    pub const ZERO: Self = Self(0);

    /// Wrap a raw nanosecond count.
    #[inline]
    pub const fn from_nanos(nanos: i64) -> Self {
        Self(nanos)
    }

    /// `n` whole days.
    ///
    /// Checked: `n * 86_400e9` overflows at about 106,751 days, and a silently
    /// wrapped window is the bug this module exists to prevent, so the
    /// constructor refuses instead of wrapping.
    pub const fn days(n: i64) -> Self {
        match n.checked_mul(DAYS.0) {
            Some(v) => Self(v),
            None => panic!("Duration::days overflowed i64 nanoseconds"),
        }
    }

    /// `n` whole hours.
    pub const fn hours(n: i64) -> Self {
        match n.checked_mul(HOURS.0) {
            Some(v) => Self(v),
            None => panic!("Duration::hours overflowed i64 nanoseconds"),
        }
    }

    /// `n` whole minutes.
    pub const fn minutes(n: i64) -> Self {
        match n.checked_mul(MINUTES.0) {
            Some(v) => Self(v),
            None => panic!("Duration::minutes overflowed i64 nanoseconds"),
        }
    }

    /// Raw nanoseconds, for the `i64` entry points in `csr.rs`.
    #[inline]
    pub const fn nanos(self) -> i64 {
        self.0
    }

    /// True for a zero span.
    ///
    /// Worth asking explicitly: a zero window is almost always the symptom of a
    /// unit mistake upstream, and a rule that silently accepts one reports
    /// "nothing found" for every input.
    #[inline]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    /// Refuse a span that cannot describe a window.
    ///
    /// A window must be strictly positive: `[at - w, at)` with `w <= 0` is
    /// empty, so every caller of [`crate::Timestamp::saturating_sub`] with such
    /// a span would scan nothing and report clean.
    pub fn require_positive(self, what: &str) -> Result<Self> {
        if self.0 < 1 {
            return Err(GtvError::InvalidArgument(format!(
                "{what} must be a positive duration, got {} ns",
                self.0
            )));
        }
        Ok(self)
    }

    /// Whole days contained in this span, rounded down.
    #[inline]
    pub const fn whole_days(self) -> i64 {
        self.0.div_euclid(DAYS.0)
    }
}

impl fmt::Display for Duration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The largest unit that divides the span exactly, so a policy value
        // round-trips: 30 days prints as "30d", not "2592000000000000ns".
        for (unit, name) in [
            (DAYS.0, "d"),
            (HOURS.0, "h"),
            (MINUTES.0, "m"),
            (SECONDS.0, "s"),
        ] {
            if self.0 != 0 && self.0 % unit == 0 {
                return write!(f, "{}{}", self.0 / unit, name);
            }
        }
        write!(f, "{}ns", self.0)
    }
}

impl Add<Duration> for Timestamp {
    type Output = Timestamp;
    #[inline]
    fn add(self, rhs: Duration) -> Timestamp {
        self.saturating_add(rhs)
    }
}

impl Sub<Duration> for Timestamp {
    type Output = Timestamp;
    #[inline]
    fn sub(self, rhs: Duration) -> Timestamp {
        self.saturating_sub(rhs)
    }
}

impl Sub<Timestamp> for Timestamp {
    type Output = Option<Duration>;
    /// Signed subtraction is not a duration: when `rhs > self` there is no
    /// span, and returning a negative one would compare as "less than zero
    /// elapsed" at every call site instead of forcing the caller to handle it.
    #[inline]
    fn sub(self, rhs: Timestamp) -> Option<Duration> {
        rhs.span_to(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_day_is_a_day_in_nanoseconds() {
        // The mistake this prevents: reading `7` as nanoseconds.
        assert_eq!(DAYS.nanos(), 86_400 * 1_000_000_000);
        assert_eq!(Duration::days(7).nanos(), 604_800 * 1_000_000_000);
        assert_ne!(Duration::days(7).nanos(), 7);
        assert_eq!(Duration::days(7).whole_days(), 7);
    }

    #[test]
    fn windows_clamp_instead_of_wrapping() {
        // A 30-day window before a near-epoch instant goes negative, which is
        // the intended clamp target (`Timestamp::MIN` is the floor, not zero).
        let at = Timestamp::from_nanos(10);
        assert_eq!(
            at.saturating_sub(Duration::days(30)),
            Timestamp::from_nanos(10 - Duration::days(30).nanos())
        );
        // The clamp itself, at the edge.
        assert_eq!(Timestamp::MIN.saturating_sub(DAYS), Timestamp::MIN);
        assert_eq!(Timestamp::MAX.saturating_add(DAYS), Timestamp::MAX);
    }

    #[test]
    fn a_window_must_be_positive() {
        assert!(Duration::from_nanos(0).require_positive("window").is_err());
        assert!(Duration::from_nanos(-1).require_positive("window").is_err());
        assert!(Duration::days(1).require_positive("window").is_ok());
    }

    #[test]
    fn a_negative_span_is_not_a_duration() {
        let earlier = Timestamp::from_nanos(1);
        let later = Timestamp::from_nanos(5);
        assert_eq!(later.span_to(earlier), None);
        assert_eq!(earlier.span_to(later), Some(Duration::from_nanos(4)));
        assert_eq!(later - earlier, Some(Duration::from_nanos(4)));
        assert_eq!(earlier - later, None);
    }

    #[test]
    fn display_picks_the_unit_a_policy_was_written_in() {
        assert_eq!(Duration::days(30).to_string(), "30d");
        // 24h is exactly one day, and the largest exact unit wins, so a span
        // that does not divide by a day keeps the hour.
        assert_eq!(Duration::hours(24).to_string(), "1d");
        assert_eq!(Duration::hours(36).to_string(), "36h");
        assert_eq!(Duration::from_nanos(7).to_string(), "7ns");
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn an_overflowing_span_panics_rather_than_wrapping() {
        let _ = Duration::days(i64::MAX / 1000);
    }
}
