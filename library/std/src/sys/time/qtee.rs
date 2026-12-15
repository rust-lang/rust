use core::num::niche_types::Nanoseconds;

use crate::time::{Duration, Instant};

/// Based on [`qsee_get_uptime`] that has millisecond level precision.
pub fn now() -> Instant {
    let millis = unsafe { libc::qsee_get_uptime() };
    let secs = (millis / 1000) as i64;
    let nanos = Nanoseconds::new(1_000_000 * (millis % 1000) as u32).unwrap();
    Instant { secs, nanos }
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub struct SystemTime(Duration);

pub const UNIX_EPOCH: SystemTime = SystemTime(Duration::from_secs(0));

impl SystemTime {
    pub const MAX: SystemTime = SystemTime(Duration::MAX);

    pub const MIN: SystemTime = SystemTime(Duration::ZERO);

    /// Based on [`time_getutcsec`] that provides precision based on HLOS clock.
    pub fn now() -> SystemTime {
        const SUCCESS: core::ffi::c_int = 0;
        let mut time = libc::tztimespec { tv_sec: 0, tv_nsec: 0 };
        assert!(
            unsafe { libc::time_getutcsec(&mut time) } == SUCCESS,
            "Cannot access system clock"
        );

        SystemTime(
            Duration::from_secs(time.tv_sec.into())
                .checked_add(Duration::from_nanos(time.tv_nsec.into()))
                .unwrap(),
        )
    }

    pub fn sub_time(&self, other: &SystemTime) -> Result<Duration, Duration> {
        self.0.checked_sub(other.0).ok_or_else(|| other.0 - self.0)
    }

    pub fn checked_add_duration(&self, other: &Duration) -> Option<SystemTime> {
        Some(SystemTime(self.0.checked_add(*other)?))
    }

    pub fn checked_sub_duration(&self, other: &Duration) -> Option<SystemTime> {
        Some(SystemTime(self.0.checked_sub(*other)?))
    }
}
