use crate::sync::atomic::Ordering::Relaxed;
use crate::sync::atomic::{Atomic, AtomicU64};
use crate::time::Duration;

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub struct Instant(Duration);

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub struct SystemTime(Duration);

pub const UNIX_EPOCH: SystemTime = SystemTime(Duration::ZERO);

fn timebase_frequency() -> u64 {
    static FREQ: Atomic<u64> = AtomicU64::new(0);
    let cached = FREQ.load(Relaxed);
    if cached != 0 {
        return cached;
    }
    let hz = unsafe { ps3_sys::raw::sys_time_get_timebase_frequency() };
    FREQ.store(hz, Relaxed);
    hz
}

impl Instant {
    pub fn now() -> Instant {
        let hz = timebase_frequency();
        let ticks = ps3_sys::sys_time_get_timebase();
        let secs = ticks / hz;
        let rem = ticks % hz;
        let nanos = ((rem as u128 * 1_000_000_000) / hz as u128) as u32;
        Self(Duration::new(secs, nanos))
    }

    pub fn checked_sub_instant(&self, other: &Instant) -> Option<Duration> {
        self.0.checked_sub(other.0)
    }

    pub fn checked_add_duration(&self, other: &Duration) -> Option<Instant> {
        Some(Instant(self.0.checked_add(*other)?))
    }

    pub fn checked_sub_duration(&self, other: &Duration) -> Option<Instant> {
        Some(Instant(self.0.checked_sub(*other)?))
    }
}

impl SystemTime {
    pub const MAX: SystemTime = SystemTime(Duration::MAX);

    pub const MIN: SystemTime = SystemTime(Duration::ZERO);

    pub fn now() -> SystemTime {
        let mut sec: i64 = 0;
        let mut nsec: i64 = 0;
        let ret = unsafe { ps3_sys::raw::sys_time_get_current_time(&mut sec, &mut nsec) };
        assert_eq!(ret, ps3_sys::error::CELL_OK, "sys_time_get_current_time failed");
        Self(Duration::new(sec as u64, nsec as u32))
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
