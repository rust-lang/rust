use core::num::niche_types::Nanoseconds;

use crate::sys::pal::abi::usercalls;
use crate::time::{Duration, Instant};

pub fn now() -> Instant {
    let t = usercalls::insecure_time();
    Instant {
        // The raw `insecure_time` usercall returns a 64-bit nanosecond count,
        // hence the number of seconds must be significantly smaller than i64::MAX.
        secs: t.as_secs() as i64,
        nanos: Nanoseconds::new(t.subsec_nanos()).unwrap(),
    }
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub struct SystemTime(Duration);

pub const UNIX_EPOCH: SystemTime = SystemTime(Duration::from_secs(0));

impl SystemTime {
    pub const MAX: SystemTime = SystemTime(Duration::MAX);

    pub const MIN: SystemTime = SystemTime(Duration::ZERO);

    pub fn now() -> SystemTime {
        SystemTime(usercalls::insecure_time())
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
