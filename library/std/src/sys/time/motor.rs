use core::num::niche_types::Nanoseconds;

pub use moto_rt::time::{SystemTime, UNIX_EPOCH};

use crate::time::Instant;

pub fn now() -> Instant {
    let uptime = moto_rt::time::since_system_start();
    let secs = uptime.as_secs().cast_signed();
    let nanos = Nanoseconds::new(uptime.subsec_nanos()).unwrap();
    Instant { secs, nanos }
}
