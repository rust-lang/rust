//@ignore-target: windows # no libc time APIs on Windows
//@compile-flags: -Zmiri-disable-isolation
//@run-native: ignore-output

use std::time::{Duration, Instant};
use std::{env, mem, ptr};

#[path = "../../utils/libc.rs"]
mod libc_utils;
use libc_utils::errno_check;

fn set_tz(name: &str) {
    // FIXME: use libc declaration once <https://github.com/rust-lang/libc/pull/5792> is released.
    extern "C" {
        fn tzset();
    }

    env::set_var("TZ", name);
    unsafe { tzset() }; // re-read TZ env var (POSIX allows it to be cached)
}

fn main() {
    test_clocks();
    test_posix_gettimeofday();
    test_localtime_r_gmt();
    test_localtime_r_dst();
    test_localtime_r_posix_tz_string();
    test_localtime_r_epoch();
    test_localtime_r_invalid_tz();
    if libc::time_t::BITS == 64 {
        test_localtime_r_range();
    }
    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "freebsd",
        target_os = "android"
    ))]
    test_localtime_r_multiple_calls_deduplication();
    // Architecture-specific tests.
    #[cfg(target_pointer_width = "32")]
    test_localtime_r_future_32b();
    #[cfg(target_pointer_width = "64")]
    test_localtime_r_future_64b();

    test_nanosleep();
    #[cfg(any(
        target_os = "freebsd",
        target_os = "linux",
        target_os = "android",
        target_os = "solaris",
        target_os = "illumos"
    ))]
    {
        test_clock_nanosleep::absolute();
        test_clock_nanosleep::relative();
    }

    #[cfg(target_os = "macos")]
    test_mach_wait_until();
}

/// Tests whether clock support exists at all
fn test_clocks() {
    let mut tp = mem::MaybeUninit::<libc::timespec>::uninit();
    errno_check(unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, tp.as_mut_ptr()) });
    errno_check(unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, tp.as_mut_ptr()) });
    #[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "android"))]
    {
        errno_check(unsafe { libc::clock_gettime(libc::CLOCK_REALTIME_COARSE, tp.as_mut_ptr()) });
        errno_check(unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC_COARSE, tp.as_mut_ptr()) });
    }
    #[cfg(target_os = "macos")]
    {
        errno_check(unsafe { libc::clock_gettime(libc::CLOCK_UPTIME_RAW, tp.as_mut_ptr()) });
    }
}

fn test_posix_gettimeofday() {
    let mut tp = mem::MaybeUninit::<libc::timeval>::uninit();
    let tz = ptr::null_mut::<libc::timezone>();
    errno_check(unsafe { libc::gettimeofday(tp.as_mut_ptr(), tz.cast()) });
    let tv = unsafe { tp.assume_init() };
    assert!(tv.tv_sec > 0);
    assert!(tv.tv_usec >= 0); // Theoretically this could be 0.
}

#[derive(Debug)]
struct Tm {
    sec: libc::c_int,
    min: libc::c_int,
    hour: libc::c_int,
    mday: libc::c_int,
    mon: libc::c_int,
    year: libc::c_int,
    wday: libc::c_int,
    yday: libc::c_int,
    isdst: libc::c_int,
    gmtoff: libc::c_long,
    /// If this is empty, it is ignored for the comparison.
    zone: &'static str,
}

impl Tm {
    #[track_caller]
    fn assert_eq(&self, tm: &libc::tm) {
        let libc::tm {
            tm_sec,
            tm_min,
            tm_hour,
            tm_mday,
            tm_mon,
            tm_year,
            tm_wday,
            tm_yday,
            tm_isdst,
            #[cfg(any(
                target_os = "linux",
                target_os = "macos",
                target_os = "freebsd",
                target_os = "android"
            ))]
            tm_gmtoff,
            #[cfg(any(
                target_os = "linux",
                target_os = "macos",
                target_os = "freebsd",
                target_os = "android"
            ))]
            tm_zone,
        } = *tm;

        #[cfg(any(
            target_os = "linux",
            target_os = "macos",
            target_os = "freebsd",
            target_os = "android"
        ))]
        let tm_zone = unsafe { std::ffi::CStr::from_ptr(tm_zone).to_str().unwrap() };

        let eq = self.sec == tm_sec
            && self.min == tm_min
            && self.hour == tm_hour
            && self.mday == tm_mday
            && self.mon == tm_mon
            && self.year == tm_year
            && self.wday == tm_wday
            && self.yday == tm_yday
            && self.isdst == tm_isdst
            // Compare platform-specific fields.
            && cfg_select! {
                any(
                    target_os = "linux",
                    target_os = "macos",
                    target_os = "freebsd",
                    target_os = "android"
                ) => self.gmtoff == tm_gmtoff && (self.zone.is_empty() || self.zone == tm_zone),
                _ => {{
                    // Ignore non-existent fields.
                    let _unused = (self.gmtoff, self.zone);
                    true
                }}
            };
        if !eq {
            panic!(
                "`tm` value does not match expected reference:\nexpected: {self:?}\ngot: {tm:?}{}",
                cfg_select! {
                    any(
                        target_os = "linux",
                        target_os = "macos",
                        target_os = "freebsd",
                        target_os = "android"
                    ) => format_args!("\n  *tm_zone = {tm_zone:?}"),
                    _ => "",
                }
            );
        }
    }
}

/// Original GMT test
fn test_localtime_r_gmt() {
    set_tz("GMT");

    const TIME_SINCE_EPOCH: libc::time_t = 1712475836; // 2024-04-07 07:43:56 GMT
    let custom_time_ptr = &TIME_SINCE_EPOCH;
    let mut tm = unsafe { mem::zeroed::<libc::tm>() };
    let res = unsafe { libc::localtime_r(custom_time_ptr, &mut tm) };
    assert!(ptr::eq(res, &raw mut tm));

    let expected = Tm {
        sec: 56,
        min: 43,
        hour: 7,
        mday: 7,
        mon: 3,
        year: 124,
        wday: 0,
        yday: 97,
        isdst: 0,
        gmtoff: 0,
        zone: "GMT",
    };
    expected.assert_eq(&tm);
}

/// DST test
fn test_localtime_r_dst() {
    set_tz("Europe/London");

    const TIME_SINCE_EPOCH: libc::time_t = 1712475836; // 2024-04-21 07:43:56 GMT
    let custom_time_ptr = &TIME_SINCE_EPOCH;
    let mut tm = unsafe { mem::zeroed::<libc::tm>() };
    let res = unsafe { libc::localtime_r(custom_time_ptr, &mut tm) };
    assert!(ptr::eq(res, &raw mut tm));

    let expected = Tm {
        sec: 56,
        min: 43,
        hour: 8,
        mday: 7,
        mon: 3,
        year: 124,
        wday: 0,
        yday: 97,
        isdst: 1,
        gmtoff: 3600,
        zone: "BST",
    };
    expected.assert_eq(&tm);

    // If we go a bit earlier in the same timezone, we're out of DST!
    let custom_time_ptr = &(TIME_SINCE_EPOCH - 31 * 24 * 3600);
    let mut tm = unsafe { mem::zeroed::<libc::tm>() };
    let res = unsafe { libc::localtime_r(custom_time_ptr, &mut tm) };
    assert!(ptr::eq(res, &raw mut tm));

    let expected = Tm {
        sec: 56,
        min: 43,
        hour: 7,
        mday: 7,
        mon: 2,
        year: 124,
        wday: (5 * 7 - 31) % 7,
        yday: 97 - 31,
        isdst: 0,
        gmtoff: 0,
        zone: "GMT",
    };
    expected.assert_eq(&tm);
}

/// PST timezone test (testing different timezone handling).
fn test_localtime_r_posix_tz_string() {
    // `PST8PDT` often works but doesn't actually specify the DST rule.
    // jiff refuses to guess, so we only support TZ strings with explicit DST rules.
    set_tz("PST8PDT,M3.2.0,M11.1.0");

    const TIME_SINCE_EPOCH: libc::time_t = 1712475836; // 2024-04-07 07:43:56 GMT
    let custom_time_ptr = &TIME_SINCE_EPOCH;
    let mut tm = unsafe { mem::zeroed::<libc::tm>() };

    let res = unsafe { libc::localtime_r(custom_time_ptr, &mut tm) };
    assert!(ptr::eq(res, &mut tm));

    let expected = Tm {
        sec: 56,
        min: 43,
        hour: 0, // 7 - 7 = 0 (PDT offset)
        mday: 7,
        mon: 3,
        year: 124,
        wday: 0,
        yday: 97,
        isdst: 1,
        gmtoff: -7 * 3600, // -7 hours in seconds
        zone: "PDT",
    };
    expected.assert_eq(&tm);
}

/// Unix epoch test (edge case testing).
fn test_localtime_r_epoch() {
    set_tz("GMT");

    const TIME_SINCE_EPOCH: libc::time_t = 0; // 1970-01-01 00:00:00
    let custom_time_ptr = &TIME_SINCE_EPOCH;
    let mut tm = unsafe { mem::zeroed::<libc::tm>() };

    let res = unsafe { libc::localtime_r(custom_time_ptr, &mut tm) };
    assert!(ptr::eq(res, &raw mut tm));

    let expected = Tm {
        sec: 0,
        min: 0,
        hour: 0,
        mday: 1,
        mon: 0,
        year: 70,
        wday: 4, // Thursday
        yday: 0,
        isdst: 0,
        gmtoff: 0,
        zone: "GMT",
    };
    expected.assert_eq(&tm);
}

fn test_localtime_r_invalid_tz() {
    // Invalid time zones seem to be interpreted like GMT/UTC.
    set_tz("TimeZoneDoesNotExist");

    const TIME_SINCE_EPOCH: libc::time_t = 1712475836; // 2024-04-07 07:43:56 GMT
    let custom_time_ptr = &TIME_SINCE_EPOCH;
    let mut tm = unsafe { mem::zeroed::<libc::tm>() };
    let res = unsafe { libc::localtime_r(custom_time_ptr, &mut tm) };
    assert!(ptr::eq(res, &raw mut tm));

    let expected = Tm {
        sec: 56,
        min: 43,
        hour: 7,
        mday: 7,
        mon: 3,
        year: 124,
        wday: 0,
        yday: 97,
        isdst: 0,
        gmtoff: 0,
        // On Linux this seems to preserve the given name, but on macOS/FreeBSD we see
        // different behavior. The "natural" behavior of our implementation yields "UTC".
        zone: if cfg!(any(miri, target_vendor = "apple")) { "UTC" } else { "" },
    };
    expected.assert_eq(&tm);
}

/// Future date test (testing large values).
#[cfg(target_pointer_width = "64")]
fn test_localtime_r_future_64b() {
    set_tz("GMT");

    // Using 2050-01-01 00:00:00 for 64-bit systems
    // value that's safe for 64-bit time_t
    const TIME_SINCE_EPOCH: libc::time_t = 2524608000;
    let custom_time_ptr = &TIME_SINCE_EPOCH;
    let mut tm = unsafe { mem::zeroed::<libc::tm>() };

    let res = unsafe { libc::localtime_r(custom_time_ptr, &mut tm) };
    assert!(ptr::eq(res, &raw mut tm));

    let expected = Tm {
        sec: 0,
        min: 0,
        hour: 0,
        mday: 1,
        mon: 0,
        year: 150, // 2050 - 1900
        wday: 6,   // Saturday
        yday: 0,
        isdst: 0,
        gmtoff: 0,
        zone: "GMT",
    };
    expected.assert_eq(&tm);
}

/// Check timestamps outside the supported range.
fn test_localtime_r_range() {
    set_tz("UTC0");
    let mut tm = mem::MaybeUninit::<libc::tm>::uninit();
    for timestamp in [libc::time_t::MIN, libc::time_t::MAX] {
        assert!(unsafe { libc::localtime_r(&timestamp, tm.as_mut_ptr()) }.is_null());
        assert_eq!(libc_utils::errno(), libc::EOVERFLOW);
    }
}

/// Future date test (testing large values for 32b target).
#[cfg(target_pointer_width = "32")]
fn test_localtime_r_future_32b() {
    set_tz("GMT");

    // Using 2030-01-01 00:00:00 for 32-bit systems
    // Safe value within i32 range
    const TIME_SINCE_EPOCH: libc::time_t = 1893456000;
    let custom_time_ptr = &TIME_SINCE_EPOCH;
    let mut tm = unsafe { mem::zeroed::<libc::tm>() };

    let res = unsafe { libc::localtime_r(custom_time_ptr, &mut tm) };
    assert!(ptr::eq(res, &raw mut tm));

    // Verify 2030-01-01 00:00:00
    let expected = Tm {
        sec: 0,
        min: 0,
        hour: 0,
        mday: 1,
        mon: 0,
        year: 130, // 2030 - 1900
        wday: 2,   // Tuesday
        yday: 0,
        isdst: 0,
        gmtoff: 0,
        zone: "GMT",
    };
    expected.assert_eq(&tm);
}

/// Tests the behavior of `localtime_r` with multiple calls to ensure deduplication of `tm_zone` pointers.
#[cfg(any(target_os = "linux", target_os = "macos", target_os = "freebsd", target_os = "android"))]
fn test_localtime_r_multiple_calls_deduplication() {
    set_tz("PST8PDT");

    const TIME_SINCE_EPOCH_BASE: libc::time_t = 1712475836; // Base timestamp: 2024-04-07 07:43:56 GMT
    const NUM_CALLS: usize = 50;

    let mut unique_pointers = std::collections::HashSet::new();

    for i in 0..NUM_CALLS {
        let timestamp = TIME_SINCE_EPOCH_BASE + (i as libc::time_t * 3600); // Increment by 1 hour for each call
        let mut tm: libc::tm = unsafe { mem::zeroed::<libc::tm>() };
        let tm_ptr = unsafe { libc::localtime_r(&timestamp, &mut tm) };

        assert!(!tm_ptr.is_null(), "localtime_r failed for timestamp {timestamp}");

        unique_pointers.insert(tm.tm_zone);
    }

    let unique_count = unique_pointers.len();

    // Miri non-determinisitcally de-duplicates. Native always deduplicates.
    let min = if cfg!(miri) { 2 } else { 1 };
    assert!(
        unique_count >= min && unique_count <= (NUM_CALLS - 1),
        "Unexpected number of unique tm_zone pointers: {} (expected between {min} and {})",
        unique_count,
        NUM_CALLS - 1
    );
}

fn test_nanosleep() {
    let start_test_sleep = Instant::now();
    let duration_zero = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    let remainder = ptr::null_mut::<libc::timespec>();
    errno_check(unsafe { libc::nanosleep(&duration_zero, remainder) });
    assert!(start_test_sleep.elapsed() < Duration::from_millis(100));

    let start_test_sleep = Instant::now();
    let duration_100_millis = libc::timespec { tv_sec: 0, tv_nsec: 1_000_000_000 / 10 };
    let remainder = ptr::null_mut::<libc::timespec>();
    errno_check(unsafe { libc::nanosleep(&duration_100_millis, remainder) });
    assert!(start_test_sleep.elapsed() > Duration::from_millis(100));
}

#[cfg(any(
    target_os = "freebsd",
    target_os = "linux",
    target_os = "android",
    target_os = "solaris",
    target_os = "illumos"
))]
mod test_clock_nanosleep {
    use super::*;

    /// Helper function used to create an instant in the future
    fn add_100_millis(mut ts: libc::timespec) -> libc::timespec {
        // While tv_nsec has type `c_long` tv_sec has type `time_t`. These might
        // end up as different types (for example: like i32 and i64).
        const SECOND: libc::c_long = 1_000_000_000;
        ts.tv_nsec += SECOND / 10;
        // If this pushes tv_nsec to SECOND or higher, we need to overflow to tv_sec.
        ts.tv_sec += (ts.tv_nsec / SECOND) as libc::time_t;
        ts.tv_nsec %= SECOND;
        ts
    }

    /// Helper function to get the current time for testing relative sleeps
    fn timespec_now(clock: libc::clockid_t) -> libc::timespec {
        let mut timespec = mem::MaybeUninit::<libc::timespec>::uninit();
        errno_check(unsafe { libc::clock_gettime(clock, timespec.as_mut_ptr()) });
        unsafe { timespec.assume_init() }
    }

    pub fn absolute() {
        let start_test_sleep = Instant::now();
        let before_start = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        let remainder = ptr::null_mut::<libc::timespec>();
        errno_check(unsafe {
            // this will not sleep since unix time zero is in the past
            libc::clock_nanosleep(
                libc::CLOCK_MONOTONIC,
                libc::TIMER_ABSTIME,
                &before_start,
                remainder,
            )
        });
        assert!(start_test_sleep.elapsed() < Duration::from_millis(100));

        let start_test_sleep = Instant::now();
        let hunderd_millis_after_start = add_100_millis(timespec_now(libc::CLOCK_MONOTONIC));
        let remainder = ptr::null_mut::<libc::timespec>();
        errno_check(unsafe {
            libc::clock_nanosleep(
                libc::CLOCK_MONOTONIC,
                libc::TIMER_ABSTIME,
                &hunderd_millis_after_start,
                remainder,
            )
        });
        assert!(start_test_sleep.elapsed() > Duration::from_millis(100));
    }

    pub fn relative() {
        const NO_FLAGS: i32 = 0;

        let start_test_sleep = Instant::now();
        let duration_zero = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        let remainder = ptr::null_mut::<libc::timespec>();
        errno_check(unsafe {
            libc::clock_nanosleep(libc::CLOCK_MONOTONIC, NO_FLAGS, &duration_zero, remainder)
        });
        assert!(start_test_sleep.elapsed() < Duration::from_millis(100));

        let start_test_sleep = Instant::now();
        let duration_100_millis = libc::timespec { tv_sec: 0, tv_nsec: 1_000_000_000 / 10 };
        let remainder = ptr::null_mut::<libc::timespec>();
        errno_check(unsafe {
            libc::clock_nanosleep(libc::CLOCK_MONOTONIC, NO_FLAGS, &duration_100_millis, remainder)
        });
        assert!(start_test_sleep.elapsed() > Duration::from_millis(100));
    }
}

/// Tests that the thread does not wake up before the deadline arrives.
#[cfg(target_os = "macos")]
fn test_mach_wait_until() {
    let deadline = unsafe { mach2::mach_time::mach_absolute_time() } + 100_000_000;

    assert_eq!(
        unsafe { mach2::mach_time::mach_wait_until(deadline) },
        mach2::kern_return::KERN_SUCCESS
    );
    assert!(unsafe { mach2::mach_time::mach_absolute_time() } >= deadline);
}
