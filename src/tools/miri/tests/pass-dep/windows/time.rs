//@only-target: windows # this directly tests windows-only functions
//@revisions: with_isolation without_isolation
//@[without_isolation] compile-flags: -Zmiri-disable-isolation
//@[without_isolation]run-native

use std::mem::MaybeUninit;
use std::thread;
use std::time::Duration;

use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows_sys::Win32::System::Threading::Sleep;

fn performance_counter() -> i64 {
    let mut counter = MaybeUninit::uninit();
    assert_ne!(unsafe { QueryPerformanceCounter(counter.as_mut_ptr()) }, 0);
    unsafe { counter.assume_init() }
}

fn performance_frequency() -> i64 {
    let mut frequency = MaybeUninit::uninit();
    assert_ne!(unsafe { QueryPerformanceFrequency(frequency.as_mut_ptr()) }, 0);
    unsafe { frequency.assume_init() }
}

fn test_sleep() {
    let before = std::time::Instant::now();
    unsafe { Sleep(10) };
    let after = std::time::Instant::now();
    let elapsed = after - before;
    let expected = Duration::from_millis(10);
    // Allow up to 10x the expected duration for scheduling delays.
    assert!(
        expected <= elapsed && elapsed <= 10 * expected,
        "elapsed time: {elapsed:?}\nexpected time: {expected:?}"
    );
}

#[cfg(without_isolation)]
fn test_system_time(
    get_system_time: unsafe extern "system" fn(*mut windows_sys::Win32::Foundation::FILETIME),
) {
    let mut time = MaybeUninit::uninit();
    unsafe { get_system_time(time.as_mut_ptr()) };
    let before = unsafe { time.assume_init() };
    let before = (before.dwHighDateTime as u64) << 32 | (before.dwLowDateTime as u64);
    unsafe { Sleep(10) };
    unsafe { get_system_time(time.as_mut_ptr()) };
    let after = unsafe { time.assume_init() };
    let after = (after.dwHighDateTime as u64) << 32 | (after.dwLowDateTime as u64);
    let elapsed = after - before;
    // FILETIME is in 100-nanosecond intervals, so 10ms = 100_000 ticks.
    let expected = 100_000;
    // Allow up to 10x the expected duration for scheduling delays.
    assert!(
        expected <= elapsed && elapsed <= 10 * expected,
        "elapsed ticks: {elapsed}\nexpected ticks: {expected}"
    );
}

fn main() {
    let frequency = performance_frequency();
    assert!(frequency > 0);

    // The frequency is fixed and shared across threads.
    assert_eq!(thread::spawn(performance_frequency).join().unwrap(), frequency);

    let before = performance_counter();
    thread::sleep(Duration::from_millis(10));
    let after = performance_counter();
    assert!(after >= before);
    let elapsed = after - before;
    // frequency is ticks-per-second; compute ticks-per-10ms
    let expected = frequency / 100;
    // Allow up to 10x the expected duration for scheduling delays.
    assert!(
        expected <= elapsed && elapsed <= 10 * expected,
        "elapsed ticks: {elapsed}\nexpected ticks: {expected}"
    );

    test_sleep();
    #[cfg(without_isolation)]
    {
        use windows_sys::Win32::System::SystemInformation::{
            GetSystemTimeAsFileTime, GetSystemTimePreciseAsFileTime,
        };
        test_system_time(GetSystemTimeAsFileTime);
        test_system_time(GetSystemTimePreciseAsFileTime);
    }
}
