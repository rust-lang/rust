use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::*;

fn init_trace_logger() {
    let cfg = rustc_log::LoggerConfig {
        filter: Ok("trace".to_owned()),
        color_logs: Ok("never".to_owned()),
        verbose_entry_exit: Err(env::VarError::NotPresent),
        verbose_thread_ids: Err(env::VarError::NotPresent),
        backtrace: Err(env::VarError::NotPresent),
        json: Err(env::VarError::NotPresent),
        output_target: Err(env::VarError::NotPresent),
        wraptree: Err(env::VarError::NotPresent),
        lines: Err(env::VarError::NotPresent),
    };
    rustc_log::init_logger(cfg).unwrap();
}

fn run_ignored_in_subprocess(test_name: &str) -> String {
    let mut child = Command::new(env::current_exe().unwrap())
        .arg("--ignored")
        .arg("--exact")
        .arg(test_name)
        .arg("--nocapture")
        .env("RUSTC_ICE", "0")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stderr_pipe = child.stderr.take().unwrap();
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr_pipe.read_to_end(&mut buf);
        buf
    });

    let deadline = Instant::now() + Duration::from_secs(30);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("timed out waiting for `{test_name}` (possible deadlock)");
        }
        std::thread::sleep(Duration::from_millis(10));
    };

    let stderr = reader.join().unwrap();
    let stderr_str = String::from_utf8_lossy(&stderr).into_owned();
    assert!(status.success(), "`{test_name}` failed with {status}:\n{stderr_str}");
    stderr_str
}

// Regression test for <https://github.com/rust-lang/rust/issues/159280>:
// panicking while another thread is actively logging via `RUSTC_LOG=trace`
// must not ABBA-deadlock on `stderr` and the tracing subscriber lock.
#[test]
fn no_deadlock_on_panic_with_concurrent_tracing() {
    let stderr = run_ignored_in_subprocess("tests::concurrent_panic_with_tracing_worker");
    assert!(stderr.contains("error: the compiler unexpectedly panicked"), "{stderr}");
    assert!(stderr.contains("background tracing event"), "{stderr}");
}

#[test]
#[ignore]
fn concurrent_panic_with_tracing_worker() {
    let _ = ICE_PATH.set(None);
    init_trace_logger();
    install_ice_hook(DEFAULT_BUG_REPORT_URL, |_| ());

    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let bg = std::thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            trace!("background tracing event");
        }
    });

    for _ in 0..50 {
        let _ = panic::catch_unwind(|| {
            panic!("simulated ICE panic");
        });
    }

    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
}

// Ensure panicking inside a traced argument's `Debug` impl does not
// self-deadlock when `report_ice` emits diagnostics.
#[test]
fn no_deadlock_on_panic_inside_tracing_format() {
    let stderr = run_ignored_in_subprocess("tests::panic_inside_tracing_format_worker");
    assert!(stderr.contains("error: the compiler unexpectedly panicked"), "{stderr}");
}

#[test]
#[ignore]
fn panic_inside_tracing_format_worker() {
    struct PanicOnDebug;
    impl std::fmt::Debug for PanicOnDebug {
        fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            panic!("panic inside Debug::fmt");
        }
    }

    let _ = ICE_PATH.set(None);
    init_trace_logger();
    install_ice_hook(DEFAULT_BUG_REPORT_URL, |_| ());

    let _ = panic::catch_unwind(|| {
        trace!(?PanicOnDebug);
    });
}
