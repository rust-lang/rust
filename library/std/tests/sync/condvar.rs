use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::channel;
use std::thread;
use std::time::Duration;

use super::{nonpoison_and_poison_unwrap_test, run_while_unwinding};

nonpoison_and_poison_unwrap_test!(
    name: smoke,
    test_body: {
        use locks::Condvar;

        let c = Condvar::new();
        c.notify_one();
        c.notify_all();
    }
);

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn poison_notify_one() {
    use std::sync::poison::{Condvar, Mutex};

    let m = Arc::new(Mutex::new(()));
    let m2 = m.clone();
    let c = Arc::new(Condvar::new());
    let c2 = c.clone();

    let g = m.lock().unwrap();
    let _t = thread::spawn(move || {
        let _g = m2.lock().unwrap();
        c2.notify_one();
    });

    let g = c.wait(g).unwrap();
    drop(g);
}

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn nonpoison_notify_one() {
    use std::sync::nonpoison::{Condvar, Mutex};

    let m = Arc::new(Mutex::new(()));
    let m2 = m.clone();
    let c = Arc::new(Condvar::new());
    let c2 = c.clone();

    let mut g = m.lock();
    let _t = thread::spawn(move || {
        let _g = m2.lock();
        c2.notify_one();
    });

    c.wait(&mut g);
    drop(g);
}

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn poison_notify_all() {
    use std::sync::poison::{Condvar, Mutex};

    const N: usize = 10;

    let data = Arc::new((Mutex::new(0), Condvar::new()));
    let (tx, rx) = channel();
    for _ in 0..N {
        let data = data.clone();
        let tx = tx.clone();
        thread::spawn(move || {
            let &(ref lock, ref cond) = &*data;
            let mut cnt = lock.lock().unwrap();
            *cnt += 1;
            if *cnt == N {
                tx.send(()).unwrap();
            }
            while *cnt != 0 {
                cnt = cond.wait(cnt).unwrap();
            }
            tx.send(()).unwrap();
        });
    }
    drop(tx);

    let &(ref lock, ref cond) = &*data;
    rx.recv().unwrap();
    let mut cnt = lock.lock().unwrap();
    *cnt = 0;
    cond.notify_all();
    drop(cnt);

    for _ in 0..N {
        rx.recv().unwrap();
    }
}

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn nonpoison_notify_all() {
    use std::sync::nonpoison::{Condvar, Mutex};

    const N: usize = 10;

    let data = Arc::new((Mutex::new(0), Condvar::new()));
    let (tx, rx) = channel();
    for _ in 0..N {
        let data = data.clone();
        let tx = tx.clone();
        thread::spawn(move || {
            let &(ref lock, ref cond) = &*data;
            let mut cnt = lock.lock();
            *cnt += 1;
            if *cnt == N {
                tx.send(()).unwrap();
            }
            while *cnt != 0 {
                cond.wait(&mut cnt);
            }
            tx.send(()).unwrap();
        });
    }
    drop(tx);

    let &(ref lock, ref cond) = &*data;
    rx.recv().unwrap();
    let mut cnt = lock.lock();
    *cnt = 0;
    cond.notify_all();
    drop(cnt);

    for _ in 0..N {
        rx.recv().unwrap();
    }
}

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn poison_test_mutex_arc_condvar() {
    use std::sync::poison::{Condvar, Mutex};

    struct Packet<T>(Arc<(Mutex<T>, Condvar)>);

    let packet = Packet(Arc::new((Mutex::new(false), Condvar::new())));
    let packet2 = Packet(packet.0.clone());

    let (tx, rx) = channel();

    let _t = thread::spawn(move || {
        // Wait until our parent has taken the lock.
        rx.recv().unwrap();
        let &(ref lock, ref cvar) = &*packet2.0;

        // Set the data to `true` and wake up our parent.
        let mut guard = lock.lock().unwrap();
        *guard = true;
        cvar.notify_one();
    });

    let &(ref lock, ref cvar) = &*packet.0;
    let mut guard = lock.lock().unwrap();
    // Wake up our child.
    tx.send(()).unwrap();

    // Wait until our child has set the data to `true`.
    assert!(!*guard);
    while !*guard {
        guard = cvar.wait(guard).unwrap();
    }
}

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn nonpoison_test_mutex_arc_condvar() {
    use std::sync::nonpoison::{Condvar, Mutex};

    struct Packet<T>(Arc<(Mutex<T>, Condvar)>);

    let packet = Packet(Arc::new((Mutex::new(false), Condvar::new())));
    let packet2 = Packet(packet.0.clone());

    let (tx, rx) = channel();

    let _t = thread::spawn(move || {
        // Wait until our parent has taken the lock.
        rx.recv().unwrap();
        let &(ref lock, ref cvar) = &*packet2.0;

        // Set the data to `true` and wake up our parent.
        let mut guard = lock.lock();
        *guard = true;
        cvar.notify_one();
    });

    let &(ref lock, ref cvar) = &*packet.0;
    let mut guard = lock.lock();
    // Wake up our child.
    tx.send(()).unwrap();

    // Wait until our child has set the data to `true`.
    assert!(!*guard);
    while !*guard {
        cvar.wait(&mut guard);
    }
}

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn poison_wait_while() {
    use std::sync::poison::{Condvar, Mutex};

    let pair = Arc::new((Mutex::new(false), Condvar::new()));
    let pair2 = pair.clone();

    // Inside of our lock, spawn a new thread, and then wait for it to start.
    thread::spawn(move || {
        let &(ref lock, ref cvar) = &*pair2;
        let mut started = lock.lock().unwrap();
        *started = true;
        // We notify the condvar that the value has changed.
        cvar.notify_one();
    });

    // Wait for the thread to start up.
    let &(ref lock, ref cvar) = &*pair;
    let guard = cvar.wait_while(lock.lock().unwrap(), |started| !*started).unwrap();
    assert!(*guard);
}

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn nonpoison_wait_while() {
    use std::sync::nonpoison::{Condvar, Mutex};

    let pair = Arc::new((Mutex::new(false), Condvar::new()));
    let pair2 = pair.clone();

    // Inside of our lock, spawn a new thread, and then wait for it to start.
    thread::spawn(move || {
        let &(ref lock, ref cvar) = &*pair2;
        let mut started = lock.lock();
        *started = true;
        // We notify the condvar that the value has changed.
        cvar.notify_one();
    });

    // Wait for the thread to start up.
    let &(ref lock, ref cvar) = &*pair;
    let mut guard = lock.lock();
    cvar.wait_while(&mut guard, |started| !*started);
    assert!(*guard);
}

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn poison_wait_timeout_wait() {
    use std::sync::poison::{Condvar, Mutex};

    let m = Arc::new(Mutex::new(()));
    let c = Arc::new(Condvar::new());

    loop {
        let g = m.lock().unwrap();
        let (_g, no_timeout) = c.wait_timeout(g, Duration::from_millis(1)).unwrap();
        assert!(m.try_lock().is_err());

        // spurious wakeups mean this isn't necessarily true
        // so execute test again, if not timeout
        if !no_timeout.timed_out() {
            continue;
        }

        break;
    }
}

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn nonpoison_wait_timeout_wait() {
    use std::sync::nonpoison::{Condvar, Mutex};

    let m = Arc::new(Mutex::new(()));
    let c = Arc::new(Condvar::new());

    loop {
        let mut g = m.lock();
        let no_timeout = c.wait_timeout(&mut g, Duration::from_millis(1));
        assert!(m.try_lock().is_err());

        // spurious wakeups mean this isn't necessarily true
        // so execute test again, if not timeout
        if !no_timeout.timed_out() {
            continue;
        }

        break;
    }
}

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn poison_wait_timeout_while_wait() {
    use std::sync::poison::{Condvar, Mutex};

    let m = Arc::new(Mutex::new(()));
    let c = Arc::new(Condvar::new());

    let g = m.lock().unwrap();
    let (_g, wait) = c.wait_timeout_while(g, Duration::from_millis(1), |_| true).unwrap();
    // no spurious wakeups. ensure it timed-out
    assert!(wait.timed_out());
}

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn nonpoison_wait_timeout_while_wait() {
    use std::sync::nonpoison::{Condvar, Mutex};

    let m = Arc::new(Mutex::new(()));
    let c = Arc::new(Condvar::new());

    let mut g = m.lock();
    let wait = c.wait_timeout_while(&mut g, Duration::from_millis(1), |_| true);
    // no spurious wakeups. ensure it timed-out
    assert!(wait.timed_out());
}

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn poison_wait_timeout_while_instant_satisfy() {
    use std::sync::poison::{Condvar, Mutex};

    let m = Arc::new(Mutex::new(()));
    let c = Arc::new(Condvar::new());

    let g = m.lock().unwrap();
    let (_g, wait) = c.wait_timeout_while(g, Duration::from_millis(0), |_| false).unwrap();
    // ensure it didn't time-out even if we were not given any time.
    assert!(!wait.timed_out());
}

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn nonpoison_wait_timeout_while_instant_satisfy() {
    use std::sync::nonpoison::{Condvar, Mutex};

    let m = Arc::new(Mutex::new(()));
    let c = Arc::new(Condvar::new());

    let mut g = m.lock();
    let wait = c.wait_timeout_while(&mut g, Duration::from_millis(0), |_| false);
    // ensure it didn't time-out even if we were not given any time.
    assert!(!wait.timed_out());
}

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn poison_wait_timeout_while_wake() {
    use std::sync::poison::{Condvar, Mutex};

    let pair = Arc::new((Mutex::new(false), Condvar::new()));
    let pair_copy = pair.clone();

    let &(ref m, ref c) = &*pair;
    let g = m.lock().unwrap();
    let _t = thread::spawn(move || {
        let &(ref lock, ref cvar) = &*pair_copy;
        let mut started = lock.lock().unwrap();
        thread::sleep(Duration::from_millis(1));
        *started = true;
        cvar.notify_one();
    });

    let (g2, wait) = c
        .wait_timeout_while(g, Duration::from_millis(u64::MAX), |&mut notified| !notified)
        .unwrap();
    // ensure it didn't time-out even if we were not given any time.
    assert!(!wait.timed_out());
    assert!(*g2);
}

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn nonpoison_wait_timeout_while_wake() {
    use std::sync::nonpoison::{Condvar, Mutex};

    let pair = Arc::new((Mutex::new(false), Condvar::new()));
    let pair_copy = pair.clone();

    let &(ref m, ref c) = &*pair;
    let mut g = m.lock();
    let _t = thread::spawn(move || {
        let &(ref lock, ref cvar) = &*pair_copy;
        let mut started = lock.lock();
        thread::sleep(Duration::from_millis(1));
        *started = true;
        cvar.notify_one();
    });

    let wait =
        c.wait_timeout_while(&mut g, Duration::from_millis(u64::MAX), |&mut notified| !notified);
    // ensure it didn't time-out even if we were not given any time.
    assert!(!wait.timed_out());
    assert!(*g);
}

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn poison_wait_timeout_woken_before_timeout() {
    use std::sync::poison::{Condvar, Mutex};

    let m = Mutex::new(false);
    let c = Condvar::new();
    let count = AtomicUsize::new(0);

    thread::scope(|s| {
        let mut g = m.lock().unwrap();

        // Spawn a child thread that will notify the condvar while it holds the lock.
        s.spawn(|| {
            // Since the main thread currently holds the lock, the child thread cannot acquire the
            // lock until the main thread calls `wait_timeout`.
            let mut g = m.lock().unwrap();

            // Wait a little bit to give the parent thread a chance to block (for testing purposes).
            thread::sleep(Duration::from_millis(1));

            *g = true;
            c.notify_one();
        });

        while !*g {
            // We sincerely hope that we do not need to wait this long...
            let (g2, timeout_res) = c.wait_timeout(g, Duration::from_millis(u64::MAX)).unwrap();

            assert!(!timeout_res.timed_out()); // We indeed did not have to wait that long!

            g = g2;
            count.fetch_add(1, Ordering::Relaxed);

            // Note that the condvar might spuriously wake up so we still need to check the
            // condition we were waiting for actually happened, which is why we have this loop.
        }
    });

    assert!(
        count.load(Ordering::Relaxed) > 0,
        "parent somehow did not wait for the notification from the child"
    );
}

#[test]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))] // No threads.
fn nonpoison_wait_timeout_woken_before_timeout() {
    use std::sync::nonpoison::{Condvar, Mutex};

    let m = Mutex::new(false);
    let c = Condvar::new();
    let count = AtomicUsize::new(0);

    thread::scope(|s| {
        let mut g = m.lock();

        // Spawn a child thread that will notify the condvar while it holds the lock.
        s.spawn(|| {
            // Since the main thread currently holds the lock, the child thread cannot acquire the
            // lock until the main thread calls `wait_timeout`.
            let mut g = m.lock();

            // Wait a little bit to give the parent thread a chance to block (for testing purposes).
            thread::sleep(Duration::from_millis(1));

            *g = true;
            c.notify_one();
        });

        while !*g {
            // We sincerely hope that we do not need to wait this long...
            let timeout_res = c.wait_timeout(&mut g, Duration::from_millis(u64::MAX));

            assert!(!timeout_res.timed_out()); // We indeed did not have to wait that long!

            count.fetch_add(1, Ordering::Relaxed);

            // Note that the condvar might spuriously wake up so we still need to check the
            // condition we were waiting for actually happened, which is why we have this loop.
        }
    });

    assert!(
        count.load(Ordering::Relaxed) > 0,
        "parent somehow did not wait for the notification from the child"
    );
}

// Some platforms internally cast the timeout duration into nanoseconds.
// If they fail to consider overflow during the conversion (I'm looking
// at you, macOS), `wait_timeout` will return immediately and indicate a
// timeout for durations that are slightly longer than u64::MAX nanoseconds.
// `std` should guard against this by clamping the timeout.
// See #37440 for context.
#[test]
fn poison_timeout_nanoseconds() {
    use std::sync::poison::{Condvar, Mutex};

    let sent = Mutex::new(false);
    let cond = Condvar::new();

    thread::scope(|s| {
        s.spawn(|| {
            // Sleep so that the other thread has a chance to encounter the
            // timeout.
            thread::sleep(Duration::from_secs(2));
            *sent.lock().unwrap() = true;
            cond.notify_all();
        });

        let mut guard = sent.lock().unwrap();
        // Loop until `sent` is set by the thread to guard against spurious
        // wakeups. If the `wait_timeout` happens just before the signal by
        // the other thread, such a spurious wakeup might prevent the
        // miscalculated timeout from occurring, but this is basically just
        // a smoke test anyway.
        loop {
            if *guard {
                break;
            }

            // If there is internal overflow, this call will return almost
            // immediately, before the other thread has reached the `notify_all`,
            // and indicate a timeout.
            let (g, res) = cond
                .wait_timeout(guard, Duration::from_secs(u64::MAX.div_ceil(1_000_000_000)))
                .unwrap();
            assert!(!res.timed_out());
            guard = g;
        }
    })
}

#[test]
fn nonpoison_timeout_nanoseconds() {
    use std::sync::nonpoison::{Condvar, Mutex};

    let sent = Mutex::new(false);
    let cond = Condvar::new();

    thread::scope(|s| {
        s.spawn(|| {
            // Sleep so that the other thread has a chance to encounter the
            // timeout.
            thread::sleep(Duration::from_secs(2));
            sent.set(true);
            cond.notify_all();
        });

        let mut guard = sent.lock();
        // Loop until `sent` is set by the thread to guard against spurious
        // wakeups. If the `wait_timeout` happens just before the signal by
        // the other thread, such a spurious wakeup might prevent the
        // miscalculated timeout from occurring, but this is basically just
        // a smoke test anyway.
        loop {
            if *guard {
                break;
            }

            // If there is internal overflow, this call will return almost
            // immediately, before the other thread has reached the `notify_all`,
            // and indicate a timeout.
            let res = cond
                .wait_timeout(&mut guard, Duration::from_secs(u64::MAX.div_ceil(1_000_000_000)));
            assert!(!res.timed_out());
        }
    })
}

#[test]
#[cfg_attr(not(panic = "unwind"), ignore = "test requires unwinding support")]
fn test_arc_condvar_poison() {
    use std::sync::poison::{Condvar, Mutex};

    struct Packet<T>(Arc<(Mutex<T>, Condvar)>);

    let packet = Packet(Arc::new((Mutex::new(1), Condvar::new())));
    let packet2 = Packet(packet.0.clone());
    let (tx, rx) = channel();

    let _t = thread::spawn(move || -> () {
        rx.recv().unwrap();
        let &(ref lock, ref cvar) = &*packet2.0;
        let _g = lock.lock().unwrap();
        cvar.notify_one();
        // Parent should fail when it wakes up.
        panic!();
    });

    let &(ref lock, ref cvar) = &*packet.0;
    let mut lock = lock.lock().unwrap();
    tx.send(()).unwrap();
    while *lock == 1 {
        match cvar.wait(lock) {
            Ok(l) => {
                lock = l;
                assert_eq!(*lock, 1);
            }
            Err(..) => break,
        }
    }
}

#[test]
#[cfg_attr(not(panic = "unwind"), ignore = "test requires unwinding support")]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))]
fn wait_while_reports_poison_on_reacquisition() {
    use std::sync::poison::{Condvar, Mutex, TryLockError};

    let mutex = Mutex::new(false);
    let condvar = Condvar::new();
    let guard = mutex.lock().unwrap();

    thread::scope(|scope| {
        // A thread can notify a waiter and then panic before releasing the mutex.
        let worker = scope.spawn(|| {
            let mut guard = mutex.lock().unwrap();
            *guard = true;
            condvar.notify_one();

            panic!("spoke too soon");
        });

        let error = condvar
            .wait_while(guard, |ready| {
                // The worker holds the mutex from the time it sets `ready` until it panics.
                // If the predicate sees `true`, `wait_while` called it again when it should
                // have returned the poison error.
                assert!(!*ready, "wait_while called the predicate after poisoning");
                true
            })
            .unwrap_err();

        assert!(**error.get_ref());
        assert!(matches!(mutex.try_lock(), Err(TryLockError::WouldBlock)));
        worker.join().unwrap_err();
    });
}

#[test]
#[cfg_attr(not(panic = "unwind"), ignore = "test requires unwinding support")]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))]
fn wait_while_preserves_acquisition_during_unwind() {
    use std::sync::poison::{Condvar, Mutex};

    let mutex = Mutex::new(false);
    let condvar = Condvar::new();

    let guard = run_while_unwinding(|| mutex.lock()).unwrap();

    thread::scope(|scope| {
        scope.spawn(|| {
            *mutex.lock().unwrap() = true;
            condvar.notify_one();
        });

        // The thread was already panicking when it acquired the guard, so dropping it during a
        // second panic must leave the mutex unpoisoned. If `wait_while` recorded the panic state
        // again between panics, the guard would incorrectly poison the mutex on drop.
        let guard = condvar.wait_while(guard, |ready| !*ready).unwrap();
        run_while_unwinding(|| drop(guard));
    });

    assert!(*mutex.try_lock().unwrap());
}

#[test]
#[cfg_attr(not(panic = "unwind"), ignore = "test requires unwinding support")]
#[cfg(not(any(target_os = "emscripten", target_os = "wasi")))]
fn wait_timeout_during_unwind_poisons_on_drop() {
    use std::sync::poison::{Condvar, Mutex, TryLockError};

    let mutex = Mutex::new(());
    let condvar = Condvar::new();
    let guard = mutex.lock().unwrap();

    // The panic started while the thread held the guard, so dropping it during unwinding must
    // poison the mutex. If `wait_timeout` recorded the panic state again during the wait, the
    // guard would incorrectly leave the mutex unpoisoned on drop.
    let result = run_while_unwinding(|| condvar.wait_timeout(guard, Duration::ZERO).map(drop));
    result.unwrap();

    assert!(matches!(mutex.try_lock(), Err(TryLockError::Poisoned(_))));
}
