use crate::io;
use crate::num::NonZero;
use crate::time::Duration;

pub fn available_parallelism() -> io::Result<NonZero<usize>> {
    // QTEE is single threaded
    Ok(NonZero::new(1).unwrap())
}

pub fn sleep(dur: Duration) {
    let now = crate::time::Instant::now();
    while now.elapsed() <= dur {
        crate::hint::spin_loop();
    }
}
