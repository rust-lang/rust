fn main() {
    let panic_at = std::env::args().nth(1).map(|argument| argument.parse().unwrap()).unwrap_or(-1);
    PANIC_AT.with(|cell| cell.set(panic_at));
    // The log is printed at every panic too, so that it is complete when a panic aborts.
    panic::set_hook(Box::new(|_| print_log()));
    let result = panic::catch_unwind(|| body());
    print_log();
    if LOG_LENGTH.load(Ordering::Relaxed) > LOG.len() {
        println!("log overflow");
    }
    println!("end:{}", result.is_err());
    println!("steps:{}", STEPS.with(Cell::get));
}
