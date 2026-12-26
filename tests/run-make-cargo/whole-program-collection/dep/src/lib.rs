use std::cell::Cell;

#[unsafe(no_mangle)]
pub static A: u8 = 0;

// `main.rs` only calls this through its own `extern` declaration, so nothing in MIR tells the
// collector that it is used.
#[unsafe(no_mangle)]
pub extern "C" fn wpc_add(a: u32, b: u32) -> u32 {
    a + b
}

thread_local! {
    static COUNTER: Cell<u32> = const { Cell::new(0) };
}

pub fn increment_counter() -> u32 {
    COUNTER.with(|counter| {
        counter.set(counter.get() + 1);
        counter.get()
    })
}

pub fn sum<T: Into<u64>>(items: Vec<T>) -> u64 {
    items.into_iter().map(Into::into).sum()
}

#[inline(never)]
pub fn do_panic(message: &str) -> ! {
    panic!("{message}")
}
