//@check-pass

mod _extern {
    #[no_mangle]
    fn myextern() {}
}

extern "Rust" {
    fn myextern();
}

static X: unsafe fn() = myextern;

fn main() {}
