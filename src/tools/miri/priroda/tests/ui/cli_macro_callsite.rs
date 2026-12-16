// Calls through a macro report the invocation site, not the expansion.
macro_rules! wrapper {
    () => {
        inner()
    };
}

fn inner() {
    let leaf = 1;
    let _ = leaf;
}

fn main() {
    wrapper!();
}
