macro_rules! foo {
    () => {};
}

fn main() {
    let _ = foo![];
    //~^ERROR
}
