// Regression test for <https://github.com/rust-lang/rust/issues/168343> and
// <https://github.com/rust-lang/rust/issues/168344>, where an if-else chain
// with coercions failed to compile.

//@ check-pass

fn repro_slice(a: bool, b: bool, v: &Vec<u8>) {
    let _bytes = if a {
        v
    } else if b {
        &[]
    } else {
        &v[1..]
    };
}

pub fn f(n: u8) -> Box<dyn Iterator<Item = u8>> {
    let iter = if n == 0 {
        Box::new(Some(1).into_iter())
    } else if n == 1 {
        Box::new(std::iter::once(1))
    } else {
        Box::new(std::iter::empty()) as Box<dyn Iterator<Item = u8>>
    };
    iter
}

fn main() {}
