//@ edition: 2024
//@ dont-require-annotations: ERROR
//@ compare-output-by-lines
// Regression test for https://github.com/rust-lang/rust/issues/166458
trait Uto {}

struct Bar<A> {
    f: A
}

fn foo(b: Box<Bar() -> [u32; {
        impl Uto for &(Bar(),()) {}

    }] >) {
}

fn main() {}
