//@ run-pass
//@ edition: 2024
//@ compile-flags: -Znext-solver=globally
//@ ignore-compare-mode-next-solver

// Higher-ranked, alpha-equivalent projection clauses.

trait Super<'a, T> {
    type Assoc;
}

trait Sub<T, U>:
    for<'a> Super<'a, T, Assoc = &'a u8>
    + for<'b> Super<'b, U, Assoc = &'b u8>
{
    fn value(&self) -> u32 { 4 }
}

struct Thing;

impl<'a> Super<'a, i32> for Thing {
    type Assoc = &'a u8;
}

impl Sub<i32, i32> for Thing {}

#[inline(never)]
fn call(x: &dyn Sub<i32, i32>) -> u32 {
    x.value()
}

fn main() {
    assert_eq!(call(&Thing), 4);
}
