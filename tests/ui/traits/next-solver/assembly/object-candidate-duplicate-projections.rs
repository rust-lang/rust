//@ run-pass
//@ edition: 2024
//@ compile-flags: -Znext-solver=globally
//@ ignore-compare-mode-next-solver

// Regression test for #167513: identical supertrait projections
// must not introduce another object-candidate replacement choice.

trait Super<T> {
    type Assoc;
}

trait Two<T, U>:
    Super<T, Assoc = u32>
    + Super<U, Assoc = u32>
{
    fn value(&self) -> u32 { 2 }
}

trait Three<T, U, V>:
    Super<T, Assoc = u32>
    + Super<U, Assoc = u32>
    + Super<V, Assoc = u32>
{
    fn value(&self) -> u32 { 3 }
}

struct Thing;

impl Super<i32> for Thing {
    type Assoc = u32;
}

impl Two<i32, i32> for Thing {}
impl Three<i32, i32, i32> for Thing {}

#[inline(never)]
fn call_two<T, U>(x: &dyn Two<T, U>) -> u32 {
    x.value()
}

#[inline(never)]
fn call_three<T, U, V>(x: &dyn Three<T, U, V>) -> u32 {
    x.value()
}

fn main() {
    let thing = Thing;
    assert_eq!(call_two::<i32, i32>(&thing), 2);
    assert_eq!(call_three::<i32, i32, i32>(&thing), 3);
}
