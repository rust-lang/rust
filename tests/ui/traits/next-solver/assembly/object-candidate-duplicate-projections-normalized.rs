//@ run-pass
//@ edition: 2024
//@ compile-flags: -Znext-solver=globally

trait Super<T> { type Assoc; }
trait Alias { type Output; }
struct Marker;
impl Alias for Marker { type Output = u32; }
trait Many<T, U>:
    Super<T, Assoc = u32>
    + Super<U, Assoc = <Marker as Alias>::Output>
{
    fn method(&self) {}
}
struct S;
impl Super<i32> for S { type Assoc = u32; }
impl Many<i32, i32> for S {}
fn call<T, U>(x: &dyn Many<T, U>) { x.method(); }
fn main() { call(&S); }
