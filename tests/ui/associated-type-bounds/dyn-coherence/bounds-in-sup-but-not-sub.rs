// Make sure that the dyn-compatibility check for coherent associated types
// also checks supertraits.
// This is done because method confirmation doesn't like it when
// a subtrait is dyn-compatible but the supertrait is not.

trait Super<T> {
    type Assoc;
}
// `Sub` is dyn-incompatible due to conflicting associated type bounds,
// since we can't prove that `Super<T>` and `Super<U>` are distinct traits.
trait Sub<T, U>: Super<T, Assoc = u32> + Super<U, Assoc = u64> {
    fn method(&self);
}
// If not for the supertrait check, `SubSub` would be dyn-compatible,
// since it has associated type bounds on `Super<i32>` and `Super<i64>`,
// which are definitely distinct traits.
trait SubSub: Sub<i32, i64> {}

fn check(x: &dyn SubSub) {
    //~^ ERROR the trait `SubSub` is not dyn compatible
    x.method();
}

fn main() {}
