// Because we currently use an empty param env while equating `T::Bar` with `u16`,
// we cannot prove that `T::Bar != u16`.
// Therefore, we currently reject this code, even though we could accept it.

trait Foo {
    type Bar;
}

trait Super<T> {
    type Assoc;
}

trait Sub<T: Foo<Bar = u8>>: Super<T::Bar, Assoc = i32> + Super<u16, Assoc = i64> {}

fn foo<T: Foo<Bar = u8>>(x: &dyn Sub<T>) {}
//~^ ERROR the trait `Sub` is not dyn compatible

fn main() {}
