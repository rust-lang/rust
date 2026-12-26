// Unifying `T::Bar` with `u16` requires normalizing `T::Bar`.
// Naively doing so while there are infer vars in the param env makes the trait solver unhappy.
// So, test that we handle this case correctly.

trait Foo {
    type Bar;
}

trait Super<T> {
    type Assoc;
}

trait Sub<T: Foo>: Super<T::Bar, Assoc = u32> + Super<u16, Assoc = u64> {}

fn foo<T: Foo>(_: &dyn Sub<T>) {}
//~^ ERROR the trait `Sub` is not dyn compatible

fn main() {}
