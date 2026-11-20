// Because we currently discard region information after equating `'a` with `'b`,
// but before equating `&'a i32` with `&'b i32`, we can't keep track of the fact that
// `'a = 'b` implies `&'a i32 = &'b i32`.
// Therefore, we reject this code, even though we could accept it.

trait Super<'a, T> {
    type Assoc;
}

trait Sub<T, U>: for<'a> Super<'a, T, Assoc = &'a i32> + for<'b> Super<'b, U, Assoc = &'b i32> {
    fn method(&self) {}
}

fn foo<T, U>(x: &dyn Sub<T, U>) {
    //~^ ERROR the trait `Sub` is not dyn compatible
    x.method();
}

fn main() {}
