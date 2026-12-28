//@ compile-flags: -Znext-solver
// The error should say that `Empty` cannot be compared, but it said that
// `Wrapper<Empty>` cannot be compared.
#[derive(PartialEq)]
struct Wrapper<T> {
    value: T,
}

struct Empty;

fn needs_partial_eq<T: PartialEq>(_: T) {}

fn main() {
    let a = Wrapper { value: Empty };
    let b = Wrapper { value: Empty };

    let _ = a.eq(&b);
    //~^ ERROR the method `eq` exists for struct `Wrapper<Empty>`, but its trait bounds were not satisfied
    let _ = a == b;
    //~^ ERROR cannot compare `Wrapper<Empty>`
    needs_partial_eq(a);
    //~^ ERROR can't compare `Empty` with `Empty`
}
