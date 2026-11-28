// Regression test for https://github.com/rust-lang/rust/issues/149669.
// Option::max should report the missing Ord implementation.

enum NonOrd {
    A,
    B,
}

fn main() {
    let a = Some(NonOrd::A);
    let b = Some(NonOrd::B);

    let _ = a.max(b);
    //~^ ERROR the method `max` exists for enum `Option<NonOrd>`, but its trait bounds were not satisfied

    let _ = Option::max(
    //~^ ERROR the trait bound `NonOrd: Ord` is not satisfied
        Some(NonOrd::A),
        Some(NonOrd::B),
    );
}
