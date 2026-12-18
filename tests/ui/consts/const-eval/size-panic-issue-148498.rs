// Regression test for https://github.com/rust-lang/rust/issues/148498

struct TwoStrs([u8; panic! {"\t"}])
//~^ ERROR: evaluation panicked
where
    str: Sized;
    //~^ ERROR: the size for values of type `str` cannot be known at compilation time [E0277]

fn main() {}
