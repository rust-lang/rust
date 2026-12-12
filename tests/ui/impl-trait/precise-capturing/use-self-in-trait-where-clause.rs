// Regression test for https://github.com/rust-lang/rust/issues/132126

trait Trait where Self: use<Self> {}
//~^ ERROR `use<...>` precise capturing syntax not allowed in bounds

fn main() {}
