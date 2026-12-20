//! regression test for #140099

struct A;
impl<T> From<T> for A where for<'any> &'any mut (): Clone {}
//~^ ERROR: conflicting impl

fn b() -> Result<(), std::convert::Infallible> {
    || -> Result<_, A> { b()? }
    //~^ ERROR: mismatched types
    //~| ERROR: incompatible types
    //~| ERROR: `for<'any> &'any mut (): Clone` is not satisfied
}

fn main() {}
