//@ known-bug: #167806
//@ compile-flags: -Zdeduplicate-diagnostics=yes
//@ edition: 2024

// Regression test for #167806 (Diesel). The argument implies
// `C::Buffer<'b>: 'a` without requiring `'b: 'a`.

trait Connection {
    type Buffer<'b>;
    fn make_row<'a, 'b>(buffer: &'a Self::Buffer<'b>) -> impl Sized + 'a;
}

struct Pool<C>(C);

impl<C: Connection> Connection for Pool<C> {
    type Buffer<'b> = C::Buffer<'b>;

    fn make_row<'a, 'b>(buffer: &'a Self::Buffer<'b>) -> impl Sized + 'a {
        C::make_row(buffer)
    }
}

fn main() {}
