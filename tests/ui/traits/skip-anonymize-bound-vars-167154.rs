//@ check-pass

trait Super {
    type Assoc;
    type Gat<'a>;
}

trait A: Super {}
trait B: for<'a> Super<Gat<'a> = &'a ()> {}
trait C: A + B {}

fn f<T: C<Assoc = ()>>() {}

fn main() {}
