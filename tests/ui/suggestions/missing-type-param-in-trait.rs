//! Regression test for <https://github.com/rust-lang/rust/issues/117709>.
//! A single-letter name in a trait should also suggest adding a type parameter.

struct Point<T>(T);

enum Either<L, R> {
    L(L),
    R(R),
}

trait OneLetter {
    fn fun(&self, p: Point<A>); //~ ERROR cannot find type `A` in this scope
}

trait LongName {
    fn fun(&self, p: Point<Abc>); //~ ERROR cannot find type `Abc` in this scope
}

trait NotInGenericArgs {
    fn fun(&self, a: A); //~ ERROR cannot find type `A` in this scope
}

// FIXME(#117709): the enum variant suggestion is wrong here, `Either` needs generic arguments.
trait SameNameAsVariant {
    fn fun(&self, p: Point<L>); //~ ERROR cannot find type `L` in this scope
}

fn main() {}
