//@ revisions: current old
//@[old] compile-flags: -Znext-solver=coherence
//@ ignore-compare-mode-next-solver (explicit revisions)

pub struct Outer<T>(Inner<T>);
pub struct Inner<T>(T);

// FIXME(#162274): The old auto-trait finder implementation
// did not work with the new trait solver, so the current impl
// is very limited and unsatisfactory.

//@ has bounds/struct.Outer.html
//@[current] has - '//*[@id="synthetic-implementations-list"]\
// //*[@class="impl"]//h3[@class="code-header"]' \
//   "impl<T> Unpin for Outer<T>where Inner<T>: Unpin,"
//@[old] has - '//*[@id="synthetic-implementations-list"]\
// //*[@class="impl"]//h3[@class="code-header"]' \
//   "impl<T> Unpin for Outer<T>where \
//   T: for<'any> Trait<A = (), B<'any> = (), X = ()>,"
impl<T> std::marker::Unpin for Inner<T>
where
    T: for<'any> Trait<A = (), B<'any> = (), X = ()>,
{}

pub trait Trait: SuperTrait {
    type A;
    type B<'a>;
}

pub trait SuperTrait {
    type X;
}
