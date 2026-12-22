//@ revisions: current old
//@[old] compile-flags: -Znext-solver=coherence
//@ ignore-compare-mode-next-solver (explicit revisions)

pub struct Inner<T> {
    field: T,
}

unsafe impl<T> Send for Inner<T>
where
    T: Copy,
{
}

// FIXME(#162274): The old auto-trait finder implementation
// did not work with the new trait solver, so the current impl
// is very limited and unsatisfactory.

//@ has nested/struct.Foo.html
//@[current] has - '//*[@id="synthetic-implementations-list"]\
// //*[@class="impl"]//h3[@class="code-header"]' \
//   'impl<T> Send for Foo<T>where Inner<T>: Send,'
//@[old] has - '//*[@id="synthetic-implementations-list"]\
// //*[@class="impl"]//h3[@class="code-header"]' \
//   'impl<T> Send for Foo<T>where T: Copy,'
//
//@ has - '//*[@id="synthetic-implementations-list"]//*[@class="impl"]//h3[@class="code-header"]' \
//   'impl<T> Sync for Foo<T>where T: Sync'
pub struct Foo<T> {
    inner_field: Inner<T>,
}
