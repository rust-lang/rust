pub struct Inner<T> {
    field: T,
}

unsafe impl<T> Send for Inner<T>
where
    T: Copy + Send,
{
}

// FIXME(#162274): The old auto-trait finder implementation
// did not work with the new trait solver, so the current impl
// is very limited and unsatisfactory.

//@ has no_redundancy/struct.Outer.html
//@ has - '//*[@id="synthetic-implementations-list"]//*[@class="impl"]//h3[@class="code-header"]' \
// "impl<T> Send for Outer<T>where Inner<T>: Send,"
pub struct Outer<T> {
    inner_field: Inner<T>,
}
