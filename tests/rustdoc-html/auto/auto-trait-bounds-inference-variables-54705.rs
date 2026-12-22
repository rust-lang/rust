// issue: <https://github.com/rust-lang/rust/issues/54705>
//
//@ revisions: current old
//@[old] compile-flags: -Znext-solver=coherence
//@ ignore-compare-mode-next-solver (explicit revisions)

#![crate_name="foo"]

pub trait ScopeHandle<'scope> {}

// FIXME(#162274): The old auto-trait finder implementation
// did not work with the new trait solver, so the current impl
// is very limited and unsatisfactory.

//@ has foo/struct.ScopeFutureContents.html
//@[current] has - '//*[@id="synthetic-implementations-list"]\
// //*[@class="impl"]//h3[@class="code-header"]' \
//   "impl<'scope, S> Send for ScopeFutureContents<'scope, S>where &'scope S: Send, \
//   BoxRaw<ScopeFuture<'scope, S>>: Send,"
//@[old] has - '//*[@id="synthetic-implementations-list"]\
// //*[@class="impl"]//h3[@class="code-header"]' \
//   "impl<'scope, S> Send for ScopeFutureContents<'scope, S>where S: Sync"
//
//@[current] has - '//*[@id="synthetic-implementations-list"]\
// //*[@class="impl"]//h3[@class="code-header"]' \
//   "impl<'scope, S> Sync for ScopeFutureContents<'scope, S>where S: Sync, \
//   BoxRaw<ScopeFuture<'scope, S>>: Sync,"
//@[old] has - '//*[@id="synthetic-implementations-list"]\
// //*[@class="impl"]//h3[@class="code-header"]' \
//   "impl<'scope, S> Sync for ScopeFutureContents<'scope, S>where S: Sync"
pub struct ScopeFutureContents<'scope, S>
    where S: ScopeHandle<'scope>,
{
    dummy: &'scope S,
    this: Box<ScopeFuture<'scope, S>>,
}

struct ScopeFuture<'scope, S>
    where S: ScopeHandle<'scope>,
{
    contents: ScopeFutureContents<'scope, S>,
}

unsafe impl<'scope, S> Send for ScopeFuture<'scope, S>
    where S: ScopeHandle<'scope>,
{}
unsafe impl<'scope, S> Sync for ScopeFuture<'scope, S>
    where S: ScopeHandle<'scope>,
{}
