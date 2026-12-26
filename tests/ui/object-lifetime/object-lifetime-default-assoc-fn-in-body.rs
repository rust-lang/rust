// FIXME(fmease): This compiles on stable. It should not stop compiling.
//                Blocked on WIP PR #155020 (needs FCP):
//@ known-bug: unknown

trait Trait0<'a, T: ?Sized + 'a> { fn f(); }

impl Trait0<'_, dyn Bound + 'static> for () { fn f() {} }

fn f<'r>()
{
    // REGRESSION:
    <() as Trait0<'r, dyn Bound>>::f();
}

trait Trait1 { fn f<'a, T: ?Sized + 'a>() -> Option<Box<T>>; }
impl Trait1 for () { fn f<'a, T: ?Sized + 'a>() -> Option<Box<T>> { None } }

fn g<'r>() {
    // REGRESSION:
    let _: Option<Box<dyn Bound + 'static>> = <() as Trait1>::f::<'r, dyn Bound>();
}

trait Bound {}

fn main() {}
