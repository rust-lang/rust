//@check-pass

trait Param {}
impl<T> Param for Vec<T> {}

fn do_something_with_param(_: &dyn Param) {}

// `<[&str] as Param>` has escaping bound vars, so it cannot be wrapped in a dummy binder.
//
// Issue: https://github.com/rust-lang/rust-clippy/issues/18228
fn str_as_param(values: &Vec<&str>) {
    do_something_with_param(values);
}

// Other types has escaping bound vars also should not panic.
fn u8_as_param(values: &Vec<&u8>) {
    do_something_with_param(values)
}
