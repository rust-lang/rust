// Constants of non-structural types that contain pointers should report the
// non-structural-type error, not the raw/fn pointer error.
// See <https://github.com/rust-lang/rust/issues/166630>.

use std::any::TypeId;

// The issue. Manual `PartialEq`, raw pointers inside.
const TYPE_ID: TypeId = TypeId::of::<i32>();

// Same bug with a local type. Manual `PartialEq`, fn pointer inside.
struct ManualFnPtr(fn());

impl PartialEq for ManualFnPtr {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

fn f() {}

const MANUAL: ManualFnPtr = ManualFnPtr(f);

// The type is structural (derived `PartialEq`), so the pointer error is correct here.
#[derive(PartialEq)]
struct DerivedFnPtr(fn());

const DERIVED: DerivedFnPtr = DerivedFnPtr(f);

fn main() {
    match TypeId::of::<i32>() {
        TYPE_ID => {} //~ ERROR constant of non-structural type
        _ => {}
    }
    match ManualFnPtr(f) {
        MANUAL => {} //~ ERROR constant of non-structural type
        _ => {}
    }
    match DerivedFnPtr(f) {
        DERIVED => {} //~ ERROR patterns behave unpredictably
        _ => {}
    }
}
