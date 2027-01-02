// A non-structural type containing any type that can't be used in a pattern should report
// the non-structural type error even when nested inside a structural type.
// See <https://github.com/rust-lang/rust/issues/167711>.

use std::any::TypeId;

struct ManualFnPtr(fn());

impl PartialEq for ManualFnPtr {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

#[derive(PartialEq)]
struct Wrapper {
    inner: ManualFnPtr,
}

#[derive(PartialEq)]
struct DerivedFnPtr(fn());

struct ManualOuter(ManualFnPtr);

impl PartialEq for ManualOuter {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

union Union {
    field: usize,
}

struct ManualUnion(Union);

impl PartialEq for ManualUnion {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

fn f() {}

const OPTION: Option<TypeId> = Some(TypeId::of::<i32>());
const FIELD: Wrapper = Wrapper { inner: ManualFnPtr(f) };
const TUPLE: (u8, ManualFnPtr) = (0, ManualFnPtr(f));
const ARRAY: [ManualFnPtr; 1] = [ManualFnPtr(f)];
const REFERENCE: &ManualFnPtr = &ManualFnPtr(f);
const OUTERMOST: Option<ManualOuter> = Some(ManualOuter(ManualFnPtr(f)));
const UNION: Option<ManualUnion> = Some(ManualUnion(Union { field: 0 }));

// The pointer is not inside the non-structural type, so the pointer error is the correct one.
const UNRELATED_POINTER: (Option<ManualFnPtr>, DerivedFnPtr) = (None, DerivedFnPtr(f));

fn main() {
    match Some(TypeId::of::<i32>()) {
        OPTION => {} //~ ERROR constant of non-structural type
        _ => {}
    }
    match (Wrapper { inner: ManualFnPtr(f) }) {
        FIELD => {} //~ ERROR constant of non-structural type
        _ => {}
    }
    match (0, ManualFnPtr(f)) {
        TUPLE => {} //~ ERROR constant of non-structural type
        _ => {}
    }
    match [ManualFnPtr(f)] {
        ARRAY => {} //~ ERROR constant of non-structural type
        _ => {}
    }
    match &ManualFnPtr(f) {
        REFERENCE => {} //~ ERROR constant of non-structural type
        _ => {}
    }
    match (None, DerivedFnPtr(f)) {
        UNRELATED_POINTER => {} //~ ERROR patterns behave unpredictably
        _ => {}
    }
    match Some(ManualOuter(ManualFnPtr(f))) {
        OUTERMOST => {} //~ ERROR constant of non-structural type
        _ => {}
    }
    match Some(ManualUnion(Union { field: 0 })) {
        UNION => {} //~ ERROR constant of non-structural type
        _ => {}
    }
}
