// noalias in return position means that the returned pointer does not alias anything else reachable
// from the caller, including things reachable before the function call. Essentially, it means the
// function behaves like malloc.
// This test checks that we do not use return position noalias for functions returning Box and &mut,
// even if the signature kind of looks like malloc.

//@ compile-flags: -Copt-level=1 -Cno-prepopulate-passes

#![crate_type = "lib"]

// CHECK: define noundef dereferenceable(1) ptr @box_(ptr noalias noundef dereferenceable(1)
#[no_mangle]
pub fn box_(b: Box<u8>) -> Box<u8> {
    b
}

// CHECK: define noundef dereferenceable(1) ptr @mk_box()
#[no_mangle]
pub fn mk_box() -> Box<u8> {
    Box::new(0u8)
}

// CHECK: define noundef dereferenceable(1) ptr @mut_ref(ptr noalias nofree noundef dereferenceable(1)
#[no_mangle]
pub fn mut_ref(x: &mut u8) -> &mut u8 {
    x
}

// CHECK: define noundef dereferenceable(1) ptr @mk_mut_ref()
#[no_mangle]
pub fn mk_mut_ref() -> &'static mut u8 {
    static mut X: u8 = 0u8;
    unsafe { &mut X }
}
