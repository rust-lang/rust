#![crate_type = "lib"]
#![warn(improper_ctypes_definitions)]

pub extern "C" fn foo(
    _: Option<Option<Option<Option<Option<Option<Option<Option<i32>>>>>>>>,
    _: Option<Option<Option<Option<Option<Option<Option<Option<u64>>>>>>>>,
) {
}
