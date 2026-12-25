#![crate_type = "rlib"]
#![feature(linkage)]

pub fn foo<T>() -> *const () {
    extern "C" {
        #[linkage = "extern_weak"]
        static mut FOO: std::ops::Weak<()>;
    }
    unsafe { std::mem::transmute((&raw mut FOO).as_non_null()) }
}
