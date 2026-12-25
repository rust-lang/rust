#![crate_type = "rlib"]
#![feature(linkage)]

pub fn foo<T>() -> *const () {
    extern "C" {
        #[linkage = "extern_weak"]
        static mut FOO: std::marker::Weak<()>;
    }
    unsafe { (&raw mut FOO).as_ptr() }
}
