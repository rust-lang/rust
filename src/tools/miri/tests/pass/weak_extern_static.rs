#![feature(linkage)]

use std::marker::Weak;

mod _definitions {
    #[no_mangle]
    static mut foo: isize = 3;
}

extern "C" {
    #[linkage = "extern_weak"]
    static mut foo: Weak<isize>;
    #[linkage = "extern_weak"]
    static mut something_that_should_never_exist: Weak<isize>;
}

fn main() {
    unsafe {
        let foo_ptr = (&raw mut foo).as_non_null();
        assert_eq!(foo_ptr.unwrap().read(), 3);

        assert!((&raw mut something_that_should_never_exist).as_non_null().is_none());
    }
}
