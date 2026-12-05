//@ run-pass

#![allow(dead_code)]

#[repr(align(128))]
enum Foo {
    A(!),
}

#[repr(align(128))]
enum Bar {
    A(!),
    B(!),
}

#[repr(align(128))]
enum Baz {
    A(u32, !),
}

#[repr(align(128))]
enum Quux {
    A(!),
    B(u32),
}

fn main() {
    assert_eq!(align_of::<Foo>(), 128);
    assert_eq!(align_of::<Bar>(), 128);
    assert_eq!(align_of::<Baz>(), 128);
    assert_eq!(align_of::<Quux>(), 128);
}
