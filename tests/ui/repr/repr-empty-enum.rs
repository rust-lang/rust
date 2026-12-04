//@ run-pass

#![allow(unused)]

#[repr(u8)]
enum Foo {}

#[repr(i128)]
enum Bar {}

#[repr(align(64))]
enum Baz {}

fn main() {
    assert_eq!(size_of::<Foo>(), 1);
    assert_eq!(align_of::<Foo>(), 1);

    assert_eq!(size_of::<Bar>(), 16);
    assert_eq!(align_of::<Bar>(), align_of::<i128>());

    assert_eq!(size_of::<Baz>(), 0);
    assert_eq!(align_of::<Baz>(), 64);
}
