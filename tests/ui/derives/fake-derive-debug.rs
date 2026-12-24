//@ run-pass
//@ compile-flags: -Zvalidate-mir

#![allow(dead_code)]

#[derive(Debug)]
enum Example {
    Empty,
    One(u8),
    Two(u8, u8),
    Three(u8, u8, u8),
    Four(u8, u8, u8, u8),
    Five { a: u8, b: u8, c: u8, d: u8, e: u8 },
    Six { a: u8, b: u8, c: u8, d: u8, e: u8, f: u8 },
}

fn main() {
    use Example::*;
    assert_eq!(format!("{:?}", Empty), "Empty");
    assert_eq!(format!("{:?}", One(1)), "One(1)");
    assert_eq!(format!("{:?}", Two(1, 2)), "Two(1, 2)");
    assert_eq!(format!("{:?}", Three(1, 2, 3)), "Three(1, 2, 3)");
    assert_eq!(format!("{:?}", Four(1, 2, 3, 4)), "Four(1, 2, 3, 4)");
    let five = Five { a: 1, b: 2, c: 3, d: 4, e: 5 };
    let six = Six { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6 };
    assert_eq!(format!("{five:?}"), "Five { a: 1, b: 2, c: 3, d: 4, e: 5 }");
    assert_eq!(format!("{six:?}"), "Six { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6 }");
}
