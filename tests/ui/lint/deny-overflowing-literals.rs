#![deny(
    overflowing_literals, overflowing_negative_literals, overflowing_consts,
    overflowing_discriminants,
)]
fn main() {
    let x: u8 = 256; //~ ERROR: literal out of range for `u8`

    for _ in 0..256u8 {} //~ ERROR: range endpoint is out of range for `u8`
    for _ in 0..257u8 {} //~ ERROR: literal out of range for `u8`
}

fn deny_casts() {
    let _ = 1 as u8; // ok
    let _ = 1234 as u8; //~ ERROR: literal out of range for `u8`
    let _ = 1234usize as u8; //~ ERROR: literal out of range for `u8`
    let _ = 1234isize as u8; //~ ERROR: literal out of range for `u8`
    let _ = 1234u8 as u8; //~ ERROR: literal out of range for `u8`
    let _ = -1isize as u8; //~ ERROR: literal out of range for `u8`
    let _ = -1i16 as u8; //~ ERROR: literal out of range for `u8`
    let _ = -1234 as i8; //~ ERROR: literal out of range for `i8`
    let _ = -1234isize as i8; //~ ERROR: literal out of range for `i8`
    let _ = -1234i8 as i8; //~ ERROR: literal out of range for `i8`
    let _ = X as u8; //~ ERROR: constant value `1234` out of range for `u8`
    let _ = Y::Foo as u8; //~ ERROR: discriminant value `-1234` out of range for `u8`
    let _ = Y::Bar as u8; //~ ERROR: discriminant value `1234` out of range for `u8`
    let _ = Z::Foo as u8; //~ ERROR: discriminant value `-1234` out of range for `u8`
    let _ = Z::Bar as u8; //~ ERROR: discriminant value `1234` out of range for `u8`
}

const X: i16 = 1234;

enum Y {
    Foo = -1234,
    Bar = 1234,
}

#[repr(i16)]
enum Z {
    Foo = -1234,
    Bar = 1234,
}
