#[repr(u8)]
enum E {
    A(u8, u128) = 0x1_0000_0000,
    //~^ ERROR: literal out of range for `u8`
}

#[repr(C, u8)]
enum C {
    A(u8, u128) = 0x1_0000_0000,
    //~^ ERROR: literal out of range for `u8`
}

fn main() {}
