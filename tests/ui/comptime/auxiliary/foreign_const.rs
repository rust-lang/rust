//@ compile-flags: -Z experimental-comptime-files=../files/N

#![feature(comptime_ops_fs)]

pub const N: u8 = {
    let file_content = read_file("../files/N").unwrap();
    if file_content.len() != 1 {
        panic!("invalid size in N")
    }

    file_content[0].wrapping_sub(b'0').unwrap()
};
