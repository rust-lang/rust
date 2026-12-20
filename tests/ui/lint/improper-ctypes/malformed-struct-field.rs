//! Make sure we don't emit the lint for malformed struct fields.
//! This test relies on a CTFE hang instead of a differently malformed
//! const as hard errors abort compilation before linting.

#![deny(improper_ctypes)]

struct RustType<T>(T);

#[repr(C)]
struct CType(RustType<[u8; const { let _: u8 = loop {}; 1 }]>);
//~^ ERROR constant evaluation is taking a long time

unsafe extern "C" { static BAD: CType; }

fn main() {}
