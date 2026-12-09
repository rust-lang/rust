// Compiler:
//
// Run-time:
//   status: 0

// Without a `#[global_allocator]`, the backend generates the `__rust_dealloc` shim. A shim that
// does not forward to the default allocator leaks every block and exceeds the address-space limit.

use std::ffi::{c_int, c_ulong};
use std::hint::black_box;

#[repr(C)]
struct ResourceLimit {
    current: c_ulong,
    maximum: c_ulong,
}

const RLIMIT_AS: c_int = 9;
const ADDRESS_SPACE_LIMIT: c_ulong = 1 << 30;
const BLOCK_SIZE: usize = 16 << 20;
const BLOCK_COUNT: usize = 128;

unsafe extern "C" {
    fn setrlimit(resource: c_int, limit: *const ResourceLimit) -> c_int;
}

fn main() {
    let limit = ResourceLimit { current: ADDRESS_SPACE_LIMIT, maximum: ADDRESS_SPACE_LIMIT };
    assert_eq!(unsafe { setrlimit(RLIMIT_AS, &limit) }, 0);

    // Zeroed blocks are mapped without being touched, so a leak only consumes address space.
    for _ in 0..BLOCK_COUNT {
        drop(black_box(vec![0_u8; BLOCK_SIZE]));
    }
}
