//@ compile-flags:-g
//@ ignore-backends: gcc

//@ lldb-command:run
//@ lldb-command:v map
//@ lldb-check:[...]size=0[...]

use std::collections::HashMap;
use std::mem::MaybeUninit;

fn main() {
    let mut map = MaybeUninit::<HashMap<u32, u32>>::uninit();

    // `lldb` used to hang when it interpreted these bytes as a huge bucket mask.
    // SAFETY: The storage is writable and we never assume the map is initialised.
    unsafe { map.as_mut_ptr().write_bytes(0x5a, 1) };

    __break(); // #break
}

fn __break() {}
