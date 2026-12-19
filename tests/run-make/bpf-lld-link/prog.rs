#![feature(no_core)]
#![no_core]
#![no_std]
#![no_main]

extern crate helpers;
extern crate minicore;

use helpers::{Event, used_helper};

// The merged BTF, as printed by LLVM's `print_btf.py`, holds types from both
// crates: `Event` comes from `helpers` and appears once, and the
// internalized `used_helper` is a static FUNC. `unused_helper` was removed by
// LTO, so nothing follows the last DATASEC.
//
// CHECK-BTF:      [1] PTR '(anon)' type_id=2
// CHECK-BTF-NEXT: [2] STRUCT 'Event' size=16 vlen=2
// CHECK-BTF-NEXT:         'pid' type_id=3 bits_offset=0
// CHECK-BTF-NEXT:         'len' type_id=4 bits_offset=64
// CHECK-BTF-NEXT: [3] INT 'u32' size=4 bits_offset=0 nr_bits=32 encoding=(none)
// CHECK-BTF-NEXT: [4] INT 'u64' size=8 bits_offset=0 nr_bits=64 encoding=(none)
// CHECK-BTF-NEXT: [5] FUNC_PROTO '(anon)' ret_type_id=3 vlen=1
// CHECK-BTF-NEXT:         'ctx' type_id=1
// CHECK-BTF-NEXT: [6] FUNC 'sock_prog' type_id=5 linkage=global
// CHECK-BTF-NEXT: [7] FUNC_PROTO '(anon)' ret_type_id=3 vlen=2
// CHECK-BTF-NEXT:         'ev' type_id=1
// CHECK-BTF-NEXT:         'pid' type_id=3
// CHECK-BTF-NEXT: [8] FUNC 'used_helper' type_id=7 linkage=static
// CHECK-BTF-NEXT: [9] FUNC_PROTO '(anon)' ret_type_id=3 vlen=1
// CHECK-BTF-NEXT:         'ctx' type_id=1
// CHECK-BTF-NEXT: [10] FUNC 'xdp_prog' type_id=9 linkage=global
// CHECK-BTF-NEXT: [11] INT 'u8' size=1 bits_offset=0 nr_bits=8 encoding=(none)
// CHECK-BTF-NEXT: [12] ARRAY '(anon)' type_id=11 index_type_id=13 nr_elems=4
// CHECK-BTF-NEXT: [13] INT '__ARRAY_SIZE_TYPE__' size=4 bits_offset=0 nr_bits=32 encoding=(none)
// CHECK-BTF-NEXT: [14] VAR 'LICENSE' type_id=12, linkage=global
// CHECK-BTF-NEXT: [15] VAR 'LAST_EVENT' type_id=2, linkage=global
// CHECK-BTF-NEXT: [16] DATASEC '.data.events' size=0 vlen=1
// CHECK-BTF-NEXT:         type_id=15 offset=0 size=16
// CHECK-BTF-NEXT: [17] DATASEC 'license' size=0 vlen=1
// CHECK-BTF-NEXT:         type_id=14 offset=0 size=4
// CHECK-BTF-NOT:  {{.}}

#[unsafe(no_mangle)]
#[unsafe(link_section = "xdp")]
pub extern "C" fn xdp_prog(ctx: *mut Event) -> u32 {
    used_helper(ctx, 1)
}

#[unsafe(no_mangle)]
#[unsafe(link_section = "socket")]
pub extern "C" fn sock_prog(ctx: *mut Event) -> u32 {
    used_helper(ctx, 2)
}

#[unsafe(no_mangle)]
#[unsafe(link_section = "license")]
pub static LICENSE: [u8; 4] = *b"GPL\0";

#[unsafe(no_mangle)]
#[unsafe(link_section = ".data.events")]
pub static mut LAST_EVENT: Event = Event { pid: 0, len: 0 };
