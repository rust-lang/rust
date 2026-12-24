#![feature(no_core, btf_tags)]
#![crate_type = "rlib"]
#![no_core]

extern crate minicore;
use minicore::*;

unsafe extern "C" {
    // A kfunc prototype. As in C, only the outermost pointer of a declaration can be tagged.
    #[unsafe(link_section = ".ksyms")]
    #[btf_decl_tag("kf_tag")]
    #[btf_type_tag("kf_ret")]
    fn kfunc(
        #[btf_decl_tag("arg:nullable")]
        #[btf_type_tag("user")]
        p: *mut u32,
        #[btf_type_tag("outer")] pp: *mut *mut u32,
        #[btf_type_tag("v")] v: *mut c_void,
    ) -> *mut u64;

    // A ksym.
    #[unsafe(link_section = ".ksyms")]
    #[btf_type_tag("percpu")]
    static ksym: *mut u32;
}

#[no_mangle]
pub fn call(p: *mut u32, pp: *mut *mut u32, v: *mut c_void) -> *mut u64 {
    unsafe { kfunc(p, pp, v) }
}

#[no_mangle]
pub fn read_ksym() -> *mut u32 {
    unsafe { ksym }
}

// Untagged pointers of `call`, for comparison with the tagged ones of `kfunc`.
// CHECK-BTF:      [1] PTR '(anon)' type_id=2
// CHECK-BTF-NEXT: [2] INT 'u32' size=4 bits_offset=0 nr_bits=32 encoding=(none)
// CHECK-BTF-NEXT: [3] PTR '(anon)' type_id=1
// CHECK-BTF-NEXT: [4] PTR '(anon)' type_id=0
// CHECK-BTF-NEXT: [5] FUNC_PROTO '(anon)' ret_type_id=6 vlen=3
// CHECK-BTF-NEXT:         'p' type_id=1
// CHECK-BTF-NEXT:         'pp' type_id=3
// CHECK-BTF-NEXT:         'v' type_id=4
// CHECK-BTF-NEXT: [6] PTR '(anon)' type_id=7
// CHECK-BTF-NEXT: [7] INT 'u64' size=8 bits_offset=0 nr_bits=64 encoding=(none)
// CHECK-BTF-NEXT: [8] FUNC 'call' type_id=5 linkage=global
// CHECK-BTF-NEXT: [9] FUNC_PROTO '(anon)' ret_type_id=11 vlen=3
// CHECK-BTF-NEXT:         '(anon)' type_id=13
// CHECK-BTF-NEXT:         '(anon)' type_id=15
// CHECK-BTF-NEXT:         '(anon)' type_id=17
// CHECK-BTF-NEXT: [10] TYPE_TAG 'kf_ret' type_id=7
// CHECK-BTF-NEXT: [11] PTR '(anon)' type_id=10
// CHECK-BTF-NEXT: [12] TYPE_TAG 'user' type_id=2
// CHECK-BTF-NEXT: [13] PTR '(anon)' type_id=12
// `pp`'s inner pointer (type 1) is untagged.
// CHECK-BTF-NEXT: [14] TYPE_TAG 'outer' type_id=1
// CHECK-BTF-NEXT: [15] PTR '(anon)' type_id=14
// A tagged `*mut c_void` is still a pointer to void.
// CHECK-BTF-NEXT: [16] TYPE_TAG 'v' type_id=0
// CHECK-BTF-NEXT: [17] PTR '(anon)' type_id=16
// CHECK-BTF-NEXT: [18] FUNC 'kfunc' type_id=9 linkage=extern
// CHECK-BTF-NEXT: [19] DECL_TAG 'arg:nullable' type_id=18 component_idx=0
// CHECK-BTF-NEXT: [20] DECL_TAG 'kf_tag' type_id=18 component_idx=-1
// CHECK-BTF-NEXT: [21] FUNC_PROTO '(anon)' ret_type_id=1 vlen=0
// CHECK-BTF-NEXT: [22] FUNC 'read_ksym' type_id=21 linkage=global
// CHECK-BTF-NEXT: [23] TYPE_TAG 'percpu' type_id=2
// CHECK-BTF-NEXT: [24] PTR '(anon)' type_id=23
// CHECK-BTF-NEXT: [25] VAR 'ksym' type_id=24, linkage=extern
// CHECK-BTF-NEXT: [26] DATASEC '.ksyms' size=0 vlen=2
// CHECK-BTF-NEXT:         type_id=18 offset=0 size=0
// CHECK-BTF-NEXT:         type_id=25 offset=0 size=8
// CHECK-BTF-NOT:  {{.}}
