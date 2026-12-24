//@ revisions: x86_64 aarch64
//@[x86_64] only-x86_64
//@[aarch64] only-aarch64
//@ compile-flags: -Copt-level=3 -Cno-prepopulate-passes
#![crate_type = "lib"]

pub union Mixed {
    pub flag: bool,
    pub byte: u8,
}

// CHECK-LABEL: define {{.*}}{ i8, i64 } @round_trip(i8 {{[^,)]*}}, i64 {{[^,)]*}})
#[unsafe(no_mangle)]
pub fn round_trip(value: (Mixed, u64)) -> (Mixed, u64) {
    value
}
