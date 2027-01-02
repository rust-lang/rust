//@ compile-flags: -g -Copt-level=0 -Cno-prepopulate-passes
#![crate_type = "lib"]

// CHECK-LABEL: @bar
#[no_mangle]
pub fn bar() -> i32 {
    // CHECK: store i32 5, {{.*}}, !dbg ![[LOC:[0-9]+]]
    5
}
// CHECK: ![[LOC]] = !DILocation(line: [[#@LINE-2]],
