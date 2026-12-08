//@ needs-sanitizer-address
//@ compile-flags: -Zsanitizer=address -Ctarget-feature=-crt-static -Zsanitizer-ignorelist={{src-base}}/sanitizer/ignorelist/global-ignorelist.txt

#![crate_type = "lib"]

// CHECK: @IGNORED_GLOBAL = {{.*}} no_sanitize_address
#[no_mangle]
pub static IGNORED_GLOBAL: i64 = 42;

// CHECK: @CHECKED_GLOBAL = {{.*}} no_sanitize_address
// (because of src:*global-ignorelist.rs)
#[no_mangle]
pub static CHECKED_GLOBAL: i64 = 42;

// CHECK: @NESTED_MUT = {{.*}}global {{.*}}ptr [[NESTED:@[^, ]+]]{{.*}} no_sanitize_address
// CHECK: [[NESTED]] = {{.*}}global {{.*}}c"\01\02\03"{{.*}} no_sanitize_address
#[no_mangle]
pub static mut NESTED_MUT: &mut [u8] = &mut [1, 2, 3];
