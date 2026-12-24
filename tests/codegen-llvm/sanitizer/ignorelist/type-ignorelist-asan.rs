//@ needs-sanitizer-address
//@ compile-flags: -Zsanitizer=address -Ctarget-feature=-crt-static -Zsanitizer-ignorelist={{src-base}}/sanitizer/ignorelist/type-ignorelist-asan.txt

#![crate_type = "lib"]

// CHECK: @IGNORED_GLOBAL = {{.*}} no_sanitize_address
#[no_mangle]
pub static IGNORED_GLOBAL: i32 = 42;

// CHECK: @CHECKED_GLOBAL =
// CHECK-NOT: no_sanitize_address
#[no_mangle]
pub static CHECKED_GLOBAL: i64 = 42;

// CHECK: @MY_STRUCT = {{.*}} no_sanitize_address
#[no_mangle]
pub static MY_STRUCT: MyStruct = MyStruct { x: 42 };

pub struct MyStruct {
    #[allow(dead_code)]
    x: i32,
}

// CHECK: @NESTED_MUT = {{.*}}global {{.*}}ptr [[NESTED:@[^, ]+]]
// CHECK-NOT: no_sanitize_address
// CHECK: [[NESTED]] = {{.*}}global {{.*}}c"\01\02\03"
// CHECK-NOT: no_sanitize_address
#[no_mangle]
pub static mut NESTED_MUT: &mut [u8] = &mut [1, 2, 3];
