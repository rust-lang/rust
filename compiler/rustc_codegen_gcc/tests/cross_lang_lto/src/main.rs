/*
 * Compile the C code with:
 * gcc -c -flto add.c -masm=intel -fPIC -O3
 * ar rcs libadd.a add.o
 *
 * Compile the Rust code with:
 * CG_RUSTFLAGS="-L native=. -Clinker-plugin-lto -Clinker=gcc -Clink-arg=-Werror=lto-type-mismatch" y cargo build --release
 */

#[link(name = "add")]
unsafe extern "C" {
    fn my_add(a: u32, b: u32) -> u32;
    fn call_rust(value: *const u32) -> u32;
}

#[unsafe(no_mangle)]
pub extern "C" fn my_read_from_rust(value: *const u32) -> u32 {
    unsafe { *value }
}

fn main() {
    let res = unsafe { my_add(30, 12) };
    let value = 42u32;
    let read = unsafe { call_rust(&value) };
    println!("{} {}", res, read);
}
