// Consumer crate. Byte-identical across all invocations of the test; only the
// tokens spliced in by `#[derive(NativeValue)]` change between builds.

extern crate native_macro;

use native_macro::NativeValue;

#[allow(dead_code)]
#[derive(NativeValue)]
struct Marker;

fn main() {
    println!("{VALUE}");
}
