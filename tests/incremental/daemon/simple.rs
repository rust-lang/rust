//@ revisions: cpass1 cpass2 cpass3 cpass4 cpass5

//@[cpass1] compile-flags: -Z daemon
//@[cpass2] compile-flags: -Z daemon
//@[cpass3] compile-flags: -Z daemon=kill
//@[cpass4] compile-flags: -Z daemon
//@[cpass5] compile-flags: -Z daemon=kill

fn main() {
    println!("Hello world!");
}
