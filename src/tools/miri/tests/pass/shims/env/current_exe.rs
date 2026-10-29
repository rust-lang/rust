//@compile-flags: -Zmiri-disable-isolation
//@run-native: ignore-output
use std::env;

fn main() {
    let exe = env::current_exe().unwrap();
    assert!(exe.is_absolute());
    println!("{}", exe.file_name().unwrap().display());
}
