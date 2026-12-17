//@compile-flags: -Zmiri-disable-isolation
//@run-native
use std::env;

fn main() {
    let exe = env::current_exe().unwrap();
    assert!(exe.is_absolute());
    let filename = exe.file_name().unwrap().display().to_string();
    if cfg!(miri) {
        assert_eq!(filename, "current_exe.rs");
    } else if cfg!(windows) {
        assert_eq!(filename, "current_exe.exe");
    } else {
        assert_eq!(filename, "current_exe");
    }
}
