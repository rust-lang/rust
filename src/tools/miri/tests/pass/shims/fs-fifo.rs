//@ignore-target: windows # FIFOs are Unix-only
//@ignore-host: windows # FIFOs are Unix-only
//@compile-flags: -Zmiri-disable-isolation
//@run-native

#![feature(unix_mkfifo)]

use std::fs;
use std::io::{Read, Write};
use std::os::unix::fs::{FileTypeExt, PermissionsExt, mkfifo};

#[path = "../../utils/mod.rs"]
mod utils;

fn main() {
    let fifoname = utils::prepare("miri_test_fifo");
    mkfifo(&fifoname, fs::Permissions::from_mode(0o774)).unwrap();

    let file_type = fs::metadata(&fifoname).unwrap().file_type();
    assert!(file_type.is_fifo());
    assert!(!file_type.is_file());

    let mut wx = fs::File::options().read(true).write(true).open(&fifoname).unwrap();
    let mut rx = fs::File::open(&fifoname).unwrap();

    wx.write_all(b"hello, world!").unwrap();
    drop(wx);

    let mut s = String::new();
    rx.read_to_string(&mut s).unwrap();

    assert_eq!(s, "hello, world!");
}
