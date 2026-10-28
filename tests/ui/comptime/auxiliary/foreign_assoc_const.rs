//@ compile-flags: -Z experimental-comptime-files=../files/N

#![feature(comptime_ops_fs)]

use std::mem::comptime::read_file;

pub struct LetterFileReader<const FILE: u8>;

impl<const FILE: u8> LetterFileReader<FILE> {
    /// CONTENT should never get evaluated here, as we are in a generic type
    pub const CONTENT: &[u8] = {
        if !(FILE as char).is_ascii_alphanumeric() {
            panic!("invalid file name! only alphanumeric ascii >:(");
        }

        let mut file: [u8; _] = *b"../files/.";
        file[file.len() - 1] = FILE;
        let Ok(file) = core::str::from_utf8(&file) else {
            panic!("bad file path");
        };

        if let Some(content) = read_file(file) {
            content
        } else {
            b""
        }
    };
}
