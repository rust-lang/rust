//@ run-pass
//@ needs-subprocess

#![feature(parse_line)]

use std::env;
use std::io::{self, ParseLineError, Write};
use std::process::{self, Command, Stdio};

fn main() {
    match env::args().nth(1).as_deref() {
        Some("eof") => {
            print!("prompt> ");
            let res = io::parse_line::<u32>();
            eprint!("{}", matches!(res, Err(ParseLineError::Eof)));
            // `abort` skips the flush at exit, so the prompt can only
            // be in the pipe if `parse_line` flushed it.
            process::abort();
        }
        Some("lines") => {
            for _ in 0..3 {
                eprintln!("{:?}", io::parse_line::<u32>());
            }
        }
        _ => parent(),
    }
}

fn parent() {
    let me = env::current_exe().unwrap();

    let out = Command::new(&me).arg("eof").stdin(Stdio::null()).output().unwrap();
    assert_eq!(out.stdout, b"prompt> ");
    assert_eq!(out.stderr, b"true");

    let mut child = Command::new(&me)
        .arg("lines")
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"  7 \nx\n").unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let stderr = String::from_utf8(out.stderr).unwrap();
    let lines: Vec<&str> = stderr.lines().collect();
    assert_eq!(lines[0], "Ok(7)");
    assert!(lines[1].starts_with("Err(Parse("), "{}", lines[1]);
    assert_eq!(lines[2], "Err(Eof)");
}
