//! Regression test for rust-lang/rust#167353.
//! This cannot be a libs test because Rust usually ignores `SIGPIPE`.
//! `-Zon-broken-pipe=kill` is required to restore the default `SIGPIPE` behavior.
//@ run-pass
//@ compile-flags: -Zon-broken-pipe=kill
//@ only-linux
//@ edition: 2021

#![feature(unix_socket_ancillary_data)]

use std::io::{ErrorKind, IoSlice, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::net::{SocketAncillary, UnixStream};

fn main() {
    let bufs = [IoSlice::new(b"hello")];

    let (mut a, b) = UnixStream::pair().unwrap();
    drop(b);
    assert_eq!(a.write_vectored(&bufs).unwrap_err().kind(), ErrorKind::BrokenPipe);
    let mut buf = [0; 64];
    let mut ancillary = SocketAncillary::new(&mut buf);
    let err = a.send_vectored_with_ancillary(&bufs, &mut ancillary).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::BrokenPipe);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut a = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    drop(listener.accept().unwrap());
    let err = loop {
        if let Err(e) = a.write_vectored(&bufs) {
            break e;
        }
    };
    assert!(matches!(err.kind(), ErrorKind::BrokenPipe | ErrorKind::ConnectionReset), "{err:?}");
}
