//@only-target: linux android
//@compile-flags: -Zmiri-disable-isolation
//@only-host: linux android
//@run-native

use std::net::{TcpListener, TcpStream};

fn main() {
    test_sockopt_quickack();
}

/// Test setting and reading the TCP_QUICKACK socket option.
fn test_sockopt_quickack() {
    cfg_select! {
        target_os = "linux" => {
            use std::os::linux::net::TcpStreamExt;
        }
        target_os = "android" => {
            use std::os::android::net::TcpStreamExt;
        }
    }

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();

    let stream = TcpStream::connect(address).unwrap();
    let _other_end = listener.accept().unwrap();

    stream.set_quickack(true).unwrap();
    assert_eq!(stream.quickack().unwrap(), true);
    stream.set_quickack(false).unwrap();
    assert_eq!(stream.quickack().unwrap(), false);
}
