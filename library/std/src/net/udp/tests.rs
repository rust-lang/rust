#![cfg(not(all(windows, skip_unsupported_miri_tests)))] // Miri has no net support on Windows

use crate::io::ErrorKind;
use crate::net::tests::{LOCALHOST_IP4, LOCALHOST_IP6, compare_ignore_zoneid};
use crate::net::*;
use crate::sync::mpsc::channel;
use crate::thread;
use crate::time::{Duration, Instant};

macro_rules! t {
    ($e:expr) => {
        match $e {
            Ok(t) => t,
            Err(e) => panic!("received error for `{}`: {}", stringify!($e), e),
        }
    };
}

fn each_ip(f: &mut dyn FnMut(UdpSocket, UdpSocket)) {
    f(t!(UdpSocket::bind(LOCALHOST_IP4)), t!(UdpSocket::bind(LOCALHOST_IP4)));
    f(t!(UdpSocket::bind(LOCALHOST_IP6)), t!(UdpSocket::bind(LOCALHOST_IP6)));
}

#[test]
fn bind_error() {
    match UdpSocket::bind("1.1.1.1:9999") {
        Ok(..) => panic!(),
        Err(e) => assert_eq!(e.kind(), ErrorKind::AddrNotAvailable),
    }
}

#[test]
#[cfg_attr(target_os = "wasi", ignore)] // no threads
fn socket_smoke_test_ip4() {
    each_ip(&mut |server, client| {
        let server_ip = t!(server.local_addr());
        let client_ip = t!(client.local_addr());

        let (tx1, rx1) = channel();
        let (tx2, rx2) = channel();

        let _t = thread::spawn(move || {
            rx1.recv().unwrap();
            t!(client.send_to(&[99], &server_ip));
            tx2.send(()).unwrap();
        });

        tx1.send(()).unwrap();
        let mut buf = [0];
        let (nread, src) = t!(server.recv_from(&mut buf));
        assert_eq!(nread, 1);
        assert_eq!(buf[0], 99);
        assert_eq!(compare_ignore_zoneid(&src, &client_ip), true);
        rx2.recv().unwrap();
    })
}

#[test]
fn socket_and_peer_name() {
    each_ip(&mut |sock1, sock2| {
        let addr1 = t!(sock1.local_addr());
        let addr2 = t!(sock2.local_addr());

        assert_eq!(sock1.peer_addr().unwrap_err().kind(), ErrorKind::NotConnected);
        assert!(addr1.ip() == LOCALHOST_IP4.ip() || addr1.ip() == LOCALHOST_IP6.ip());

        t!(sock1.connect(addr2));
        t!(sock2.connect(addr1));

        assert_eq!(addr2, t!(sock1.peer_addr()));
        assert_eq!(addr1, t!(sock2.peer_addr()));
    })
}

#[test]
#[cfg_attr(target_os = "wasi", ignore)] // no threads
fn udp_clone_smoke() {
    each_ip(&mut |sock1, sock2| {
        let addr1 = t!(sock1.local_addr());
        let addr2 = t!(sock2.local_addr());

        let _t = thread::spawn(move || {
            let mut buf = [0, 0];
            let res = sock2.recv_from(&mut buf).unwrap();
            assert_eq!(res.0, 1);
            assert_eq!(compare_ignore_zoneid(&res.1, &addr1), true);
            assert_eq!(buf[0], 1);
            t!(sock2.send_to(&[2], &addr1));
        });

        let sock3 = t!(sock1.try_clone());

        let (tx1, rx1) = channel();
        let (tx2, rx2) = channel();
        let _t = thread::spawn(move || {
            rx1.recv().unwrap();
            t!(sock3.send_to(&[1], &addr2));
            tx2.send(()).unwrap();
        });
        tx1.send(()).unwrap();
        let mut buf = [0, 0];
        let res = sock1.recv_from(&mut buf).unwrap();
        assert_eq!(res.0, 1);
        assert_eq!(compare_ignore_zoneid(&res.1, &addr2), true);
        rx2.recv().unwrap();
    })
}

#[test]
#[cfg_attr(target_os = "wasi", ignore)] // no threads
fn udp_clone_two_read() {
    each_ip(&mut |sock1, sock2| {
        let addr1 = t!(sock1.local_addr());

        let (tx1, rx) = channel();
        let tx2 = tx1.clone();

        let _t = thread::spawn(move || {
            t!(sock2.send_to(&[1], &addr1));
            rx.recv().unwrap();
            t!(sock2.send_to(&[2], &addr1));
            rx.recv().unwrap();
        });

        let sock3 = t!(sock1.try_clone());

        let (done, rx) = channel();
        let _t = thread::spawn(move || {
            let mut buf = [0, 0];
            t!(sock3.recv_from(&mut buf));
            tx2.send(()).unwrap();
            done.send(()).unwrap();
        });
        let mut buf = [0, 0];
        t!(sock1.recv_from(&mut buf));
        tx1.send(()).unwrap();

        rx.recv().unwrap();
    })
}

#[test]
#[cfg_attr(target_os = "wasi", ignore)] // no threads
fn udp_clone_two_write() {
    each_ip(&mut |sock1, sock2| {
        let addr2 = t!(sock2.local_addr());

        let (tx, rx) = channel();
        let (serv_tx, serv_rx) = channel();

        let _t = thread::spawn(move || {
            let mut buf = [0, 1];
            rx.recv().unwrap();
            t!(sock2.recv_from(&mut buf));
            serv_tx.send(()).unwrap();
        });

        let sock3 = t!(sock1.try_clone());

        let (done, rx) = channel();
        let tx2 = tx.clone();
        let _t = thread::spawn(move || {
            if sock3.send_to(&[1], &addr2).is_ok() {
                let _ = tx2.send(());
            }
            done.send(()).unwrap();
        });
        if sock1.send_to(&[2], &addr2).is_ok() {
            let _ = tx.send(());
        }
        drop(tx);

        rx.recv().unwrap();
        serv_rx.recv().unwrap();
    })
}

#[test]
fn debug() {
    let name = if cfg!(windows) { "socket" } else { "fd" };

    let udpsock = t!(UdpSocket::bind(LOCALHOST_IP4));
    let socket_addr = t!(udpsock.local_addr());
    let udpsock_inner = udpsock.0.socket().as_raw();
    let compare = format!("UdpSocket {{ addr: {socket_addr:?}, {name}: {udpsock_inner:?} }}");
    assert_eq!(format!("{udpsock:?}"), compare);
}

// FIXME: re-enabled openbsd/netbsd tests once their socket timeout code
//        no longer has rounding errors.
// VxWorks ignores SO_SNDTIMEO.
#[cfg_attr(
    any(
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "vxworks",
        target_os = "nto",
        target_os = "qnx"
    ),
    ignore
)]
#[cfg_attr(target_os = "wasi", ignore)] // timeout not supported
#[test]
fn timeouts() {
    let stream = t!(UdpSocket::bind(LOCALHOST_IP4));
    let dur = Duration::new(15410, 0);

    assert_eq!(None, t!(stream.read_timeout()));

    t!(stream.set_read_timeout(Some(dur)));
    assert_eq!(Some(dur), t!(stream.read_timeout()));

    assert_eq!(None, t!(stream.write_timeout()));

    t!(stream.set_write_timeout(Some(dur)));
    assert_eq!(Some(dur), t!(stream.write_timeout()));

    t!(stream.set_read_timeout(None));
    assert_eq!(None, t!(stream.read_timeout()));

    t!(stream.set_write_timeout(None));
    assert_eq!(None, t!(stream.write_timeout()));
}

#[test]
#[cfg_attr(target_os = "wasi", ignore)] // timeout not supported
fn test_read_timeout() {
    let stream = t!(UdpSocket::bind(LOCALHOST_IP4));
    t!(stream.set_read_timeout(Some(Duration::from_millis(1000))));

    let mut buf = [0; 10];

    let start = Instant::now();
    loop {
        let kind = stream.recv_from(&mut buf).err().expect("expected error").kind();
        if kind != ErrorKind::Interrupted {
            assert!(
                kind == ErrorKind::WouldBlock || kind == ErrorKind::TimedOut,
                "unexpected_error: {:?}",
                kind
            );
            break;
        }
    }
    assert!(start.elapsed() > Duration::from_millis(400));
}

#[test]
#[cfg_attr(target_os = "wasi", ignore)] // timeout not supported
fn test_read_with_timeout() {
    let stream = t!(UdpSocket::bind(LOCALHOST_IP4));
    let addr = t!(stream.local_addr());
    t!(stream.set_read_timeout(Some(Duration::from_millis(1000))));

    t!(stream.send_to(b"hello world", &addr));

    let mut buf = [0; 11];
    t!(stream.recv_from(&mut buf));
    assert_eq!(b"hello world", &buf[..]);

    let start = Instant::now();
    loop {
        let kind = stream.recv_from(&mut buf).err().expect("expected error").kind();
        if kind != ErrorKind::Interrupted {
            assert!(
                kind == ErrorKind::WouldBlock || kind == ErrorKind::TimedOut,
                "unexpected_error: {:?}",
                kind
            );
            break;
        }
    }
    assert!(start.elapsed() > Duration::from_millis(400));
}

// Ensure the `set_read_timeout` and `set_write_timeout` calls return errors
// when passed zero Durations
#[test]
fn test_timeout_zero_duration() {
    let socket = t!(UdpSocket::bind(LOCALHOST_IP4));

    let result = socket.set_write_timeout(Some(Duration::new(0, 0)));
    let err = result.unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    let result = socket.set_read_timeout(Some(Duration::new(0, 0)));
    let err = result.unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
}

#[test]
fn connect_send_recv() {
    let socket = t!(UdpSocket::bind(LOCALHOST_IP4));
    let addr = t!(socket.local_addr());
    t!(socket.connect(addr));

    t!(socket.send(b"hello world"));

    let mut buf = [0; 11];
    t!(socket.recv(&mut buf));
    assert_eq!(b"hello world", &buf[..]);
}

#[test]
#[cfg(windows)]
fn recv_with_short_buffer() {
    use crate::sys::c::WSAEMSGSIZE;

    let sender = t!(UdpSocket::bind(LOCALHOST_IP4));
    let receiver = t!(UdpSocket::bind(LOCALHOST_IP4));
    let sender_addr = t!(sender.local_addr());
    let receiver_addr = t!(receiver.local_addr());
    t!(receiver.set_read_timeout(Some(Duration::from_secs(5))));

    t!(sender.send_to(b"hi", receiver_addr));
    let mut buf = [0; 1];
    let err = receiver.peek_from(&mut buf).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(WSAEMSGSIZE));
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    let mut full_buf = [0; 2];
    let (len, addr) = t!(receiver.recv_from(&mut full_buf));
    assert_eq!(&full_buf[..len], b"hi");
    assert_eq!(addr, sender_addr);

    t!(sender.send_to(b"hi", receiver_addr));
    let err = receiver.recv_from(&mut buf).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(WSAEMSGSIZE));
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    let connected = t!(UdpSocket::bind(LOCALHOST_IP4));
    t!(connected.set_read_timeout(Some(Duration::from_secs(5))));
    t!(connected.connect(sender_addr));
    let connected_addr = t!(connected.local_addr());

    t!(sender.send_to(b"hi", connected_addr));
    let err = connected.peek(&mut buf).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(WSAEMSGSIZE));
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    let mut full_buf = [0; 2];
    assert_eq!(t!(connected.recv(&mut full_buf)), 2);
    assert_eq!(&full_buf, b"hi");

    t!(sender.send_to(b"hi", connected_addr));
    let err = connected.recv(&mut buf).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(WSAEMSGSIZE));
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
}

#[test]
#[cfg(windows)]
fn send_oversized_datagram() {
    use crate::sys::c::WSAEMSGSIZE;

    // The maximum IPv4 UDP payload is 65507 bytes; one more byte is too large.
    let data = vec![0u8; 65_508];

    let receiver = t!(UdpSocket::bind(LOCALHOST_IP4));
    let receiver_addr = t!(receiver.local_addr());
    let sender = t!(UdpSocket::bind(LOCALHOST_IP4));

    let err = sender.send_to(&data, receiver_addr).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(WSAEMSGSIZE));
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    t!(sender.connect(receiver_addr));
    let err = sender.send(&data).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(WSAEMSGSIZE));
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
}

#[test]
#[cfg_attr(target_os = "wasi", ignore)] // peek not supported
fn connect_send_peek_recv() {
    each_ip(&mut |socket, _| {
        let addr = t!(socket.local_addr());
        t!(socket.connect(addr));

        t!(socket.send(b"hello world"));

        for _ in 1..3 {
            let mut buf = [0; 11];
            let size = t!(socket.peek(&mut buf));
            assert_eq!(b"hello world", &buf[..]);
            assert_eq!(size, 11);
        }

        let mut buf = [0; 11];
        let size = t!(socket.recv(&mut buf));
        assert_eq!(b"hello world", &buf[..]);
        assert_eq!(size, 11);
    })
}

#[test]
#[cfg_attr(target_os = "wasi", ignore)] // peek_from not supported
fn peek_from() {
    each_ip(&mut |socket, _| {
        let addr = t!(socket.local_addr());
        t!(socket.send_to(b"hello world", &addr));

        for _ in 1..3 {
            let mut buf = [0; 11];
            let (size, _) = t!(socket.peek_from(&mut buf));
            assert_eq!(b"hello world", &buf[..]);
            assert_eq!(size, 11);
        }

        let mut buf = [0; 11];
        let (size, _) = t!(socket.recv_from(&mut buf));
        assert_eq!(b"hello world", &buf[..]);
        assert_eq!(size, 11);
    })
}

#[test]
fn ttl() {
    let ttl = 100;

    let stream = t!(UdpSocket::bind(LOCALHOST_IP4));

    t!(stream.set_ttl(ttl));
    assert_eq!(ttl, t!(stream.ttl()));
}

#[test]
#[cfg(any(target_family = "unix", target_os = "windows"))]
fn hop_limit() {
    let hlim = 100;

    let stream = t!(UdpSocket::bind(LOCALHOST_IP6));

    t!(stream.set_hop_limit_v6(hlim));
    assert_eq!(hlim, t!(stream.hop_limit_v6()));
}

#[test]
fn set_nonblocking() {
    each_ip(&mut |socket, _| {
        let addr = t!(socket.local_addr());

        t!(socket.set_nonblocking(true));
        t!(socket.set_nonblocking(false));

        t!(socket.connect(addr));

        t!(socket.set_nonblocking(false));
        t!(socket.set_nonblocking(true));

        let mut buf = [0];
        match socket.recv(&mut buf) {
            Ok(_) => panic!("expected error"),
            Err(ref e) if e.kind() == ErrorKind::WouldBlock => {}
            Err(e) => panic!("unexpected error {e}"),
        }
    })
}

// #115325: a datagram larger than `c_int::MAX` bytes can't be sent atomically
// and must be rejected rather than truncated.
#[test]
#[cfg(all(target_pointer_width = "64", unix))]
fn send_datagram_larger_than_c_int_max() {
    // A read-only anonymous mapping rather than a 2 GiB `Vec`: the datagram is
    // rejected before the kernel ever reads the pages, so this costs no
    // physical memory.
    let data = crate::net::tests::ZeroedMmap::new(crate::ffi::c_int::MAX as usize + 1);

    let socket = t!(UdpSocket::bind("127.0.0.1:0"));
    let addr = t!(socket.local_addr());
    assert!(socket.send_to(&data, addr).is_err());
    t!(socket.connect(addr));
    assert!(socket.send(&data).is_err());
}

// Same as above, for the platforms where the `mmap` trick isn't available and
// the buffer really has to be allocated.
#[test]
#[cfg(all(target_pointer_width = "64", not(unix)))]
#[ignore = "requires ~2 GiB of memory"]
fn send_datagram_larger_than_c_int_max() {
    let data = vec![0u8; crate::ffi::c_int::MAX as usize + 1];

    let socket = t!(UdpSocket::bind("127.0.0.1:0"));
    let addr = t!(socket.local_addr());
    assert!(socket.send_to(&data, addr).is_err());
    t!(socket.connect(addr));
    assert!(socket.send(&data).is_err());
}
