#[cfg(unix)]
pub(crate) use unix::*;

#[cfg(unix)]
mod unix {
    use std::os::unix::net::{UnixListener, UnixStream};

    pub(crate) type Listener = UnixListener;
    pub(crate) type Stream = UnixStream;
}

#[cfg(not(unix))]
pub(crate) use fallback::*;

/// These are a placeholder implementation of unix sockets for non-unix targets
/// We still compile this on unix, because this makes development easier
#[allow(dead_code)]
mod fallback {
    use std::io;
    use std::io::{Read, Write};
    use std::net::{Shutdown, SocketAddr};
    use std::path::Path;

    pub(crate) struct FakeListener;
    impl FakeListener {
        pub(crate) fn bind(_path: &Path) -> Result<Listener, io::Error> {
            unimplemented!()
        }
        pub(crate) fn accept(&self) -> Result<(Stream, SocketAddr), io::Error> {
            unimplemented!()
        }
    }

    pub(crate) type Listener = FakeListener;

    pub(crate) struct FakeStream;
    impl FakeStream {
        pub(crate) fn connect(_path: &Path) -> Result<Stream, io::Error> {
            unimplemented!()
        }
        pub(crate) fn shutdown(&self, _side: Shutdown) -> Result<Stream, io::Error> {
            unimplemented!()
        }
    }
    impl Read for FakeStream {
        fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
            unimplemented!()
        }
    }
    impl Write for FakeStream {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            unimplemented!()
        }
        fn flush(&mut self) -> io::Result<()> {
            unimplemented!()
        }
    }
    pub(crate) type Stream = FakeStream;
}
