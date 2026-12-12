cfg_select! {
    any(
        target_family = "unix",
        target_os = "windows",
        target_os = "hermit",
        all(target_os = "wasi", any(target_env = "p2", target_env = "p3")),
        target_os = "solid_asp3",
    ) => {
        mod socket;
        pub use socket::*;
    }
    all(target_vendor = "fortanix", target_env = "sgx") => {
        mod sgx;
        pub use sgx::*;
    }
    all(target_os = "wasi", target_env = "p1") => {
        mod wasip1;
        pub use wasip1::*;
    }
    target_os = "motor" => {
        mod motor;
        pub use motor::*;
    }
    target_os = "ps3" => {
        mod ps3;
        pub use ps3::*;
    }
    target_os = "xous" => {
        mod xous;
        pub use xous::*;
    }
    target_os = "uefi" => {
        mod uefi;
        pub use uefi::*;
    }
    _ => {
        mod unsupported;
        pub use unsupported::*;
    }
}

#[cfg_attr(
    // Make sure that this is used on some platforms at least.
    not(any(target_os = "linux", target_os = "windows")),
    allow(dead_code)
)]
fn each_addr<A: crate::net::ToSocketAddrs, F, T>(addr: A, mut f: F) -> crate::io::Result<T>
where
    F: FnMut(&crate::net::SocketAddr) -> crate::io::Result<T>,
{
    use crate::io::Error;

    let mut last_err = None;
    for addr in addr.to_socket_addrs()? {
        match f(&addr) {
            Ok(l) => return Ok(l),
            Err(e) => last_err = Some(e),
        }
    }

    match last_err {
        Some(err) => Err(err),
        None => Err(Error::NO_ADDRESSES),
    }
}

// Default implementation, may be overridden by platform-specific implementations.
#[cfg(not(all(target_vendor = "fortanix", target_env = "sgx")))]
pub(crate) fn lookup_host_string(
    addr: &str,
) -> crate::io::Result<impl Iterator<Item = crate::net::SocketAddr>> {
    use crate::io;

    // Split the string by ':' and convert the second part to u16...
    let Some((host, port_str)) = addr.rsplit_once(':') else {
        return Err(io::const_error!(io::ErrorKind::InvalidInput, "invalid socket address"));
    };
    let Ok(port) = port_str.parse::<u16>() else {
        return Err(io::const_error!(io::ErrorKind::InvalidInput, "invalid port value"));
    };

    // ... and make the system look up the host.
    crate::sys::net::lookup_host(host, port)
}
