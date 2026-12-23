use crate::ffi::OsString;

/// Returns the standard host name for the current machine.
///
/// Note that the host name does not necessarily correspond to any domain name
/// known to the DNS, and is not required to follow the same conventions. As
/// such, the string returned by this function might e.g. contain non-ASCII
/// Unicode codepoints, or have a length longer than the 63 byte maximum DNS
/// label length.
///
/// # Underlying system calls
///
/// | Platform     | System call                                                                                             |
/// |--------------|---------------------------------------------------------------------------------------------------------|
/// | UNIX         | [`gethostname`](https://pubs.opengroup.org/onlinepubs/9799919799/functions/gethostname.html)                           |
/// | Windows (8+) | [`GetHostNameW`](https://learn.microsoft.com/en-us/windows/win32/api/winsock2/nf-winsock2-gethostnamew) |
///
/// Note that platform-specific behavior [may change in the future][changes].
///
/// # Example
///
/// ```rust
/// # fn main() -> std::io::Result<()> {
/// use std::net::hostname;
///
/// let hostname = hostname()?;
/// println!("hostname: {}", hostname.display());
/// # Ok(())
/// # }
/// ```
///
/// [changes]: crate::io#platform-specific-behavior
#[stable(feature = "gethostname", since = "CURRENT_RUSTC_VERSION")]
pub fn hostname() -> crate::io::Result<OsString> {
    crate::sys::net::hostname()
}
