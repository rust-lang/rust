use crate::ffi::OsStr;
#[cfg(target_os = "motor")]
use crate::os::motor::ffi::OsStrExt;
use crate::path::{Path, PathBuf, Prefix};
use crate::{env, io};

cfg_select! {
    target_os = "motor" => {
        #[inline]
        pub fn with_native_path<T>(
            path: &Path,
            f: &dyn Fn(&str) -> io::Result<T>,
        ) -> io::Result<T> {
            f(path.as_os_str().as_str())
        }
    }
    any(
        target_family = "unix",
        target_os = "vexos",
        target_os = "hermit",
        target_os = "qurt",
        target_os = "wasi",
        target_os = "web"
    ) => {
        pub use crate::sys::helpers::run_path_with_cstr as with_native_path;
    }
    _ => {
        #[inline]
        pub fn with_native_path<T>(
            path: &Path,
            f: &dyn Fn(&Path) -> io::Result<T>,
        ) -> io::Result<T> {
            f(path)
        }
    }
}

path_separator_bytes!(b'/');

#[inline]
pub const fn is_verbatim_sep(b: u8) -> bool {
    is_sep_byte(b)
}

#[inline]
pub fn parse_prefix(_: &OsStr) -> Option<Prefix<'_>> {
    None
}

pub const HAS_PREFIXES: bool = false;

/// Make a POSIX path absolute without changing its semantics.
pub(crate) fn absolute(path: &Path) -> io::Result<PathBuf> {
    // This is mostly a wrapper around collecting `Path::components`, with
    // exceptions made where this conflicts with the POSIX specification.
    // See 4.16 Pathname Resolution, IEEE Std 1003.1-2024
    // https://pubs.opengroup.org/onlinepubs/9799919799/basedefs/V1_chap04.html#tag_04_16

    // Get the components, skipping the redundant leading "." component if it exists.
    let mut components = path.strip_prefix(".").unwrap_or(path).components();
    let path_os = path.as_os_str().as_encoded_bytes();

    let mut normalized = if path.is_absolute() {
        // "If a pathname begins with two successive <slash> characters, the
        // first component following the leading <slash> characters may be
        // interpreted in an implementation-defined manner, although more than
        // two leading <slash> characters shall be treated as a single <slash>
        // character."
        if path_os.starts_with(b"//") && !path_os.starts_with(b"///") {
            components.next();
            PathBuf::from("//")
        } else {
            PathBuf::new()
        }
    } else {
        env::current_dir()?
    };
    normalized.extend(components);

    // "Interfaces using pathname resolution may specify additional constraints
    // when a pathname that does not name an existing directory contains at
    // least one non- <slash> character and contains one or more trailing
    // <slash> characters".
    // A trailing <slash> is also meaningful if "a symbolic link is
    // encountered during pathname resolution".
    if path_os.ends_with(b"/") {
        normalized.push("");
    }

    Ok(normalized)
}

pub(crate) fn is_absolute(path: &Path) -> bool {
    if cfg!(any(
        unix,
        target_os = "hermit",
        target_os = "wasi",
        target_os = "web",
        target_os = "motor"
    )) {
        path.has_root()
    } else {
        path.has_root() && path.prefix().is_some()
    }
}
