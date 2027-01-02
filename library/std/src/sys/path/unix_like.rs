use crate::ffi::{OsStr, OsString};
#[cfg(target_os = "motor")]
use crate::os::motor::ffi::OsStrExt;
use crate::os::unix::ffi::OsStringExt;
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
    // See 4.16 Pathname Resolution, IEEE Std 1003.1-2024
    // https://pubs.opengroup.org/onlinepubs/9799919799/basedefs/V1_chap04.html#tag_04_16

    // Retain only one intermediate slash between components (e.g. "/foo///bar" should just be "/foo/bar")
    // However, this does not remove double leading slashes from the root component (e.g. "//foo" should
    // still be "//foo"). This is due to the following POSIX specification that states:
    // "If a pathname begins with two successive <slash> characters, the first component following the
    // leading <slash> characters may be interpreted in an implementation-defined manner, although more
    // than two leading <slash> characters shall be treated as a single <slash> character."
    let mut saw_slash = false;
    let path_bytes = path.as_u8_slice();
    let mut check_leading_slash = path_bytes.starts_with(b"//") && !path_bytes.starts_with(b"///");
    let mut path_vec = path.to_path_buf().into_os_string().into_vec();

    path_vec.retain(|&b| {
        if is_sep_byte(b) {
            if saw_slash {
                false
            } else {
                if check_leading_slash {
                    check_leading_slash = false;
                } else {
                    saw_slash = true;
                }
                true
            }
        } else {
            saw_slash = false;
            true
        }
    });

    let normalized_path = PathBuf::from(OsString::from_vec(path_vec));
    let normalized = if normalized_path.is_absolute() {
        normalized_path
    } else {
        let mut cwd = env::current_dir()?;
        cwd.push(normalized_path);
        cwd
    };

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
