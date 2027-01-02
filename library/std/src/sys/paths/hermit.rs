use crate::ffi::{CStr, OsString};
use crate::io;
use crate::os::hermit::ffi::OsStringExt;
use crate::os::hermit::hermit_abi;
use crate::path::{Path, PathBuf};
use crate::sys::cvt;
use crate::sys::helpers::run_path_with_cstr;

pub fn getcwd() -> io::Result<PathBuf> {
    let mut buf: Vec<u8> = Vec::with_capacity(512);
    loop {
        // SAFETY: `buf` is valid for writes of `buf.capacity()` bytes.
        let ptr = unsafe { hermit_abi::getcwd(buf.as_mut_ptr().cast(), buf.capacity()) };
        if !ptr.is_null() {
            // SAFETY: on success, `getcwd` returns a pointer to a null-terminated string.
            let path = unsafe { CStr::from_ptr(ptr) }.to_bytes().to_vec();
            return Ok(PathBuf::from(OsString::from_vec(path)));
        }

        let error = io::Error::last_os_error();
        if error.raw_os_error() != Some(hermit_abi::errno::ERANGE) {
            return Err(error);
        }

        buf.reserve(buf.capacity() * 2);
    }
}

pub fn chdir(path: &Path) -> io::Result<()> {
    run_path_with_cstr(path, &|path| cvt(unsafe { hermit_abi::chdir(path.as_ptr()) }).map(drop))
}

pub fn temp_dir() -> PathBuf {
    PathBuf::from("/tmp")
}
