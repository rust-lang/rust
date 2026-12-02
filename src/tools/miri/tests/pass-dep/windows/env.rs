//@only-target: windows # this directly tests windows-only functions
//@compile-flags: -Zmiri-disable-isolation
//@run-native

use windows_sys::Win32::Foundation::{
    ERROR_INSUFFICIENT_BUFFER, GetLastError, MAX_PATH, SetLastError,
};
use windows_sys::Win32::System::Environment::GetCommandLineW;
use windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW;

fn main() {
    test_getcommandlinew();
    test_getmodulefilenamew();
}

fn test_getcommandlinew() {
    let ptr = unsafe { GetCommandLineW() };
    assert!(!ptr.is_null());
    let cmd_line = unsafe {
        String::from_utf16_lossy({
            let mut len = 0;
            while *ptr.add(len) != 0 {
                len += 1;
            }
            core::slice::from_raw_parts(ptr, len)
        })
    };

    // The program name is always quoted: Miri does this itself, and natively the test
    // runner spawns us through std, which always quotes it.
    // In Miri, `argv[0]` is the source file path;
    // natively, it is the path to the compiled program.
    // No other arguments are passed here.
    if cfg!(miri) {
        assert_eq!(cmd_line, format!("\"{}\"", file!()));
    } else {
        assert!(cmd_line.starts_with("\""));
        assert!(cmd_line.ends_with("\\env.exe\""));
    }
}

fn test_getmodulefilenamew() {
    let mut full_buf = [1u16; MAX_PATH as usize];
    let full_bufsize = full_buf.len() as u32;

    let full_len =
        unsafe { GetModuleFileNameW(std::ptr::null_mut(), full_buf.as_mut_ptr(), full_bufsize) };
    assert_ne!(full_len, 0);
    assert!(full_len < full_bufsize);

    let path = &full_buf[..full_len as usize];
    assert_eq!(full_buf[path.len()], 0);
    // In Miri, this path is the absolute path to the source file,
    // whereas natively, it is the absolute path to the compiled program,
    // so we check that it ends with the file name.
    if cfg!(miri) {
        assert!(path.ends_with(&"\\env.rs".encode_utf16().collect::<Vec<_>>()));
    } else {
        assert!(path.ends_with(&"\\env.exe".encode_utf16().collect::<Vec<_>>()));
    }

    // If the buffer is too small, the path is truncated to `nSize - 1` characters
    // plus a null terminator, the function returns `nSize`, and the last error
    // is set to `ERROR_INSUFFICIENT_BUFFER`.
    let mut small_buf = [1u16; 4];
    let small_bufsize = small_buf.len() as u32;

    unsafe { SetLastError(0) };
    assert_eq!(
        unsafe { GetModuleFileNameW(std::ptr::null_mut(), small_buf.as_mut_ptr(), small_bufsize) },
        small_bufsize
    );
    assert_eq!(unsafe { GetLastError() }, ERROR_INSUFFICIENT_BUFFER);
    assert_eq!(small_buf[small_buf.len() - 1], 0);
    assert_eq!(small_buf[..small_buf.len() - 1], path[..small_buf.len() - 1]);

    // With a zero-sized buffer, nothing (not even the null terminator) is written.
    // The function returns `nSize`, which is 0 here,
    // and the last error is set to `ERROR_INSUFFICIENT_BUFFER`.
    // We pass a real buffer so we can check that it is left untouched.
    unsafe { SetLastError(0) };
    small_buf.fill(1);
    assert_eq!(unsafe { GetModuleFileNameW(std::ptr::null_mut(), small_buf.as_mut_ptr(), 0) }, 0);
    assert_eq!(unsafe { GetLastError() }, ERROR_INSUFFICIENT_BUFFER);
    assert_eq!(small_buf, [1u16; 4]);
}
