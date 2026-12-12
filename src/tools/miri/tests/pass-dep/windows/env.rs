//@only-target: windows # this directly tests windows-only functions
//@compile-flags: -Zmiri-disable-isolation -Zmiri-env-set=MIRI_ENV_VAR_TEST=test_value_1
//@run-native

use windows_sys::Win32::Foundation::{
    ERROR_ENVVAR_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER, GetLastError, MAX_PATH, SetLastError, TRUE,
};
use windows_sys::Win32::System::Environment::{
    FreeEnvironmentStringsW, GetCommandLineW, GetEnvironmentStringsW, GetEnvironmentVariableW,
    SetEnvironmentVariableW,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW;

fn main() {
    test_getcommandlinew();
    test_getmodulefilenamew();
    test_get_setenvironmentvariablew();
    test_get_free_environment_stringsw();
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

fn test_get_setenvironmentvariablew() {
    let name_nul = "MIRI_ENV_VAR_TEST".encode_utf16().chain(Some(0)).collect::<Vec<_>>();
    let value_1 = "test_value_1".encode_utf16().collect::<Vec<_>>();
    let value_2_nul = "test_value_2".encode_utf16().chain(Some(0)).collect::<Vec<_>>();
    let value_2 = "test_value_2".encode_utf16().collect::<Vec<_>>();
    let mut buf = [1u16; MAX_PATH as usize];

    let getenvironmentvariablew = |buf: &mut [u16]| {
        unsafe { GetEnvironmentVariableW(name_nul.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) }
    };

    let setenvironmentvariablew =
        |value| unsafe { SetEnvironmentVariableW(name_nul.as_ptr(), value) };

    // Check `GetEnvironmentVariableW` without `SetEnvironmentVariableW`
    // with the `-Zmiri-env-set` flag.
    // This flag only works in Miri.
    if cfg!(miri) {
        assert_eq!(getenvironmentvariablew(&mut buf), value_1.len() as u32);
        assert_eq!(&buf[..value_1.len()], value_1);
    }

    assert_eq!(setenvironmentvariablew(value_2_nul.as_ptr()), TRUE);
    assert_eq!(getenvironmentvariablew(&mut buf), value_2.len() as u32);
    assert_eq!(&buf[..value_2.len()], value_2);

    // When `value_2.len()` is used, the value fits,
    // but the null terminator does not.
    let mut small_buf = vec![1u16; value_2.len()];

    // If the buffer is too small, the function returns the required size,
    // including the null terminator.
    // The buffer contents are undefined, so the test does not check the buffer.
    assert_eq!(getenvironmentvariablew(&mut small_buf), (value_2.len() + 1) as u32);
    // Windows says the buffer contents are "undefined" when there was not enough space,
    // so we do not check them.

    // If the length is set to 0, the return value is the required size, including `\0`.
    assert_eq!(getenvironmentvariablew(&mut small_buf[..0]), (value_2.len() + 1) as u32);

    // `SetEnvironmentVariableW` deletes the variable when it receives null.
    assert_eq!(setenvironmentvariablew(std::ptr::null()), TRUE);

    // If the variable does not exist, `GetEnvironmentVariableW` returns 0 and
    // sets the last error to `ERROR_ENVVAR_NOT_FOUND`.
    unsafe { SetLastError(0) };
    assert_eq!(getenvironmentvariablew(&mut buf), 0);
    assert_eq!(unsafe { GetLastError() }, ERROR_ENVVAR_NOT_FOUND);
}

fn test_get_free_environment_stringsw() {
    let name_1_nul = "MIRI_ENV_VAR_TEST_1".encode_utf16().chain(Some(0)).collect::<Vec<_>>();
    let name_2_nul = "MIRI_ENV_VAR_TEST_2".encode_utf16().chain(Some(0)).collect::<Vec<_>>();
    let value_1_nul = "test_value_1".encode_utf16().chain(Some(0)).collect::<Vec<_>>();
    let value_2_nul = "test_value_2".encode_utf16().chain(Some(0)).collect::<Vec<_>>();

    assert_eq!(unsafe { SetEnvironmentVariableW(name_1_nul.as_ptr(), value_1_nul.as_ptr()) }, TRUE);
    assert_eq!(unsafe { SetEnvironmentVariableW(name_2_nul.as_ptr(), value_2_nul.as_ptr()) }, TRUE);

    // `GetEnvironmentStringsW` returns a pointer to a block of memory
    // containing the environment variables as null-terminated strings,
    // with an additional null terminator at the end of the block.
    // Var1=Value1\0Var2=Value2\0...VarN=ValueN\0\0
    let ptr = unsafe { GetEnvironmentStringsW() };
    assert!(!ptr.is_null());

    let mut current = ptr;
    let mut env_vars = Vec::new();
    unsafe {
        while *current != 0 {
            let mut len = 0;
            env_vars.push(String::from_utf16_lossy({
                while *current.add(len) != 0 {
                    len += 1;
                }
                core::slice::from_raw_parts(current, len)
            }));
            current = current.add(len + 1);
        }
    };

    assert!(env_vars.contains(&"MIRI_ENV_VAR_TEST_1=test_value_1".to_string()));
    assert!(env_vars.contains(&"MIRI_ENV_VAR_TEST_2=test_value_2".to_string()));
    assert!(unsafe { FreeEnvironmentStringsW(ptr) } != 0);
}
