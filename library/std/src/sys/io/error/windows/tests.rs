use crate::io::{Error, ErrorKind};
use crate::sys::pal::c;

// tests `format_error`
#[test]
fn ntstatus_error() {
    const STATUS_UNSUCCESSFUL: i32 = 0xc000_0001_u32 as i32;
    assert!(
        !Error::from_raw_os_error((STATUS_UNSUCCESSFUL | c::FACILITY_NT_BIT) as _)
            .to_string()
            .contains("FormatMessageW() returned error")
    );
}

#[test]
fn wsae_msg_size_is_invalid_input() {
    let err = Error::from_raw_os_error(c::WSAEMSGSIZE);
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    assert_eq!(err.raw_os_error(), Some(c::WSAEMSGSIZE));
}
