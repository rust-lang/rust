//! Tests that do not actually perform networking.
//! This is useful to distinguish so that Miri can run these in CI.

use super::*;

#[repr(C)]
struct CmsghdrAligned<const N: usize>([libc::cmsghdr; 0], [u8; N]);

#[cfg(any(target_os = "android", target_os = "linux"))]
#[test]
fn provenance_issue_168237() {
    let mut backing = CmsghdrAligned([], [0u8; 128]);
    let mut ancillary = SocketAncillary::new(&mut backing.1);
    assert!(ancillary.add_fds(&[42]));
    assert!(ancillary.add_fds(&[99]));

    let mut fds = [42, 99].into_iter();
    for msg in ancillary.messages() {
        if let Ok(AncillaryData::ScmRights(rights)) = msg {
            for fd in rights {
                assert_eq!(fd, fds.next().unwrap());
            }
        }
    }
}

#[cfg(any(target_os = "android", target_os = "linux"))]
#[test]
fn align_test() {
    use crate::panic;

    let mut buf = [0u8; 129];
    let buf = if buf.as_ptr().is_aligned_to(align_of::<libc::cmsghdr>()) {
        &mut buf[1..]
    } else {
        &mut buf
    };

    if buf.as_ptr().is_aligned_to(align_of::<libc::cmsghdr>()) {
        assert_eq!(align_of::<libc::cmsghdr>(), 1);
        return;
    }

    panic::catch_unwind(panic::AssertUnwindSafe(move || {
        let buf = buf;
        SocketAncillary::new(buf)
    }))
    .expect_err("should fail on misaligned buffer");
}
