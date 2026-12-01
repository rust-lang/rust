//@ignore-target: windows # FIFOs are Unix-only
//@ignore-host: windows # FIFOs are Unix-only
//@compile-flags: -Zmiri-disable-isolation
//@run-native

#[path = "../../utils/mod.rs"]
mod utils;

#[path = "../../utils/libc.rs"]
mod libc_utils;
use libc_utils::{errno_check, errno_check_err, errno_result};

fn main() {
    unsafe {
        let fifoname = utils::prepare("miri_test_libc_fifo");
        let c_fifoname = utils::into_c_string(&fifoname);

        errno_check(libc::mkfifo(c_fifoname.as_ptr(), 0o600));
        assert_eq!(errno_check_err(libc::mkfifo(c_fifoname.as_ptr(), 0o600)), libc::EEXIST);

        let data = b"Hello world";

        // Need to open writer RDWR to make it not wait for a reader.
        // Also see <https://github.com/rust-lang/miri/issues/5703>.
        let fwrite = errno_result(libc::open(c_fifoname.as_ptr(), libc::O_RDWR)).unwrap();
        let fread = errno_result(libc::open(c_fifoname.as_ptr(), libc::O_RDONLY)).unwrap();

        // FIFO writes are not split.
        let num = errno_result(libc::write(fwrite, data.as_ptr().cast(), data.len())).unwrap();
        assert_eq!(num as usize, data.len());

        errno_check(libc::close(fwrite));

        // FIFO reads are not split.
        let mut buf = [0u8; 32];
        let num = errno_result(libc::read(fread, buf.as_mut_ptr().cast(), data.len())).unwrap();
        assert_eq!(num as usize, data.len());
        assert_eq!(&buf[..data.len()], data);

        errno_check(libc::close(fread));
    }
}
