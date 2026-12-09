//@ignore-target: windows # No libc IO on Windows
//@normalize-stderr-test: "\d+ bytes" -> "$$NUM bytes"

fn main() {
    let mut buf = [0u8; 4];
    // Reading from stdin blocks or returns EOF, but we first check the buffer.
    // `usize::MAX` used to ICE here, hence the check with such a big size.
    unsafe { libc::read(0, buf.as_mut_ptr().cast(), usize::MAX) };
    //~^ ERROR: only 4 bytes from the end of the allocation
}
