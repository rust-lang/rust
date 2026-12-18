//@ assembly-output: emit-asm
//@ only-x86_64-unknown-linux-gnu
//@ compile-flags: -Copt-level=2

#![crate_type = "lib"]

// The two buffers are never live together, so they share one 256-byte stack slot. A backend that
// lets `_Unwind_Resume` return merges the paths after the resumes and needs 512 bytes.

pub struct Guard<'a>(&'a mut [u8; 256]);

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        unsafe { self.0.as_ptr().read_volatile() };
    }
}

unsafe extern "Rust" {
    safe fn visit(buffer: &mut [u8; 256]);
}

fn inner(buffer: &mut [u8; 256]) {
    let guard = Guard(buffer);
    visit(guard.0)
}

fn outer(buffer: &mut [u8; 256]) {
    let guard = Guard(buffer);
    inner(guard.0)
}

// CHECK-LABEL: "resume_paths":
// CHECK: sub rsp, 256{{$}}
#[unsafe(no_mangle)]
pub fn resume_paths(tag: u8) {
    if tag == 0 { outer(&mut [0; 256]) } else { outer(&mut [1; 256]) }
}
