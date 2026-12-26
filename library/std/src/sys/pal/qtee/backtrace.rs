use unwind::abi::{_Unwind_Backtrace, _Unwind_GetIP, UnwindContext, UnwindReasonCode};

use crate::ffi::c_void;
use crate::io::Write;

struct Context<'a> {
    image_base: usize,
    current_frame: usize,
    max_frames: usize,
    w: &'a mut dyn Write,
}

impl<'a> Context<'a> {
    #[inline]
    fn new(image_base: usize, w: &'a mut dyn Write, max_frames: usize) -> Self {
        Self { image_base, current_frame: 0, max_frames, w }
    }
}

#[cold]
#[inline(never)]
extern "C" fn trace(ctx: &UnwindContext<'_>, arg: *mut c_void) -> UnwindReasonCode {
    let context = unsafe { &mut *arg.cast::<Context<'_>>() };
    let current_frame = context.current_frame;
    let max_frames = context.max_frames;

    let ip = _Unwind_GetIP(ctx);

    _ = writeln!(context.w, "{:4}: 0x{:08x?}", current_frame, ip.wrapping_sub(context.image_base));

    if current_frame >= max_frames - 1 {
        UnwindReasonCode::END_OF_STACK
    } else {
        context.current_frame = current_frame + 1;
        UnwindReasonCode::NO_REASON
    }
}

#[cold]
#[inline(never)]
pub fn print(
    w: &mut dyn Write,
    max_frames: usize,
    _format: crate::backtrace_rs::PrintFmt,
) -> crate::io::Result<()> {
    let mut context = Context::new(crate::os::qtee::mem::image_base().addr(), w, max_frames);
    _ = writeln!(context.w, "stack backtrace:");
    _Unwind_Backtrace(trace, crate::ptr::addr_of_mut!(context).cast());
    Ok(())
}
