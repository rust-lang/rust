use rustc_middle::ty::Ty;
use rustc_span::Symbol;
use rustc_target::callconv::FnAbi;
use rustc_target::spec::Arch;

use crate::shims::unix::env::EvalContextExt as _;
use crate::shims::unix::fs::EvalContextExt as _;
use crate::shims::unix::linux_like::eventfd::EvalContextExt as _;
use crate::shims::unix::linux_like::sync::futex;
use crate::shims::unix::socket::EvalContextExt as _;
use crate::*;

pub fn syscall<'tcx>(
    ecx: &mut MiriInterpCx<'tcx>,
    link_name: Symbol,
    abi: &FnAbi<'tcx, Ty<'tcx>>,
    args: &[OpTy<'tcx>],
    dest: &MPlaceTy<'tcx>,
) -> InterpResult<'tcx> {
    let ([op], varargs) = ecx.check_shim_sig_variadic(
        shim_sig!(extern "C" fn(isize, ...) -> isize),
        (link_name, abi, args),
    )?;
    // The syscall variadic function is legal to call with more arguments than needed,
    // extra arguments are simply ignored. The important check is that when we use an
    // argument, we have to also check all arguments *before* it to ensure that they
    // have the right type.

    let sys_getrandom = ecx.eval_libc("SYS_getrandom").to_target_usize(ecx)?;
    // riscv32 only has `SYS_futex_time64`. `libc::timespec` already uses 64-bit time there, so it
    // behaves exactly like `SYS_futex` on other targets.
    let sys_futex = if ecx.tcx.sess.target.arch == Arch::RiscV32 {
        ecx.eval_libc("SYS_futex_time64")
    } else {
        ecx.eval_libc("SYS_futex")
    }
    .to_target_usize(ecx)?;
    let sys_eventfd2 = ecx.eval_libc("SYS_eventfd2").to_target_usize(ecx)?;
    let sys_gettid = ecx.eval_libc("SYS_gettid").to_target_usize(ecx)?;
    let sys_accept4 = ecx.eval_libc("SYS_accept4").to_target_usize(ecx)?;
    let sys_copy_file_range = ecx.eval_libc("SYS_copy_file_range").to_target_usize(ecx)?;
    let sys_statx = ecx.eval_libc("SYS_statx").to_target_usize(ecx)?;

    match ecx.read_target_usize(&op)? {
        // `libc::syscall(NR_GETRANDOM, buf.as_mut_ptr(), buf.len(), GRND_NONBLOCK)`
        // is called if a `HashMap` is created the regular way (e.g. HashMap<K, V>).
        num if num == sys_getrandom => {
            // Used by getrandom 0.1
            // The first argument is the syscall id, so skip over it.
            let ([ptr, len, flags], _) = ecx.check_varargs(
                shim_varargs![*libc::c_void, usize, i32, ...],
                varargs,
                "syscall(SYS_getrandom, ...)",
            )?;

            let ptr = ecx.read_pointer(&ptr)?;
            let len = ecx.read_target_usize(&len)?;
            // The only supported flags are GRND_RANDOM and GRND_NONBLOCK,
            // neither of which have any effect on our current PRNG.
            // See <https://github.com/rust-lang/rust/pull/79196> for a discussion of argument sizes.
            let _flags = ecx.read_scalar(&flags)?.to_i32()?;

            ecx.gen_random(ptr, len)?;
            ecx.write_scalar(Scalar::from_target_usize(len, ecx), dest)?;
        }
        // `futex` is used by some synchronization primitives.
        num if num == sys_futex => {
            futex(ecx, varargs, dest)?;
        }
        num if num == sys_eventfd2 => {
            let ([initval, flags], _) = ecx.check_varargs(
                shim_varargs![u32, i32, ...],
                varargs,
                "syscall(SYS_evetfd2, ...)",
            )?;

            let result = ecx.eventfd(&initval, &flags)?;
            ecx.write_int(result.to_i32()?, dest)?;
        }
        num if num == sys_gettid => {
            let result = ecx.unix_gettid("SYS_gettid")?;
            ecx.write_int(result.to_u32()?, dest)?;
        }
        num if num == sys_accept4 => {
            // Used on Android.
            let ([socket, address, address_len, flags], _) = &ecx.check_varargs(
                shim_varargs![i32, *libc::sockaddr, *libc::socklen_t, i32, ...],
                varargs,
                "syscall(SYS_accept4, ...)",
            )?;
            ecx.accept4([socket, address, address_len], Some(flags), dest)?;
        }
        num if num == sys_copy_file_range => {
            let ([fd_in, off_in, fd_out, off_out, len, flags], _) = &ecx.check_varargs(
                shim_varargs![i32, *libc::off_t, i32, *libc::off_t, libc::size_t, u32, ...],
                varargs,
                "syscall(SYS_copy_file_range, ...)",
            )?;
            ecx.linux_copy_file_range(fd_in, off_in, fd_out, off_out, len, flags, dest)?;
        }
        num if num == sys_statx => {
            let ([dirfd, pathname, flags, mask, statxbuf], _) = &ecx.check_varargs(
                shim_varargs![i32, *_, i32, u32, *libc::statx, ...],
                varargs,
                "syscall(SYS_statx, ...)",
            )?;
            ecx.linux_statx(dirfd, pathname, flags, mask, statxbuf, dest)?;
        }
        num => {
            // ENOSYS for unknown syscalls. That matches us returning null for all
            // unknown weak symbols.
            if ecx.machine.error_on_unknown_optional_symbols {
                throw_unsup_format!("encountered unknown syscall number {num}");
            }
            ecx.set_errno_and_return_neg1(LibcError("ENOSYS"), dest)?;
        }
    };

    interp_ok(())
}
