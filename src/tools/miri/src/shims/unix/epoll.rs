use std::io;
use std::rc::Rc;
use std::time::Duration;

use rustc_abi::FieldIdx;

use crate::helpers::Flags;
use crate::shims::files::{FileDescription, FileDescriptionRef, FileDescriptorFlags};
use crate::shims::unix::UnixFileDescription;
use crate::*;

/// An `Epoll` file descriptor connects file handles and epoll events
#[derive(Debug)]
pub struct Epoll {
    /// Watcher used for registering interests in the global readiness
    /// interest table.
    watcher: Rc<ReadinessWatcher>,
}

impl FileDescription for Epoll {
    fn name(&self) -> &'static str {
        "epoll"
    }

    fn metadata<'tcx>(
        &self,
        _communicate_allowed: bool,
    ) -> InterpResult<'tcx, Either<io::Result<std::fs::Metadata>, &'static str>> {
        // On Linux, epoll is an "anonymous inode" reported as S_IFREG.
        interp_ok(Either::Right("S_IFREG"))
    }

    fn as_unix(self: FileDescriptionRef<Self>) -> FileDescriptionRef<dyn UnixFileDescription> {
        self
    }
}

impl UnixFileDescription for Epoll {}

impl<'tcx> EvalContextExt<'tcx> for crate::MiriInterpCx<'tcx> {}
pub trait EvalContextExt<'tcx>: crate::MiriInterpCxExt<'tcx> {
    declare_shim! {
        name: epoll_create1,
        sig: extern "C" fn(i32) -> i32,
        available_on: |tcx| matches!(tcx.sess.target.os, Os::Linux | Os::Android | Os::Illumos),
    }
    /// This function returns a file descriptor referring to the new `Epoll` instance. This file
    /// descriptor is used for all subsequent calls to the epoll interface. If the `flags` argument
    /// is 0, then this function is the same as `epoll_create()`.
    ///
    /// <https://linux.die.net/man/2/epoll_create1>
    fn epoll_create1(
        &mut self,
        [flags]: [&OpTy<'tcx>; 1],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let flags = ecx.read_scalar(flags)?.to_i32()?;

        let mut flags = Flags(flags);
        let is_cloexec = flags.take(ecx.eval_libc_i32("EPOLL_CLOEXEC"));
        flags.check_empty("epoll_create1")?;

        let fd = ecx.machine.fds.new_ref(Epoll { watcher: Rc::new(ReadinessWatcher::default()) });
        let Some(fd) = ecx.machine.fds.insert(fd, FileDescriptorFlags { is_cloexec }) else {
            return ecx.set_errno_and_return_neg1(LibcError("EMFILE"), dest);
        };
        ecx.write_int(fd, dest)
    }

    declare_shim! {
        name: epoll_ctl,
        sig: extern "C" fn(i32, i32, i32, *libc::epoll_event) -> i32,
        available_on: |tcx| matches!(tcx.sess.target.os, Os::Linux | Os::Android | Os::Illumos),
    }
    /// This function performs control operations on the `Epoll` instance referred to by the file
    /// descriptor `epfd`. It requests that the operation `op` be performed for the target file
    /// descriptor, `fd`.
    ///
    /// Valid values for the op argument are:
    /// `EPOLL_CTL_ADD` - Register the target file descriptor `fd` on the `Epoll` instance referred
    /// to by the file descriptor `epfd` and associate the event `event` with the internal file
    /// linked to `fd`.
    /// `EPOLL_CTL_MOD` - Change the event `event` associated with the target file descriptor `fd`.
    /// `EPOLL_CTL_DEL` - Deregister the target file descriptor `fd` from the `Epoll` instance
    /// referred to by `epfd`. The `event` is ignored and can be null.
    ///
    /// <https://linux.die.net/man/2/epoll_ctl>
    fn epoll_ctl(
        &mut self,
        [epfd, op, fd, event]: [&OpTy<'tcx>; 4],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let epfd_value = ecx.read_scalar(epfd)?.to_i32()?;
        let op = ecx.read_scalar(op)?.to_i32()?;
        let fd = ecx.read_scalar(fd)?.to_i32()?;
        let event = ecx.deref_pointer(event)?;

        let epoll_ctl_add = ecx.eval_libc_i32("EPOLL_CTL_ADD");
        let epoll_ctl_mod = ecx.eval_libc_i32("EPOLL_CTL_MOD");
        let epoll_ctl_del = ecx.eval_libc_i32("EPOLL_CTL_DEL");

        // Throw EFAULT if epfd and fd have the same value.
        if epfd_value == fd {
            return ecx.set_errno_and_return_neg1(LibcError("EFAULT"), dest);
        }

        // Check if epfd is a valid epoll file descriptor.
        let Some(epfd) = ecx.machine.fds.get(epfd_value) else {
            return ecx.set_errno_and_return_neg1(LibcError("EBADF"), dest);
        };
        let epfd = epfd
            .downcast::<Epoll>()
            .ok_or_else(|| err_unsup_format!("non-epoll FD passed to `epoll_ctl`"))?;

        let Some(fd_ref) = ecx.machine.fds.get(fd) else {
            return ecx.set_errno_and_return_neg1(LibcError("EBADF"), dest);
        };
        let id = fd_ref.id();
        let interest_key = (id, fd);

        if op == epoll_ctl_add || op == epoll_ctl_mod {
            // Read event bitmask and data from epoll_event passed by caller.
            let relevant_events =
                ecx.read_scalar(&ecx.project_field(&event, FieldIdx::ZERO)?)?.to_u32()?;
            let data = ecx.read_scalar(&ecx.project_field(&event, FieldIdx::ONE)?)?.to_u64()?;

            let mut relevant_events = Flags(relevant_events);
            let is_edge_triggered = relevant_events.take(ecx.eval_libc_u32("EPOLLET"));
            let readable = relevant_events.take(ecx.eval_libc_u32("EPOLLIN"));
            let writable = relevant_events.take(ecx.eval_libc_u32("EPOLLOUT"));
            let read_closed = relevant_events.take(ecx.eval_libc_u32("EPOLLRDHUP"));
            let write_closed = relevant_events.take(ecx.eval_libc_u32("EPOLLHUP"));
            let error = relevant_events.take(ecx.eval_libc_u32("EPOLLERR"));
            relevant_events.check_empty("`epoll_ctl` events")?;

            let relevant = Readiness {
                readable,
                writable,
                read_closed,
                // epoll_wait(2) will always wake for epollhup and epollerr
                write_closed: write_closed || true,
                error: error || true,
            };

            if op == epoll_ctl_add {
                // Add a new interest to the watcher.
                let result =
                    epfd.watcher.add_interest(fd, relevant, is_edge_triggered, data, ecx)?;
                if result.is_err() {
                    // We already had an interest in this.
                    return ecx.set_errno_and_return_neg1(LibcError("EEXIST"), dest);
                }
            } else {
                // Modify the existing interest.
                let result = epfd.watcher.update_interest(interest_key, ecx, |interest| {
                    interest.is_edge_triggered = is_edge_triggered;
                    interest.relevant = relevant;
                    interest.data = data;
                })?;
                if result.is_none() {
                    // There is no interest registered for the specified key.
                    return ecx.set_errno_and_return_neg1(LibcError("ENOENT"), dest);
                }
            }
        } else if op == epoll_ctl_del {
            if epfd.watcher.remove_interest(interest_key).is_none() {
                // We did not have interest in this.
                return ecx.set_errno_and_return_neg1(LibcError("ENOENT"), dest);
            };
        } else {
            throw_unsup_format!("unsupported epoll_ctl operation: {op}");
        }

        ecx.write_int(0, dest)
    }

    declare_shim! {
        name: epoll_wait,
        sig: extern "C" fn(i32, *libc::epoll_event, i32, i32) -> i32,
        available_on: |tcx| matches!(tcx.sess.target.os, Os::Linux | Os::Android | Os::Illumos),
    }
    /// The `epoll_wait()` system call waits for events on the `Epoll`
    /// instance referred to by the file descriptor `epfd`. The buffer
    /// pointed to by `events` is used to return information from the ready
    /// list about file descriptors in the interest list that have some
    /// events available. Up to `maxevents` are returned by `epoll_wait()`.
    /// The `maxevents` argument must be greater than zero.
    ///
    /// The `timeout` argument specifies the number of milliseconds that
    /// `epoll_wait()` will block. Time is measured against the
    /// CLOCK_MONOTONIC clock. If the timeout is zero, the function will not block,
    /// while if the timeout is -1, the function will block
    /// until at least one event has been retrieved (or an error
    /// occurred).
    ///
    /// A call to `epoll_wait()` will block until either:
    /// • a file descriptor delivers an event;
    /// • the call is interrupted by a signal handler; or
    /// • the timeout expires.
    ///
    /// Note that the timeout interval will be rounded up to the system
    /// clock granularity, and kernel scheduling delays mean that the
    /// blocking interval may overrun by a small amount. Specifying a
    /// timeout of -1 causes `epoll_wait()` to block indefinitely, while
    /// specifying a timeout equal to zero cause `epoll_wait()` to return
    /// immediately, even if no events are available.
    ///
    /// On success, `epoll_wait()` returns the number of file descriptors
    /// ready for the requested I/O, or zero if no file descriptor became
    /// ready during the requested timeout milliseconds. On failure,
    /// `epoll_wait()` returns -1 and errno is set to indicate the error.
    ///
    /// <https://man7.org/linux/man-pages/man2/epoll_wait.2.html>
    fn epoll_wait(
        &mut self,
        [epfd, events_op, maxevents, timeout]: [&OpTy<'tcx>; 4],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let epfd_value = ecx.read_scalar(epfd)?.to_i32()?;
        let events = ecx.deref_pointer(events_op)?;
        let maxevents = ecx.read_scalar(maxevents)?.to_i32()?;
        let timeout = ecx.read_scalar(timeout)?.to_i32()?;

        if epfd_value <= 0 || maxevents <= 0 {
            return ecx.set_errno_and_return_neg1(LibcError("EINVAL"), dest);
        }
        let maxevents = u32::try_from(maxevents).unwrap();

        let Some(epfd) = ecx.machine.fds.get(epfd_value) else {
            return ecx.set_errno_and_return_neg1(LibcError("EBADF"), dest);
        };
        let Some(epfd) = epfd.downcast::<Epoll>() else {
            return ecx.set_errno_and_return_neg1(LibcError("EBADF"), dest);
        };

        if timeout == 0 || epfd.watcher.ready_count() != 0 {
            // If the timeout is 0 or there is a ready event, we can return immediately.
            ecx.return_ready_list(&epfd, dest, &events, maxevents)?;
        } else {
            // Blocking, with a relative timeout.
            let deadline = match timeout {
                0.. => {
                    let duration = Duration::from_millis(timeout.try_into().unwrap());
                    Some(ecx.machine.monotonic_clock.now().add_lossy(duration).into())
                }
                -1 => None,
                ..-1 => {
                    throw_unsup_format!(
                        "epoll_wait: Only timeout values greater than or equal to -1 are supported."
                    );
                }
            };

            // Record this thread as blocked.
            epfd.watcher.add_blocked_thread(ecx.active_thread());
            // And block it.
            let dest = dest.clone();
            // We keep a strong ref to the underlying `ReadinessWatcher` to make sure it sticks around.
            // This means there'll be a leak if we never wake up, but that anyway would imply
            // a thread is permanently blocked so this is fine.
            ecx.block_thread(
                BlockReason::Readiness,
                deadline,
                callback!(
                    @capture<'tcx> {
                        epfd: FileDescriptionRef<Epoll>,
                        dest: MPlaceTy<'tcx>,
                        events: MPlaceTy<'tcx>,
                        maxevents: u32,
                    }
                    |ecx, unblock: UnblockKind| {
                        match unblock {
                            UnblockKind::Ready => {
                                let events = ecx.return_ready_list(&epfd, &dest, &events, maxevents)?;
                                assert!(events > 0, "we got woken up with no events to deliver");
                                interp_ok(())
                            },
                            UnblockKind::TimedOut => {
                                // Remove the current active thread id from the blocked threads list.
                                epfd.watcher.remove_blocked_thread(ecx.active_thread());
                                ecx.write_int(0, &dest)?;
                                interp_ok(())
                            },
                        }
                    }
                ),
            );
        }
        interp_ok(())
    }
}

impl<'tcx> EvalContextPrivExt<'tcx> for crate::MiriInterpCx<'tcx> {}
trait EvalContextPrivExt<'tcx>: crate::MiriInterpCxExt<'tcx> {
    /// Convert a [`Readiness`] instance into the corresponding epoll
    /// readiness bitflag.
    fn readiness_to_epoll_bitflag(&self, readiness: &Readiness) -> u32 {
        let ecx = self.eval_context_ref();

        let epollin = ecx.eval_libc_u32("EPOLLIN");
        let epollout = ecx.eval_libc_u32("EPOLLOUT");
        let epollrdhup = ecx.eval_libc_u32("EPOLLRDHUP");
        let epollhup = ecx.eval_libc_u32("EPOLLHUP");
        let epollerr = ecx.eval_libc_u32("EPOLLERR");

        let mut bitflag = 0;
        if readiness.readable {
            bitflag |= epollin;
        }
        if readiness.writable {
            bitflag |= epollout;
        }
        if readiness.read_closed {
            bitflag |= epollrdhup;
        }
        if readiness.write_closed {
            bitflag |= epollhup;
        }
        if readiness.error {
            bitflag |= epollerr;
        }
        bitflag
    }

    /// Stores the ready list of the `epfd` epoll instance into `events`,
    /// and the number of returned events into `dest`.
    fn return_ready_list(
        &mut self,
        epfd: &FileDescriptionRef<Epoll>,
        dest: &MPlaceTy<'tcx>,
        events: &MPlaceTy<'tcx>,
        maxevents: u32,
    ) -> InterpResult<'tcx, i32> {
        let ecx = self.eval_context_mut();

        let mut num_of_events = 0i32;

        // We get up to the first `max_events_num` ready events from the
        // watcher and fill them into the slots of the array.
        let readiness_interests = epfd.watcher.get_ready_interests(maxevents.to_usize(), ecx)?;
        for (idx, interest) in readiness_interests.into_iter().enumerate() {
            let slot = ecx.project_c_array_field(events, idx.to_u64())?;
            // Deliver event to caller.
            ecx.write_int_fields_named(
                &[
                    ("events", ecx.readiness_to_epoll_bitflag(interest.active()).into()),
                    ("u64", interest.data.into()),
                ],
                &slot,
            )?;
            num_of_events = num_of_events.strict_add(1);
        }
        ecx.write_int(num_of_events, dest)?;
        interp_ok(num_of_events)
    }
}
