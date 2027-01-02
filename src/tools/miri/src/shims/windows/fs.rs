use std::io::{Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::SystemTime;
use std::{fs, io, path};

use bitflags::bitflags;
use rustc_abi::Size;
use rustc_target::spec::Os;

use crate::helpers::Flags;
use crate::shims::files::{DirHandle, FileHandle, open_file_or_dir};
use crate::shims::windows::handle::{EvalContextExt as _, Handle};
use crate::*;

#[cfg(windows)]
fn win_get_full_path_name<'tcx>(path: &Path) -> InterpResult<'tcx, io::Result<PathBuf>> {
    // We are on Windows so we can simply let the host do this.
    interp_ok(path::absolute(path))
}

#[cfg(unix)]
#[expect(clippy::get_first, clippy::arithmetic_side_effects)]
fn win_get_full_path_name<'tcx>(path: &Path) -> InterpResult<'tcx, io::Result<PathBuf>> {
    use std::sync::LazyLock;

    use rustc_data_structures::fx::FxHashSet;

    use crate::shims::os_str::bytes_to_os_str;

    // We are on Unix, so we need to implement parts of the logic ourselves. `path` will use `/`
    // separators, and the result should also use `/`.
    // See <https://chrisdenton.github.io/omnipath/Overview.html#absolute-win32-paths> for more
    // information about Windows paths.
    // This does not handle all corner cases correctly, see
    // <https://github.com/rust-lang/miri/pull/4262#issuecomment-2792168853> for more cursed
    // examples.
    let bytes = path.as_os_str().as_encoded_bytes();
    // If it starts with `//./` or `//?/` then this is a magic special path, we just leave it
    // unchanged.
    if bytes.get(0).copied() == Some(b'/')
        && bytes.get(1).copied() == Some(b'/')
        && matches!(bytes.get(2), Some(b'.' | b'?'))
        && bytes.get(3).copied() == Some(b'/')
    {
        return interp_ok(Ok(path.into()));
    };
    let is_unc = bytes.starts_with(b"//");
    // Special treatment for Windows' magic filenames: they are treated as being relative to `//./`.
    static MAGIC_FILENAMES: LazyLock<FxHashSet<&'static str>> = LazyLock::new(|| {
        FxHashSet::from_iter([
            "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7",
            "COM8", "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
        ])
    });
    if str::from_utf8(bytes).is_ok_and(|s| MAGIC_FILENAMES.contains(&*s.to_ascii_uppercase())) {
        let mut result: Vec<u8> = b"//./".into();
        result.extend(bytes);
        return interp_ok(Ok(bytes_to_os_str(&result)?.into()));
    }
    // Otherwise we try to do something kind of close to what Windows does, but this is probably not
    // right in all cases.
    let mut result: Vec<&[u8]> = vec![]; // will be a vector of components, joined by `/`.
    let mut bytes = bytes; // the remaining bytes to process
    let mut stop = false;
    while !stop {
        // Find next component, and advance `bytes`.
        let mut component = match bytes.iter().position(|&b| b == b'/') {
            Some(pos) => {
                let (component, tail) = bytes.split_at(pos);
                bytes = &tail[1..]; // remove the `/`.
                component
            }
            None => {
                // There's no more `/`.
                stop = true;
                let component = bytes;
                bytes = &[];
                component
            }
        };
        // `NUL` and only `NUL` also gets changed to be relative to `//./` later in the path.
        // (This changed with Windows 11; previously, all magic filenames behaved like this.)
        // Also, this does not apply to UNC paths.
        if !is_unc && component.eq_ignore_ascii_case(b"NUL") {
            let mut result: Vec<u8> = b"//./".into();
            result.extend(component);
            return interp_ok(Ok(bytes_to_os_str(&result)?.into()));
        }
        // Deal with `..` -- Windows handles this entirely syntactically.
        if component == b".." {
            // Remove previous component, unless we are at the "root" already, then just ignore the `..`.
            let is_root = {
                // Paths like `/C:`.
                result.len() == 2 && matches!(result[0], []) && matches!(result[1], [_, b':'])
            } || {
                // Paths like `//server/share`
                result.len() == 4 && matches!(result[0], []) && matches!(result[1], [])
            };
            if !is_root {
                result.pop();
            }
            continue;
        }
        // Preserve this component.
        // Strip trailing `.`, but preserve trailing `..`. But not for UNC paths!
        let len = component.len();
        if !is_unc && len >= 2 && component[len - 1] == b'.' && component[len - 2] != b'.' {
            component = &component[..len - 1];
        }
        // Add this component to output.
        result.push(component);
    }
    // Drive letters must be followed by a `/`.
    if result.len() == 2 && matches!(result[0], []) && matches!(result[1], [_, b':']) {
        result.push(&[]);
    }
    // Let the host `absolute` function do working-dir handling.
    let result = result.join(&b'/');
    interp_ok(path::absolute(bytes_to_os_str(&result)?))
}

#[derive(Copy, Clone, Debug, PartialEq)]
enum CreationDisposition {
    /// Truncates the file if it exists; create it if it is missing.
    CreateAlways,
    /// Fails if the file already exists; create it if it is missing.
    CreateNew,
    /// Create the file if it is missing.
    OpenAlways,
    /// Fail if the file is missing.
    OpenExisting,
    /// Truncates the file if it exists; fails if it is missing.
    TruncateExisting,
}

impl CreationDisposition {
    fn new<'tcx>(
        value: u32,
        ecx: &mut MiriInterpCx<'tcx>,
    ) -> InterpResult<'tcx, CreationDisposition> {
        let create_always = ecx.eval_windows_u32("c", "CREATE_ALWAYS");
        let create_new = ecx.eval_windows_u32("c", "CREATE_NEW");
        let open_always = ecx.eval_windows_u32("c", "OPEN_ALWAYS");
        let open_existing = ecx.eval_windows_u32("c", "OPEN_EXISTING");
        let truncate_existing = ecx.eval_windows_u32("c", "TRUNCATE_EXISTING");

        let out = if value == create_always {
            CreationDisposition::CreateAlways
        } else if value == create_new {
            CreationDisposition::CreateNew
        } else if value == open_always {
            CreationDisposition::OpenAlways
        } else if value == open_existing {
            CreationDisposition::OpenExisting
        } else if value == truncate_existing {
            CreationDisposition::TruncateExisting
        } else {
            throw_unsup_format!("CreateFileW: Unsupported creation disposition: {value}");
        };
        interp_ok(out)
    }
}

bitflags! {
    #[derive(PartialEq)]
    struct FileAttributes: u32 {
        const ZERO = 0;
        const NORMAL = 1 << 0;
        /// This must be passed to allow getting directory handles. If not passed, we error on trying
        /// to open directories
        const BACKUP_SEMANTICS = 1 << 1;
        /// Open a reparse point as a regular file - this is basically similar to 'readlink' in Unix
        /// terminology. A reparse point is a file with custom logic when navigated to, of which
        /// a symlink is one specific example.
        const OPEN_REPARSE = 1 << 2;
    }
}

impl FileAttributes {
    fn new<'tcx>(value: u32, ecx: &mut MiriInterpCx<'tcx>) -> InterpResult<'tcx, FileAttributes> {
        let mut value = Flags(value);
        let mut out = FileAttributes::ZERO;
        if value.take(ecx.eval_windows_u32("c", "FILE_FLAG_BACKUP_SEMANTICS")) {
            out |= FileAttributes::BACKUP_SEMANTICS;
        }
        if value.take(ecx.eval_windows_u32("c", "FILE_FLAG_OPEN_REPARSE_POINT")) {
            out |= FileAttributes::OPEN_REPARSE;
        }
        if value.take(ecx.eval_windows_u32("c", "FILE_ATTRIBUTE_NORMAL")) {
            out |= FileAttributes::NORMAL;
        }
        value.check_empty("`CreateFileW` dwFlagsAndAttributes")?;

        if out == FileAttributes::ZERO {
            // NORMAL is equivalent to 0. Avoid needing to check both cases by unifying the two.
            out = FileAttributes::NORMAL;
        }
        interp_ok(out)
    }
}

impl<'tcx> EvalContextExt<'tcx> for MiriInterpCx<'tcx> {}
#[allow(non_snake_case)]
pub trait EvalContextExt<'tcx>: MiriInterpCxExt<'tcx> {
    declare_shim! {
        name: CreateFileW,
        sig: extern "system" fn(
            *_,
            u32,
            u32,
            *_,
            u32,
            u32,
            winapi::HANDLE,
        ) -> winapi::HANDLE,
    }
    fn CreateFileW(
        &mut self,
        [
            file_name,            // LPCWSTR
            desired_access,       // DWORD
            share_mode,           // DWORD
            security_attributes,  // LPSECURITY_ATTRIBUTES
            creation_disposition, // DWORD
            flags_and_attributes, // DWORD
            template_file,        // HANDLE
        ]: [&OpTy<'tcx>; 7],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        use CreationDisposition::*;

        let ecx = self.eval_context_mut();
        ecx.assert_target_os(Os::Windows, "CreateFileW");
        ecx.check_no_isolation("`CreateFileW`")?;

        // This function appears to always set the error to 0. This is important for some flag
        // combinations, which may set error code on success.
        ecx.set_last_error(IoError::Raw(Scalar::from_i32(0)))?;

        let file_name = ecx.read_path_from_wide_str(ecx.read_pointer(file_name)?)?;
        let desired_access = ecx.read_scalar(desired_access)?.to_u32()?;
        let share_mode = ecx.read_scalar(share_mode)?.to_u32()?;
        let security_attributes = ecx.read_pointer(security_attributes)?;
        let creation_disposition = ecx.read_scalar(creation_disposition)?.to_u32()?;
        let flags_and_attributes = ecx.read_scalar(flags_and_attributes)?.to_u32()?;
        let template_file = ecx.read_target_usize(template_file)?;

        let generic_read = ecx.eval_windows_u32("c", "GENERIC_READ");
        let generic_write = ecx.eval_windows_u32("c", "GENERIC_WRITE");

        let file_share_delete = ecx.eval_windows_u32("c", "FILE_SHARE_DELETE");
        let file_share_read = ecx.eval_windows_u32("c", "FILE_SHARE_READ");
        let file_share_write = ecx.eval_windows_u32("c", "FILE_SHARE_WRITE");

        let creation_disposition = CreationDisposition::new(creation_disposition, ecx)?;
        let attributes = FileAttributes::new(flags_and_attributes, ecx)?;

        if share_mode != (file_share_delete | file_share_read | file_share_write) {
            throw_unsup_format!("CreateFileW: Unsupported share mode: {share_mode}");
        }
        if !ecx.ptr_is_null(security_attributes)? {
            throw_unsup_format!("CreateFileW: Security attributes are not supported");
        }
        if template_file != 0 {
            throw_unsup_format!("CreateFileW: Template files are not supported");
        }

        // Parse desired_access
        let mut desired_access = Flags(desired_access);
        let desired_read = desired_access.take(generic_read);
        let desired_write = desired_access.take(generic_write);
        desired_access.check_empty("`CreateFileW` dwDesiredAccess")?;

        // Attribute validation.
        if attributes.contains(FileAttributes::OPEN_REPARSE) != (creation_disposition == CreateNew)
        {
            // For CreateNew, the effect of OPEN_REPARSE is to avoid creating a file wherever
            // a dangling symlink points to. That's always how `OpenOptions::create_new` behaves
            // so we cannot even support anything else.
            // But for all other creation dispositions we'd have to do actual work, so reject those.
            throw_unsup_format!(
                "CreateFileW: FILE_FLAG_OPEN_REPARSE_POINT must be set if and only if CREATE_NEW is set"
            );
        }
        if attributes.contains(FileAttributes::BACKUP_SEMANTICS)
            && creation_disposition != OpenExisting
        {
            throw_unsup_format!(
                "CreateFileW: FILE_FLAG_BACKUP_SEMANTICS is only supported with OPEN_EXISTING"
            );
        }
        if attributes.contains(FileAttributes::BACKUP_SEMANTICS) && desired_write {
            throw_unsup_format!(
                "CreateFileW: FILE_FLAG_BACKUP_SEMANTICS is not supported with GENERIC_WRITE"
            );
        }

        // We start a retry loop to deal with the `exists_already` race, see below.
        // We add a retry counter to avoid infinite loops when things go wrong.
        let mut counter = 0u32;
        loop {
            if counter >= 100 {
                panic!(
                    "CreateFileW seems stuck in an infinite retry loop. \
                    If you can reproduce this, please file a bug."
                );
            }
            counter = counter.strict_add(1);

            // Per the documentation:
            // If the specified file exists and is writable, the function truncates the file,
            // the function succeeds, and last-error code is set to ERROR_ALREADY_EXISTS.
            // If the specified file does not exist and is a valid path, a new file is created,
            // the function succeeds, and the last-error code is set to zero.
            // https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew
            //
            // We check whether it exists before trying to open it. This is racy, but there
            // doesn't appear to be an std API that both succeeds whether or not a file already
            // exists and tells us whether it is new. So instead we will open the file in a way
            // that we can verify whether our guess is correct, and retry if it is not.
            let exists_already = file_name.exists();

            // Compute the OpenOptions.
            let mut options = fs::OpenOptions::new();
            options.read(desired_read);
            options.write(desired_write);
            match creation_disposition {
                CreateAlways | OpenAlways => {
                    // These two create the file if it is missing, but also succeed if it
                    // already exists. As explained above we cannot just always set `create_new`
                    // here, so we only do that if we think it is needed.
                    // We later verify our `exists_already` guess: if we expect it to already
                    // exist, we set no flag, thus failing if it doesn't exist. If we expect the
                    // file to not exist, we use `create_new` to fail if it does exist.
                    if !exists_already {
                        options.create_new(true);
                        // Per `create_new` documentation:
                        // The file must be opened with write or append access in order to create a new file.
                        // https://doc.rust-lang.org/std/fs/struct.OpenOptions.html#method.create_new
                        // So we open it for writing anyway, to make creating the file work. Write
                        // accesses will still be rejected because `writable` is not set on the
                        // `FileHandle`.
                        options.write(true);
                    }
                    if creation_disposition == CreateAlways {
                        options.truncate(true);
                    }
                }
                CreateNew => {
                    options.create_new(true);
                    // See above for why we need to also request write access.
                    options.write(true);
                }
                OpenExisting => {
                    if !desired_read && !desired_write {
                        // Windows supports handles with no permissions. These allow things such as
                        // reading metadata, but not file content. This is used by `Path::metadata`.
                        // `std` does not support this. To ensure we behave correctly as often as
                        // possible, we open the file for reading and live with the fact that this
                        // might incorrectly return `PermissionDenied`.
                        // FIXME: We could probably use `OpenOptionsExt`? On a Unix host,
                        // `O_PATH` apparently can open files for metadata use only.
                        options.read(true);
                    }
                }
                TruncateExisting => {
                    options.truncate(true);
                }
            }

            // Let's see what we get when we open this!
            let result = match open_file_or_dir(None, &file_name, &options) {
                Err(err) => {
                    let kind = err.kind();
                    if exists_already && kind == io::ErrorKind::NotFound {
                        // The file disappeared. Retry.
                        continue;
                    }
                    if !exists_already && kind == io::ErrorKind::AlreadyExists {
                        // The file got created by something else. Retry.
                        continue;
                    }

                    if kind == io::ErrorKind::IsADirectory && desired_write {
                        // This can happen on Unix hosts when write permissions are requested.
                        // Windows uses a different error code in that case.
                        ecx.set_last_error(IoError::WindowsError("ERROR_ACCESS_DENIED"))?;
                    } else {
                        ecx.set_last_error(err)?;
                    }
                    Handle::Invalid
                }
                Ok((Either::Right(dir), _file_type)) => {
                    // BACKUP_SEMANTICS is how Windows calls the act of opening a directory handle.
                    if !attributes.contains(FileAttributes::BACKUP_SEMANTICS) {
                        ecx.set_last_error(IoError::WindowsError("ERROR_ACCESS_DENIED"))?;
                        return ecx.write_scalar(Handle::Invalid.to_scalar(ecx), dest);
                    }
                    // We excluded this above.
                    if matches!(creation_disposition, CreateAlways | OpenAlways) {
                        unreachable!()
                    }

                    let Some(fd_num) = ecx.machine.fds.insert_new(DirHandle { dir }) else {
                        throw_unsup_format!("we ran out of FD numbers")
                    };
                    Handle::File(fd_num)
                }
                Ok((Either::Left(file), file_type)) => {
                    // CreateAlways | OpenAlways update the status code even on success.
                    if matches!(creation_disposition, CreateAlways | OpenAlways) && exists_already {
                        ecx.set_last_error(IoError::WindowsError("ERROR_ALREADY_EXISTS"))?;
                    }

                    let Some(fd_num) = ecx.machine.fds.insert_new(FileHandle {
                        file,
                        file_type,
                        writable: desired_write,
                        readable: desired_read,
                        append: false,
                    }) else {
                        throw_unsup_format!("we ran out of FD numbers")
                    };
                    Handle::File(fd_num)
                }
            };
            return ecx.write_scalar(result.to_scalar(ecx), dest);
        }
    }

    declare_shim! {
        name: GetFileInformationByHandle,
        sig: extern "system" fn(
            winapi::HANDLE,
            *winapi::BY_HANDLE_FILE_INFORMATION,
        ) -> winapi::BOOL,
    }
    fn GetFileInformationByHandle(
        &mut self,
        // HANDLE, LPBY_HANDLE_FILE_INFORMATION
        [file, file_information]: [&OpTy<'tcx>; 2],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();
        ecx.assert_target_os(Os::Windows, "GetFileInformationByHandle");
        ecx.check_no_isolation("`GetFileInformationByHandle`")?;

        let file = ecx.read_handle(file, "GetFileInformationByHandle")?;
        let file_information = ecx.deref_pointer(file_information)?;

        let Handle::File(fd_num) = file else { ecx.invalid_handle("GetFileInformationByHandle")? };

        let Some(desc) = ecx.machine.fds.get(fd_num) else {
            ecx.invalid_handle("GetFileInformationByHandle")?
        };

        let metadata = match desc.metadata(ecx.machine.communicate())? {
            Either::Left(Ok(meta)) => meta,
            Either::Left(Err(e)) => {
                ecx.set_last_error(e)?;
                return ecx.write_scalar(ecx.eval_windows("c", "FALSE"), dest);
            }
            Either::Right(_mode) =>
                throw_unsup_format!(
                    "`GetFileInformationByHandle` is not supported on non-file-backed handles"
                ),
        };

        let size = metadata.len();

        let file_type = metadata.file_type();
        let attributes = if file_type.is_dir() {
            ecx.eval_windows_u32("c", "FILE_ATTRIBUTE_DIRECTORY")
        } else if file_type.is_file() {
            // Normal files seem to have the "archive" attribute. There's also
            // `FILE_ATTRIBUTE_NORMAL` but that's for files without any other attribute which,
            // apparently, is not normal.
            ecx.eval_windows_u32("c", "FILE_ATTRIBUTE_ARCHIVE")
        } else {
            ecx.eval_windows_u32("c", "FILE_ATTRIBUTE_DEVICE")
        };

        // Per the Windows documentation:
        // "If the underlying file system does not support the [...] time, this member is zero (0)."
        // https://learn.microsoft.com/en-us/windows/win32/api/fileapi/ns-fileapi-by_handle_file_information
        let created = extract_windows_epoch(ecx, metadata.created())?.unwrap_or((0, 0));
        let accessed = extract_windows_epoch(ecx, metadata.accessed())?.unwrap_or((0, 0));
        let written = extract_windows_epoch(ecx, metadata.modified())?.unwrap_or((0, 0));

        ecx.write_int_fields_named(&[("dwFileAttributes", attributes.into())], &file_information)?;
        write_filetime_field(ecx, &file_information, "ftCreationTime", created)?;
        write_filetime_field(ecx, &file_information, "ftLastAccessTime", accessed)?;
        write_filetime_field(ecx, &file_information, "ftLastWriteTime", written)?;
        ecx.write_int_fields_named(
            &[
                ("dwVolumeSerialNumber", 0),
                ("nFileSizeHigh", (size >> 32).into()),
                ("nFileSizeLow", (size & 0xFFFFFFFF).into()),
                ("nNumberOfLinks", 1),
                ("nFileIndexHigh", 0),
                ("nFileIndexLow", 0),
            ],
            &file_information,
        )?;

        ecx.write_scalar(ecx.eval_windows("c", "TRUE"), dest)
    }

    declare_shim! {
        name: SetFileInformationByHandle,
        sig: extern "system" fn(
            winapi::HANDLE,
            winapi::FILE_INFO_BY_HANDLE_CLASS,
            *_,
            u32,
        ) -> winapi::BOOL
    }
    fn SetFileInformationByHandle(
        &mut self,
        // HANDLE, FILE_INFO_BY_HANDLE_CLASS, LPVOID, DWORD
        [file, class, file_information, buffer_size]: [&OpTy<'tcx>; 4],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();
        ecx.assert_target_os(Os::Windows, "SetFileInformationByHandle");
        ecx.check_no_isolation("`SetFileInformationByHandle`")?;

        let class = ecx.read_scalar(class)?.to_u32()?;
        let buffer_size = ecx.read_scalar(buffer_size)?.to_u32()?;
        let file_information = ecx.read_pointer(file_information)?;
        ecx.check_ptr_access(
            file_information,
            Size::from_bytes(buffer_size),
            CheckInAllocMsg::MemoryAccess,
        )?;

        let file = ecx.read_handle(file, "SetFileInformationByHandle")?;
        let Handle::File(fd_num) = file else { ecx.invalid_handle("SetFileInformationByHandle")? };
        let Some(desc) = ecx.machine.fds.get(fd_num) else {
            ecx.invalid_handle("SetFileInformationByHandle")?
        };
        let file = desc.downcast::<FileHandle>().ok_or_else(|| {
            err_unsup_format!(
                "`SetFileInformationByHandle` is only supported on file-backed file descriptors"
            )
        })?;

        let result = if class == ecx.eval_windows_u32("c", "FileEndOfFileInfo") {
            let place =
                ecx.ptr_to_mplace(file_information, ecx.windows_ty_layout("FILE_END_OF_FILE_INFO"));
            let new_len =
                ecx.read_scalar(&ecx.project_field_named(&place, "EndOfFile")?)?.to_i64()?;
            match file.file.set_len(new_len.try_into().unwrap()) {
                Ok(_) => ecx.eval_windows("c", "TRUE"),
                Err(e) => {
                    ecx.set_last_error(e)?;
                    ecx.eval_windows("c", "FALSE")
                }
            }
        } else if class == ecx.eval_windows_u32("c", "FileAllocationInfo") {
            // On Windows, files are somewhat similar to a `Vec` in that they have a separate
            // "length" (called "EOF position") and "capacity" (called "allocation size").
            // Growing the allocation size is largely a performance hint which we can
            // ignore -- it can also be directly queried, but we currently do not support that.
            // (Linux has something equivalent, `fallocate` with `FALLOC_FL_KEEP_SIZE`, but std does
            // not expose it so we cannot easily use it.)
            // So we only need to do something if this operation shrinks the allocation size
            // so far that it affects the EOF position.
            let place =
                ecx.ptr_to_mplace(file_information, ecx.windows_ty_layout("FILE_ALLOCATION_INFO"));
            let new_alloc_size: u64 = ecx
                .read_scalar(&ecx.project_field_named(&place, "AllocationSize")?)?
                .to_i64()?
                .try_into()
                .unwrap();
            let old_len = match (&file.file).stream_len() {
                Ok(l) => l,
                Err(e) => {
                    ecx.set_last_error(e)?;
                    return ecx.write_scalar(ecx.eval_windows("c", "FALSE"), dest);
                }
            };
            if new_alloc_size < old_len {
                match file.file.set_len(new_alloc_size) {
                    Ok(_) => ecx.eval_windows("c", "TRUE"),
                    Err(e) => {
                        ecx.set_last_error(e)?;
                        ecx.eval_windows("c", "FALSE")
                    }
                }
            } else {
                ecx.eval_windows("c", "TRUE")
            }
        } else {
            throw_unsup_format!(
                "SetFileInformationByHandle: Unsupported `FileInformationClass` value {}",
                class
            )
        };
        ecx.write_scalar(result, dest)
    }

    declare_shim! {
        name: FlushFileBuffers,
        sig: extern "system" fn(winapi::HANDLE) -> winapi::BOOL,
    }
    fn FlushFileBuffers(
        &mut self,
        // HANDLE
        [file]: [&OpTy<'tcx>; 1],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();
        ecx.assert_target_os(Os::Windows, "FlushFileBuffers");

        let file = ecx.read_handle(file, "FlushFileBuffers")?;
        let Handle::File(fd_num) = file else { ecx.invalid_handle("FlushFileBuffers")? };
        let Some(desc) = ecx.machine.fds.get(fd_num) else {
            ecx.invalid_handle("FlushFileBuffers")?
        };
        let file = desc.downcast::<FileHandle>().ok_or_else(|| {
            err_unsup_format!(
                "`FlushFileBuffers` is only supported on file-backed file descriptors"
            )
        })?;

        if !file.writable {
            ecx.set_last_error(IoError::WindowsError("ERROR_ACCESS_DENIED"))?;
            return ecx.write_scalar(ecx.eval_windows("c", "FALSE"), dest);
        }

        let result = match file.file.sync_all() {
            Ok(_) => ecx.eval_windows("c", "TRUE"),
            Err(e) => {
                ecx.set_last_error(e)?;
                ecx.eval_windows("c", "FALSE")
            }
        };
        ecx.write_scalar(result, dest)
    }

    declare_shim! {
        name: MoveFileExW,
        sig: extern "system" fn(*_, *_, u32) -> winapi::BOOL,
    }
    fn MoveFileExW(
        &mut self,
        [existing_name, new_name, flags]: [&OpTy<'tcx>; 3],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let existing_name = ecx.read_path_from_wide_str(ecx.read_pointer(existing_name)?)?;
        let new_name = ecx.read_path_from_wide_str(ecx.read_pointer(new_name)?)?;

        let flags = ecx.read_scalar(flags)?.to_u32()?;

        // Flag to indicate whether we should replace an existing file.
        // https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-movefileexw
        let movefile_replace_existing = ecx.eval_windows_u32("c", "MOVEFILE_REPLACE_EXISTING");

        if flags != movefile_replace_existing {
            throw_unsup_format!("MoveFileExW: Unsupported `dwFlags` value {}", flags);
        }

        let result = match fs::rename(existing_name, new_name) {
            Ok(_) => ecx.eval_windows("c", "TRUE"),
            Err(e) => {
                ecx.set_last_error(e)?;
                ecx.eval_windows("c", "FALSE")
            }
        };
        ecx.write_scalar(result, dest)
    }

    declare_shim! {
        name: DeleteFileW,
        sig: extern "system" fn(*_) -> winapi::BOOL,
    }
    fn DeleteFileW(
        &mut self,
        // LPCWSTR
        [file_name]: [&OpTy<'tcx>; 1],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();
        ecx.assert_target_os(Os::Windows, "DeleteFileW");
        ecx.check_no_isolation("`DeleteFileW`")?;

        let file_name = ecx.read_path_from_wide_str(ecx.read_pointer(file_name)?)?;
        let result = match fs::remove_file(file_name) {
            Ok(_) => ecx.eval_windows("c", "TRUE"),
            Err(e) => {
                ecx.set_last_error(e)?;
                ecx.eval_windows("c", "FALSE")
            }
        };
        ecx.write_scalar(result, dest)
    }

    declare_shim! {
        name: NtWriteFile,
        sig: extern "system" fn(
            winapi::HANDLE,
            winapi::HANDLE,
            *_,
            *_,
            *winapi::IO_STATUS_BLOCK,
            *_,
            u32,
            *_,
            *_,
        ) -> i32
    }
    fn NtWriteFile(
        &mut self,
        [
            handle,          // HANDLE
            event,           // HANDLE
            apc_routine,     // PIO_APC_ROUTINE
            apc_ctx,         // PVOID
            io_status_block, // PIO_STATUS_BLOCK
            buf,             // PVOID
            n,               // ULONG
            byte_offset,     // PLARGE_INTEGER
            key,             // PULONG
        ]: [&OpTy<'tcx>; 9],
        dest: &MPlaceTy<'tcx>, // return type: NTSTATUS
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let handle = ecx.read_handle(handle, "NtWriteFile")?;
        let event = ecx.read_handle(event, "NtWriteFile")?;
        let apc_routine = ecx.read_pointer(apc_routine)?;
        let apc_ctx = ecx.read_pointer(apc_ctx)?;
        let buf = ecx.read_pointer(buf)?;
        let count = ecx.read_scalar(n)?.to_u32()?;
        let byte_offset = ecx.read_target_usize(byte_offset)?; // is actually a pointer, but we only support null
        let key = ecx.read_pointer(key)?;
        let io_status_block = ecx.deref_pointer(io_status_block)?;

        if event != Handle::Null {
            throw_unsup_format!(
                "`NtWriteFile` `Event` parameter is non-null, which is unsupported"
            );
        }

        if !ecx.ptr_is_null(apc_routine)? {
            throw_unsup_format!(
                "`NtWriteFile` `ApcRoutine` parameter is non-null, which is unsupported"
            );
        }

        if !ecx.ptr_is_null(apc_ctx)? {
            throw_unsup_format!(
                "`NtWriteFile` `ApcContext` parameter is non-null, which is unsupported"
            );
        }

        if byte_offset != 0 {
            throw_unsup_format!(
                "`NtWriteFile` `ByteOffset` parameter is non-null, which is unsupported"
            );
        }

        if !ecx.ptr_is_null(key)? {
            throw_unsup_format!("`NtWriteFile` `Key` parameter is non-null, which is unsupported");
        }

        let Handle::File(fd) = handle else { ecx.invalid_handle("NtWriteFile")? };

        let Some(desc) = ecx.machine.fds.get(fd) else { ecx.invalid_handle("NtWriteFile")? };

        // Windows writes the output code to IO_STATUS_BLOCK.Status, and number of bytes written
        // to IO_STATUS_BLOCK.Information.
        // The status block value and the returned value don't need to match - but
        // for the cases implemented by miri so far, we can choose to decide that they do.
        let io_status = {
            let anon = ecx.project_field_named(&io_status_block, "Anonymous")?;
            ecx.project_field_named(&anon, "Status")?
        };
        let io_status_info = ecx.project_field_named(&io_status_block, "Information")?;

        // It seems like short writes are not a thing on Windows, so we don't truncate `count` here.
        // FIXME: if we are on a Unix host, short host writes are still visible to the program!

        let finish = {
            let io_status = io_status.clone();
            let io_status_info = io_status_info.clone();
            let dest = dest.clone();
            callback!(
                @capture<'tcx> {
                    count: u32,
                    io_status: MPlaceTy<'tcx>,
                    io_status_info: MPlaceTy<'tcx>,
                    dest: MPlaceTy<'tcx>,
                }
                |ecx, result: Result<u64, IoError>| {
                    match result {
                        Ok(read_size) => {
                            assert!(read_size <= count.into());
                            // This must fit since `count` fits.
                            ecx.write_int(read_size, &io_status_info)?;
                            ecx.write_int(0, &io_status)?;
                            ecx.write_int(0, &dest)
                        }
                        Err(e) => {
                            // Native testing indicates that `io_status_block` is not written here.
                            let status = e.into_ntstatus();
                            ecx.write_int(status, &dest)
                        }
                }}
            )
        };
        desc.write(ecx.machine.communicate(), buf, count.into(), ecx, finish)?;

        // Return status is written to `dest` and `io_status_block` on callback completion.
        interp_ok(())
    }

    declare_shim! {
        name: NtReadFile,
        sig: extern "system" fn(
            winapi::HANDLE,
            winapi::HANDLE,
            *_,
            *_,
            *winapi::IO_STATUS_BLOCK,
            *_,
            u32,
            *_,
            *_,
        ) -> i32
    }
    fn NtReadFile(
        &mut self,
        [
            handle,          // HANDLE
            event,           // HANDLE
            apc_routine,     // PIO_APC_ROUTINE
            apc_ctx,         // PVOID
            io_status_block, // PIO_STATUS_BLOCK
            buf,             // PVOID
            n,               // ULONG
            byte_offset,     // PLARGE_INTEGER
            key,             // PULONG
        ]: [&OpTy<'tcx>; 9],
        dest: &MPlaceTy<'tcx>, // return type: NTSTATUS
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let handle = ecx.read_handle(handle, "NtReadFile")?;
        let event = ecx.read_handle(event, "NtReadFile")?;
        let apc_routine = ecx.read_pointer(apc_routine)?;
        let apc_ctx = ecx.read_pointer(apc_ctx)?;
        let buf = ecx.read_pointer(buf)?;
        let count = ecx.read_scalar(n)?.to_u32()?;
        let byte_offset = ecx.read_target_usize(byte_offset)?; // is actually a pointer, but we only support null
        let key = ecx.read_pointer(key)?;
        let io_status_block = ecx.deref_pointer(io_status_block)?;

        if event != Handle::Null {
            throw_unsup_format!("`NtReadFile` `Event` parameter is non-null, which is unsupported");
        }

        if !ecx.ptr_is_null(apc_routine)? {
            throw_unsup_format!(
                "`NtReadFile` `ApcRoutine` parameter is non-null, which is unsupported"
            );
        }

        if !ecx.ptr_is_null(apc_ctx)? {
            throw_unsup_format!(
                "`NtReadFile` `ApcContext` parameter is non-null, which is unsupported"
            );
        }

        if byte_offset != 0 {
            throw_unsup_format!(
                "`NtReadFile` `ByteOffset` parameter is non-null, which is unsupported"
            );
        }

        if !ecx.ptr_is_null(key)? {
            throw_unsup_format!("`NtReadFile` `Key` parameter is non-null, which is unsupported");
        }

        // See NtWriteFile above for commentary on this
        let io_status = {
            let anon = ecx.project_field_named(&io_status_block, "Anonymous")?;
            ecx.project_field_named(&anon, "Status")?
        };
        let io_status_info = ecx.project_field_named(&io_status_block, "Information")?;

        let Handle::File(fd) = handle else { ecx.invalid_handle("NtWriteFile")? };

        let Some(desc) = ecx.machine.fds.get(fd) else { ecx.invalid_handle("NtReadFile")? };

        // It seems like short reads are not a thing on Windows, so we don't truncate `count` here.
        // FIXME: if we are on a Unix host, short host reads are still visible to the program!

        let finish = {
            let io_status = io_status.clone();
            let io_status_info = io_status_info.clone();
            let dest = dest.clone();
            callback!(
                @capture<'tcx> {
                    count: u32,
                    io_status: MPlaceTy<'tcx>,
                    io_status_info: MPlaceTy<'tcx>,
                    dest: MPlaceTy<'tcx>,
                }
                |ecx, result: Result<u64, IoError>| {
                    match result {
                        Ok(read_size) => {
                            assert!(read_size <= count.into());
                            // This must fit since `count` fits.
                            ecx.write_int(read_size, &io_status_info)?;
                            ecx.write_int(0, &io_status)?;
                            ecx.write_int(0, &dest)
                        }
                        Err(e) => {
                            // Native testing indicates that `io_status_block` is not written here.
                            let status = e.into_ntstatus();
                            ecx.write_int(status, &dest)
                        }
                }}
            )
        };
        // See NtWriteFile for commentary on this
        desc.read(ecx.machine.communicate(), buf, count.into(), ecx, finish)
    }

    declare_shim! {
        name: SetFilePointerEx,
        // i64 is actually a LARGE_INTEGER union of {u32, i32} and {i64}
        sig: extern "system" fn(winapi::HANDLE, i64, *i64, u32) -> winapi::BOOL,
    }
    fn SetFilePointerEx(
        &mut self,
        // HANDLE, LARGE_INTEGER, PLARGE_INTEGER, DWORD
        [file, dist_to_move, new_fp, move_method]: [&OpTy<'tcx>; 4],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let file = ecx.read_handle(file, "SetFilePointerEx")?;
        let dist_to_move = ecx.read_scalar(dist_to_move)?.to_i64()?;
        let new_fp_ptr = ecx.read_pointer(new_fp)?;
        let move_method = ecx.read_scalar(move_method)?.to_u32()?;

        let Handle::File(fd) = file else { ecx.invalid_handle("SetFilePointerEx")? };

        let Some(desc) = ecx.machine.fds.get(fd) else {
            throw_unsup_format!("`SetFilePointerEx` is only supported on file backed handles");
        };

        let file_begin = ecx.eval_windows_u32("c", "FILE_BEGIN");
        let file_current = ecx.eval_windows_u32("c", "FILE_CURRENT");
        let file_end = ecx.eval_windows_u32("c", "FILE_END");

        let seek = if move_method == file_begin {
            SeekFrom::Start(dist_to_move.try_into().unwrap())
        } else if move_method == file_current {
            SeekFrom::Current(dist_to_move)
        } else if move_method == file_end {
            SeekFrom::End(dist_to_move)
        } else {
            throw_unsup_format!("Invalid move method: {move_method}")
        };

        let result = match desc.seek(ecx.machine.communicate(), seek)? {
            Ok(n) => {
                if !ecx.ptr_is_null(new_fp_ptr)? {
                    ecx.write_int(n, &ecx.deref_pointer(new_fp)?)?;
                }
                ecx.eval_windows("c", "TRUE")
            }
            Err(e) => {
                ecx.set_last_error(e)?;
                ecx.eval_windows("c", "FALSE")
            }
        };
        ecx.write_scalar(result, dest)
    }

    // FIXME: This does not have a direct test (#3179).
    declare_shim! {
        name: GetFullPathNameW,
        sig: extern "system" fn(*_, u32, *_, *_) -> u32,
    }
    fn GetFullPathNameW(
        &mut self,
        // LPCWSTR, DWORD, LPWSTR, LPWSTR
        [filename, size, buffer, filepart]: [&OpTy<'tcx>; 4],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        ecx.check_no_isolation("`GetFullPathNameW`")?;

        let filename = ecx.read_pointer(filename)?;
        let size = ecx.read_scalar(size)?.to_u32()?;
        let buffer = ecx.read_pointer(buffer)?;
        let filepart = ecx.read_pointer(filepart)?;

        if !ecx.ptr_is_null(filepart)? {
            throw_unsup_format!("GetFullPathNameW: non-null `lpFilePart` is not supported");
        }

        let filename = ecx.read_path_from_wide_str(filename)?;
        let result = match win_get_full_path_name(&filename)? {
            Err(err) => {
                ecx.set_last_error(err)?;
                0 // return zero upon failure
            }
            Ok(abs_filename) => {
                helpers::windows_check_buffer_size(ecx.write_path_to_wide_str(
                    &abs_filename,
                    buffer,
                    size.into(),
                )?)
                // This can in fact return 0. It is up to the caller to set last_error to 0
                // beforehand and check it afterwards to exclude that case.
            }
        };
        ecx.write_int(result, dest)
    }
}

/// Windows FILETIME is measured in 100-nanosecs since 1601
fn extract_windows_epoch<'tcx>(
    ecx: &MiriInterpCx<'tcx>,
    time: io::Result<SystemTime>,
) -> InterpResult<'tcx, Option<(u32, u32)>> {
    match time.ok() {
        Some(time) => {
            let duration = ecx.system_time_since_windows_epoch(&time)?;
            let duration_ticks = ecx.windows_ticks_for(duration)?;
            #[expect(clippy::as_conversions)]
            interp_ok(Some((duration_ticks as u32, (duration_ticks >> 32) as u32)))
        }
        None => interp_ok(None),
    }
}

fn write_filetime_field<'tcx>(
    cx: &mut MiriInterpCx<'tcx>,
    val: &MPlaceTy<'tcx>,
    name: &str,
    (low, high): (u32, u32),
) -> InterpResult<'tcx> {
    cx.write_int_fields_named(
        &[("dwLowDateTime", low.into()), ("dwHighDateTime", high.into())],
        &cx.project_field_named(val, name)?,
    )
}
