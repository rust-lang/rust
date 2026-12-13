//! Regression test for <https://github.com/rust-lang/rust/issues/167403>.
//!
//! When `rustc` is invoked through a symlink in `argv[0]`, `from_env_args_next` checks whether a
//! `rustlib` directory exists under the suspected sysroot (the symlink's grandparent directory)
//! before falling back to locating the sysroot from `rustc_driver`.
//!
//! Previously, it checked the relative `rustlib` path against the current working directory instead
//! of joining it onto the suspected sysroot, causing two bugs:
//!
//! 1. Invoking a symlink to `rustc` (with no adjacent `rustlib`) from inside a real sysroot
//!    mistakenly selected the symlink's grandparent directory as the sysroot.
//! 2. Invoking a symlink to `rustc` that *does* have an adjacent `rustlib` (e.g. a CAS-style
//!    symlinked sysroot) from outside a sysroot failed to detect that sysroot.

//@ ignore-cross-compile
//@ needs-symlink

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use run_make_support::{CompletedProcess, bare_rustc, cmd, cwd, env_var, rfs, rustc_path};

fn run_rustc_at<I, S>(bin: &Path, dir: &Path, args: I) -> CompletedProcess
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let ld_lib_path_envvar = env_var("LD_LIB_PATH_ENVVAR");
    let mut command = cmd(bin);
    let mut paths = vec![cwd(), PathBuf::from(env_var("HOST_RUSTC_DYLIB_PATH"))];
    paths.extend(std::env::split_paths(&env_var(&ld_lib_path_envvar)));
    command.env(&ld_lib_path_envvar, std::env::join_paths(paths).unwrap());
    command.current_dir(dir);
    for arg in args {
        command.arg(arg);
    }
    command.run()
}

fn main() {
    let real_rustc = PathBuf::from(rustc_path());
    let rustc_name = real_rustc.file_name().unwrap();

    let real_sysroot = PathBuf::from(bare_rustc().print("sysroot").run().stdout_utf8().trim());
    let real_target_libdir =
        PathBuf::from(bare_rustc().print("target-libdir").run().stdout_utf8().trim());

    // Derive the relative `rustlib` directory (e.g. `lib/rustlib` or `lib64/rustlib`) from the
    // actual sysroot so this works regardless of `CFG_LIBDIR_RELATIVE`.
    let mut rel_rustlib = real_target_libdir
        .strip_prefix(&real_sysroot)
        .expect("target-libdir should be inside sysroot")
        .to_path_buf();
    // Pop `<target>/lib`.
    assert!(rel_rustlib.pop());
    assert!(rel_rustlib.pop());

    // 1. A symlink to `rustc` with no `rustlib` next to it must resolve to the real sysroot even
    // when invoked with CWD inside the real sysroot (which contains `lib/rustlib`).
    let no_rustlib_root = cwd().join("no_rustlib");
    let no_rustlib_bin = no_rustlib_root.join("bin");
    rfs::create_dir_all(&no_rustlib_bin);
    let no_rustlib_rustc = no_rustlib_bin.join(rustc_name);
    rfs::symlink_file(&real_rustc, &no_rustlib_rustc);

    let sysroot_from_cwd =
        run_rustc_at(&no_rustlib_rustc, &cwd(), ["--print", "sysroot"]).stdout_utf8();
    assert_eq!(Path::new(sysroot_from_cwd.trim()), real_sysroot);

    let sysroot_from_real_sysroot =
        run_rustc_at(&no_rustlib_rustc, &real_sysroot, ["--print", "sysroot"]).stdout_utf8();
    assert_eq!(Path::new(sysroot_from_real_sysroot.trim()), real_sysroot);

    // Compiling a crate that uses `std` from inside the real sysroot must also succeed.
    let main_rs = cwd().join("main.rs");
    rfs::write(&main_rs, "fn main() {}\n");
    run_rustc_at(
        &no_rustlib_rustc,
        &real_sysroot,
        [
            main_rs.as_os_str(),
            OsStr::new("--emit=metadata"),
            OsStr::new("--out-dir"),
            cwd().as_os_str(),
        ],
    );

    // 2. A symlink to `rustc` that *does* have a `rustlib` directory under its grandparent must
    // select that grandparent as the sysroot even when invoked from a CWD without `rustlib`.
    let cas_root = cwd().join("cas_sysroot");
    let cas_bin = cas_root.join("bin");
    rfs::create_dir_all(&cas_bin);
    rfs::create_dir_all(cas_root.join(&rel_rustlib));
    let cas_rustc = cas_bin.join(rustc_name);
    rfs::symlink_file(&real_rustc, &cas_rustc);

    let cas_sysroot = run_rustc_at(&cas_rustc, &cwd(), ["--print", "sysroot"]).stdout_utf8();
    assert_eq!(Path::new(cas_sysroot.trim()), cas_root);
}
