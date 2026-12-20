use crate::command::Command;
use crate::path_helpers::library_vendor_dir;
use crate::util::set_host_compiler_dylib_path;

/// Configures the command to resolve crates.io dependencies from the vendored library
/// sources, if the sources are vendored.
///
/// Tests that build `std` from a directory outside of the source tree cannot rely on
/// cargo's configuration discovery, which is based on the current working directory,
/// to find the repository's vendored source replacement, and would otherwise resolve
/// the registry dependencies of `std` from crates.io, requiring network access.
pub fn use_vendored_sources(cmd: &mut Command) {
    if let Some(vendor) = library_vendor_dir() {
        cmd.arg("--config")
            .arg("source.crates-io.replace-with='vendored-sources'")
            .arg("--config")
            .arg(format!("source.vendored-sources.directory='{}'", vendor.display()));
    }
}

/// Returns a command that can be used to invoke in-tree cargo. The cargo is provided by compiletest
/// through the `CARGO` env var, and is **only** available for the `run-make-cargo` test suite.
pub fn cargo() -> Command {
    let cargo_path = std::env::var("CARGO").unwrap_or_else(|e| {
        panic!(
            "in-tree `cargo` should be available for `run-make-cargo` test suite, but not \
            `run-make` test suite: {e}"
        )
    });

    let mut cmd = Command::new(cargo_path);
    set_host_compiler_dylib_path(&mut cmd);
    cmd
}
