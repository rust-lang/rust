//! Tidy check for codegen backend TODO policy.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use crate::diagnostics::{CheckId, TidyCtx};
use crate::walk::walk_many;

const CODEGEN_REPO_PATHS: &[&str] = &["rustc_codegen_cranelift", "rustc_codegen_gcc"];

fn has_supported_extension(path: &Path) -> bool {
    const EXTENSIONS: &[&str] =
        &["rs", "py", "js", "sh", "c", "cpp", "h", "md", "css", "ftl", "toml", "yml", "yaml"];
    path.extension().is_some_and(|ext| EXTENSIONS.iter().any(|e| ext == OsStr::new(e)))
}

pub fn check(path: &Path, tidy_ctx: TidyCtx) {
    let check = tidy_ctx.start_check(CheckId::new("codegen").path(path));

    fn skip(path: &Path, is_dir: bool) -> bool {
        if path.file_name().is_some_and(|name| name.to_string_lossy().starts_with(".#")) {
            // Editor temp file.
            return true;
        }

        if is_dir {
            return false;
        }

        // Scan only selected text file types.
        !has_supported_extension(path)
    }

    let paths: Vec<PathBuf> = CODEGEN_REPO_PATHS.iter().map(|p| path.join(p)).collect();
    let paths: Vec<&Path> = paths.iter().map(|p| p.as_path()).collect();

    walk_many(&paths, skip, &mut |entry, contents| {
        let file = entry.path();

        for (i, line) in contents.split('\n').enumerate() {
            // TODO policy for codegen-only trees.
            if line.contains("TODO") {
                check.error(format!(
                    "{}:{}: TODO is used for tasks that should be done before merging a PR; \
                     if you want to leave a message in the codebase use FIXME",
                    file.display(),
                    i + 1
                ));
            }
        }
    });
}
