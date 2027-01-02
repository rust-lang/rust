//! Tidy check to prevent unused `auxiliary/*` files.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::BufReader;
use std::io::prelude::*;
use std::path::{Path, PathBuf};

use crate::diagnostics::{CheckId, RunningCheck, TidyCtx};
use crate::walk::walk_dir;

const IGNORE_FILES: &[&str] = &[
    // Included with macros.
    "tests/ui/macros/auxiliary/macro-include-items-item.rs",
    "tests/ui/macros/auxiliary/macro-include-items-expr.rs",
    // Included with `mod`.
    "tests/ui/imports/import-crate-with-invalid-spans/auxiliary/crate_with_invalid_spans_macros.rs",
    "tests/ui/modules/auxiliary/two_macros_2.rs",
    "tests/incremental/stable_hash_span/auxiliary/sub1.rs",
    "tests/incremental/stable_hash_span/auxiliary/sub2.rs",
    "tests/incremental/stable_hash_span/auxiliary/mod.rs",
    "tests/incremental/remove_source_file/auxiliary/mod.rs",
    // Included with `#[path = "..."]`.
    "tests/incremental/issue-49595/auxiliary/lit_a.rs",
    "tests/incremental/issue-49595/auxiliary/lit_b.rs",
    "tests/ui/conditional-compilation/auxiliary/namespaced_enums.rs",
    // Not used with a FIXME comment.
    "tests/ui/consts/auxiliary/closure-in-foreign-crate.rs",
    // Used in the compilation arguments.
    "tests/ui-fulldeps/auxiliary/obtain-borrowck-input.rs",
];

fn unwanted_test_dirs(path: &Path) -> bool {
    let skip = ["tests/auxiliary", "tests/build-std", "tests/run-make", "tests/run-make-cargo"];
    skip.iter().any(|p| path.ends_with(p))
}

fn file_uses_aux(test_path: &Path, aux_path: &str) -> bool {
    test_aux_build_paths(test_path)
        .is_some_and(|paths| paths.iter().any(|aux_build_path| aux_build_path == aux_path))
}

fn strip_aux_prefix(s: &str) -> Option<&str> {
    let mut s = s.strip_prefix("//@")?.trim();
    if s.starts_with('[') {
        s = s.split_once(']')?.1.trim();
    }
    s = s
        .strip_prefix("aux-build")
        .or_else(|| s.strip_prefix("aux-crate"))
        .or_else(|| s.strip_prefix("aux-lint"))
        .or_else(|| s.strip_prefix("aux-bin"))
        .or_else(|| s.strip_prefix("proc-macro"))
        .or_else(|| s.strip_prefix("aux-codegen-backend"))?;
    // We assume there is never a `:` inside the auxiliary files path.
    s = s.trim().rsplit_once(":")?.1;
    if let Some((_, path)) = s.split_once('=') {
        s = path;
    }
    Some(s.trim())
}

fn between_quotes(part: &str, aux_build_paths: &mut Vec<String>, is_in_auxiliary: bool) {
    if let Some(part) = part.split('"').nth(1)
        && let Some(path) = part.split('"').next()
    {
        if let Some((_, path)) = path.split_once("auxiliary/") {
            aux_build_paths.push(path.to_string());
        } else if is_in_auxiliary {
            // If we're in a `auxiliary` folder, since it's at the same level, there won't
            // be an `auxiliary/` part.
            aux_build_paths.push(path.to_string());
        }
    }
}

fn add_aux_for_include(
    line: &str,
    aux_build_paths: &mut Vec<String>,
    macro_name: &str,
    is_in_auxiliary: bool,
) {
    if let Some((_, line)) = line.split_once(macro_name)
        && let Some(line) = line.split(")").next()
    {
        between_quotes(line, aux_build_paths, is_in_auxiliary);
    }
}

fn check_include_macros(line: &str, aux_build_paths: &mut Vec<String>, is_in_auxiliary: bool) {
    for macro_name in ["include!(", "include_bytes!(", "include_str!("] {
        add_aux_for_include(line, aux_build_paths, macro_name, is_in_auxiliary);
    }
}

fn test_aux_build_paths(test_path: &Path) -> Option<Vec<String>> {
    let Ok(file) = File::open(test_path) else { return None };
    let mut reader = BufReader::new(file);
    let mut buffer = String::new();
    let mut aux_build_paths = Vec::new();
    let is_in_auxiliary = test_path.parent().unwrap().file_name().is_some_and(|f| f == "auxiliary");

    while reader.read_line(&mut buffer).is_ok_and(|read| read != 0) {
        let line = buffer.trim();
        if let Some(path) = strip_aux_prefix(line) {
            aux_build_paths.push(path.trim().to_string());
        } else if line.contains("#[path") {
            if let Some(line) = line.split("#[path").nth(1) {
                between_quotes(line, &mut aux_build_paths, is_in_auxiliary);
            }
        } else {
            check_include_macros(line, &mut aux_build_paths, is_in_auxiliary);
        }
        buffer.clear();
    }
    Some(aux_build_paths)
}

fn check_aux_in_all_folder_tests(
    test_dir: &Path,
    entries: &mut HashSet<String>,
    check: &mut RunningCheck,
    is_in_auxiliary: bool,
) {
    let Ok(folder) = std::fs::read_dir(test_dir) else { return };
    for entry in folder.flatten() {
        if entries.is_empty() {
            return;
        }
        if entry.file_type().is_ok_and(|typ| typ.is_dir()) {
            // `auxiliary` files can include files from the same folder. But we go down only once.
            if entry.file_name() == "auxiliary" && !is_in_auxiliary {
                check_aux_in_all_folder_tests(&test_dir.join("auxiliary"), entries, check, true);
            }
            continue;
        }
        let entry_path = entry.path();
        if entry_path.extension().is_some_and(|ext| ext == "rs")
            && let Some(paths) = test_aux_build_paths(&entry_path)
        {
            for aux_build_path in paths {
                entries.remove(&aux_build_path);
            }
        }
    }
}

fn should_be_ignored(path: &str) -> bool {
    let path = Path::new(path);
    IGNORE_FILES.iter().any(|p| Path::new(p) == path)
}

pub fn check(test_dir: &Path, tidy_ctx: TidyCtx) {
    let mut check = tidy_ctx.start_check(CheckId::new("unused_auxiliary").path(test_dir));
    let mut not_found_aux_files_use: BTreeMap<PathBuf, HashSet<String>> = BTreeMap::new();

    let test_dir_prefix = test_dir.parent().unwrap();
    // First we collect all `tests/*/auxiliary/*.rs` files.
    walk_dir(test_dir, |path| unwanted_test_dirs(path), &mut |dir| {
        if dir.file_name() != "auxiliary" {
            return;
        }
        let dir = dir.path();
        let parent = dir.parent().unwrap().to_path_buf();
        let dir_without_prefix = dir.strip_prefix(&test_dir_prefix).unwrap();

        let Ok(dir) = std::fs::read_dir(&dir) else { return };
        for entry in dir.flatten() {
            if !entry.file_type().is_ok_and(|ty| ty.is_file()) {
                continue;
            }
            let file_name = entry.file_name().into_string().unwrap();
            if file_name.ends_with(".rs")
                && !should_be_ignored(&dir_without_prefix.join(&file_name).to_str().unwrap())
                // Now we check if the equivalent file in the upper folder uses it.
                && !file_uses_aux(&parent.join(&file_name), &file_name)
            {
                not_found_aux_files_use.entry(parent.clone()).or_default().insert(file_name);
            }
        }
    });

    for (test_dir, entries) in &mut not_found_aux_files_use {
        check_aux_in_all_folder_tests(test_dir, entries, &mut check, false);
    }
    for (test_dir, entries) in not_found_aux_files_use {
        let test_dir = test_dir.strip_prefix(&test_dir_prefix).unwrap();
        for entry in entries {
            check.error(&format!(
                "unused auxiliary file `{}`. If the file is actually used, add it into the \
                 `IGNORE_FILES` in {}",
                test_dir.join("auxiliary").join(entry).display(),
                file!(),
            ));
        }
    }

    // And finally we check that the `IGNORE_FILES` constant is up-to-date.
    for path in IGNORE_FILES {
        if !matches!(std::fs::exists(test_dir_prefix.join(path)), Ok(true)) {
            check.error(&format!(
                "`{path}` doesn't exist anymore and needs to be removed from the `IGNORE_FILES` \
                 constant",
            ));
        }
    }
}
