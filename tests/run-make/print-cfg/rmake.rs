//! This checks the output of `--print=cfg`
//!
//! Specifically it checks that output is correctly formatted
//! (i.e. no duplicated cfgs, values are between "", names are not).
//!
//! It also checks that some targets have the correct set cfgs.

// ignore-tidy-linelength
//@ needs-llvm-components: arm x86 webassembly
// Note: without the needs-llvm-components it will fail on LLVM built without the required
// components listed above.
//@ ignore-backends: gcc

use std::collections::HashSet;
use std::iter::FromIterator;
use std::path::PathBuf;

use run_make_support::{llvm_components_contain, rfs, rustc};

struct PrintCfg {
    target: &'static str,
    args: &'static [&'static str],
    includes: &'static [&'static str],
    disallow: &'static [&'static str],
}

fn main() {
    check(PrintCfg {
        target: "x86_64-pc-windows-gnu",
        args: &[],
        includes: &["windows", "target_arch=\"x86_64\""],
        disallow: &["unix"],
    });
    check(PrintCfg {
        target: "i686-pc-windows-msvc",
        args: &[],
        includes: &["windows", "target_env=\"msvc\""],
        disallow: &["unix"],
    });
    check(PrintCfg {
        target: "i686-apple-darwin",
        args: &[],
        includes: &["unix", "target_os=\"macos\"", "target_vendor=\"apple\""],
        disallow: &["windows"],
    });
    check(PrintCfg {
        target: "i686-unknown-linux-gnu",
        args: &[],
        includes: &["unix", "target_env=\"gnu\""],
        disallow: &["windows"],
    });
    check(PrintCfg {
        target: "arm-unknown-linux-gnueabihf",
        args: &[],
        includes: &["unix", "target_abi=\"eabihf\""],
        disallow: &["windows"],
    });
    // Regression test for #90834: Android must not have `target_env="gnu"`.
    check(PrintCfg {
        target: "i686-linux-android",
        args: &[],
        includes: &["unix", "target_os=\"android\""],
        disallow: &["windows", "target_env=\"gnu\""],
    });
    check(PrintCfg {
        target: "wasm32-unknown-unknown",
        args: &[],
        includes: &[],
        disallow: &["target_has_threads"],
    });
    check(PrintCfg {
        target: "wasm32-unknown-unknown",
        args: &["-Ctarget-feature=+atomics"],
        includes: &["target_has_threads"],
        disallow: &[],
    });
    // AVR is experimental, so don't assume it's supported.
    if llvm_components_contain("avr") {
        check(PrintCfg {
            target: "avr-none",
            args: &[],
            includes: &[
                "target_feature=\"addsubiw\"",
                "target_feature=\"ijmpcall\"",
                "target_feature=\"lpm\"",
                "target_c_int=\"i16\"",
                "target_c_long=\"i32\"",
                "target_c_double=\"f32\"",
                "target_c_longdouble=\"f32\"",
            ],
            disallow: &[],
        });
    }
}

fn check(PrintCfg { target, args, includes, disallow }: PrintCfg) {
    fn check_(output: &str, includes: &[&str], disallow: &[&str]) {
        let mut found = HashSet::<String>::new();
        let mut recorded = HashSet::<String>::new();

        for l in output.lines() {
            assert!(l == l.trim());
            if let Some((left, right)) = l.split_once('=') {
                assert!(right.starts_with("\""));
                assert!(right.ends_with("\""));
                assert!(!left.contains("\""));
            } else {
                assert!(!l.contains("\""));
            }

            assert!(recorded.insert(l.to_string()), "duplicated: {}", &l);
            assert!(!disallow.contains(&l), "found disallowed: {}", &l);
            if includes.contains(&l) {
                assert!(found.insert(l.to_string()), "duplicated (includes): {}", &l);
            }
        }

        let should_found = HashSet::<String>::from_iter(includes.iter().map(|s| s.to_string()));
        let diff: Vec<_> = should_found.difference(&found).collect();

        assert!(
            diff.is_empty(),
            "expected: {:?}, found: {:?} (~ {:?})",
            &should_found,
            &found,
            &diff
        );
    }

    // --print=cfg
    {
        let output = rustc().target(target).args(args).print("cfg").run();
        let stdout = output.stdout_utf8();

        check_(&stdout, includes, disallow);
    }

    // --print=cfg=PATH
    {
        let tmp_path = PathBuf::from(format!("{target}.cfg"));

        rustc().target(target).args(args).print(&format!("cfg={}", tmp_path.display())).run();

        let output = rfs::read_to_string(&tmp_path);

        check_(&output, includes, disallow);
    }
}
