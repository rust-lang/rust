//@ ignore-cross-compile
//@ needs-crate-type: rlib

use std::path::PathBuf;

use run_make_support::{Rustc, rfs, rustc, shallow_find_directories};

const NO_SESSION: &str = "there is no previous session to compare with";
const LOADED: &str = "expected the previous session to be discarded, but it was loaded";
const NOT_ENCODED: &str = "this session did not encode metadata";
const DISCARDED: &str = "expected the previous session to be loaded, but it was discarded";

#[derive(Clone, Copy, Debug)]
enum Cause {
    ChangedFlags,
    Damaged(&'static str, Damage),
}

#[derive(Clone, Copy, Debug)]
enum Damage {
    Deleted,
    Truncated,
    OverwrittenHeader,
}

fn main() {
    for cfg in ["expect_reused", "expect_changed", "expect_discarded"] {
        compile("no-session").cfg(cfg).run_fail().assert_stderr_contains(NO_SESSION);
    }

    compile("loaded").run();
    compile("loaded").cfg("expect_discarded").run_fail().assert_stderr_contains(LOADED);

    compile("loaded")
        .cfg("expect_reused")
        .emit("dep-info")
        .run_fail()
        .assert_stderr_contains(NOT_ENCODED);

    compile("loaded")
        .cfg("expect_discarded")
        .env("RUSTC_FORCE_RUSTC_VERSION", "another version")
        .run_fail()
        .assert_stderr_contains(NO_SESSION);

    for (index, cause) in [
        Cause::ChangedFlags,
        Cause::Damaged("dep-graph.bin", Damage::Deleted),
        Cause::Damaged("dep-graph.bin", Damage::Truncated),
        Cause::Damaged("dep-graph.bin", Damage::OverwrittenHeader),
        Cause::Damaged("work-products.bin", Damage::Truncated),
    ]
    .into_iter()
    .enumerate()
    {
        println!("{cause:?}");
        let incremental = format!("discarded-{index}");
        compile(&incremental).run();
        if let Cause::Damaged(file, damage) = cause {
            damage.apply(finalized_session(&incremental).join(file));
        }

        let second = |cfg: &str| {
            let mut rustc = compile(&incremental);
            rustc.cfg(cfg);
            match cause {
                Cause::ChangedFlags => {
                    rustc.arg("-Coverflow-checks=no");
                }
                Cause::Damaged(_, _) => {}
            }
            rustc
        };
        for cfg in ["expect_reused", "expect_changed"] {
            second(cfg).run_fail().assert_stderr_contains(DISCARDED);
        }
        second("expect_discarded").run();
    }
}

impl Damage {
    fn apply(self, path: PathBuf) {
        let mut contents = rfs::read(&path);
        match self {
            Damage::Deleted => rfs::remove_file(path),
            Damage::Truncated => rfs::write(path, &contents[..contents.len() / 2]),
            Damage::OverwrittenHeader => {
                contents[..4].copy_from_slice(b"????");
                rfs::write(path, contents);
            }
        }
    }
}

fn compile(incremental: &str) -> Rustc {
    let mut rustc = rustc();
    rustc
        .input("lib.rs")
        .crate_type("rlib")
        .incremental(incremental)
        .arg("-Zquery-dep-graph")
        .arg("-Coverflow-checks=yes");
    rustc
}

fn finalized_session(incremental: &str) -> PathBuf {
    let [crate_dir] = shallow_find_directories(incremental, |_| true).try_into().unwrap();
    let [session] = shallow_find_directories(crate_dir, |_| true).try_into().unwrap();
    session
}
