// Known bug: with `-Zcache-proc-macros`, a derive whose output depends on a
// native library linked into the proc-macro returns a stale cached expansion
// after only the native code changes.
//
// The cached `derive_macro_expansion` query is invalidated only through
// `tcx.crate_hash` of the crate defining the macro. Rebuilding the proc-macro
// against a changed `libnative_value.a` changes its behavior but leaves its
// SVH unchanged: its HIR and metadata are identical, and `-l` / `#[link]` are
// hashed by name and kind, never by library contents. The incremental
// consumer therefore reuses the old expansion.
//
// This happens under both `-Zmetadata-crate-hash=yes` and `=no`, so it
// predates the metadata-based SVH (PR #154724). Without `-Zcache-proc-macros`
// the derive re-expands every session and the consumer is correct.
//
// The assertions below pin the current, incorrect behavior. When this is
// fixed, the cached consumer should print 2 after the native change, and the
// proc-macro's SVH may or may not change depending on the fix.

//@ ignore-cross-compile
// Reason: the compiled consumer is executed
//@ needs-crate-type: proc-macro
//@ ignore-musl (FIXME: can't find `-lunwind`)

use run_make_support::{build_native_static_lib, diff, dynamic_lib_name, rfs, run, rustc};

fn build_native(value: i32) {
    rfs::write("native_value.c", format!("int native_value(void) {{ return {value}; }}\n"));
    build_native_static_lib("native_value");
}

/// Builds the proc-macro into `dir` and returns its `-Zls=root` dump (which
/// includes the SVH).
fn build_macro(dir: &str, hash_flag: &str) -> String {
    rustc()
        .input("native_macro.rs")
        .crate_type("proc-macro")
        .arg(hash_flag)
        .library_search_path(".")
        .out_dir(dir)
        .run();
    rustc()
        .arg("-Zls=root")
        .input(format!("{dir}/{}", dynamic_lib_name("native_macro")))
        .run()
        .stdout_utf8()
}

/// Builds and runs the consumer. With `cache`, it is built incrementally with
/// `-Zcache-proc-macros` into a session directory reused across calls.
fn consumer_output(macro_dir: &str, hash_flag: &str, cache: bool) -> String {
    let out_dir = format!("{macro_dir}_{}", if cache { "cached" } else { "uncached" });
    let mut cmd = rustc();
    cmd.input("consumer.rs").arg(hash_flag).library_search_path(macro_dir).out_dir(&out_dir);
    if cache {
        cmd.incremental(format!("{macro_dir}_incr")).arg("-Zcache-proc-macros");
    }
    cmd.run();
    run(&format!("{out_dir}/consumer")).stdout_utf8().trim().to_owned()
}

fn check(mode: &str) {
    let hash_flag = format!("-Zmetadata-crate-hash={mode}");
    let dir = format!("hash_{mode}");
    rfs::create_dir(&dir);

    // First build: native code returns 1. Both consumers see it.
    build_native(1);
    let before = build_macro(&dir, &hash_flag);
    assert_eq!(consumer_output(&dir, &hash_flag, true), "1");
    assert_eq!(consumer_output(&dir, &hash_flag, false), "1");

    // Change only the C source, then rebuild the native lib and the proc-macro.
    build_native(2);
    let after = build_macro(&dir, &hash_flag);

    // The proc-macro's SVH (in the `-Zls=root` dump) does not change, even
    // though its behavior did. This is the root cause.
    diff().expected_text("before", &before).actual_text("after", &after).run();

    // Sanity: without caching, the consumer sees the new native value, so the
    // proc-macro really does expand differently now.
    assert_eq!(consumer_output(&dir, &hash_flag, false), "2");

    // BUG: the incremental consumer with `-Zcache-proc-macros` reuses the
    // expansion cached in the first session and still sees 1.
    assert_eq!(consumer_output(&dir, &hash_flag, true), "1");
}

fn main() {
    // Metadata-based SVH (the default).
    check("yes");
    // Legacy HIR-based SVH: same result, so the gap is pre-existing.
    check("no");
}
