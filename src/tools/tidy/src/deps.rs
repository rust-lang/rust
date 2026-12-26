//! Checks the licenses of third-party dependencies.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, File, read_dir};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::{io, thread};

use cargo_metadata::semver::Version;
use cargo_metadata::{Metadata, Package, PackageId};

use crate::diagnostics::{RunningCheck, TidyCtx};

/// These are licenses that are allowed for all crates, including the runtime,
/// rustc, tools, etc.
#[rustfmt::skip]
const LICENSES: &[&str] = &[
    // tidy-alphabetical-start
    "(MIT OR Apache-2.0) AND MIT",
    "0BSD OR MIT OR Apache-2.0",                           // adler2 license
    "Apache-2.0 / MIT",
    "Apache-2.0 OR ISC OR MIT",
    "Apache-2.0 OR MIT",
    "Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT", // wasi license
    "Apache-2.0/MIT",
    "BSD-2-Clause OR Apache-2.0 OR MIT",                   // zerocopy
    "BSD-2-Clause OR MIT OR Apache-2.0",
    "BSD-3-Clause/MIT",
    "CC0-1.0 OR MIT-0 OR Apache-2.0",
    "ISC",
    "MIT / Apache-2.0",
    "MIT AND (MIT OR Apache-2.0)",
    "MIT AND Apache-2.0 WITH LLVM-exception AND (MIT OR Apache-2.0)", // compiler-builtins
    "MIT OR Apache-2.0 OR BSD-1-Clause",
    "MIT OR Apache-2.0 OR LGPL-2.1-or-later",              // r-efi, r-efi-alloc; LGPL is not acceptable, but we use it under MIT OR Apache-2.0
    "MIT OR Apache-2.0 OR Zlib",                           // tinyvec_macros
    "MIT OR Apache-2.0",
    "MIT OR Zlib OR Apache-2.0",                           // miniz_oxide
    "MIT",
    "MIT/Apache-2.0",
    "Unlicense OR MIT",
    "Unlicense/MIT",
    "Zlib",                                                // foldhash (FIXME: see PERMITTED_STDLIB_DEPENDENCIES)
    // tidy-alphabetical-end
];

/// These are licenses that are allowed for rustc, tools, etc. But not for the runtime!
#[rustfmt::skip]
const LICENSES_TOOLS: &[&str] = &[
    // tidy-alphabetical-start
    "(Apache-2.0 OR MIT) AND BSD-3-Clause",
    "(MIT OR Apache-2.0) AND Unicode-3.0",                 // unicode_ident (1.0.14)
    "(MIT OR Apache-2.0) AND Unicode-DFS-2016",            // unicode_ident (1.0.12)
    "0BSD",
    "Apache-2.0 AND ISC",
    "Apache-2.0 OR BSL-1.0",  // BSL is not acceptable, but we use it under Apache-2.0
    "Apache-2.0 OR GPL-2.0-only",
    "Apache-2.0 WITH LLVM-exception",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "CC0-1.0 OR Apache-2.0 OR Apache-2.0 WITH LLVM-exception",
    "CC0-1.0",
    "Unicode-3.0",                                         // icu4x
    "Unicode-DFS-2016",                                    // tinystr
    "Zlib OR Apache-2.0 OR MIT",                           // tinyvec
    "Zlib",
    // tidy-alphabetical-end
];

type ExceptionList = &'static [(&'static str, &'static str)];

#[derive(Clone, Copy)]
pub(crate) struct WorkspaceInfo<'a> {
    /// Human-readable name for this workspace.
    pub(crate) name: &'a str,
    /// Path to the directory containing the workspace root Cargo.toml file.
    pub(crate) path: &'a str,
    /// The list of license exceptions.
    pub(crate) exceptions: ExceptionList,
    /// The list of dependencies that are allowed. If None, any crate with an
    /// acceptable license is allowed.
    allowed_deps: Option<PermittedDeps<'a>>,
    /// Submodules required for the workspace
    pub(crate) submodules: &'a [&'a str],
}

#[derive(Clone, Copy)]
struct PermittedDeps<'a> {
    /// A list of crates for which dependencies need to be explicitly allowed
    /// or None to check the entire workspace.
    roots: Option<&'a [&'a str]>,
    /// The list of allowed dependencies.
    deps: &'a [&'a str],
}

impl<'a> PermittedDeps<'a> {
    const fn new(roots: Option<&'a [&'a str]>, deps: &'a [&'a str]) -> Self {
        Self { roots, deps }
    }
}

/// The workspaces to check for licensing and optionally permitted dependencies.
// FIXME auto detect all cargo workspaces
pub(crate) const WORKSPACES: &[WorkspaceInfo<'static>] = &[
    // The root workspace has to be first for check_rustfix to work.
    WorkspaceInfo {
        name: "rustc",
        path: ".",
        exceptions: EXCEPTIONS,
        allowed_deps: Some(PermittedDeps::new(Some(&["rustc-main"]), PERMITTED_RUSTC_DEPENDENCIES)),
        submodules: &[],
    },
    WorkspaceInfo {
        name: "stdlib",
        path: "library",
        exceptions: EXCEPTIONS_STDLIB,
        allowed_deps: Some(PermittedDeps::new(None, PERMITTED_STDLIB_DEPENDENCIES)),
        submodules: &[],
    },
    WorkspaceInfo {
        name: "stdarch",
        path: "library/stdarch",
        exceptions: EXCEPTIONS_STDARCH,
        allowed_deps: None,
        submodules: &[],
    },
    WorkspaceInfo {
        name: "cg-cranelift",
        path: "compiler/rustc_codegen_cranelift",
        exceptions: EXCEPTIONS_CRANELIFT,
        allowed_deps: Some(PermittedDeps::new(None, PERMITTED_CRANELIFT_DEPENDENCIES)),
        submodules: &[],
    },
    WorkspaceInfo {
        name: "cg-gcc",
        path: "compiler/rustc_codegen_gcc",
        exceptions: EXCEPTIONS_GCC,
        allowed_deps: None,
        submodules: &[],
    },
    WorkspaceInfo {
        name: "bootstrap",
        path: "src/bootstrap",
        exceptions: EXCEPTIONS_BOOTSTRAP,
        allowed_deps: None,
        submodules: &[],
    },
    WorkspaceInfo {
        name: "cargo",
        path: "src/tools/cargo",
        exceptions: EXCEPTIONS_CARGO,
        allowed_deps: None,
        submodules: &["src/tools/cargo"],
    },
    // FIXME uncomment once all deps are vendored
    //  WorkspaceInfo {
    //      path: "src/tools/miri/test-cargo-miri",
    //      crates_and_deps: None
    //      submodules: &[],
    //  },
    // WorkspaceInfo {
    //      path: "src/tools/miri/test_dependencies",
    //      crates_and_deps: None,
    //      submodules: &[],
    //  }
    WorkspaceInfo {
        name: "rust-analyzer",
        path: "src/tools/rust-analyzer",
        exceptions: EXCEPTIONS_RUST_ANALYZER,
        allowed_deps: None,
        submodules: &[],
    },
    WorkspaceInfo {
        name: "rustbook",
        path: "src/tools/rustbook",
        exceptions: EXCEPTIONS_RUSTBOOK,
        allowed_deps: None,
        submodules: &["src/doc/book", "src/doc/reference"],
    },
    WorkspaceInfo {
        name: "rustc-perf",
        path: "src/tools/rustc-perf",
        exceptions: EXCEPTIONS_RUSTC_PERF,
        allowed_deps: None,
        submodules: &["src/tools/rustc-perf"],
    },
    WorkspaceInfo {
        name: "uefi-qemu-test",
        path: "tests/run-make-cargo/uefi-qemu/uefi_qemu_test",
        exceptions: EXCEPTIONS_UEFI_QEMU_TEST,
        allowed_deps: None,
        submodules: &[],
    },
];

/// These are exceptions to Rust's permissive licensing policy, and
/// should be considered bugs. Exceptions are only allowed in Rust
/// tooling. It is _crucial_ that no exception crates be dependencies
/// of the Rust runtime (std/test).
#[rustfmt::skip]
const EXCEPTIONS: ExceptionList = &[
    // tidy-alphabetical-start
    ("colored", "MPL-2.0"),                                  // rustfmt
    ("option-ext", "MPL-2.0"),                               // cargo-miri (via `directories`)
    // tidy-alphabetical-end
];

/// These are exceptions to Rust's permissive licensing policy, and
/// should be considered bugs. Exceptions are only allowed in Rust
/// tooling. It is _crucial_ that no exception crates be dependencies
/// of the Rust runtime (std/test).
#[rustfmt::skip]
const EXCEPTIONS_STDLIB: ExceptionList = &[
    // tidy-alphabetical-start
    ("fortanix-sgx-abi", "MPL-2.0"), // libstd but only for `sgx` target. FIXME: this dependency violates the documentation comment above.
    // tidy-alphabetical-end
];

const EXCEPTIONS_CARGO: ExceptionList = &[
    // tidy-alphabetical-start
    ("bitmaps", "MPL-2.0+"),
    ("im-rc", "MPL-2.0+"),
    ("sized-chunks", "MPL-2.0+"),
    // tidy-alphabetical-end
];

const EXCEPTIONS_RUST_ANALYZER: ExceptionList = &[
    // tidy-alphabetical-start
    ("option-ext", "MPL-2.0"),
    // tidy-alphabetical-end
];

const EXCEPTIONS_RUSTC_PERF: ExceptionList = &[
    // tidy-alphabetical-start
    ("aws-lc-rs", "ISC AND (Apache-2.0 OR ISC)"),
    (
        "aws-lc-sys",
        "ISC AND (Apache-2.0 OR ISC) AND Apache-2.0 AND MIT AND BSD-3-Clause AND (Apache-2.0 OR ISC OR MIT) AND (Apache-2.0 OR ISC OR MIT-0)",
    ),
    ("brotli", "BSD-3-Clause AND MIT"),
    ("fast-srgb8", "MIT OR Apache-2.0 OR CC0-1.0"),
    ("inferno", "CDDL-1.0"),
    ("option-ext", "MPL-2.0"),
    ("wasite", "Apache-2.0 OR BSL-1.0 OR MIT"),
    ("webpki-root-certs", "CDLA-Permissive-2.0"),
    ("whoami", "Apache-2.0 OR BSL-1.0 OR MIT"),
    // tidy-alphabetical-end
];

const EXCEPTIONS_RUSTBOOK: ExceptionList = &[
    // tidy-alphabetical-start
    ("font-awesome-as-a-crate", "CC-BY-4.0 AND MIT"),
    ("mdbook-core", "MPL-2.0"),
    ("mdbook-driver", "MPL-2.0"),
    ("mdbook-html", "MPL-2.0"),
    ("mdbook-markdown", "MPL-2.0"),
    ("mdbook-preprocessor", "MPL-2.0"),
    ("mdbook-renderer", "MPL-2.0"),
    ("mdbook-summary", "MPL-2.0"),
    // tidy-alphabetical-end
];

const EXCEPTIONS_STDARCH: ExceptionList = &[];

const EXCEPTIONS_CRANELIFT: ExceptionList = &[];

const EXCEPTIONS_GCC: ExceptionList = &[
    // tidy-alphabetical-start
    ("gccjit", "GPL-3.0"),
    ("gccjit_sys", "GPL-3.0"),
    // tidy-alphabetical-end
];

const EXCEPTIONS_BOOTSTRAP: ExceptionList = &[];

const EXCEPTIONS_UEFI_QEMU_TEST: ExceptionList = &[];

/// Crates rustc is allowed to depend on. Avoid adding to the list if possible.
///
/// This list is here to provide a speed-bump to adding a new dependency to
/// rustc. Please check with the compiler team before adding an entry.
const PERMITTED_RUSTC_DEPENDENCIES: &[&str] = &[
    // tidy-alphabetical-start-rustc
    "addr2line",
    "adler2",
    "aho-corasick",
    "allocator-api2", // FIXME: only appears in Cargo.lock due to https://github.com/rust-lang/cargo/issues/10801
    "annotate-snippets",
    "anstream",
    "anstyle",
    "anstyle-parse",
    "anstyle-query",
    "anstyle-wincon",
    "anyhow",
    "ar_archive_writer",
    "arbitrary",
    "arrayvec",
    "async-trait",
    "bitflags",
    "blake3",
    "block-buffer",
    "block2",
    "bstr",
    "bumpalo",
    "bytes",
    "cc",
    "cfg-if",
    "cfg_aliases",
    "chacha20",
    "cobs",
    "colorchoice",
    "constant_time_eq",
    "core_detect",
    "cpp_demangle",
    "cpufeatures",
    "cranelift-assembler-x64",
    "cranelift-assembler-x64-meta",
    "cranelift-bforest",
    "cranelift-bitset",
    "cranelift-codegen",
    "cranelift-codegen-meta",
    "cranelift-codegen-shared",
    "cranelift-control",
    "cranelift-entity",
    "cranelift-frontend",
    "cranelift-isle",
    "cranelift-native",
    "cranelift-srcgen",
    "crc32fast",
    "crossbeam-deque",
    "crossbeam-epoch",
    "crossbeam-utils",
    "crypto-common",
    "ctrlc",
    "darling",
    "darling_core",
    "darling_macro",
    "datafrog",
    "derive-where",
    "derive_setters",
    "digest",
    "dispatch2",
    "displaydoc",
    "dissimilar",
    "dyn-clone",
    "either",
    "elsa",
    "embedded-io",
    "ena",
    "encoding_rs",
    "equivalent",
    "errno",
    "expect-test",
    "fastrand",
    "find-msvc-tools",
    "flate2",
    "fluent-bundle",
    "fluent-langneg",
    "fluent-syntax",
    "fnv",
    "foldhash",
    "form_urlencoded",
    "futures",
    "futures-channel",
    "futures-core",
    "futures-io",
    "futures-sink",
    "futures-task",
    "futures-util",
    "generic-array",
    "getopts",
    "getrandom",
    "gimli",
    "gsgdt",
    "hashbrown",
    "heck",
    "icu_collections",
    "icu_locale_core",
    "icu_normalizer",
    "icu_normalizer_data",
    "icu_properties",
    "icu_properties_data",
    "icu_provider",
    "id-arena",
    "ident_case",
    "idna",
    "idna_adapter",
    "indexmap",
    "intl-memoizer",
    "intl_pluralrules",
    "is_terminal_polyfill",
    "itertools",
    "itoa",
    "jiff",
    "jiff-core",
    "jiff-static",
    "jiff-tzdb",
    "jiff-tzdb-platform",
    "jobserver",
    "lazy_static",
    "leb128fmt",
    "libc",
    "libloading",
    "libm",
    "linux-raw-sys",
    "litemap",
    "lock_api",
    "log",
    "mach2",
    "matchers",
    "md-5",
    "measureme",
    "memchr",
    "memfd",
    "memmap2",
    "miniz_oxide",
    "mio",
    "multiversion_no_op",
    "nix",
    "nu-ansi-term",
    "objc2",
    "objc2-encode",
    "object",
    "odht",
    "once_cell",
    "once_cell_polyfill",
    "parking_lot",
    "parking_lot_core",
    "pathdiff",
    "percent-encoding",
    "perf-event-open-sys",
    "pin-project-lite",
    "polonius-engine",
    "portable-atomic", // dependency for platforms doesn't support `AtomicU64` in std
    "portable-atomic-util",
    "postcard",
    "potential_utf",
    "ppv-lite86",
    "prettyplease",
    "proc-macro-hack",
    "proc-macro2",
    "pulldown-cmark",
    "pulldown-cmark-escape",
    "pulley-interpreter",
    "pulley-macros",
    "punycode",
    "quote",
    "r-efi",
    "rand",
    "rand_chacha",
    "rand_core",
    "rand_xorshift", // dependency for doc-tests in rustc_thread_pool
    "rand_xoshiro",
    "redox_syscall",
    "ref-cast",
    "ref-cast-impl",
    "regalloc2",
    "regex",
    "regex-automata",
    "regex-syntax",
    "rustc-demangle",
    "rustc-hash",
    "rustc-literal-escaper",
    "rustc-stable-hash",
    "rustc_apfloat",
    "rustix",
    "rustix-linux-procfs",
    "rustversion",
    "ruzstd", // via object in thorin-dwp
    "schemars",
    "schemars_derive",
    "scoped-tls",
    "scopeguard",
    "self_cell",
    "semver",
    "serde",
    "serde_core",
    "serde_derive",
    "serde_derive_internals",
    "serde_json",
    "serde_path_to_error",
    "sha1",
    "sha2",
    "sharded-slab",
    "shlex",
    "simd-adler32",
    "simdutf8",
    "slab",
    "smallvec",
    "socket2",
    "stable_deref_trait",
    "static_assertions",
    "strsim",
    "syn",
    "synstructure",
    "target-lexicon",
    "tempfile",
    "termcolor",
    "termize",
    "thin-vec",
    "thiserror",
    "thiserror-impl",
    "thorin-dwp",
    "thread_local",
    "tikv-jemalloc-sys",
    "tinystr",
    "tinyvec",
    "tokio",
    "tracing",
    "tracing-attributes",
    "tracing-core",
    "tracing-log",
    "tracing-serde",
    "tracing-subscriber",
    "tracing-tree",
    "twox-hash",
    "type-map",
    "typenum",
    "unic-langid",
    "unic-langid-impl",
    "unic-langid-macros",
    "unic-langid-macros-impl",
    "unicase",
    "unicode-ident",
    "unicode-normalization",
    "unicode-properties",
    "unicode-script",
    "unicode-security",
    "unicode-width",
    "unicode-xid",
    "url",
    "utf8_iter",
    "utf8parse",
    "utf_types",
    "valuable",
    "version_check",
    "wasi",
    "wasm-encoder",
    "wasm-metadata",
    "wasmparser",
    "wasmprinter",
    "wasmtime",
    "wasmtime-environ",
    "wasmtime-internal-component-macro",
    "wasmtime-internal-component-util",
    "wasmtime-internal-core",
    "wasmtime-internal-cranelift",
    "wasmtime-internal-fiber",
    "wasmtime-internal-jit-debug",
    "wasmtime-internal-jit-icache-coherence",
    "wasmtime-internal-unwinder",
    "wasmtime-internal-versioned-export-macros",
    "wasmtime-internal-wit-bindgen",
    "wasmtime-wasi",
    "wasmtime-wasi-io",
    "winapi-util",
    "windows",
    "windows-collections",
    "windows-core",
    "windows-future",
    "windows-implement",
    "windows-interface",
    "windows-link",
    "windows-numerics",
    "windows-result",
    "windows-strings",
    "windows-sys",
    "windows-threading",
    "wit-bindgen-core",
    "wit-bindgen-rt@0.39.0", // pinned to a specific version due to using a binary blob: <https://github.com/rust-lang/rust/pull/136395#issuecomment-2692769062>
    "wit-bindgen-rust",
    "wit-component",
    "wit-parser",
    "writeable",
    "writeable",
    "yoke",
    "yoke-derive",
    "zerocopy",
    "zerocopy-derive",
    "zerofrom",
    "zerofrom-derive",
    "zerotrie",
    "zerovec",
    "zerovec-derive",
    "zlib-rs",
    "zmij",
    // tidy-alphabetical-end-rustc
];

const PERMITTED_STDLIB_DEPENDENCIES: &[&str] = &[
    // tidy-alphabetical-start-stdlib
    "addr2line",
    "adler2",
    "cc",
    "cfg-if",
    "compiler_builtins",
    "dlmalloc",
    "find-msvc-tools", // via cc
    "foldhash", // FIXME: only appears in Cargo.lock due to https://github.com/rust-lang/cargo/issues/10801
    "fortanix-sgx-abi",
    "getopts",
    "gimli",
    "hashbrown",
    "hermit-abi",
    "libc",
    "memchr",
    "miniz_oxide",
    "moto-rt",
    "object",
    "r-efi",
    "r-efi-alloc",
    "rand",
    "rand_core",
    "rand_xorshift",
    "rustc-demangle",
    "rustc-literal-escaper",
    "shlex",
    "unwinding",
    "vex-sdk",
    "wasip1",
    "wasip2",
    "wasip3",
    "windows-link",
    "windows-sys@0.61.100", // Enforce the usage of our dummy windows-sys patch. Keep version in sync.
    "wit-bindgen",
    // tidy-alphabetical-end-stdlib
];

const PERMITTED_CRANELIFT_DEPENDENCIES: &[&str] = &[
    // tidy-alphabetical-start-cg-cranelift
    "allocator-api2",
    "anyhow",
    "arbitrary",
    "bitflags",
    "bumpalo",
    "cc",
    "cfg-if",
    "cranelift-assembler-x64",
    "cranelift-assembler-x64-meta",
    "cranelift-bforest",
    "cranelift-bitset",
    "cranelift-codegen",
    "cranelift-codegen-meta",
    "cranelift-codegen-shared",
    "cranelift-control",
    "cranelift-entity",
    "cranelift-frontend",
    "cranelift-isle",
    "cranelift-jit",
    "cranelift-module",
    "cranelift-native",
    "cranelift-object",
    "cranelift-srcgen",
    "crc32fast",
    "equivalent",
    "find-msvc-tools",
    "fnv",
    "foldhash",
    "gimli",
    "hashbrown",
    "heck",
    "indexmap",
    "libc",
    "libloading",
    "libm",
    "log",
    "mach2",
    "memchr",
    "memmap2",
    "object",
    "proc-macro2",
    "quote",
    "regalloc2",
    "region",
    "rustc-hash",
    "serde",
    "serde_core",
    "serde_derive",
    "shlex",
    "smallvec",
    "stable_deref_trait",
    "syn",
    "target-lexicon",
    "unicode-ident",
    "wasmtime-internal-core",
    "wasmtime-internal-jit-debug",
    "wasmtime-internal-jit-icache-coherence",
    "wasmtime-internal-versioned-export-macros",
    "windows-link",
    "windows-sys",
    "windows-targets",
    "windows_aarch64_gnullvm",
    "windows_aarch64_msvc",
    "windows_i686_gnu",
    "windows_i686_gnullvm",
    "windows_i686_msvc",
    "windows_x86_64_gnu",
    "windows_x86_64_gnullvm",
    "windows_x86_64_msvc",
    // tidy-alphabetical-end-cg-cranelift
];

/// Dependency checks.
///
/// `root` is path to the directory with the root `Cargo.toml` (for the workspace). `cargo` is path
/// to the cargo executable.
pub fn check(root: &Path, cargo: &Path, sem: &'_ crate::Semaphore, tidy_ctx: TidyCtx) {
    let mut check = tidy_ctx.start_check("deps");
    let bless = tidy_ctx.is_bless_enabled();
    let is_ci = tidy_ctx.is_running_on_ci();

    let checked_runtime_licenses = AtomicBool::new(false);

    check_proc_macro_dep_list(root, cargo, bless, &mut check);

    let permitted_deps_results = thread::scope(|s| {
        let mut handles = Vec::new();
        for (
            i,
            WorkspaceInfo { name, path, exceptions, allowed_deps: crates_and_deps, submodules },
        ) in WORKSPACES.iter().enumerate()
        {
            let check = &check;
            let checked_runtime_licenses = &checked_runtime_licenses;
            // starting deps::check already consumed one semaphore permit, with concurrency == 1
            // this would deadlock if we tried to get one here for the first thread, so
            // we only do it for additional threads beyond the first one.
            let guard = if i > 0 { Some(sem.acquire()) } else { None };
            handles.push(s.spawn(move || {
                if has_missing_submodule(root, submodules, is_ci) {
                    return None;
                }

                if !root.join(path).join("Cargo.lock").exists() {
                    check.error(format!("the `{path}` workspace doesn't have a Cargo.lock"));
                    return None;
                }

                let mut cmd = cargo_metadata::MetadataCommand::new();
                cmd.cargo_path(cargo)
                    .manifest_path(root.join(path).join("Cargo.toml"))
                    .features(cargo_metadata::CargoOpt::AllFeatures)
                    .other_options(vec!["--locked".to_owned()]);
                let metadata = t!(cmd.exec());

                // Check for packages which have been moved into a different workspace and not updated
                let absolute_root =
                    if *path == "." { root.to_path_buf() } else { t!(std::path::absolute(root.join(path))) };
                let absolute_root_real = t!(std::path::absolute(&metadata.workspace_root));
                if absolute_root_real != absolute_root {
                    check.error(format!("{path} is part of another workspace ({} != {}), remove from `tidy::deps::WORKSPACES`", absolute_root.display(), absolute_root_real.display()));
                }
                check_license_exceptions(&metadata, path, exceptions, &check);
                let mut result = None;
                if let Some(PermittedDeps { roots, deps: permitted_deps, .. }) = crates_and_deps {
                    result = Some(check_permitted_dependencies(
                        &metadata,
                        name,
                        permitted_deps,
                        *roots,
                    ));
                }


                if *path == "library" {
                    check_runtime_license_exceptions(&metadata, &check);
                    check_runtime_no_duplicate_dependencies(&metadata, &check);
                    check_runtime_no_proc_macros(&metadata, &check);
                    checked_runtime_licenses.store(true, Ordering::Relaxed);
                }

                let _guard = guard;
                result
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
    });

    if bless {
        let path = root.join(file!());
        let mut source: Vec<String> =
            BufReader::new(File::open(&path).unwrap()).lines().map(|r| r.unwrap()).collect();
        for PermittedDepenendenciesCheckResult { name, action_list, .. } in
            permitted_deps_results.into_iter().filter_map(|action| action).rev()
        {
            edit_allowed_dependencies(&mut source, name, action_list);
        }
        let mut source = source.join("\n");
        source.push('\n');
        std::fs::write(path, source).unwrap();
    } else {
        let mut has_error = false;
        for PermittedDepenendenciesCheckResult { errors, .. } in
            permitted_deps_results.into_iter().filter_map(|action| action).rev()
        {
            for error in errors {
                has_error = true;
                check.error(error);
            }
        }
        if has_error {
            eprintln!("Rerun with `--bless` to regenerate the list.",);
        }
    }

    // Sanity check to ensure we don't accidentally remove the workspace containing the runtime
    // crates.
    assert!(checked_runtime_licenses.load(Ordering::Relaxed));
}

fn edit_allowed_dependencies(
    source: &mut Vec<String>,
    name: &'static str,
    actions: Vec<PermittedDependenciesBlessAction>,
) {
    let start_pattern = format!("tidy-alphabetical-start-{name}");
    let end_pattern = format!("tidy-alphabetical-end-{name}");
    let start = source.iter().position(|l| l.contains(&start_pattern)).unwrap() + 1;
    let mut end = source.iter().position(|l| l.contains(&end_pattern)).unwrap();
    assert!(end > start);

    fn line_to_dep(line: &str) -> &str {
        let (_, rest) = line.split_once('"').unwrap_or_else(|| panic!("failed on `{line}`"));
        let (dep, _) = rest.rsplit_once('"').unwrap();
        match dep.split_once('@') {
            Some((name, _version)) => name,
            None => dep,
        }
    }

    for action in actions {
        let name = action.name();
        let position = source[start..end].binary_search_by(|val| line_to_dep(val).cmp(name));
        match (position, action) {
            (Ok(i), PermittedDependenciesBlessAction::Remove(_)) => {
                source.remove(start + i);
                end -= 1;
            }
            (Err(i), PermittedDependenciesBlessAction::Insert(name)) => {
                source.insert(start + i, format!("    \"{name}\","));
                end += 1;
            }
            _ => unreachable!(),
        }
    }
}

/// Ensure the list of proc-macro crate transitive dependencies is up to date
fn check_proc_macro_dep_list(root: &Path, cargo: &Path, bless: bool, check: &mut RunningCheck) {
    if std::env::var("RUSTC").is_err() {
        panic!("tidy must be run under bootstrap (./x test tidy), not as a standalone command");
    }
    let mut cmd = cargo_metadata::MetadataCommand::new();
    cmd.cargo_path(cargo)
        .manifest_path(root.join("Cargo.toml"))
        .features(cargo_metadata::CargoOpt::AllFeatures)
        .other_options(vec!["--locked".to_owned()]);
    let metadata = t!(cmd.exec());
    let is_proc_macro_pkg = |pkg: &Package| pkg.targets.iter().any(|target| target.is_proc_macro());

    let mut proc_macro_deps = HashSet::new();
    for pkg in metadata.packages.iter().filter(|pkg| is_proc_macro_pkg(pkg)) {
        deps_of(&metadata, &pkg.id, &mut proc_macro_deps);
    }
    // Remove the proc-macro crates themselves
    proc_macro_deps.retain(|pkg| !is_proc_macro_pkg(&metadata[pkg]));
    // Sort and deduplicate the crate names.
    // Cargo package names may contain `-`, but will normalize these to `_` before passing to rustc.
    // As bootstrap parses the `--crate-name` flag, use the name of the actual lib target which has
    // been normalized.
    let proc_macro_deps = proc_macro_deps
        .into_iter()
        .filter_map(|dep| {
            metadata[dep].targets.iter().find_map(|target| target.is_lib().then_some(&target.name))
        })
        .collect::<BTreeSet<_>>();

    let expected = {
        use std::fmt::Write;

        const HEADER: &str = "\
/// Do not update manually - use `./x.py test tidy --bless`
/// Holds all direct and indirect dependencies of proc-macro crates in tree.
/// See <https://github.com/rust-lang/rust/issues/134863>
pub static CRATES: &[&str] = &[
    // tidy-alphabetical-start
";
        const FOOTER: &str = "    // tidy-alphabetical-end
];
";

        let mut buf = String::with_capacity(4096);
        buf.push_str(HEADER);
        for dep in proc_macro_deps {
            writeln!(buf, "    {dep:?},").unwrap();
        }
        buf.push_str(FOOTER);
        buf
    };

    const PROC_MACRO_DEPS_RS: &str = "src/bootstrap/src/utils/proc_macro_deps.rs";
    let proc_macro_deps_rs_path = &root.join(PROC_MACRO_DEPS_RS);
    let actual = match fs::read_to_string(proc_macro_deps_rs_path) {
        Ok(actual) => actual,
        Err(e) => {
            if e.kind() == io::ErrorKind::NotFound {
                check.error(format!(
                    "`{PROC_MACRO_DEPS_RS}` not found; has it been moved or renamed?"
                ));
            } else {
                check.error(format!("`{PROC_MACRO_DEPS_RS}` could not be read: {e:?}"));
            }
            return;
        }
    };

    if actual != expected {
        if bless {
            fs::write(proc_macro_deps_rs_path, &expected).unwrap();
        } else {
            let diff = similar::TextDiff::from_lines(&actual, &expected);
            let mut unified = diff.unified_diff();
            unified.header(PROC_MACRO_DEPS_RS, "(expected)");

            check.error(format!("`{PROC_MACRO_DEPS_RS}` is not up-to-date:\n{unified}"));
            check.message("Run `./x.py test tidy --bless` to regenerate the list");
        }
    }
}

/// Used to skip a check if a submodule is not checked out, and not in a CI environment.
///
/// This helps prevent enforcing developers to fetch submodules for tidy.
pub fn has_missing_submodule(root: &Path, submodules: &[&str], is_ci: bool) -> bool {
    !is_ci
        && submodules.iter().any(|submodule| {
            let path = root.join(submodule);
            !path.exists()
            // If the directory is empty, we can consider it as an uninitialized submodule.
            || read_dir(path).unwrap().next().is_none()
        })
}

/// Check that all licenses of runtime dependencies are in the valid list in `LICENSES`.
///
/// Unlike for tools we don't allow exceptions to the `LICENSES` list for the runtime with the sole
/// exception of `fortanix-sgx-abi` which is only used on x86_64-fortanix-unknown-sgx.
fn check_runtime_license_exceptions(metadata: &Metadata, check: &RunningCheck) {
    for pkg in &metadata.packages {
        if pkg.source.is_none() {
            // No need to check local packages.
            continue;
        }
        let license = match &pkg.license {
            Some(license) => license,
            None => {
                check
                    .error(format!("dependency `{}` does not define a license expression", pkg.id));
                continue;
            }
        };
        if !LICENSES.contains(&license.as_str()) {
            // This is a specific exception because SGX is considered "third party".
            // See https://github.com/rust-lang/rust/issues/62620 for more.
            // In general, these should never be added and this exception
            // should not be taken as precedent for any new target.
            if *pkg.name == "fortanix-sgx-abi" && pkg.license.as_deref() == Some("MPL-2.0") {
                continue;
            }

            check.error(format!("invalid license `{}` in `{}`", license, pkg.id));
        }
    }
}

/// Check that all licenses of tool dependencies are in the valid list in `LICENSES`.
///
/// Packages listed in `exceptions` are allowed for tools.
fn check_license_exceptions(
    metadata: &Metadata,
    workspace: &str,
    exceptions: &[(&str, &str)],
    check: &RunningCheck,
) {
    // Validate the EXCEPTIONS list hasn't changed.
    for (name, license) in exceptions {
        // Check that the package actually exists.
        if !metadata.packages.iter().any(|p| *p.name == *name) {
            check.error(format!(
                "could not find exception package `{name}` in workspace `{workspace}`\n\
                Remove from EXCEPTIONS list if it is no longer used.",
            ));
        }
        // Check that the license hasn't changed.
        for pkg in metadata.packages.iter().filter(|p| *p.name == *name) {
            match &pkg.license {
                None => {
                    check.error(format!(
                        "dependency exception `{}` in workspace `{workspace}` does not declare a license expression",
                        pkg.id
                    ));
                }
                Some(pkg_license) => {
                    if pkg_license.as_str() != *license {
                        check.error(format!(r#"dependency exception `{name}` license in workspace `{workspace}` has changed
    previously `{license}` now `{pkg_license}`
    update EXCEPTIONS for the new license
"#));
                    }
                }
            }
        }
        if LICENSES.contains(license) || LICENSES_TOOLS.contains(license) {
            check.error(format!(
                "dependency exception `{name}` is not necessary. `{license}` is an allowed license"
            ));
        }
    }

    let exception_names: Vec<_> = exceptions.iter().map(|(name, _license)| *name).collect();

    // Check if any package does not have a valid license.
    for pkg in &metadata.packages {
        if pkg.source.is_none() {
            // No need to check local packages.
            continue;
        }
        if exception_names.contains(&pkg.name.as_str()) {
            continue;
        }
        let license = match &pkg.license {
            Some(license) => license,
            None => {
                check.error(format!(
                    "dependency `{}` in workspace `{workspace}` does not define a license expression",
                    pkg.id
                ));
                continue;
            }
        };
        if !LICENSES.contains(&license.as_str()) && !LICENSES_TOOLS.contains(&license.as_str()) {
            check.error(format!(
                "invalid license `{}` for package `{}` in workspace `{workspace}`",
                license, pkg.id
            ));
        }
    }
}

fn check_runtime_no_duplicate_dependencies(metadata: &Metadata, check: &RunningCheck) {
    let mut seen_pkgs = HashSet::new();
    for pkg in &metadata.packages {
        if pkg.source.is_none() {
            continue;
        }

        if !seen_pkgs.insert(&*pkg.name) {
            check.error(format!(
                "duplicate package `{}` is not allowed for the standard library",
                pkg.name
            ));
        }
    }
}

fn check_runtime_no_proc_macros(metadata: &Metadata, check: &RunningCheck) {
    for pkg in &metadata.packages {
        if pkg.targets.iter().any(|target| target.is_proc_macro()) {
            check.error(format!(
                "proc macro `{}` is not allowed as standard library dependency.\n\
                Using proc macros in the standard library would break cross-compilation \
                as proc-macros don't get shipped for the host tuple.",
                pkg.name
            ));
        }
    }
}

enum PermittedDependenciesBlessAction {
    Remove(&'static str),
    Insert(String),
}

impl PermittedDependenciesBlessAction {
    fn name(&self) -> &str {
        match self {
            Self::Remove(n) => *n,
            Self::Insert(n) => n.as_str(),
        }
    }
}

struct PermittedDepenendenciesCheckResult<'a> {
    /// The name of the dependency list checked against.
    name: &'a str,
    /// Actions needed to `bless` the existing list
    /// by removing/adding entries.
    action_list: Vec<PermittedDependenciesBlessAction>,
    /// Errors to report. If non-empty and not blessing, the check fails.
    errors: Vec<String>,
}

/// Checks the dependency of `restricted_dependency_crates` at the given path. Changes `bad` to
/// `true` if a check failed.
///
/// Specifically, this checks that the dependencies are on the `permitted_dependencies`.
fn check_permitted_dependencies(
    metadata: &Metadata,
    name: &'static str,
    permitted_dependencies: &[&'static str],
    restricted_dependency_crates: Option<&[&'static str]>,
) -> PermittedDepenendenciesCheckResult<'static> {
    let mut action_list = Vec::new();
    let mut errors = Vec::new();
    let mut deps = HashSet::new();
    if let Some(restricted_dependency_crates) = restricted_dependency_crates {
        for to_check in restricted_dependency_crates {
            let to_check = pkg_from_name(metadata, to_check);
            deps_of(metadata, &to_check.id, &mut deps);
        }
    } else {
        for to_check in &metadata.packages {
            deps_of(metadata, &to_check.id, &mut deps);
        }
    }

    // Check that the PERMITTED_DEPENDENCIES does not have unused entries.
    for permitted in permitted_dependencies {
        fn compare(pkg: &Package, name: &str, version: Option<&str>) -> bool {
            if let Some(version) = version {
                let Ok(version) = Version::parse(version) else {
                    return false;
                };
                *pkg.name == name && pkg.version == version
            } else {
                *pkg.name == name
            }
        }

        let (name, version) = match permitted.split_once('@') {
            Some((name, version)) => (name, Some(version)),
            None => (*permitted, None),
        };
        if !deps.iter().any(|dep_id| compare(pkg_from_id(metadata, dep_id), name, version)) {
            errors.push(format!(
                "could not find allowed package `{permitted}`\n\
                Remove from PERMITTED_DEPENDENCIES list if it is no longer used.",
            ));
            // Explicit version pins are there for a reason and should have human intervention.
            if version.is_none() {
                action_list.push(PermittedDependenciesBlessAction::Remove(*permitted))
            }
        }
    }

    // Get in a convenient form.
    let permitted_dependencies: HashMap<_, _> = permitted_dependencies
        .iter()
        .map(|s| {
            if let Some((name, version)) = s.split_once('@') {
                (name, Version::parse(version).ok())
            } else {
                (*s, None)
            }
        })
        .collect();

    for dep in deps {
        let dep = pkg_from_id(metadata, dep);
        // If this path is in-tree, we don't require it to be explicitly permitted.
        if dep.source.is_some() {
            let (is_eq, version_pinned) =
                if let Some(version) = permitted_dependencies.get(dep.name.as_str()) {
                    if let Some(version) = version {
                        (version == &dep.version, true)
                    } else {
                        (true, false)
                    }
                } else {
                    (false, false)
                };
            if !is_eq {
                errors.push(format!("Dependency for {name} not explicitly permitted: {}", dep.id));
                if !version_pinned {
                    action_list
                        .push(PermittedDependenciesBlessAction::Insert(dep.name.to_string()));
                }
            }
        }
    }

    action_list.sort_by(|a, b| a.name().cmp(b.name()));
    action_list.dedup_by(|a, b| a.name() == b.name());

    PermittedDepenendenciesCheckResult { name, action_list, errors }
}

/// Finds a package with the given name.
fn pkg_from_name<'a>(metadata: &'a Metadata, name: &'static str) -> &'a Package {
    let mut i = metadata.packages.iter().filter(|p| *p.name == name);
    let result =
        i.next().unwrap_or_else(|| panic!("could not find package `{name}` in package list"));
    assert!(i.next().is_none(), "more than one package found for `{name}`");
    result
}

fn pkg_from_id<'a>(metadata: &'a Metadata, id: &PackageId) -> &'a Package {
    metadata.packages.iter().find(|p| &p.id == id).unwrap()
}

/// Recursively find all dependencies.
fn deps_of<'a>(metadata: &'a Metadata, pkg_id: &'a PackageId, result: &mut HashSet<&'a PackageId>) {
    if !result.insert(pkg_id) {
        return;
    }
    let node = metadata
        .resolve
        .as_ref()
        .unwrap()
        .nodes
        .iter()
        .find(|n| &n.id == pkg_id)
        .unwrap_or_else(|| panic!("could not find `{pkg_id}` in resolve"));
    for dep in &node.deps {
        deps_of(metadata, &dep.pkg, result);
    }
}
