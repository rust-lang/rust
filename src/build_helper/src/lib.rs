//! Types and functions shared across tools in this workspace.

pub mod ci;
pub mod dep_info;
pub mod drop_bomb;
pub mod fs;
pub mod git;
#[cfg(feature = "metrics")]
pub mod metrics;
pub mod npm;
pub mod stage0_parser;
pub mod targets;
pub mod util;

/// The default set of crates for opt-dist to collect backend (LLVM, Cranelift) profiles.
pub const BACKEND_PGO_CRATES: &[&str] = &[
    "syn-2.0.101",
    "cargo-0.101.0",
    "serde-1.0.219",
    "ripgrep-14.1.1",
    "regex-automata-0.4.8",
    "clap_derive-4.5.32",
    "hyper-1.6.0",
];

/// The default set of crates for opt-dist to collect rustc profiles.
pub const RUSTC_PGO_CRATES: &[&str] = &[
    "externs",
    "ctfe-stress-5",
    "cargo-0.101.0",
    "token-stream-stress",
    "enum-stress",
    "tuple-stress",
    "diesel-2.2.10",
    "bitmaps-3.2.1",
    "serde-1.0.219-old-solver",
];
