use std::path::Path;

use rustc_macros::Diagnostic;
use rustc_span::Span;

#[derive(Diagnostic)]
#[diag("GCC backend does not support unwinding from inline asm")]
pub(crate) struct UnwindingInlineAsm {
    #[primary_span]
    pub span: Span,
}

#[derive(Diagnostic)]
#[diag("failed to copy bitcode to object file: {$err}")]
pub(crate) struct CopyBitcode {
    pub err: std::io::Error,
}

#[derive(Diagnostic)]
#[diag("failed to get bitcode from object file for LTO ({$gcc_err})")]
pub(crate) struct LtoBitcodeFromRlib {
    pub gcc_err: String,
}

#[derive(Diagnostic)]
#[diag(
    "cannot perform LTO: libgccjit cannot find `lto1`; install the GCC LTO tools or disable LTO with `-Clto=off`"
)]
pub(crate) struct LtoNotAvailable;

#[derive(Diagnostic)]
#[diag("libgccjit cannot find `lto1`, so the crate is linked without LTO")]
pub(crate) struct ThinLtoWithoutLto;

#[derive(Diagnostic)]
#[diag("libgccjit failed to compile `{$path}`: {$gcc_err}")]
pub(crate) struct CompileFailed<'a> {
    pub path: &'a str,
    pub gcc_err: String,
}

#[derive(Diagnostic)]
#[diag("failed to write LLVM IR to {$path}: {$err}")]
pub(crate) struct WriteLlvmIr<'a> {
    pub path: &'a Path,
    pub err: std::io::Error,
}

#[derive(Diagnostic)]
#[diag("asm contains a NUL byte")]
pub(crate) struct NulBytesInAsm {
    #[primary_span]
    pub span: Span,
}

#[derive(Diagnostic)]
#[diag("symbol `{$symbol_name}` is already defined")]
pub(crate) struct SymbolAlreadyDefined<'a> {
    #[primary_span]
    pub span: Span,
    pub symbol_name: &'a str,
}
