#![cfg_attr(all(feature = "native-lib", unix), feature(iter_advance_by))]
#![cfg_attr(
    all(
        feature = "native-lib",
        target_os = "linux",
        target_env = "gnu",
        any(target_arch = "x86", target_arch = "x86_64")
    ),
    feature(abort_unwind)
)]
#![cfg_attr(windows, feature(windows_by_handle))]
#![cfg_attr(unix, feature(unix_mkfifo))]
#![cfg_attr(not(bootstrap), feature(open_options_nofollow))]
#![feature(array_try_from_fn)]
#![feature(clamp_to)]
#![feature(rustc_private)]
#![feature(default_field_values)]
#![feature(dirfd)]
#![feature(f16)]
#![feature(float_gamma)]
#![feature(float_erf)]
#![feature(map_try_insert)]
#![feature(try_blocks)]
#![feature(io_error_more)]
#![feature(io_error_inprogress)]
#![feature(io_error_input_output_error)]
#![feature(io_error_too_many_open_files)]
#![feature(seek_stream_len)]
#![feature(set_permissions_nofollow)]
#![feature(variant_count)]
#![feature(yeet_expr)]
#![feature(pointer_is_aligned_to)]
#![feature(unqualified_local_imports)]
#![feature(derive_coerce_pointee)]
#![feature(arbitrary_self_types)]
#![feature(macro_metavar_expr)]
#![feature(macro_metavar_expr_concat)]
#![feature(uint_carryless_mul)]
#![feature(rename_noreplace)]
// Configure clippy and other lints
#![allow(
    clippy::collapsible_if,
    clippy::needless_ifs,
    clippy::enum_variant_names,
    clippy::manual_map,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::new_without_default,
    clippy::single_match,
    clippy::useless_format,
    clippy::derive_partial_eq_without_eq,
    clippy::derived_hash_with_manual_eq,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::bool_to_int_with_if,
    clippy::needless_question_mark,
    clippy::needless_lifetimes,
    clippy::too_long_first_doc_paragraph,
    clippy::len_zero,
    clippy::while_let_loop,
    clippy::new_instead_of_clear,
    clippy::needless_late_init,
    // We are not implementing queries here so it's fine
    rustc::potential_query_instability,
)]
#![cfg_attr(not(unix), allow(clippy::permissions_set_readonly_false))]
#![warn(
    rust_2018_idioms,
    unqualified_local_imports,
    clippy::as_conversions,
    clippy::manual_let_else
)]
// Needed for rustdoc from bootstrap (with `-Znormalize-docs`).
#![recursion_limit = "256"]

// The rustc crates we need
extern crate rustc_abi;
extern crate rustc_apfloat;
extern crate rustc_ast;
extern crate rustc_attr_ir;
extern crate rustc_codegen_ssa;
extern crate rustc_const_eval;
extern crate rustc_data_structures;
extern crate rustc_errors;
extern crate rustc_hir;
extern crate rustc_hir_analysis;
extern crate rustc_index;
extern crate rustc_log;
extern crate rustc_middle;
extern crate rustc_session;
extern crate rustc_span;
extern crate rustc_structures;
extern crate rustc_symbol_mangling;
extern crate rustc_target;
// Linking `rustc_driver` pulls in the required  object code as the rest of the rustc crates are
// shipped only as rmeta files.
#[allow(unused_extern_crates)]
extern crate rustc_driver;

mod alloc;
mod alloc_addresses;
mod borrow_tracker;
mod clock;
mod concurrency;
mod data_structures;
mod diagnostics;
mod eval;
mod helpers;
mod intrinsics;
mod machine;
mod math;
mod meta_obj;
mod operator;
mod provenance_gc;
mod shims;
pub mod sym;

// Establish a "crate-wide prelude": we often import `crate::*`.
// Make all those symbols available in the same place as our own.
#[doc(no_inline)]
pub use rustc_const_eval::interpret::*;
// Resolve ambiguity.
#[doc(no_inline)]
pub use rustc_const_eval::interpret::{self, Provenance as _};
use rustc_data_structures::either::Either;
use rustc_log::tracing::{self, info, trace, warn};
use rustc_middle::ty::TyCtxt;
use rustc_span::{bug, span_bug};

#[cfg(all(feature = "native-lib", unix))]
pub mod native_lib {
    pub use crate::shims::{init_sv, register_retcode_sv};
}

// Type aliases that set the provenance parameter.
pub type Pointer = interpret::Pointer<Option<machine::Provenance>>;
pub type StrictPointer = interpret::Pointer<machine::Provenance>;
pub type Scalar = interpret::Scalar<machine::Provenance>;
pub type ImmTy<'tcx> = interpret::ImmTy<'tcx, machine::Provenance>;
pub type OpTy<'tcx> = interpret::OpTy<'tcx, machine::Provenance>;
pub type FnArg<'tcx> = interpret::FnArg<'tcx, machine::Provenance>;
pub type PlaceTy<'tcx> = interpret::PlaceTy<'tcx, machine::Provenance>;
pub type MPlaceTy<'tcx> = interpret::MPlaceTy<'tcx, machine::Provenance>;

pub use crate::alloc::MiriAllocBytes;
pub use crate::alloc_addresses::{EvalContextExt as _, ProvenanceMode};
pub use crate::borrow_tracker::stacked_borrows::{
    EvalContextExt as _, Item, Permission, Stack, Stacks,
};
pub use crate::borrow_tracker::tree_borrows::{EvalContextExt as _, Tree};
pub use crate::borrow_tracker::{
    BorTag, BorrowTrackerMethod, EvalContextExt as _, TreeBorrowsParams,
};
pub use crate::clock::{Deadline, Instant, MonotonicClock, TimeoutClock, TimeoutStyle};
pub use crate::concurrency::blocking_io::{
    BlockingIoInterest, BlockingIoManager, EvalContextExt as _, SourceFileDescription,
};
pub use crate::concurrency::data_race::{
    AtomicFenceOrd, AtomicReadOrd, AtomicRwOrd, AtomicWriteOrd, EvalContextExt as _,
};
pub use crate::concurrency::init_once::{EvalContextExt as _, InitOnceRef};
pub use crate::concurrency::scheduler::EvalContextExt as _;
pub use crate::concurrency::sync::{
    CondvarRef, EvalContextExt as _, MutexRef, RwLockRef, SemaphoreRef,
};
pub use crate::concurrency::thread::{
    BlockReason, DynUnblockCallback, EvalContextExt as _, StackEmptyCallback, ThreadId,
    ThreadManager, UnblockKind,
};
pub use crate::concurrency::{GenmcConfig, GenmcCtx, run_genmc_mode};
pub use crate::data_structures::dedup_range_map::DedupRangeMap;
pub use crate::data_structures::mono_hash_map::MonoHashMap;
pub use crate::diagnostics::{
    EvalContextExt as _, NonHaltingDiagnostic, TerminationInfo, report_result,
};
pub use crate::eval::{MiriConfig, MiriEntryFnType, create_ecx, entry_fn, eval_entry};
pub use crate::helpers::{EvalContextExt as _, ToU64 as _, ToUsize as _};
pub use crate::intrinsics::EvalContextExt as _;
pub use crate::machine::{
    AlignmentCheck, AllocExtra, BacktraceStyle, DynMachineCallback, FloatRoundingErrorMode,
    FrameExtra, IsolatedOp, MachineCallback, MemoryKind, MiriInterpCx, MiriInterpCxExt,
    MiriMachine, MiriMemoryKind, PrimitiveLayouts, Provenance, ProvenanceExtra, RejectOpWith,
    ValidationMode,
};
pub use crate::meta_obj::{EvalContextExt as _, MetaObj};
pub use crate::operator::EvalContextExt as _;
pub use crate::provenance_gc::{
    EvalContextExt as _, LiveAllocs, ProvenanceGcState, VisitProvenance, VisitWith,
};
pub use crate::shims::EmulateItemResult;
pub use crate::shims::cpu_affinity::MAX_CPUS;
pub use crate::shims::env::{EnvVars, EvalContextExt as _};
pub use crate::shims::extern_static::EvalContextExt as _;
pub use crate::shims::foreign_items::{DynSym, EvalContextExt as _};
pub use crate::shims::io_error::{EvalContextExt as _, IoError, LibcError};
pub use crate::shims::os_str::EvalContextExt as _;
pub use crate::shims::panic::EvalContextExt as _;
pub use crate::shims::readiness::{
    EvalContextExt as _, Readiness, ReadinessInterest, ReadinessUpdateFlags, ReadinessWatched,
    ReadinessWatcher,
};
pub use crate::shims::sig::EvalContextExt as _;
pub use crate::shims::time::EvalContextExt as _;
pub use crate::shims::tls::TlsData;
pub use crate::shims::unwind::{CatchUnwindData, EvalContextExt as _};

/// Insert rustc arguments at the beginning of the argument list that Miri wants to be
/// set per default, for maximal validation power.
/// Also disable the MIR pass that inserts an alignment check on every pointer dereference. Miri
/// does that too, and with a better error message.
pub const MIRI_DEFAULT_ARGS: &[&str] = &[
    "--cfg=miri",
    "-Zalways-encode-mir",
    "-Zextra-const-ub-checks",
    "-Zmir-preserve-ub",
    "-Zmir-opt-level=0",
    // Disable passes that add checks for language UB -- we get better diagnostics if
    // we let Miri do these checks.
    "-Zmir-enable-passes=-CheckAlignment,-CheckNull,-CheckEnums",
    // FIXME: Disable some passes to make higher opt levels also work.
    // - ReferencePropagation is incompatible with SB's ref-to-raw cast behavior.
    //   The fix here is to ditch SB and use TB instead but we're not yet ready for that.
    // - GVN is not yet adjusted for implicit retags during assignments.
    //   <https://github.com/rust-lang/rust/issues/165327>
    "-Zmir-enable-passes=-ReferencePropagation,-GVN",
    // Deduplicating diagnostics means we miss events when tracking what happens during an
    // execution. Let's not do that.
    "-Zdeduplicate-diagnostics=no",
];
