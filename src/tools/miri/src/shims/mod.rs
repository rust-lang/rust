#![warn(clippy::arithmetic_side_effects)]

mod alloc;
mod backtrace;
mod files;
mod math;
#[cfg(all(feature = "native-lib", unix))]
pub mod native_lib;
mod unix;
mod windows;

pub mod cpu_affinity;
pub mod env;
pub mod extern_static;
pub mod foreign_items;
pub mod global_ctor;
pub mod io_error;
pub mod os_str;
pub mod panic;
pub mod readiness;
pub mod sig;
pub mod time;
pub mod tls;
pub mod unwind;

use std::rc::Rc;

use rustc_const_eval::interpret::InterpResult;
use rustc_data_structures::fx::FxHashMap;
use rustc_middle::ty::{Ty, TyCtxt};
use rustc_span::Symbol;
use rustc_target::callconv::FnAbi;
use rustc_target::spec::Os;

pub use self::cpu_affinity::CpuAffinityMask;
pub use self::files::{FdId, FdTable, FileDescription, FileDescriptionRef, WeakFileDescriptionRef};
use self::foreign_items::EvalContextExt as _;
#[cfg(all(feature = "native-lib", unix))]
pub use self::native_lib::trace::{init_sv, register_retcode_sv};
pub use self::unix::DirTable;
use self::unwind::EvalContextExt as _;
use crate::helpers::target_os_is_unix;
use crate::{MPlaceTy, MiriInterpCx, OpTy, StrictPointer, VisitProvenance};

/// Populate the shims table with function shims.
fn register_shims<'tcx>(tcx: TyCtxt<'tcx>, shims: &mut ShimTable<'tcx>) {
    // unwind.rs
    MiriInterpCx::register_miri_start_unwind(tcx, shims);
    MiriInterpCx::register__Unwind_RaiseException(tcx, shims);
    // foreign_items.rs
    MiriInterpCx::register_strlen(tcx, shims);

    // Platform-specific shims
    match &tcx.sess.target.os {
        _ if target_os_is_unix(tcx) => unix::register_shims(tcx, shims),
        Os::Windows => windows::register_shims(tcx, shims),
        _ => {}
    }
}

/// What needs to be done after emulating an item (a shim or an intrinsic) is done.
pub enum EmulateItemResult {
    /// The caller is expected to jump to the return block.
    NeedsReturn,
    /// The caller is expected to jump to the unwind block.
    NeedsUnwind,
    /// Jumping to the next block has already been taken care of.
    AlreadyJumped,
    /// The item is not supported.
    NotSupported,
}

impl EmulateItemResult {
    pub fn jump_to_next_block<'tcx, T: Default>(
        self,
        ecx: &mut crate::MiriInterpCx<'tcx>,
        dest: &crate::PlaceTy<'tcx>,
        ret: Option<rustc_middle::mir::BasicBlock>,
        unwind: Option<rustc_middle::mir::UnwindAction>,
        not_supported: impl FnOnce(&mut crate::MiriInterpCx<'tcx>) -> crate::InterpResult<'tcx, T>,
    ) -> crate::InterpResult<'tcx, T> {
        use crate::*;

        match self {
            EmulateItemResult::NeedsReturn => {
                trace!("{:?}", ecx.dump_place(dest));
                ecx.return_to_block(ret)?;
                interp_ok(T::default())
            }
            EmulateItemResult::NeedsUnwind => {
                // Jump to the unwind block to begin unwinding.
                ecx.unwind_to_block(unwind.unwrap())?;
                interp_ok(T::default())
            }
            EmulateItemResult::AlreadyJumped => interp_ok(T::default()),
            EmulateItemResult::NotSupported => not_supported(ecx),
        }
    }
}

// Since the majority of shims returns `EmulateItemResult::NeedsReturn`, we
// add this conversion such that those shims can return `InterpResult<'tcx, ()>`
// and the `()` gets implicitly converted into an `EmulateItemResult`.
impl From<()> for EmulateItemResult {
    fn from(_: ()) -> Self {
        EmulateItemResult::NeedsReturn
    }
}

/// Describes the signature of a call to a shimmed function.
pub struct ShimCall<'tcx, 'a> {
    pub link_name: Symbol,
    pub abi: &'a FnAbi<'tcx, Ty<'tcx>>,
    pub args: &'a [OpTy<'tcx>],
    pub dest: &'a MPlaceTy<'tcx>,
}

type Shim<'tcx> = Rc<
    dyn Fn(&mut MiriInterpCx<'tcx>, ShimCall<'tcx, '_>) -> InterpResult<'tcx, EmulateItemResult>
        + 'tcx,
>;

#[derive(Clone)]
enum ShimmedSymbol<'tcx> {
    /// The symbol belongs to a function and Miri contains a shim for it.
    Function(Shim<'tcx>),
    /// The symbol belongs to some extern static data.
    StaticData(StrictPointer),
}

pub struct ShimTable<'tcx>(FxHashMap<Symbol, ShimmedSymbol<'tcx>>);

impl<'tcx> ShimTable<'tcx> {
    pub fn new(tcx: TyCtxt<'tcx>) -> Self {
        let mut shims = ShimTable(FxHashMap::default());
        register_shims(tcx, &mut shims);
        shims
    }

    fn register_function(&mut self, name: Symbol, shim: Shim<'tcx>) {
        self.0
            .try_insert(name, ShimmedSymbol::Function(shim))
            .unwrap_or_else(|_| panic!("attempted to register multiple shims for `{name}`"));
    }

    fn register_static(&mut self, name: Symbol, ptr: StrictPointer) {
        self.0
            .try_insert(name, ShimmedSymbol::StaticData(ptr))
            .unwrap_or_else(|_| panic!("attempted to register multiple shims for `{name}`"));
    }

    fn get(&self, foreign_name: Symbol) -> Option<ShimmedSymbol<'tcx>> {
        self.0.get(&foreign_name).cloned()
    }
}

impl<'tcx> VisitProvenance for ShimTable<'tcx> {
    fn visit_provenance(&self, visit: &mut crate::VisitWith<'_>) {
        self.0.values().for_each(|shim| {
            match shim {
                ShimmedSymbol::Function(_) => {}
                ShimmedSymbol::StaticData(ptr) => ptr.visit_provenance(visit),
            }
        });
    }
}

/// Declares a shim, defining its registration function.
///
/// ```rust
/// declare_shim! {
///     name: poll,
///     sig: extern "C" fn(*libc::pollfd, libc::nfds_t, i32) -> i32
/// }
/// ```
///
/// This will create a function `register_poll` which will invoke `ecx.poll(args, dest)` when
/// a foreign function invocation on `poll` is encountered. `args` is the array of argument
/// operands and `dest` is the destination place of the foreign function invocation.
///
/// For variadic shims like `fcntl`, the macro generates a function `register_fcntl` which internally
/// invokes `ecx.fcntl(args, varargs, dest)` where the varargs are of type `Varargs`. Whether a shim
/// is variadic or not is determined based off the signature (i.e., whether it contains an `...` argument).
///
/// Besides the required `name` and `sig` "fields", the macro also supports some optional "fields":
///
/// - `call`: A closure-like "field" which allows customizing the handler for a shim. This is
///   useful when multiple shims share the same handler (e.g., in the case of `accept` and `accept4`):
///   ```rust
///   // `accept` doesn't have a `flags` argument, thus we add a `None` argument
///   // to the handler.
///   declare_shim! {
///       name: accept,
///       sig: extern "C" fn(i32, *libc::sockaddr, *libc::socklen_t) -> i32,
///       call: |ecx, args, dest| ecx.accept4(args, /* flags */ None, dest)
///   }
///   // `accept4` has a `flags` argument, thus we insert `Some(flags)` argument
///   // to the handler.
///   declare_shim! {
///       name: accept4,
///       sig: extern "C" fn(i32, *libc::sockaddr, *libc::socklen_t, i32) -> i32,
///       call: |ecx, [args @ .., flags], dest| ecx.accept4(args, Some(flags), dest)
///   }
///   ```
///   **Note**: If the shimmed function is variadic, the "closure" has an additional `varargs` "argument"
///   and thus it has the form `|ecx, args, varargs, dest|`.
///
/// - `available_on`: A closure-like "field" which returns whether the shim is available on the
///   current target ([`true`]) or not ([`false`]). For this, the closure has access to the current [`TyCtxt`].
///   ```rust
///   declare_shim! {
///       name: eventfd,
///       sig: extern "C" fn(u32, i32) -> i32,
///       // `eventfd` is only available on Linux, Android and Illumos.
///       available_on: |tcx| matches!(tcx.sess.target.os, Os::Linux | Os::Android | Os::Illumos),
///   }
///   ```
///
/// - `only_in_std`: A boolean "field" which specifies whether a shim is only available when being called
///   from the standard library. By default, this is [`false`].
///
/// - `link_name`: Some shim symbol names aren't valid Rust identifiers, thus passing their name via the `name` field
///   is not possible. For those cases, the `link_name` field can be used to specify the name of the shim's symbol as
///   a string literal. The `name` field is still used to generate the registration function and to determine the name
///   of the shim implementation function.
///   ```rust
///   // Rust identifiers aren't allowed to contain a `$`, we thus specify the symbol name in the `link_name` field.
///   declare_shim! {
///       name: fstat_inode64,
///       sig: extern "C" fn(i32, *libc::stat) -> i32,
///       link_name: "fstat$INODE64",
///       available_on: |tcx| matches!(tcx.sess.target.os, Os::MacOs),
///   }
///   // When the shim is called, `ecx.fstat_inode64` will be invoked.
///   // The registration function is still generated using the value of the `name` field:
///   MiriInterpCx::register_fstat_inode64(tcx, shims);
///   ```
#[macro_export]
macro_rules! declare_shim {
    (name: $name:ident, sig: $($rest:tt)*) => {
        declare_shim! { @sig $name [] [ /* placeholder `call` */ [] [_tcx /* available_on */ true] [/* only_in_std */ false] [/* link_name */ stringify!($name)]] ; $($rest)* }
    };

    // Since signatures can contain arbitrary token trees, we need to have a TT-mangler for them.
    // We consume everything into `sig` until we either encounter the start of a new "field"
    // (i.e., `, <ident>: <rest>`) or when only an optional trailing comma is left in the input.

    // Stop `sig` when the next token trees are the start of a new "field".
    (@sig $name:ident $sig:tt $defaults:tt ; , $field:ident : $($rest:tt)*) => {
        declare_shim! { @sig_collected $name $sig $defaults ; $field: $($rest)* }
    };
    // Stop `sig` when there is only an optional trailing comma left.
    (@sig $name:ident $sig:tt $defaults:tt ; $(,)?) => {
        declare_shim! { @sig_collected $name $sig $defaults ; }
    };
    // Consume a single token tree into `sig` and continue matching on the rest.
    (@sig $name:ident [$($sig:tt)*] $defaults:tt ; $tok:tt $($rest:tt)*) => {
        declare_shim! { @sig $name [$($sig)* $tok] $defaults ; $($rest)* }
    };
    // The signature has been fully collected. We now need to invoke `shim_sig_args_sep!` with the
    // arguments of the signature and a callback to extract whether the signature is variadic or not.
    (@sig_collected $name:ident [extern $abi:literal fn($($args:tt)*) -> $($ret:tt)*] $defaults:tt ; $($rest:tt)*) => {
        shim_sig_args_sep! {
            ecx: dummy_ecx,
            args: [$($args)*],
            callback: declare_shim!(@sig_resolved [$name [extern $abi fn($($args)*) -> $($ret)*] $defaults ; $($rest)*]),
        }
    };
    // Branch which is passed to `shim_sig_args_sep!` as a callback. We ignore the resolved arguments
    // since we only want to know whether the signature is variadic or not.
    (@sig_resolved [$name:ident $sig:tt $defaults:tt ; $($rest:tt)*] $_ecx:tt $_args:tt $variadic:tt) => {
        declare_shim! { @emit $name $variadic $sig $defaults ; $($rest)* }
    };

    // Since this is the earliest point where we know whether the signature is variadic or not, we can
    // set the default "value" of the `call` "field" here.

    // In the non-variadic case we invoke `ecx.<name>(args, dest)` by default.
    (@emit $name:ident [/* variadic */ false] $sig:tt [[] $($defaults:tt)*] ; $($rest:tt)*) => {
        declare_shim! { @emit $name [/* variadic */ false] $sig [[ecx args dest ecx.$name(args, dest)] $($defaults)*] ; $($rest)* }
    };
    // In the variadic case we invoke `ecx.<name>(args, varargs, dest)` by default.
    (@emit $name:ident [/* variadic */ true] $sig:tt [[] $($defaults:tt)*] ; $($rest:tt)*) => {
        declare_shim! { @emit $name [/* variadic */ true] $sig [[ecx args varargs dest ecx.$name(args, varargs, dest)] $($defaults)*] ; $($rest)* }
    };

    // For every optional "field" that is provided, overwrite the default "value" for that field
    // using the provided "value".

    // Handle the "call" field.
    // In the non-variadic case we don't have the `varargs` "closure" argument.
    (@emit $name:ident [/* variadic */ false] $sig:tt [$call:tt $($defaults:tt)*] ; call: |$ecx:ident, $args:tt, $dest:ident| $handler:expr $(, $($rest:tt)*)?) => {
        declare_shim! { @emit $name [/* variadic */ false] $sig [[$ecx $args $dest $handler] $($defaults)*] ; $($($rest)*)? }
    };
    // In the variadic case we also have the `varargs` "closure" argument.
    (@emit $name:ident [/* variadic */ true] $sig:tt [$call:tt $($defaults:tt)*] ; call: |$ecx:ident, $args:tt, $varargs:ident, $dest:ident| $handler:expr $(, $($rest:tt)*)?) => {
        declare_shim! { @emit $name [/* variadic */ true] $sig [[$ecx $args $varargs $dest $handler] $($defaults)*] ; $($($rest)*)? }
    };
    // We emit a compile error should one try to provide a "closure" without `varargs` for a variadic shim.
    (@emit $name:ident $variadic:tt $sig:tt $defaults:tt ; call: |$ecx:ident, $args:tt, $dest:ident| $handler:expr $(, $($rest:tt)*)?) => {
        compile_error!("expected signature `|ecx, args, varargs, dest|` for variadic shim, but got `|ecx, args, dest|`");
    };

    // Handle the "available_on" field.
    (@emit $name:ident $variadic:tt $sig:tt [$call:tt $_available_on:tt $($defaults:tt)*] ; available_on: |$tcx:ident| $available_on:expr $(, $($rest:tt)*)?) => {
        declare_shim! { @emit $name $variadic $sig [$call [$tcx $available_on] $($defaults)*] ; $($($rest)*)? }
    };
    // Handle the "only_in_std" field.
    (@emit $name:ident $variadic:tt $sig:tt [$call:tt $available_on:tt $_only_in_std:tt $($defaults:tt)*] ; only_in_std: $only_in_std:literal $(, $($rest:tt)*)?) => {
        declare_shim! { @emit $name $variadic $sig [$call $available_on [$only_in_std] $($defaults)*] ; $($($rest)*)? }
    };
    // Handle the "link_name" field.
    (@emit $name:ident $variadic:tt $sig:tt [$call:tt $available_on:tt $only_in_std:tt $_link_name:tt $($defaults:tt)*] ; link_name: $link_name:literal $(, $($rest:tt)*)?) => {
        declare_shim! { @emit $name $variadic $sig [$call $available_on $only_in_std [$link_name] $($defaults)*] ; $($($rest)*)? }
    };

    // When all "fields" are populated, we can emit the actual registration function.
    // The `sig` token trees are passed to the `shim_sig!` macro.

    (@emit $name:ident $variadic:tt [$($sig:tt)*] [[$ecx:ident $($args:tt)*] [$tcx:ident $available_on:expr] [$only_in_std:literal] [$link_name:expr]] ; ) => {
        #[allow(non_snake_case)]
        fn ${concat(register_, $name)}<'a>(
            #[allow(unused)] tcx: ::rustc_middle::ty::TyCtxt<'a>,
            shims: &mut $crate::shims::ShimTable<'a>
        ) {
            #[allow(unused)]
            use ::rustc_target::spec::{Arch, Env, Os}; // for `$available_on` to use

            let $tcx = tcx;
            if !$available_on { return; }

            let cell = ::std::cell::OnceCell::new();
            let eval_shim_sig: fn(&mut $crate::MiriInterpCx<'a>) -> _ =
                shim_sig!($($sig)*);

            shims.register_function(
                ::rustc_span::Symbol::intern($link_name),
                ::std::rc::Rc::new(move |$ecx, call| {
                    let shim_sig = cell.get_or_init(|| eval_shim_sig($ecx));

                    if $only_in_std && !$ecx.frame_in_std() {
                        return interp_ok($crate::EmulateItemResult::NotSupported)
                    }

                    declare_shim! { @emit_inner $variadic call shim_sig [$ecx $($args)*] }
                }),
            );
        }
    };

    // Depending on whether the signature is variadic or not, we need to emit different bodies for
    // the shim callback function.

    // In the non-variadic case, we internally use `call.check_sig`.
    (@emit_inner [/* variadic */ false] $call:ident $shim_sig:ident [$ecx:ident $args:tt $dest:ident $handler:expr]) => {
        let (args, ref $dest) = $call.check_sig($ecx, $shim_sig)?;
        let $args = args.each_ref();

        $crate::InterpResult::map($handler, $crate::EmulateItemResult::from)
    };
    // In the variadic case, we internally use `call.check_sig_variadic`.
    (@emit_inner [/* variadic */ true] $call:ident $shim_sig:ident [$ecx:ident $args:tt $varargs:tt $dest:ident $handler:expr])  => {
        let (args, $varargs, ref $dest) = $call.check_sig_variadic($ecx, $shim_sig)?;
        let $args = args.each_ref();

        $crate::InterpResult::map($handler, $crate::EmulateItemResult::from)
    };
}
