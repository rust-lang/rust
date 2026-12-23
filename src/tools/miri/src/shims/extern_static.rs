//! Provides the `extern static` that this platform expects.

use rustc_ast::Mutability;
use rustc_attr_ir::Linkage;
use rustc_hir::def::DefKind;
use rustc_middle::ty::Instance;
use rustc_middle::ty::layout::HasTypingEnv;
use rustc_span::Symbol;
use rustc_span::def_id::DefId;
use rustc_target::spec::{Env, Os};

use super::ShimmedSymbol;
use crate::*;

impl<'tcx> MiriMachine<'tcx> {
    fn add_extern_static(ecx: &mut MiriInterpCx<'tcx>, name: &str, ptr: Pointer) {
        // This got just allocated, so there definitely is a pointer here.
        let ptr = ptr.into_pointer_or_addr().unwrap();
        ecx.machine.shims.register_static(Symbol::intern(name), ptr);
    }

    fn alloc_extern_static(
        ecx: &mut MiriInterpCx<'tcx>,
        name: &str,
        val: ImmTy<'tcx>,
    ) -> InterpResult<'tcx, Pointer> {
        let place = ecx.allocate(val.layout, MiriMemoryKind::ExternStatic.into())?;
        ecx.write_immediate(*val, &place)?;
        Self::add_extern_static(ecx, name, place.ptr());
        interp_ok(place.ptr())
    }

    /// Make `ptr` available as a weak symbol with the given name.
    fn add_weak_symbol(
        ecx: &mut MiriInterpCx<'tcx>,
        name: &str,
        ptr: Pointer,
    ) -> InterpResult<'tcx> {
        // Allocate the extra indirection place and add it to the map.
        let layout = ecx.machine.layouts.unit_ptr_mut;
        let place = ecx.allocate(layout, MiriMemoryKind::ExternStatic.into())?;
        ecx.write_scalar(Scalar::from_maybe_pointer(ptr, ecx), &place)?;
        let weak_ptr = place.ptr().into_pointer_or_addr().unwrap();
        ecx.machine.extern_statics_imports.try_insert(Symbol::intern(name), weak_ptr).unwrap();
        interp_ok(())
    }

    /// Extern statics that are initialized with function pointers to the symbols of the same name.
    fn weak_fn_symbols(ecx: &mut MiriInterpCx<'tcx>, names: &[&str]) -> InterpResult<'tcx> {
        for name in names {
            let name = Symbol::intern(name);
            let shim = ecx.machine.shims.get(name);
            assert!(
                matches!(shim, Some(ShimmedSymbol::Function(_))),
                "{name} is not a dynamically invokable function"
            );
            let ptr = ecx.fn_ptr(FnVal::Other(DynSym(name)));
            Self::add_weak_symbol(ecx, name.as_str(), ptr.into())?;
        }
        interp_ok(())
    }

    /// Sets up the "extern statics" for this machine.
    pub fn init_extern_statics(ecx: &mut MiriInterpCx<'tcx>) -> InterpResult<'tcx> {
        if ecx.target_os_is_unix() {
            // "environ" is mandated by POSIX.
            let environ = ecx.machine.env_vars.unix().environ();
            Self::add_extern_static(ecx, "environ", environ);
            // We also provide it as a weak symbol, which is needed on FreeBSD.
            Self::add_weak_symbol(ecx, "environ", environ)?;
        }

        match &ecx.tcx.sess.target.os {
            Os::Linux => {
                Self::weak_fn_symbols(
                    ecx,
                    &["copy_file_range", "getrandom", "gettid", "renameat2", "statx", "strlen"],
                )?;
                if let Some(ShimmedSymbol::Function(_)) =
                    ecx.machine.shims.get(Symbol::intern("__futimens64"))
                {
                    Self::weak_fn_symbols(ecx, &["__futimens64"])?;
                }
                if ecx.tcx.sess.target.env == Env::Gnu {
                    Self::weak_fn_symbols(ecx, &["__cxa_thread_atexit_impl"])?;
                    // The __dso_handle symbol just marks a unique global address.
                    let val = ImmTy::from_int(0, ecx.machine.layouts.u8);
                    let ptr = Self::alloc_extern_static(ecx, "__dso_handle", val)?;
                    // We also need a weak symbol for `__dso_handle`.
                    Self::add_weak_symbol(ecx, "__dso_handle", ptr)?;
                }
            }
            Os::Android => {
                Self::weak_fn_symbols(
                    ecx,
                    &[
                        "signal",
                        "getrandom",
                        "gettid",
                        "futimens",
                        "utimensat",
                        "preadv",
                        "pwritev",
                        "renameat2",
                    ],
                )?;
            }
            Os::Windows => {
                // "_tls_used"
                // This is some obscure hack that is part of the Windows TLS story. It's a `u8`.
                let val = ImmTy::from_int(0, ecx.machine.layouts.u8);
                Self::alloc_extern_static(ecx, "_tls_used", val)?;
            }
            Os::Illumos | Os::Solaris => {
                Self::weak_fn_symbols(ecx, &["pthread_setname_np"])?;
            }
            _ => {} // No "extern statics" supported on this target.
        }

        // Also initialize `missing_weak_symbol`.
        let place = ecx.allocate(ecx.machine.layouts.usize, MiriMemoryKind::ExternStatic.into())?;
        ecx.write_int(0, &place)?;
        ecx.machine.extern_static_weak_import_default =
            Some(place.ptr().into_pointer_or_addr().unwrap());

        interp_ok(())
    }
}

impl<'tcx> EvalContextExt<'tcx> for crate::MiriInterpCx<'tcx> {}
pub trait EvalContextExt<'tcx>: crate::MiriInterpCxExt<'tcx> {
    fn extern_static_pointer(&self, def_id: DefId) -> InterpResult<'tcx, StrictPointer> {
        let ecx = self.eval_context_ref();

        let link_name = Symbol::intern(ecx.tcx.symbol_name(Instance::mono(*ecx.tcx, def_id)).name);
        let def_ty = ecx.tcx.type_of(def_id).instantiate_identity().skip_norm_wip();
        let extern_decl_layout =
            ecx.tcx.layout_of(ecx.typing_env().as_query_input(def_ty)).unwrap();

        // Look up the `ptr` in the right map, depending on whether this is an "import"
        // static or a real one.
        let ptr = if ecx.tcx.codegen_fn_attrs(def_id).import_linkage.is_some() {
            ecx.machine.extern_statics_imports.get(&link_name).cloned()
        } else {
            match ecx.machine.shims.get(link_name) {
                Some(ShimmedSymbol::Function(_)) =>
                    throw_ub_format!(
                        "attempting to use shimmed function `{link_name}` as data via `extern static`"
                    ),
                Some(ShimmedSymbol::StaticData(ptr)) => Some(ptr),
                None => None,
            }
        };
        if let Some(ptr) = ptr {
            ecx.check_shim_symbol_clash(link_name)?;
            // Various parts of the engine rely on `get_alloc_info` for size and alignment
            // information. That uses the type information of this static.
            // Make sure it matches the Miri allocation for this.
            let Provenance::Concrete { alloc_id, .. } = ptr.provenance else {
                panic!("extern_statics cannot contain wildcards")
            };
            let info = ecx.get_alloc_info(alloc_id);
            if extern_decl_layout.size > info.size || extern_decl_layout.align > info.align {
                throw_ub_format!(
                    "extern static `{link_name}` has been declared as `{krate}::{name}` \
                    with a size of {decl_size} bytes and alignment of {decl_align} bytes, \
                    but Miri emulates it via an extern static shim \
                    with a size of {shim_size} bytes and alignment of {shim_align} bytes",
                    name = ecx.tcx.def_path_str(def_id),
                    krate = ecx.tcx.crate_name(def_id.krate),
                    decl_size = extern_decl_layout.size.bytes(),
                    decl_align = extern_decl_layout.align.bytes(),
                    shim_size = info.size.bytes(),
                    shim_align = info.align.bytes(),
                )
            }
            interp_ok(ptr)
        } else if let Some(linkage) = ecx.tcx.codegen_fn_attrs(def_id).import_linkage {
            if linkage != Linkage::ExternalWeak || ecx.machine.error_on_unknown_optional_symbols {
                throw_unsup_format!(
                    "encountered unknown symbol {link_name} with linkage {linkage:?}"
                );
            }
            // Symbols with weak linkage default to null if they are not defined. However we can't
            // create new allocations here. On the plus side we know rustc rejects non-ptr-sized
            // weak statics so we can just use a single global "null" allocation for all of them.
            // The memory we are assigning this address to is anyway somewhat "fake", it's an
            // indirection introduced by how Rust represents external symbols with linkage (see
            // <https://github.com/rust-lang/rust/issues/156468>). So we can just specify that such
            // memory does not have unique addresses, despite being technically a `static`.
            assert_eq!(
                extern_decl_layout.size,
                ecx.tcx.data_layout.pointer_size(),
                "non-pointer-sized weak static"
            );
            interp_ok(
                ecx.machine
                    .extern_static_weak_import_default
                    .expect("`missing_weak_symbol` should have been initialized"),
            )
        } else {
            // Look for a Rust static with this symbol name in the crate graph.
            let Some(instance) = ecx.lookup_exported_static(link_name)? else {
                throw_unsup_format!("extern static `{link_name}` is not supported by Miri");
            };
            // Evaluate the static to get its allocation.
            let place = ecx.eval_global(instance)?;
            let static_ptr = place.ptr().into_pointer_or_addr().unwrap();
            // Validate the allocation matches the declared size and alignment.
            let alloc_id = static_ptr.provenance.get_alloc_id().unwrap();
            let info = ecx.get_alloc_info(alloc_id);
            if extern_decl_layout.size > info.size || extern_decl_layout.align > info.align {
                throw_ub_format!(
                    "extern static `{link_name}` has been declared as `{krate}::{name}` \
                    with a size of {decl_size} bytes and alignment of {decl_align} bytes, \
                    but the exported static with that name has a size of {shim_size} bytes and \
                    alignment of {shim_align} bytes",
                    name = ecx.tcx.def_path_str(def_id),
                    krate = ecx.tcx.crate_name(def_id.krate),
                    decl_size = extern_decl_layout.size.bytes(),
                    decl_align = extern_decl_layout.align.bytes(),
                    shim_size = info.size.bytes(),
                    shim_align = info.align.bytes(),
                )
            }
            // Check that the mutability of the declared static matches that of the backing.
            // If the backing static can be modified (because it is a `static mut`, or because
            // it is a `static` whose type has interior mutability) while the declaration here
            // is a non-mut `static` with a `Freeze` type, then the compiler's assumption that
            // the value never changes may be violated, so this may cause UB.
            // This is somehow defensive, as the allocation might be mutable but no mutation
            // ever happens, but this is probably the most precise thing we can do.
            // Specially, the second case is very defensive and we may be able to lift it.
            let DefKind::Static { mutability, .. } = ecx.tcx.def_kind(def_id) else {
                unreachable!("`{def_id:?}` is not a static");
            };
            let decl_is_mut =
                !(mutability == Mutability::Not && ecx.type_is_freeze(extern_decl_layout.ty));
            let backing_is_mut = ecx.get_alloc_mutability(alloc_id)? == Mutability::Mut;
            if !decl_is_mut && backing_is_mut {
                throw_ub_format!(
                    "extern static `{krate}::{name}` is declared as an immutable `static`, \
                    but the backing static is mutable",
                    name = ecx.tcx.def_path_str(def_id),
                    krate = ecx.tcx.crate_name(def_id.krate),
                )
            }
            if decl_is_mut && !backing_is_mut {
                throw_ub_format!(
                    "extern static `{krate}::{name}` is declared as an mutable `static`, \
                    but the backing static is immutable",
                    name = ecx.tcx.def_path_str(def_id),
                    krate = ecx.tcx.crate_name(def_id.krate),
                )
            }
            interp_ok(static_ptr)
        }
    }
}
