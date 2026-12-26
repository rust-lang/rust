//! Provides the `extern static` that this platform expects.

use rustc_abi::{Align, Size};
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

    /// Sets up the "extern statics" for this machine.
    pub fn init_extern_statics(ecx: &mut MiriInterpCx<'tcx>) -> InterpResult<'tcx> {
        if ecx.target_os_is_unix() {
            // "environ" is mandated by POSIX.
            let environ = ecx.machine.env_vars.unix().environ();
            Self::add_extern_static(ecx, "environ", environ);
        }

        match &ecx.tcx.sess.target.os {
            Os::Linux => {
                if ecx.tcx.sess.target.env == Env::Gnu {
                    // The __dso_handle symbol just marks a unique global address.
                    let val = ImmTy::from_int(0, ecx.machine.layouts.u8);
                    Self::alloc_extern_static(ecx, "__dso_handle", val)?;
                }
            }
            Os::Windows => {
                // "_tls_used"
                // This is some obscure hack that is part of the Windows TLS story. It's a `u8`.
                let val = ImmTy::from_int(0, ecx.machine.layouts.u8);
                Self::alloc_extern_static(ecx, "_tls_used", val)?;
            }
            _ => {} // No "extern statics" supported on this target.
        }

        // Also initialize `missing_weak_symbol`.
        let place = ecx.allocate(ecx.machine.layouts.usize, MiriMemoryKind::ExternStatic.into())?;
        ecx.write_int(0, &place)?;
        // ecx.machine.extern_static_weak_import_default =
        //     Some(place.ptr().into_pointer_or_addr().unwrap());

        interp_ok(())
    }
}

impl<'tcx> EvalContextExt<'tcx> for crate::MiriInterpCx<'tcx> {}
pub trait EvalContextExt<'tcx>: crate::MiriInterpCxExt<'tcx> {
    fn extern_static_pointer(&self, def_id: DefId) -> InterpResult<'tcx, Pointer> {
        let ecx = self.eval_context_ref();

        let link_name = Symbol::intern(ecx.tcx.symbol_name(Instance::mono(*ecx.tcx, def_id)).name);
        let def_ty = ecx.tcx.type_of(def_id).instantiate_identity().skip_norm_wip();
        let extern_decl_layout =
            ecx.tcx.layout_of(ecx.typing_env().as_query_input(def_ty)).unwrap();

        // Handle special linkages.
        // if let Some(linkage) = ecx.tcx.codegen_fn_attrs(def_id).import_linkage {
        //     match linkage {
        //         Linkage::ExternalWeak => {
        //             // At this point we behave basically like `dlsym`.
        //             // Let's see if this is a symbol we support
        //         }
        //         _ => {
        //             throw_unsup_format!("encountered `extern static` with unsupported linkage {linkage:?}");
        //         }
        //     }
        // }

        // Check if this is a symbol that we have a shim for.
        if let Some(shim) = ecx.machine.shims.get(link_name) {
            ecx.check_shim_symbol_clash(link_name)?;
            match shim {
                ShimmedSymbol::Function(_) => {
                    if extern_decl_layout.size > Size::ZERO || extern_decl_layout.align > Align::ONE
                    {
                        throw_ub_format!(
                            "extern static `{link_name}` has been declared as `{krate}::{name}` \
                            with a size of {decl_size} bytes and alignment of {decl_align} bytes, \
                            but Miri emulates it via an function shim with has no data and is not aligned",
                            name = ecx.tcx.def_path_str(def_id),
                            krate = ecx.tcx.crate_name(def_id.krate),
                            decl_size = extern_decl_layout.size.bytes(),
                            decl_align = extern_decl_layout.align.bytes(),
                        )
                    }
                    interp_ok(ecx.fn_ptr(FnVal::Other(DynSym(link_name))))
                }
                ShimmedSymbol::StaticData(ptr) => {
                    // Ensure the actual data is at least as big and as aligned as declared.
                    let Provenance::Concrete { alloc_id, .. } = ptr.provenance else {
                        panic!("extern_statics must have concrete provenance")
                    };
                    let info = ecx.get_alloc_info(alloc_id);
                    if extern_decl_layout.size > info.size || extern_decl_layout.align > info.align
                    {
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
                    interp_ok(ptr.into())
                }
            }
        } else if let Some(instance) = ecx.lookup_exported_static(link_name)? {
            // We found a Rust static with this symbol name in the crate graph.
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
            interp_ok(static_ptr.into())
        } else if let Some(linkage) = ecx.tcx.codegen_fn_attrs(def_id).import_linkage {
            if linkage != Linkage::ExternalWeak || ecx.machine.error_on_unknown_optional_symbols {
                throw_unsup_format!(
                    "encountered unknown symbol {link_name} with linkage {linkage:?}"
                );
            }
            // Symbols with weak linkage default to null if they are not defined.
            interp_ok(Pointer::null())
        } else {
            throw_unsup_format!("extern static `{link_name}` is not supported by Miri");
        }
    }
}
