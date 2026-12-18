//! Codegen the MIR to the LLVM IR.
//!
//! Hopefully useful general knowledge about codegen:
//!
//! * There's no way to find out the [`Ty`] type of a [`Value`]. Doing so
//!   would be "trying to get the eggs out of an omelette" (credit:
//!   pcwalton). You can, instead, find out its [`llvm::Type`] by calling [`val_ty`],
//!   but one [`llvm::Type`] corresponds to many [`Ty`]s; for instance, `tup(int, int,
//!   int)` and `rec(x=int, y=int, z=int)` will have the same [`llvm::Type`].
//!
//! [`Ty`]: rustc_middle::ty::Ty
//! [`val_ty`]: crate::common::val_ty

use std::time::Instant;

use rustc_attr_ir::Linkage;
use rustc_codegen_ssa::ModuleCodegen;
use rustc_codegen_ssa::base::maybe_create_entry_wrapper;
use rustc_codegen_ssa::mono_item::MonoItemExt;
use rustc_codegen_ssa::traits::*;
use rustc_data_structures::small_c_str::SmallCStr;
use rustc_hir::def::DefKind;
use rustc_middle::dep_graph;
use rustc_middle::middle::codegen_fn_attrs::{CodegenFnAttrs, SanitizerFnAttrs};
use rustc_middle::mono::Visibility;
use rustc_middle::ty::TyCtxt;
use rustc_session::config::{DebugInfo, Offload};
use rustc_span::{SourceFileHash, StableSourceFileId, Symbol};
use rustc_target::spec::SanitizerSet;

use crate::builder::Builder;
use crate::builder::gpu_offload::OffloadGlobals;
use crate::context::CodegenCx;
use crate::llvm::{self, Value};
use crate::{ModuleLlvm, attributes};

pub(crate) struct ValueIter<'ll> {
    cur: Option<Value<'ll>>,
    step: unsafe extern "C" fn(Value<'ll>) -> Option<Value<'ll>>,
}

impl<'ll> Iterator for ValueIter<'ll> {
    type Item = Value<'ll>;

    fn next(&mut self) -> Option<Value<'ll>> {
        let old = self.cur;
        if let Some(old) = old {
            self.cur = unsafe { (self.step)(old) };
        }
        old
    }
}

pub(crate) fn iter_globals<'ll>(llmod: llvm::Module<'ll>) -> ValueIter<'ll> {
    unsafe { ValueIter { cur: llvm::LLVMGetFirstGlobal(llmod), step: llvm::LLVMGetNextGlobal } }
}

pub(crate) fn iter_global_aliases<'ll>(llmod: llvm::Module<'ll>) -> ValueIter<'ll> {
    unsafe {
        ValueIter { cur: llvm::LLVMGetFirstGlobalAlias(llmod), step: llvm::LLVMGetNextGlobalAlias }
    }
}

pub(crate) fn compile_codegen_unit(
    tcx: TyCtxt<'_>,
    cgu_name: Symbol,
    bitcode_needed: bool,
) -> (ModuleCodegen<ModuleLlvm>, u64) {
    let start_time = Instant::now();

    let dep_node = tcx.codegen_unit(cgu_name).codegen_dep_node(tcx);
    // With `-Zincremental-patch-lines`, the positions that the codegen unit reads are not
    // tracked, but saved and checked by the next session.
    let patch_lines = rustc_codegen_ssa::back::line_patch::enabled(tcx.sess);
    let mut files = Vec::new();
    let mut defs = Default::default();
    let (module, _) = tcx.dep_graph.with_task(
        dep_node,
        tcx,
        || {
            if patch_lines {
                let (module, read) = dep_graph::deferred_positions::collect(|| {
                    module_codegen(tcx, cgu_name, bitcode_needed, &mut files)
                });
                defs = read;
                module
            } else {
                module_codegen(tcx, cgu_name, bitcode_needed, &mut files)
            }
        },
        Some(dep_graph::hash_result),
    );
    if patch_lines {
        rustc_codegen_ssa::back::line_patch::write_positions(tcx, cgu_name.as_str(), &defs, &files);
    }
    let time_to_codegen = start_time.elapsed();

    // We assume that the cost to run LLVM on a CGU is proportional to
    // the time we needed for codegenning it.
    let cost = time_to_codegen.as_nanos() as u64;

    fn module_codegen(
        tcx: TyCtxt<'_>,
        cgu_name: Symbol,
        needs_bitcode: bool,
        files: &mut Vec<(StableSourceFileId, SourceFileHash)>,
    ) -> ModuleCodegen<ModuleLlvm> {
        let cgu = tcx.codegen_unit(cgu_name);
        let _prof_timer =
            tcx.prof.generic_activity_with_arg_recorder("codegen_module", |recorder| {
                recorder.record_arg(cgu_name.to_string());
                recorder.record_arg(cgu.size_estimate().to_string());
            });
        // Instantiate monomorphizations without filling out definitions yet...
        let llvm_module = ModuleLlvm::new(tcx, cgu_name.as_str());
        llvm_module.with_module_refs(|module_refs| {
            let mut cx = CodegenCx::new(tcx, cgu, module_refs, needs_bitcode);

            // Declare and store globals shared by all offload kernels
            //
            // These globals are left in the LLVM-IR host module so all kernels can access them.
            // They are necessary for correct offload execution. We do this here to simplify the
            // `offload` intrinsic, avoiding the need for tracking whether it's the first
            // intrinsic call or not.
            let has_host_offload =
                cx.sess().opts.unstable_opts.offload.iter().any(|o| matches!(o, Offload::Host));
            if has_host_offload && !cx.sess().target.is_like_gpu {
                cx.offload_globals.replace(Some(OffloadGlobals::declare(&cx)));
            }

            let mono_items = cx.codegen_unit.items_in_deterministic_order(cx.tcx);
            for &(mono_item, data) in &mono_items {
                mono_item.predefine::<Builder<'_, '_, '_>>(
                    &mut cx,
                    cgu_name.as_str(),
                    data.linkage,
                    data.visibility,
                );
            }

            // ... and now that we have everything pre-defined, fill out those definitions.
            for &(mono_item, item_data) in &mono_items {
                mono_item.define::<Builder<'_, '_, '_>>(&mut cx, cgu_name.as_str(), item_data);
            }

            // Collect constants in the crate and emit debuginfo for them
            if cgu.is_primary()
                && tcx.sess.opts.debuginfo == DebugInfo::Full
                && cx.sess().opts.unstable_opts.debug_info_const_items
            {
                for def_id in tcx
                    .hir_free_items()
                    .filter(|i| {
                        tcx.def_kind(i.owner_id) == DefKind::Const
                            && !tcx.generics_of(i.owner_id).own_requires_monomorphization()
                    })
                    .map(|i| i.owner_id.to_def_id())
                {
                    cx.codegen_const(def_id)
                }
            }

            // If this codegen unit contains the main function, also create the
            // wrapper here
            if let Some(entry) =
                maybe_create_entry_wrapper::<Builder<'_, '_, '_>>(&cx, cx.codegen_unit)
            {
                let mut attrs =
                    attributes::sanitize_attrs(&cx, tcx, SanitizerFnAttrs::default(), None, None);
                // When pointer authentication is enabled, ensure that the ptrauth-* attributes are
                // also attached to the entry wrapper.
                //
                // FIXME(jchlanda) If it ever becomes necessary to ensure that all compiler
                // generated functions receive the ptrauth-* attributes, `declare_fn` or
                // `declare_raw_fn` could be used to provide those.
                if cx.sess().pointer_authentication() {
                    let cfg = cx.sess().pointer_auth_config.as_ref().unwrap();
                    for ptrauth_attr in cfg.fn_attrs() {
                        attrs.push(llvm::CreateAttrString(cx.llcx, ptrauth_attr));
                    }
                }
                attributes::apply_to_llfn(entry, llvm::AttributePlace::Function, &attrs);
            }

            // Define Objective-C module info and module flags. Note, the module info will
            // also be added to the `llvm.compiler.used` variable, created later.
            //
            // These are only necessary when we need the linker to do its Objective-C-specific
            // magic. We could theoretically do it unconditionally, but at a slight cost to linker
            // performance in the common case where it's unnecessary.
            if !cx.objc_classrefs.borrow().is_empty() || !cx.objc_selrefs.borrow().is_empty() {
                if cx.objc_abi_version() == 1 {
                    cx.define_objc_module_info();
                }
                cx.add_objc_module_flags();
            }

            if cx.sess().pointer_authentication() {
                let cfg = cx.sess().pointer_auth_config.as_ref().unwrap();

                let aarch64_elf_pauthabi_version =
                    cfg.calculate_pauth_abi_version(&cx.sess().target);
                if aarch64_elf_pauthabi_version != 0 {
                    cx.add_ptrauth_pauthabi_version_and_platform_flags(
                        aarch64_elf_pauthabi_version,
                    );
                }
                if cfg.elf_got {
                    cx.add_ptrauth_elf_got_flag();
                }
                if cx.sess().pointer_authentication_functions().is_some() {
                    cx.add_ptrauth_sign_personality_flag();
                }
            }

            // Finalize code coverage by injecting the coverage map. Note, the coverage map will
            // also be added to the `llvm.compiler.used` variable, created next.
            if cx.sess().instrument_coverage() {
                cx.coverageinfo_finalize();
            }

            // Create the llvm.used variable.
            if !cx.used_statics.is_empty() {
                cx.create_used_variable_impl(c"llvm.used", &cx.used_statics);
            }

            // Create the llvm.compiler.used variable.
            {
                let compiler_used_statics = cx.compiler_used_statics.borrow();
                if !compiler_used_statics.is_empty() {
                    cx.create_used_variable_impl(c"llvm.compiler.used", &compiler_used_statics);
                }
            }

            // Run replace-all-uses-with for statics that need it. This must
            // happen after the llvm.used variables are created.
            for &(old_g, new_g) in cx.statics_to_rauw().borrow().iter() {
                unsafe {
                    llvm::LLVMReplaceAllUsesWith(old_g, new_g);
                    llvm::LLVMDeleteGlobal(old_g);
                }
            }

            // Finalize debuginfo
            if cx.sess().opts.debuginfo != DebugInfo::None {
                if let Some(dbg_cx) = &cx.dbg_cx {
                    files.extend(dbg_cx.created_file_ids.borrow().iter().copied());
                }
                cx.debuginfo_finalize();
            }
        });

        ModuleCodegen::new_regular(cgu_name.to_string(), llvm_module)
    }

    (module, cost)
}

pub(crate) fn set_link_section<'ll>(llval: Value<'ll>, attrs: &CodegenFnAttrs) {
    let Some(sect) = attrs.link_section else { return };
    let buf = SmallCStr::new(sect.as_str());
    llvm::set_section(llval, &buf);
}

pub(crate) fn linkage_to_llvm(linkage: Linkage) -> llvm::Linkage {
    match linkage {
        Linkage::External => llvm::Linkage::ExternalLinkage,
        Linkage::AvailableExternally => llvm::Linkage::AvailableExternallyLinkage,
        Linkage::LinkOnceAny => llvm::Linkage::LinkOnceAnyLinkage,
        Linkage::LinkOnceODR => llvm::Linkage::LinkOnceODRLinkage,
        Linkage::WeakAny => llvm::Linkage::WeakAnyLinkage,
        Linkage::WeakODR => llvm::Linkage::WeakODRLinkage,
        Linkage::Internal => llvm::Linkage::InternalLinkage,
        Linkage::ExternalWeak => llvm::Linkage::ExternalWeakLinkage,
    }
}

pub(crate) fn visibility_to_llvm(linkage: Visibility) -> llvm::Visibility {
    match linkage {
        Visibility::Default => llvm::Visibility::Default,
        Visibility::Hidden => llvm::Visibility::Hidden,
        Visibility::Protected => llvm::Visibility::Protected,
    }
}

pub(crate) fn set_variable_sanitizer_attrs<'ll>(llval: Value<'ll>, attrs: &CodegenFnAttrs) {
    if attrs.sanitizers.disabled.contains(SanitizerSet::ADDRESS)
        || attrs.sanitizers.disabled.contains(SanitizerSet::KERNELADDRESS)
    {
        unsafe { llvm::LLVMRustSetNoSanitizeAddress(llval) };
    }
    if attrs.sanitizers.disabled.contains(SanitizerSet::HWADDRESS)
        || attrs.sanitizers.disabled.contains(SanitizerSet::KERNELHWADDRESS)
    {
        unsafe { llvm::LLVMRustSetNoSanitizeHWAddress(llval) };
    }
}
