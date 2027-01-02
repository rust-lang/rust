use std::ops::Range;

#[cfg(feature = "master")]
use gccjit::{FnAttribute, VarAttribute, Visibility};
use gccjit::{Function, GlobalKind, LValue, RValue, ToRValue, Type};
use rustc_abi::{self as abi, Align, HasDataLayout, Primitive, Size, WrappingRange};
use rustc_attr_ir::Linkage;
use rustc_codegen_ssa::traits::{
    BaseTypeCodegenMethods, ConstCodegenMethods, StaticCodegenMethods,
};
use rustc_hir::def::DefKind;
use rustc_hir::def_id::LOCAL_CRATE;
use rustc_log::tracing::trace;
use rustc_middle::middle::codegen_fn_attrs::{CodegenFnAttrFlags, CodegenFnAttrs};
use rustc_middle::mir::interpret::{
    self, ConstAllocation, CtfeProvenance, ErrorHandled, Scalar as InterpScalar, read_target_uint,
};
use rustc_middle::mono::MonoItem;
use rustc_middle::ty::Instance;
use rustc_middle::ty::layout::{HasTypingEnv as _, LayoutOf};
use rustc_span::def_id::DefId;
use rustc_span::{bug, span_bug};

use crate::common::bytes_type_in_context;
use crate::context::CodegenCx;
use crate::diagnostics::SymbolAlreadyDefined;
use crate::type_::struct_attributes;
use crate::type_of::LayoutGccExt;

pub(crate) fn const_alloc_to_gcc<'gcc, 'tcx>(
    cx: &CodegenCx<'gcc, 'tcx>,
    alloc: ConstAllocation<'_>,
) -> RValue<'gcc> {
    // We ignore the alignment for the purpose of deduping RValues
    // The alignment is not handled / used in any way by `const_alloc_to_gcc`,
    // so it is OK to overwrite it here.
    let mut mock_alloc = alloc.inner().clone();
    mock_alloc.align = rustc_abi::Align::MAX;
    // Check if the rvalue is already in the cache - if so, just return it directly.
    if let Some(res) = cx.const_cache.borrow().get(&mock_alloc) {
        return *res;
    }
    // Rvalue not in the cache - convert and add it.
    let res = crate::consts::const_alloc_to_gcc_uncached(cx, alloc);
    cx.const_cache.borrow_mut().insert(mock_alloc, res);
    res
}

fn set_global_alignment<'gcc, 'tcx>(
    cx: &CodegenCx<'gcc, 'tcx>,
    gv: LValue<'gcc>,
    mut align: Align,
) {
    // The target may require greater alignment for globals than the type does.
    // Note: GCC and Clang also allow `__attribute__((aligned))` on variables,
    // which can force it to be smaller. Rust doesn't support this yet.
    if let Some(min_global) = cx.sess().target.min_global_align {
        align = Ord::max(align, min_global);
    }
    gv.set_alignment(align.bytes() as i32);
}

impl<'gcc, 'tcx> StaticCodegenMethods for CodegenCx<'gcc, 'tcx> {
    fn static_addr_of(&self, alloc: ConstAllocation<'_>, kind: Option<&str>) -> RValue<'gcc> {
        let cv = const_alloc_to_gcc(self, alloc);
        let align = alloc.inner().align;

        if let Some(&mut (variable, ref mut global_align)) =
            self.const_globals.borrow_mut().get_mut(&cv)
        {
            // `set_alignment` replaces the alignment, which is on the global's type and thus not
            // reported by `get_alignment`: only raise it, or a smaller use would lower it.
            if align > *global_align
                && let Some(global_variable) = self.global_lvalues.borrow().get(&variable)
            {
                global_variable.set_alignment(align.bytes() as i32);
                *global_align = align;
            }
            return variable;
        }
        let global_value = self.static_addr_of_mut(cv, align, kind);
        #[cfg(feature = "master")]
        self.global_lvalues
            .borrow()
            .get(&global_value)
            .expect("`static_addr_of_mut` did not add the global to `self.global_lvalues`")
            .global_set_readonly();
        self.const_globals.borrow_mut().insert(cv, (global_value, align));
        global_value
    }

    fn codegen_static(&mut self, def_id: DefId) {
        let attrs = self.tcx.codegen_fn_attrs(def_id);

        let Ok((value, alloc)) = codegen_static_initializer(self, def_id) else {
            // Error has already been reported
            return;
        };
        let alloc = alloc.inner();

        // boolean SSA values are i1, but they have to be stored in i8 slots,
        // otherwise some LLVM optimization passes don't work as expected
        let val_llty = self.val_ty(value);
        if val_llty == self.type_i1() {
            unimplemented!();
        };

        let is_thread_local = attrs.flags.contains(CodegenFnAttrFlags::THREAD_LOCAL);
        let global = self.get_static_inner(def_id, val_llty);

        assert_eq!(
            global.to_rvalue().get_type(),
            val_llty,
            "`predefine_static` declared this global with a type its initializer does not have"
        );

        // NOTE: Alignment from attributes has already been applied to the allocation.
        set_global_alignment(self, global, alloc.align);

        global.global_set_initializer_rvalue(value);

        // As an optimization, all shared statics which do not have interior
        // mutability are placed into read-only memory.
        if alloc.mutability.is_not() {
            #[cfg(feature = "master")]
            global.global_set_readonly();
        }

        if is_thread_local {
            // Do not allow LLVM to change the alignment of a TLS on macOS.
            //
            // By default a global's alignment can be freely increased.
            // This allows LLVM to generate more performant instructions
            // e.g., using load-aligned into a SIMD register.
            //
            // However, on macOS 10.10 or below, the dynamic linker does not
            // respect any alignment given on the TLS (radar 24221680).
            // This will violate the alignment assumption, and causing segfault at runtime.
            //
            // This bug is very easy to trigger. In `println!` and `panic!`,
            // the `LOCAL_STDOUT`/`LOCAL_STDERR` handles are stored in a TLS,
            // which the values would be `mem::replace`d on initialization.
            // The implementation of `mem::replace` will use SIMD
            // whenever the size is 32 bytes or higher. LLVM notices SIMD is used
            // and tries to align `LOCAL_STDOUT`/`LOCAL_STDERR` to a 32-byte boundary,
            // which macOS's dyld disregarded and causing crashes
            // (see issues #51794, #51758, #50867, #48866 and #44056).
            //
            // To workaround the bug, we trick LLVM into not increasing
            // the global's alignment by explicitly assigning a section to it
            // (equivalent to automatically generating a `#[link_section]` attribute).
            // See the comment in the `GlobalValue::canIncreaseAlignment()` function
            // of `lib/IR/Globals.cpp` for why this works.
            //
            // When the alignment is not increased, the optimized `mem::replace`
            // will use load-unaligned instructions instead, and thus avoiding the crash.
            //
            // We could remove this hack whenever we decide to drop macOS 10.10 support.
            if self.tcx.sess.target.options.is_like_darwin {
                // The `inspect` method is okay here because we checked for provenance, and
                // because we are doing this access to inspect the final interpreter state
                // (not as part of the interpreter execution).
                //
                // FIXME: This check requires that the (arbitrary) value of undefined bytes
                // happens to be zero. Instead, we should only check the value of defined bytes
                // and set all undefined bytes to zero if this allocation is headed for the
                // BSS.
                unimplemented!();
            }
        }

        // Wasm statics with custom link sections get special treatment as they
        // go into custom sections of the wasm executable. The exception to this
        // is the `.init_array` section which are treated specially by the wasm linker.
        if self.tcx.sess.target.is_like_wasm
            && attrs
                .link_section
                .map(|link_section| !link_section.as_str().starts_with(".init_array"))
                .unwrap_or(true)
        {
            if let Some(_section) = attrs.link_section {
                unimplemented!();
            }
        } else if let Some(_section) = attrs.link_section {
            #[cfg(feature = "master")]
            global.add_attribute(VarAttribute::Section(_section.as_str()));
        }

        self.apply_used_attribute(global, attrs);
    }

    fn codegen_const(&mut self, _def_id: DefId) {}
}

impl<'gcc, 'tcx> CodegenCx<'gcc, 'tcx> {
    /// Ensure this global is not elided by the linker even if it appears unused.
    ///
    /// This corresponds to `#[used(linker)]`.
    pub fn mark_linker_used_global(&self, global: LValue<'gcc>) {
        // We need to add the `used` C attribute in any case.
        self.mark_compiler_used_global(global);

        // Use the `retain` attribute so that this symbol is placed in an ELF section
        // with the `SHF_GNU_RETAIN` flag.
        //
        // Requires libgccjit to have been configured with an assembler supporting
        // `SHF_GNU_RETAIN`.
        #[cfg(feature = "master")]
        global.add_attribute(VarAttribute::Retain);
    }

    /// Ensure this global is not elided by the compiler even if it appears unused.
    ///
    /// This corresponds to `#[used(compiler)]`.
    pub fn mark_compiler_used_global(&self, _global: LValue<'gcc>) {
        #[cfg(feature = "master")]
        _global.add_attribute(VarAttribute::Used);
    }

    /// Marks static definitions as used, ignores static declarations.
    pub fn add_used_static(&self, def_id: DefId) {
        // GCC warns when applying the `used` attribute to static declarations, so skip them.
        let defined_in_current_codegen_unit =
            self.codegen_unit.items().contains_key(&MonoItem::Static(def_id));

        if defined_in_current_codegen_unit {
            self.mark_compiler_used_global(self.get_static(def_id));
        }
    }

    /// Ensure this function is not elided by the compiler even if it appears unused.
    pub fn mark_compiler_used_function(&self, _function: Function<'gcc>) {
        #[cfg(feature = "master")]
        _function.add_attribute(FnAttribute::Used);
    }

    /// Apply the `#[used(...)]` attribute from the codegen attributes to the global.
    fn apply_used_attribute(&self, global: LValue<'gcc>, attrs: &CodegenFnAttrs) {
        if attrs.flags.contains(CodegenFnAttrFlags::USED_LINKER) {
            // `USED_COMPILER` and `USED_LINKER` can't be used together.
            assert!(!attrs.flags.contains(CodegenFnAttrFlags::USED_COMPILER));

            self.mark_linker_used_global(global);
        }

        if attrs.flags.contains(CodegenFnAttrFlags::USED_COMPILER) {
            // `USED_COMPILER` and `USED_LINKER` can't be used together.
            assert!(!attrs.flags.contains(CodegenFnAttrFlags::USED_LINKER));

            self.mark_compiler_used_global(global);
        }
    }

    pub fn static_addr_of_mut(
        &self,
        cv: RValue<'gcc>,
        align: Align,
        kind: Option<&str>,
    ) -> RValue<'gcc> {
        let global = match kind {
            Some(kind) if !self.tcx.sess.fewer_names() => {
                let name = self.generate_local_symbol_name(kind);
                // FIXME(antoyo): check if it's okay that no link_section is set.

                let typ = self.val_ty(cv).get_aligned(align.bytes());
                self.declare_private_global(&name[..], typ)
            }
            _ => {
                let typ = self.val_ty(cv).get_aligned(align.bytes());
                self.declare_unnamed_global(typ)
            }
        };
        global.global_set_initializer_rvalue(cv);
        // FIXME(antoyo): set unnamed address.
        let rvalue = global.get_address(None);
        self.global_lvalues.borrow_mut().insert(rvalue, global);
        rvalue
    }

    pub fn get_static(&self, def_id: DefId) -> LValue<'gcc> {
        let instance = Instance::mono(self.tcx, def_id);
        let DefKind::Static { nested, .. } = self.tcx.def_kind(def_id) else { bug!() };
        // Nested statics do not have a type, so pick a random type and let `define_static` figure out
        // the gcc type from the actual evaluated initializer.
        let gcc_type = if nested {
            self.type_i8()
        } else {
            let ty = instance.ty(self.tcx, self.typing_env());
            self.layout_of(ty).gcc_type(self)
        };

        self.get_static_inner(def_id, gcc_type)
    }

    pub(crate) fn get_static_inner(&self, def_id: DefId, gcc_type: Type<'gcc>) -> LValue<'gcc> {
        let instance = Instance::mono(self.tcx, def_id);
        if let Some(&global) = self.instances.borrow().get(&instance) {
            trace!("used cached value");
            return global;
        }

        let defined_in_current_codegen_unit =
            self.codegen_unit.items().contains_key(&MonoItem::Static(def_id));
        assert!(
            !defined_in_current_codegen_unit,
            "consts::get_static() should always hit the cache for \
                 statics defined in the same CGU, but did not for `{:?}`",
            def_id
        );
        let sym = self.symbol_name(instance);
        let fn_attrs = self.tcx.codegen_fn_attrs(def_id);

        let global = if def_id.is_local() && !self.tcx.is_foreign_item(def_id) {
            if let Some(global) = self.get_declared_value(sym)
                && self.val_ty(global) != self.type_ptr_to(gcc_type)
            {
                span_bug!(self.tcx.def_span(def_id), "Conflicting types for static");
            }

            let is_tls = fn_attrs.flags.contains(CodegenFnAttrFlags::THREAD_LOCAL);
            let global = self.declare_global(
                sym,
                gcc_type,
                GlobalKind::Imported,
                is_tls,
                fn_attrs.link_section,
            );

            if !self.tcx.is_reachable_non_generic(def_id) {
                #[cfg(feature = "master")]
                global.add_attribute(VarAttribute::Visibility(Visibility::Hidden));
            }

            global
        } else {
            check_and_apply_linkage(self, def_id, fn_attrs, gcc_type, sym)
        };

        if !def_id.is_local() {
            let needs_dll_storage_attr = false; // FIXME(antoyo)

            // If this assertion triggers, there's something wrong with commandline
            // argument validation.
            debug_assert!(
                !(self.tcx.sess.opts.cg.linker_plugin_lto.enabled()
                    && self.tcx.sess.target.options.is_like_msvc
                    && self.tcx.sess.opts.cg.prefer_dynamic)
            );

            if needs_dll_storage_attr {
                // This item is external but not foreign, i.e., it originates from an external Rust
                // crate. Since we don't know whether this crate will be linked dynamically or
                // statically in the final application, we always mark such symbols as 'dllimport'.
                // If final linkage happens to be static, we rely on compiler-emitted __imp_ stubs
                // to make things work.
                //
                // However, in some scenarios we defer emission of statics to downstream
                // crates, so there are cases where a static with an upstream DefId
                // is actually present in the current crate. We can find out via the
                // is_codegened_item query.
                if !self.tcx.is_codegened_item(def_id) {
                    unimplemented!();
                }
            }
        }

        // FIXME(antoyo): set dll storage class.

        self.instances.borrow_mut().insert(instance, global);
        global
    }
}
/// One field of the packed struct that a constant allocation is lowered to.
enum AllocField {
    /// A run of bytes carrying no provenance.
    Bytes { range: Range<usize> },
    /// A pointer with provenance, occupying one target pointer worth of bytes.
    Pointer { offset: usize, prov: CtfeProvenance },
}

/// The field-by-field shape of `alloc`.
///
/// [`const_alloc_to_gcc_uncached`] and [`const_alloc_type`] have to agree exactly on this, down to
/// the empty trailing run an allocation ending on a pointer produces, so both derive the shape here
/// instead of each walking the allocation on its own.
fn alloc_fields(cx: &CodegenCx<'_, '_>, alloc: &interpret::Allocation) -> Vec<AllocField> {
    let pointer_size = cx.data_layout().pointer_size().bytes() as usize;
    let mut fields = Vec::with_capacity(alloc.provenance().ptrs().len() + 1);

    let mut next_offset = 0;
    for &(offset, prov) in alloc.provenance().ptrs().iter() {
        let offset = offset.bytes();
        assert_eq!(offset as usize as u64, offset);
        let offset = offset as usize;
        if offset > next_offset {
            push_byte_runs(&mut fields, next_offset..offset);
        }
        fields.push(AllocField::Pointer { offset, prov });
        next_offset = offset + pointer_size;
    }
    if alloc.len() >= next_offset {
        push_byte_runs(&mut fields, next_offset..alloc.len());
    }

    fields
}

/// `gcc_jit_context_new_array_from_bytes` rejects runs of `i32::MAX` bytes or more.
const MAX_BYTE_RUN_LEN: usize = i32::MAX as usize - 1;

fn push_byte_runs(fields: &mut Vec<AllocField>, range: Range<usize>) {
    let mut start = range.start;
    while range.end - start > MAX_BYTE_RUN_LEN {
        fields.push(AllocField::Bytes { range: start..start + MAX_BYTE_RUN_LEN });
        start += MAX_BYTE_RUN_LEN;
    }
    fields.push(AllocField::Bytes { range: start..range.end });
}

/// The type [`const_alloc_to_gcc`] gives `alloc`, computed without building any rvalue.
///
/// This lets `predefine_static` declare a static's global with the type its initializer will have,
/// so that the two never disagree. It must not reach for the rvalue of anything it points at:
/// during the predefine pass the pointee may not be declared yet, and `alloc_to_backend` would
/// declare it with the wrong type behind our back.
pub(crate) fn const_alloc_type<'gcc>(
    cx: &CodegenCx<'gcc, '_>,
    alloc: ConstAllocation<'_>,
) -> Type<'gcc> {
    let fields: Vec<_> = alloc_fields(cx, alloc.inner())
        .into_iter()
        .map(|field| match field {
            AllocField::Bytes { range } => bytes_type_in_context(cx, range.len()),
            AllocField::Pointer { prov, .. } => {
                let address_space = cx.tcx.global_alloc(prov.alloc_id()).address_space(cx);
                cx.type_i8p_ext(address_space)
            }
        })
        .collect();
    cx.type_struct(&fields, &struct_attributes(true, None))
}

/// Converts a given const alloc to a gcc Rvalue, without any caching or deduplication.
/// YOU SHOULD NOT call this function directly - that may break the semantics of Rust.
/// Use `const_data_from_alloc` instead.
pub(crate) fn const_alloc_to_gcc_uncached<'gcc>(
    cx: &CodegenCx<'gcc, '_>,
    alloc: ConstAllocation<'_>,
) -> RValue<'gcc> {
    let alloc = alloc.inner();
    let dl = cx.data_layout();
    let pointer_size = dl.pointer_size();

    let llvals: Vec<_> = alloc_fields(cx, alloc)
        .into_iter()
        .map(|field| match field {
            AllocField::Bytes { range } => {
                // This `inspect` is okay since we have checked that it is not within a pointer with
                // provenance, it is within the bounds of the allocation, and it doesn't affect
                // interpreter execution (we inspect the result after interpreter execution). Any
                // undef byte is replaced with some arbitrary byte value.
                //
                // FIXME: relay undef bytes to codegen as undef const bytes
                cx.const_bytes(alloc.inspect_with_uninit_and_ptr_outside_interpreter(range))
            }
            AllocField::Pointer { offset, prov } => {
                let ptr_offset = read_target_uint(
                    dl.endian,
                    // This `inspect` is okay since it is within the bounds of the allocation, it
                    // doesn't affect interpreter execution (we inspect the result after interpreter
                    // execution), and we properly interpret the provenance as a relocation pointer
                    // offset.
                    alloc.inspect_with_uninit_and_ptr_outside_interpreter(
                        offset..(offset + pointer_size.bytes() as usize),
                    ),
                )
                .expect("const_alloc_to_gcc_uncached: could not read relocation pointer")
                    as u64;

                let address_space = cx.tcx.global_alloc(prov.alloc_id()).address_space(cx);

                cx.scalar_to_backend(
                    InterpScalar::from_pointer(
                        interpret::Pointer::new(prov, Size::from_bytes(ptr_offset)),
                        &cx.tcx,
                    ),
                    abi::Scalar::Initialized {
                        value: Primitive::Pointer(address_space),
                        valid_range: WrappingRange::full(pointer_size),
                    },
                    cx.type_i8p_ext(address_space),
                )
            }
        })
        .collect();

    // FIXME(bjorn3) avoid wrapping in a struct when there is only a single element.
    cx.const_struct(&llvals, true)
}

fn codegen_static_initializer<'gcc, 'tcx>(
    cx: &CodegenCx<'gcc, 'tcx>,
    def_id: DefId,
) -> Result<(RValue<'gcc>, ConstAllocation<'tcx>), ErrorHandled> {
    let alloc = cx.tcx.eval_static_initializer(def_id)?;
    Ok((const_alloc_to_gcc(cx, alloc), alloc))
}

fn check_and_apply_linkage<'gcc, 'tcx>(
    cx: &CodegenCx<'gcc, 'tcx>,
    def_id: DefId,
    attrs: &CodegenFnAttrs,
    gcc_type: Type<'gcc>,
    sym: &str,
) -> LValue<'gcc> {
    let is_tls = attrs.flags.contains(CodegenFnAttrFlags::THREAD_LOCAL);
    if let Some(linkage) = attrs.import_linkage {
        // Whatever the flavour, an import is an undefined reference to a symbol defined elsewhere.
        let already_declared = cx.get_declared_value(sym).is_some();
        let global1 = cx.declare_global_with_linkage(sym, cx.type_i8(), GlobalKind::Imported);

        // Only `extern_weak` lets the symbol stay unresolved, in which case it reads as null.
        // Making an existing declaration weak would also weaken its other uses, or its definition.
        if linkage == Linkage::ExternalWeak && !already_declared {
            #[cfg(feature = "master")]
            global1.add_attribute(VarAttribute::Weak);
        }

        // Declare an internal global `extern_with_linkage_foo` which
        // is initialized with the address of `foo`.  If `foo` is
        // discarded during linking (for example, if `foo` has weak
        // linkage and there are no definitions), then
        // `extern_with_linkage_foo` will instead be initialized to
        // zero.
        let real_name =
            format!("_rust_extern_with_linkage_{:016x}_{sym}", cx.tcx.stable_crate_id(LOCAL_CRATE));
        let global2 = cx
            .define_global(&real_name, gcc_type, GlobalKind::Internal, is_tls, attrs.link_section)
            .unwrap_or_else(|| {
                cx.tcx.dcx().emit_fatal(SymbolAlreadyDefined {
                    span: cx.tcx.def_span(def_id),
                    symbol_name: sym,
                })
            });
        let value = cx.const_ptrcast(global1.get_address(None), gcc_type);
        global2.global_set_initializer_rvalue(value);
        global2
    } else {
        // Generate an external declaration.
        // FIXME(nagisa): investigate whether it can be changed into define_global

        // Thread-local statics in some other crate need to *always* be linked
        // against in a thread-local fashion, so we need to be sure to apply the
        // thread-local attribute locally if it was present remotely. If we
        // don't do this then linker errors can be generated where the linker
        // complains that one object files has a thread local version of the
        // symbol and another one doesn't.
        cx.declare_global(sym, gcc_type, GlobalKind::Imported, is_tls, attrs.link_section)
    }
}
