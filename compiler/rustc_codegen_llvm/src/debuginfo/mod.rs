#![doc = include_str!("doc.md")]

use std::cell::{OnceCell, RefCell};
use std::ops::Range;
use std::sync::Arc;
use std::{iter, ptr};

use libc::c_uint;
use metadata::create_subroutine_type;
use rustc_abi::Size;
use rustc_codegen_ssa::debuginfo::type_names;
use rustc_codegen_ssa::mir::debuginfo::VariableKind;
use rustc_codegen_ssa::mir::debuginfo::VariableKind::*;
use rustc_codegen_ssa::traits::*;
use rustc_data_structures::fx::FxHashMap;
use rustc_data_structures::unord::UnordMap;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{DefId, DefIdMap};
use rustc_middle::middle::codegen_fn_attrs::BtfTags;
use rustc_middle::ty::layout::{HasTypingEnv, LayoutOf};
use rustc_middle::ty::{self, GenericArgs, Instance, Ty, TypeVisitableExt, Unnormalized};
use rustc_session::Session;
use rustc_session::config::{self, DebugInfo};
use rustc_span::{
    BytePos, Pos, SourceFile, SourceFileAndLine, SourceFileHash, Span, StableSourceFileId, Symbol,
};
use rustc_target::callconv::FnAbi;
use rustc_target::spec::DebuginfoKind;
use smallvec::SmallVec;
use tracing::debug;

pub(crate) use self::di_builder::DIBuilderExt;
use self::metadata::{
    UNKNOWN_COLUMN_NUMBER, UNKNOWN_LINE_NUMBER, file_metadata, spanned_type_di_node, type_di_node,
};
pub(crate) use self::metadata::{build_const_var_di_node, build_global_var_di_node};
use self::namespace::mangled_name_of_instance;
use self::utils::{
    DIB, create_DIArray, debug_context, get_namespace_for_item, is_node_local_to_unit,
};
use crate::builder::Builder;
use crate::common::CodegenCx;
use crate::debuginfo::di_builder::DIBuilderBox;
use crate::llvm::debuginfo::{
    DIArray, DIFile, DIFlags, DILexicalBlock, DILocation, DISPFlags, DIScope, DISubprogram,
    DITemplateTypeParameter, DIType, DIVariable,
};
use crate::llvm::{self, Value};

mod btf;
mod di_builder;
mod dwarf_const;
mod gdb;
pub(crate) mod metadata;
mod namespace;
mod utils;

/// A context object for maintaining all state needed by the debuginfo module.
pub(crate) struct CodegenUnitDebugContext<'ll, 'tcx> {
    builder: DIBuilderBox<'ll>,
    created_files: RefCell<UnordMap<Option<(StableSourceFileId, SourceFileHash)>, &'ll DIFile>>,
    type_map: metadata::TypeMap<'ll, 'tcx>,
    adt_stack: RefCell<Vec<(DefId, GenericArgs<'tcx>)>>,
    namespace_map: RefCell<DefIdMap<&'ll DIScope>>,
    recursion_marker_type: OnceCell<&'ll DIType>,

    /// A cache that lets different functions (within this CGU) that contain the same inlined
    /// callee share a single `DISubprogram`.
    inlined_function_scopes: RefCell<FxHashMap<Instance<'tcx>, &'ll DIScope>>,

    /// Used alongside `inlined_function_scopes` to ensure that each `(subprogram, arg_index)` pair
    /// has just one `DILocalVariable`, which LLVM requires.
    ///
    /// Consider the following example.
    /// ```ignore (incomplete)
    /// #[inline] fn callee(x: &[u8]) { ... }
    /// fn f1(s: &[u8]) { callee(s) }
    /// fn f2(s: &mut [u8]) { callee(&*s) }
    /// fn f3(p: *const [u8]) { callee(unsafe { &*p }) }
    /// ```
    /// The `ReferencePropagation` pass eliminates reborrows, and we end up with a MIR local in
    /// each of `f1`, `f2`, and `f3` that `callee`'s parameter debuginfo points to. But each of
    /// those MIR locals has a different type: `&[u8]`, `&mut [u8]`, and `*const [u8]`. Naively, we
    /// would end up with three distinct `DILocalVariable` entries, each one claiming to be param 1
    /// of `callee`, identical except for their type. LLVM's debug verifier doesn't like this.
    ///
    /// With `params_seen`, we create a `DILocalVariable` for `f1` and then `f2` and `f3` reuse it.
    /// (Though it's not guaranteed `f1` will come first.) That means they get a slightly wrong
    /// type in the debugger (e.g. `&[u8]` instead of `&mut [u8]` in `f2`).
    params_seen: RefCell<FxHashMap<(&'ll DISubprogram, usize), &'ll DIVariable>>,

    /// BTF tags of the parameters of functions some of whose parameters are tagged, keyed by the
    /// function's `DISubprogram`. `create_dbg_var` only gets the scope, so this is how it finds
    /// the parameter's tags.
    btf_tagged_params: RefCell<FxHashMap<&'ll DIScope, &'tcx [BtfTags<'tcx>]>>,
}

impl<'ll, 'tcx> CodegenUnitDebugContext<'ll, 'tcx> {
    pub(crate) fn new(llmod: llvm::Module<'ll>, sess: &Session) -> Self {
        debug!("CodegenUnitDebugContext::new");

        match sess.target.debuginfo_kind {
            DebuginfoKind::Dwarf | DebuginfoKind::DwarfDsym => {
                // Debuginfo generation in LLVM by default uses a higher
                // version of dwarf than macOS currently understands. We can
                // instruct LLVM to emit an older version of dwarf, however,
                // for macOS to understand. For more info see #11352
                // This can be overridden using --llvm-opts -dwarf-version,N.
                // Android has the same issue (#22398)
                llvm::add_module_flag_u32(
                    llmod,
                    // In the case where multiple CGUs with different dwarf version
                    // values are being merged together, such as with cross-crate
                    // LTO, then we want to use the highest version of dwarf
                    // we can. This matches Clang's behavior as well.
                    llvm::ModuleFlagMergeBehavior::Max,
                    "Dwarf Version",
                    sess.dwarf_version(),
                );
            }
            DebuginfoKind::Pdb => {
                // Indicate that we want CodeView debug information
                llvm::add_module_flag_u32(
                    llmod,
                    llvm::ModuleFlagMergeBehavior::Warning,
                    "CodeView",
                    1,
                );
            }
        }

        // Prevent bitcode readers from deleting the debug info.
        llvm::add_module_flag_u32(
            llmod,
            llvm::ModuleFlagMergeBehavior::Warning,
            "Debug Info Version",
            unsafe { llvm::LLVMRustDebugMetadataVersion() },
        );

        let builder = DIBuilderBox::new(llmod);
        // DIBuilder inherits context from the module, so we'd better use the same one
        CodegenUnitDebugContext {
            builder,
            created_files: Default::default(),
            type_map: Default::default(),
            adt_stack: Default::default(),
            namespace_map: Default::default(),
            recursion_marker_type: OnceCell::new(),
            inlined_function_scopes: Default::default(),
            params_seen: Default::default(),
            btf_tagged_params: Default::default(),
        }
    }

    pub(crate) fn finalize(&self) {
        unsafe { llvm::LLVMDIBuilderFinalize(self.builder.as_ref()) };
    }
}

impl<'ll> Builder<'_, 'll, '_> {
    pub(crate) fn get_dbg_loc(&self) -> Option<&'ll DILocation> {
        unsafe { llvm::LLVMGetCurrentDebugLocation2(self.llbuilder()) }
    }
}

impl<'ll, 'tcx> CodegenCx<'ll, 'tcx> {
    fn wants_foreign_item_debuginfo(&self) -> bool {
        self.dbg_cx.is_some() && self.sess().opts.debuginfo == DebugInfo::Full
    }

    /// Attaches `DISubprogram` to a foreign function declaration `llfn`. `def_id`
    /// is the item that declares it: the foreign fn itself, or the foreign static
    /// holding its address for an `extern_weak` one.
    ///
    /// The `#[btf_decl_tag]`s of `def_id` go on the subprogram. For a foreign fn, its
    /// `#[btf_type_tag]`s apply to the return type, and the BTF tags of its parameters are
    /// applied as for a function with a body.
    pub(crate) fn dbg_declare_foreign_fn(
        &self,
        def_id: DefId,
        fn_abi: &FnAbi<'tcx, Ty<'tcx>>,
        llfn: Value<'ll>,
    ) {
        if !self.wants_foreign_item_debuginfo() {
            return;
        }

        let tcx = self.tcx;
        let span = tcx.def_span(def_id);
        let loc = self.lookup_debug_loc(span.lo());
        let file_metadata = file_metadata(self, &loc.file);

        // For an `extern_weak` static, there is no return type or parameter to tag.
        let (tagged_params, ret_type_tags) = match tcx.def_kind(def_id) {
            DefKind::Fn => {
                (btf::foreign_fn_tagged_params(tcx, def_id), btf::type_tags(tcx, def_id))
            }
            _ => (None, &[][..]),
        };
        let signature = get_function_signature(self, fn_abi, span, tagged_params, ret_type_tags);
        let function_type_metadata = create_subroutine_type(self, &signature);
        let name = llvm::get_value_name(llfn);

        let mut flags = DIFlags::FlagPrototyped;
        if fn_abi.ret.layout.is_uninhabited() {
            flags |= DIFlags::FlagNoReturn;
        }
        let mut spflags = DISPFlags::SPFlagZero;
        if self.sess().opts.optimize != config::OptLevel::No {
            spflags |= DISPFlags::SPFlagOptimized;
        }

        let subprogram = unsafe {
            llvm::LLVMRustDIBuilderCreateFunction(
                DIB(self),
                get_namespace_for_item(self, def_id),
                name.as_ptr(),
                name.len(),
                "".as_ptr(),
                0,
                file_metadata,
                loc.line,
                function_type_metadata,
                loc.line,
                flags,
                spflags,
                Some(llfn),
                create_DIArray(DIB(self), &[]),
                None,
                btf::decl_tag_annotations(self, btf::decl_tags(tcx, def_id)),
            )
        };

        // A declaration has no parameter variables of its own. Like Clang does for extern
        // functions on BPF, create them to carry the parameters' `#[btf_decl_tag]`s. `DIBuilder`
        // attaches them to the subprogram's retained nodes, from which the BPF backend emits the
        // `DECL_TAG`s.
        let Some(params) = tagged_params else { return };
        if params.iter().all(|param| param.decl_tags.is_empty()) {
            return;
        }
        let names = tcx.fn_arg_idents(def_id);
        for (i, (param, ty)) in iter::zip(params, &signature[1..]).enumerate() {
            let Some(ty) = ty else { continue };
            let name = names.get(i).copied().flatten().map(|ident| ident.name);
            let name = name.as_ref().map_or("", |name| name.as_str());
            unsafe {
                llvm::LLVMRustDIBuilderCreateParameterVariable(
                    DIB(self),
                    subprogram,
                    name.as_ptr(),
                    name.len(),
                    (i + 1) as c_uint,
                    file_metadata,
                    loc.line,
                    ty,
                    true, // (preserve descriptor during optimizations)
                    DIFlags::FlagZero,
                    btf::decl_tag_annotations(self, param.decl_tags),
                );
            }
        }
    }

    /// Attaches a non-defining `DIGlobalVariable` of type `ty` to `global`, the declaration of
    /// a foreign static. `def_id` is the item that declares it, as for `dbg_declare_foreign_fn`;
    /// for an `extern_weak` static, `ty` is the type it points to.
    pub(crate) fn dbg_declare_foreign_static(
        &self,
        def_id: DefId,
        ty: Option<Ty<'tcx>>,
        global: Value<'ll>,
    ) {
        if self.wants_foreign_item_debuginfo() {
            metadata::build_extern_global_var_di_node(self, def_id, ty, global);
        }
    }
}

fn get_function_signature<'ll, 'tcx>(
    cx: &CodegenCx<'ll, 'tcx>,
    fn_abi: &FnAbi<'tcx, Ty<'tcx>>,
    span: Span,
    tagged_params: Option<&'tcx [BtfTags<'tcx>]>,
    ret_type_tags: &[Symbol],
) -> Vec<Option<&'ll llvm::Metadata>> {
    if cx.sess().opts.debuginfo != DebugInfo::Full {
        return vec![];
    }

    let mut signature = Vec::with_capacity(fn_abi.args.len() + 1);

    // Return type -- llvm::DIBuilder wants this at index 0
    signature.push(if fn_abi.ret.layout.ty.is_unit() {
        None
    } else {
        // Like for tagged parameters, the BTF `FUNC_PROTO` return type is derived from this, so a
        // tagged return pointer has to be created here.
        Some(btf::tagged_type_di_node(cx, ret_type_tags, fn_abi.ret.layout.ty, span))
    });

    // Arguments types
    if cx.sess().target.is_like_msvc {
        // FIXME(#42800):
        // There is a bug in MSDIA that leads to a crash when it encounters
        // a fixed-size array of `u8` or something zero-sized in a
        // function-type (see #40477).
        // As a workaround, we replace those fixed-size arrays with a
        // pointer-type. So a function `fn foo(a: u8, b: [u8; 4])` would
        // appear as `fn foo(a: u8, b: *const u8)` in debuginfo,
        // and a function `fn bar(x: [(); 7])` as `fn bar(x: *const ())`.
        // This transformed type is wrong, but these function types are
        // already inaccurate due to ABI adjustments (see #42800).
        signature.extend(fn_abi.args.iter().map(|arg| {
            let t = arg.layout.ty;
            let t = match t.kind() {
                ty::Array(ct, _) if (ct == cx.tcx.types.u8) || cx.layout_of(ct).is_zst() => {
                    Ty::new_imm_ptr(cx.tcx, ct)
                }
                _ => t,
            };
            Some(spanned_type_di_node(cx, t, span))
        }));
    } else {
        signature.extend(
            fn_abi.args.iter().map(|arg| Some(spanned_type_di_node(cx, arg.layout.ty, span))),
        );
    }

    // The BTF `FUNC_PROTO` of a function is derived from this subroutine type, so tagged pointer
    // parameters have to show up here and not just on the parameter variables.
    if let Some(params) = tagged_params {
        for (i, (param, arg)) in iter::zip(params, &fn_abi.args).enumerate() {
            signature[i + 1] =
                Some(btf::tagged_type_di_node(cx, param.type_tags, arg.layout.ty, span));
        }
    }

    signature
}

impl<'ll, 'tcx> DebugInfoBuilderMethods<'tcx> for Builder<'_, 'll, 'tcx> {
    fn dbg_scope_fn(
        &mut self,
        instance: Instance<'tcx>,
        fn_abi: &FnAbi<'tcx, Ty<'tcx>>,
        maybe_definition_llfn: Option<Value<'ll>>,
    ) -> &'ll DIScope {
        let tcx = self.tcx;

        // If `maybe_definition_llfn` is `None` then it's an inlined callee. Reuse the previously
        // generated scope for that callee, if there is one.
        if maybe_definition_llfn.is_none()
            && let Some(scope) = debug_context(self).inlined_function_scopes.borrow().get(&instance)
        {
            return scope;
        }

        let def_id = instance.def_id();
        let (containing_scope, is_method) = get_containing_scope(self, instance);
        let span = tcx.def_span(def_id);
        let loc = self.lookup_debug_loc(span.lo());
        let file_metadata = file_metadata(self, &loc.file);

        let tagged_params = btf::tagged_params(tcx, instance);
        let ret_type_tags = btf::ret_type_tags(tcx, instance);

        let function_type_metadata = create_subroutine_type(
            self,
            &get_function_signature(self, fn_abi, span, tagged_params, ret_type_tags),
        );

        let mut name = String::with_capacity(64);
        type_names::push_item_name(tcx, def_id, false, &mut name);

        // Find the enclosing function, in case this is a closure.
        let enclosing_fn_def_id = tcx.typeck_root_def_id(def_id);

        // We look up the generics of the enclosing function and truncate the args
        // to their length in order to cut off extra stuff that might be in there for
        // closures or coroutines.
        let generics = tcx.generics_of(enclosing_fn_def_id);
        let args = instance.args.truncate_to(tcx, generics);

        let name_args = if is_method {
            // If this is an inherent method, we don't want to include the generics
            // of the type itself, only of the method, so we skip the first `parent_count`
            // args.
            // We cannot do this for other functions (e.g., trait impl methods) because
            // multiple functions may exist in the same namespace with the same name,
            // differing only by their generics.
            tcx.mk_args(&args.as_slice()[generics.parent_count..])
        } else {
            args
        };
        type_names::push_generic_args(
            tcx,
            tcx.normalize_erasing_regions(self.typing_env(), Unnormalized::new_wip(name_args)),
            &mut name,
        );

        let template_parameters = get_template_parameters(self, generics, args);

        let linkage_name = &mangled_name_of_instance(self, instance).name;
        // Omit the linkage_name if it is the same as subprogram name.
        let linkage_name = if &name == linkage_name { "" } else { linkage_name };

        // FIXME(eddyb) does this need to be separate from `loc.line` for some reason?
        let scope_line = loc.line;

        let mut flags = DIFlags::FlagPrototyped;

        if fn_abi.ret.layout.is_uninhabited() {
            flags |= DIFlags::FlagNoReturn;
        }

        let mut spflags = DISPFlags::SPFlagDefinition;
        if is_node_local_to_unit(self, def_id) {
            spflags |= DISPFlags::SPFlagLocalToUnit;
        }
        if self.sess().opts.optimize != config::OptLevel::No {
            spflags |= DISPFlags::SPFlagOptimized;
        }
        if let Some((id, _)) = tcx.entry_fn(()) {
            if id == def_id {
                spflags |= DISPFlags::SPFlagMainSubprogram;
            }
        }

        // When we're adding a method to a type DIE, we only want a DW_AT_declaration there, because
        // LLVM LTO can't unify type definitions when a child DIE is a full subprogram definition.
        // When we use this `decl` below, the subprogram definition gets created at the CU level
        // with a DW_AT_specification pointing back to the type's declaration.
        let decl = is_method.then(|| unsafe {
            llvm::LLVMRustDIBuilderCreateMethod(
                DIB(self),
                containing_scope,
                name.as_ptr(),
                name.len(),
                linkage_name.as_ptr(),
                linkage_name.len(),
                file_metadata,
                loc.line,
                function_type_metadata,
                flags,
                spflags & !DISPFlags::SPFlagDefinition,
                template_parameters,
            )
        });

        let subprogram = unsafe {
            llvm::LLVMRustDIBuilderCreateFunction(
                DIB(self),
                containing_scope,
                name.as_ptr(),
                name.len(),
                linkage_name.as_ptr(),
                linkage_name.len(),
                file_metadata,
                loc.line,
                function_type_metadata,
                scope_line,
                flags,
                spflags,
                maybe_definition_llfn,
                template_parameters,
                decl,
                btf::decl_tag_annotations(self.cx, btf::decl_tags(tcx, def_id)),
            )
        };
        if maybe_definition_llfn.is_none() {
            debug_context(self).inlined_function_scopes.borrow_mut().insert(instance, subprogram);
        }
        if let Some(params) = tagged_params {
            debug_context(self).btf_tagged_params.borrow_mut().insert(subprogram, params);
        }

        return subprogram;

        fn get_template_parameters<'ll, 'tcx>(
            cx: &CodegenCx<'ll, 'tcx>,
            generics: &ty::Generics,
            args: GenericArgs<'tcx>,
        ) -> &'ll DIArray {
            if args.terms().next().is_none() {
                return create_DIArray(DIB(cx), &[]);
            }

            // Again, only create type information if full debuginfo is enabled
            let template_params: Vec<_> = if cx.sess().opts.debuginfo == DebugInfo::Full {
                let names = get_parameter_names(cx, generics);
                iter::zip(args, names)
                    .filter_map(|(kind, name)| {
                        // FIXME: debug info for consts (using `createTemplateValueParameter`?)
                        kind.as_type().map(|ty| {
                            let actual_type = cx.tcx.normalize_erasing_regions(
                                cx.typing_env(),
                                Unnormalized::new_wip(ty),
                            );
                            let actual_type_metadata = type_di_node(cx, actual_type);
                            Some(cx.create_template_type_parameter(
                                name.as_str(),
                                actual_type_metadata,
                            ))
                        })
                    })
                    .collect()
            } else {
                vec![]
            };

            create_DIArray(DIB(cx), &template_params)
        }

        fn get_parameter_names(cx: &CodegenCx<'_, '_>, generics: &ty::Generics) -> Vec<Symbol> {
            let mut names = generics.parent.map_or_else(Vec::new, |def_id| {
                get_parameter_names(cx, cx.tcx.generics_of(def_id))
            });
            names.extend(generics.own_params.iter().map(|param| param.name));
            names
        }

        /// Returns a scope, plus `true` if that's a type scope for "class" methods,
        /// otherwise `false` for plain namespace scopes.
        fn get_containing_scope<'ll, 'tcx>(
            cx: &CodegenCx<'ll, 'tcx>,
            instance: Instance<'tcx>,
        ) -> (&'ll DIScope, bool) {
            // First, let's see if this is a method within an inherent impl. Because
            // if yes, we want to make the result subroutine DIE a child of the
            // subroutine's self-type.
            // For trait method impls we still use the "parallel namespace"
            // strategy
            if let Some(imp_def_id) = cx.tcx.inherent_impl_of_assoc(instance.def_id()) {
                let impl_self_ty = cx.tcx.instantiate_and_normalize_erasing_regions(
                    instance.args,
                    cx.typing_env(),
                    cx.tcx.type_of(imp_def_id),
                );

                // Only "class" methods are generally understood by LLVM,
                // so avoid methods on other types (e.g., `<*mut T>::null`).
                if let ty::Adt(def, ..) = impl_self_ty.kind()
                    && !def.is_box()
                {
                    // Again, only create type information if full debuginfo is enabled
                    if cx.sess().opts.debuginfo == DebugInfo::Full && !impl_self_ty.has_param() {
                        return (type_di_node(cx, impl_self_ty), true);
                    } else {
                        return (namespace::item_namespace(cx, def.did()), false);
                    }
                }
            }

            let scope = namespace::item_namespace(
                cx,
                DefId {
                    krate: instance.def_id().krate,
                    index: cx
                        .tcx
                        .def_key(instance.def_id())
                        .parent
                        .expect("get_containing_scope: missing parent?"),
                },
            );
            (scope, false)
        }
    }

    fn dbg_create_lexical_block(
        &mut self,
        pos: BytePos,
        parent_scope: &'ll DIScope,
    ) -> &'ll DIScope {
        let loc = self.lookup_debug_loc(pos);
        let file_metadata = file_metadata(self, &loc.file);
        unsafe {
            llvm::LLVMDIBuilderCreateLexicalBlock(
                DIB(self),
                parent_scope,
                file_metadata,
                loc.line,
                loc.col,
            )
        }
    }

    fn dbg_location_clone_with_discriminator(
        &mut self,
        loc: &'ll DILocation,
        discriminator: u32,
    ) -> Option<&'ll DILocation> {
        unsafe { llvm::LLVMRustDILocationCloneWithBaseDiscriminator(loc, discriminator) }
    }

    fn dbg_loc(
        &mut self,
        scope: &'ll DIScope,
        inlined_at: Option<&'ll DILocation>,
        span: Span,
    ) -> &'ll DILocation {
        let (line, col) = if span.is_dummy() {
            (0, 0)
        } else {
            let DebugLoc { line, col, .. } = self.lookup_debug_loc(span.lo());
            (line, col)
        };

        unsafe { llvm::LLVMDIBuilderCreateDebugLocation(self.llcx, line, col, scope, inlined_at) }
    }

    fn extend_scope_to_file(
        &mut self,
        scope_metadata: &'ll DIScope,
        file: &rustc_span::SourceFile,
    ) -> &'ll DILexicalBlock {
        metadata::extend_scope_to_file(self, scope_metadata, file)
    }

    // FIXME(eddyb) find a common convention for all of the debuginfo-related
    // names (choose between `dbg`, `debug`, `debuginfo`, `debug_info` etc.).
    fn create_dbg_var(
        &mut self,
        variable_name: Symbol,
        variable_type: Ty<'tcx>,
        scope_metadata: &'ll DIScope,
        variable_kind: VariableKind,
        span: Span,
    ) -> &'ll DIVariable {
        let mut opt_subprogram = None;
        match variable_kind {
            ArgumentVariable(arg_index) => {
                // `scope_metadata` must be a local scope. The `params_seen` key must be a
                // `DISubprogram`.
                let subprogram = unsafe { llvm::LLVMRustGetDISubprogram(scope_metadata) };
                if let Some(var) =
                    debug_context(self).params_seen.borrow().get(&(subprogram, arg_index))
                {
                    return var;
                }
                opt_subprogram = Some(subprogram);
            }
            LocalVariable => {}
        }

        let loc = self.lookup_debug_loc(span.lo());
        let file_metadata = file_metadata(self, &loc.file);

        let tagged_param = match (variable_kind, opt_subprogram) {
            (ArgumentVariable(arg_index), Some(subprogram)) => debug_context(self)
                .btf_tagged_params
                .borrow()
                .get(&subprogram)
                .and_then(|params| params.get(arg_index.checked_sub(1)?).copied()),
            _ => None,
        };

        let type_metadata = match tagged_param {
            Some(param) => btf::tagged_type_di_node(self, param.type_tags, variable_type, span),
            None => spanned_type_di_node(self, variable_type, span),
        };

        let align = self.align_of(variable_type);

        let name = variable_name.as_str();

        match variable_kind {
            ArgumentVariable(arg_index) => {
                let var = unsafe {
                    llvm::LLVMRustDIBuilderCreateParameterVariable(
                        DIB(self),
                        scope_metadata,
                        name.as_ptr(),
                        name.len(),
                        arg_index as c_uint,
                        file_metadata,
                        loc.line,
                        type_metadata,
                        true, // (preserve descriptor during optimizations)
                        DIFlags::FlagZero,
                        tagged_param
                            .and_then(|param| btf::decl_tag_annotations(self.cx, param.decl_tags)),
                    )
                };
                debug_context(self)
                    .params_seen
                    .borrow_mut()
                    .insert((opt_subprogram.unwrap(), arg_index), var);
                var
            }
            LocalVariable => unsafe {
                llvm::LLVMDIBuilderCreateAutoVariable(
                    DIB(self),
                    scope_metadata,
                    name.as_ptr(),
                    name.len(),
                    file_metadata,
                    loc.line,
                    type_metadata,
                    llvm::Bool::TRUE, // (preserve descriptor during optimizations)
                    DIFlags::FlagZero,
                    align.bits() as u32,
                )
            },
        }
    }

    // FIXME(eddyb) find a common convention for all of the debuginfo-related
    // names (choose between `dbg`, `debug`, `debuginfo`, `debug_info` etc.).
    fn dbg_var_addr(
        &mut self,
        dbg_var: &'ll DIVariable,
        dbg_loc: &'ll DILocation,
        variable_alloca: Self::Value,
        direct_offset: Size,
        indirect_offsets: &[Size],
        fragment: &Option<Range<Size>>,
    ) {
        use dwarf_const::{DW_OP_LLVM_fragment, DW_OP_deref, DW_OP_plus_uconst};

        // Convert the direct and indirect offsets and fragment byte range to address ops.
        let mut addr_ops = SmallVec::<[u64; 8]>::new();

        if direct_offset.bytes() > 0 {
            addr_ops.push(DW_OP_plus_uconst);
            addr_ops.push(direct_offset.bytes());
        }
        for &offset in indirect_offsets {
            addr_ops.push(DW_OP_deref);
            if offset.bytes() > 0 {
                addr_ops.push(DW_OP_plus_uconst);
                addr_ops.push(offset.bytes());
            }
        }
        if let Some(fragment) = fragment {
            // `DW_OP_LLVM_fragment` takes as arguments the fragment's
            // offset and size, both of them in bits.
            addr_ops.push(DW_OP_LLVM_fragment);
            addr_ops.push(fragment.start.bits());
            addr_ops.push((fragment.end - fragment.start).bits());
        }

        let di_builder = DIB(self.cx());
        let addr_expr = di_builder.create_expression(&addr_ops);
        unsafe {
            llvm::LLVMDIBuilderInsertDeclareRecordAtEnd(
                di_builder,
                variable_alloca,
                dbg_var,
                addr_expr,
                dbg_loc,
                self.llbb(),
            )
        };
    }

    fn dbg_var_value(
        &mut self,
        dbg_var: &'ll DIVariable,
        dbg_loc: &'ll DILocation,
        value: Self::Value,
        direct_offset: Size,
        indirect_offsets: &[Size],
        fragment: &Option<Range<Size>>,
    ) {
        use dwarf_const::{DW_OP_LLVM_fragment, DW_OP_deref, DW_OP_plus_uconst, DW_OP_stack_value};

        // Convert the direct and indirect offsets and fragment byte range to address ops.
        let mut addr_ops = SmallVec::<[u64; 8]>::new();

        if direct_offset.bytes() > 0 {
            addr_ops.push(DW_OP_plus_uconst);
            addr_ops.push(direct_offset.bytes());
            addr_ops.push(DW_OP_stack_value);
        }
        for &offset in indirect_offsets {
            addr_ops.push(DW_OP_deref);
            if offset.bytes() > 0 {
                addr_ops.push(DW_OP_plus_uconst);
                addr_ops.push(offset.bytes());
            }
        }
        if let Some(fragment) = fragment {
            // `DW_OP_LLVM_fragment` takes as arguments the fragment's
            // offset and size, both of them in bits.
            addr_ops.push(DW_OP_LLVM_fragment);
            addr_ops.push(fragment.start.bits());
            addr_ops.push((fragment.end - fragment.start).bits());
        }

        let di_builder = DIB(self.cx());
        let addr_expr = unsafe {
            llvm::LLVMDIBuilderCreateExpression(di_builder, addr_ops.as_ptr(), addr_ops.len())
        };
        unsafe {
            llvm::LLVMDIBuilderInsertDbgValueRecordAtEnd(
                di_builder,
                value,
                dbg_var,
                addr_expr,
                dbg_loc,
                self.llbb(),
            );
        }
    }

    fn set_dbg_loc(&mut self, dbg_loc: &'ll DILocation) {
        unsafe {
            llvm::LLVMSetCurrentDebugLocation2(self.llbuilder(), dbg_loc);
        }
    }

    fn clear_dbg_loc(&mut self) {
        unsafe {
            llvm::LLVMSetCurrentDebugLocation2(self.llbuilder(), ptr::null());
        }
    }

    fn insert_reference_to_gdb_debug_scripts_section_global(&mut self) {
        gdb::insert_reference_to_gdb_debug_scripts_section_global(self)
    }

    fn set_var_name(&mut self, value: Value<'ll>, name: &str) {
        // Avoid wasting time if LLVM value names aren't even enabled.
        if self.sess().fewer_names() {
            return;
        }

        // Only function parameters and instructions are local to a function,
        // don't change the name of anything else (e.g. globals).
        let param_or_inst = unsafe {
            llvm::LLVMIsAArgument(value).is_some() || llvm::LLVMIsAInstruction(value).is_some()
        };
        if !param_or_inst {
            return;
        }

        // Avoid replacing the name if it already exists.
        // While we could combine the names somehow, it'd
        // get noisy quick, and the usefulness is dubious.
        if llvm::get_value_name(value).is_empty() {
            llvm::set_value_name(value, name.as_bytes());
        }
    }

    /// Annotate move/copy operations with debug info for profiling.
    ///
    /// This creates a temporary debug scope that makes the move/copy appear as an inlined call to
    /// `compiler_move<T, SIZE>()` or `compiler_copy<T, SIZE>()`. The provided closure is executed
    /// with this temporary debug location active.
    ///
    /// The `instance` parameter should be the monomorphized instance of the `compiler_move` or
    /// `compiler_copy` function with the actual type and size.
    fn with_move_annotation<R>(
        &mut self,
        instance: ty::Instance<'tcx>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        // Save the current debug location
        let saved_loc = self.get_dbg_loc();

        // Create a DIScope for the compiler_move/compiler_copy function
        // We use the function's FnAbi for debug info generation
        let fn_abi = self
            .cx()
            .tcx
            .fn_abi_of_instance(
                self.cx().typing_env().as_query_input((instance, ty::List::empty())),
            )
            .unwrap();

        let di_scope = self.dbg_scope_fn(instance, fn_abi, None);

        // Create an inlined debug location:
        // - scope: the compiler_move/compiler_copy function
        // - inlined_at: the current location (where the move/copy actually occurs)
        // - span: use the function's definition span
        let fn_span = self.cx().tcx.def_span(instance.def_id());
        let inlined_loc = self.dbg_loc(di_scope, saved_loc, fn_span);

        // Set the temporary debug location
        self.set_dbg_loc(inlined_loc);

        // Execute the closure (which will generate the memcpy)
        let result = f(self);

        // Restore the original debug location
        if let Some(loc) = saved_loc {
            self.set_dbg_loc(loc);
        } else {
            self.clear_dbg_loc();
        }

        result
    }
}

/// A source code location used to generate debug information.
// FIXME(eddyb) rename this to better indicate it's a duplicate of
// `rustc_span::Loc` rather than `DILocation`, perhaps by making
// `lookup_char_pos` return the right information instead.
struct DebugLoc {
    /// Information about the original source file.
    file: Arc<SourceFile>,
    /// The (1-based) line number.
    line: u32,
    /// The (1-based) column number.
    col: u32,
}

impl<'ll> CodegenCx<'ll, '_> {
    /// Looks up debug source information about a `BytePos`.
    // FIXME(eddyb) rename this to better indicate it's a duplicate of
    // `lookup_char_pos` rather than `dbg_loc`, perhaps by making
    // `lookup_char_pos` return the right information instead.
    fn lookup_debug_loc(&self, pos: BytePos) -> DebugLoc {
        let (file, line, col) = match self.sess().source_map().lookup_line(pos) {
            Ok(SourceFileAndLine { sf: file, line }) => {
                let line_pos = file.lines()[line];

                // Use 1-based indexing.
                let line = (line + 1) as u32;
                let col = (file.relative_position(pos) - line_pos).to_u32() + 1;

                (file, line, col)
            }
            Err(file) => (file, UNKNOWN_LINE_NUMBER, UNKNOWN_COLUMN_NUMBER),
        };

        // For MSVC, omit the column number.
        // Otherwise, emit it. This mimics clang behaviour.
        // See discussion in https://github.com/rust-lang/rust/issues/42921
        if self.sess().target.is_like_msvc {
            DebugLoc { file, line, col: UNKNOWN_COLUMN_NUMBER }
        } else {
            DebugLoc { file, line, col }
        }
    }

    fn create_template_type_parameter(
        &self,
        name: &str,
        actual_type_metadata: &'ll DIType,
    ) -> &'ll DITemplateTypeParameter {
        unsafe {
            llvm::LLVMRustDIBuilderCreateTemplateTypeParameter(
                DIB(self),
                None,
                name.as_ptr(),
                name.len(),
                actual_type_metadata,
            )
        }
    }

    /// Creates any deferred debug metadata nodes
    pub(crate) fn debuginfo_finalize(&self) {
        if let Some(dbg_cx) = &self.dbg_cx {
            debug!("finalize");

            if gdb::needs_gdb_debug_scripts_section(self) {
                // Add a .debug_gdb_scripts section to this compile-unit. This will
                // cause GDB to try and load the gdb_load_rust_pretty_printers.py file,
                // which activates the Rust pretty printers for binary this section is
                // contained in.
                gdb::get_or_insert_gdb_debug_scripts_section_global(self);
            }

            dbg_cx.finalize();
        }
    }
}

impl<'ll, 'tcx> DebugInfoCodegenMethods<'tcx> for CodegenCx<'ll, 'tcx> {
    fn create_vtable_debuginfo(
        &self,
        ty: Ty<'tcx>,
        trait_ref: Option<ty::ExistentialTraitRef<'tcx>>,
        vtable: Self::Value,
    ) {
        metadata::create_vtable_di_node(self, ty, trait_ref, vtable)
    }
}
