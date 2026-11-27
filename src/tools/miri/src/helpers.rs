use std::num::NonZero;
use std::sync::Mutex;
use std::{assert_matches, cmp, fmt, iter, ops};

use rand::Rng;
use rustc_abi::{Align, ExternAbi, FieldIdx, FieldsShape, Signedness, Size, Variants};
use rustc_data_structures::fx::{FxBuildHasher, FxHashSet};
use rustc_hir::def::{DefKind, Namespace};
use rustc_hir::def_id::{CRATE_DEF_INDEX, CrateNum, DefId, LOCAL_CRATE};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::middle::dependency_format::Linkage;
use rustc_middle::middle::exported_symbols::ExportedSymbol;
use rustc_middle::ty::layout::{LayoutOf, TyAndLayout};
use rustc_middle::ty::{self, FnSigKind, IntTy, Ty, UintTy};
use rustc_span::{Span, Symbol};
use rustc_structures::CrateType;
use rustc_symbol_mangling::mangle_internal_symbol;
use rustc_target::spec::Os;

use crate::*;

/// Gets an instance for a path.
///
/// A `None` namespace indicates we are looking for a module.
fn try_resolve_did(tcx: TyCtxt<'_>, path: &[&str], namespace: Option<Namespace>) -> Option<DefId> {
    let _trace = enter_trace_span!("try_resolve_did", ?path);

    /// Yield all children of the given item, that have the given name.
    fn find_children<'tcx: 'a, 'a>(
        tcx: TyCtxt<'tcx>,
        item: DefId,
        name: &'a str,
    ) -> impl Iterator<Item = DefId> + 'a {
        let name = Symbol::intern(name);
        tcx.module_children(item)
            .iter()
            .filter(move |item| item.ident.name == name)
            .map(move |item| item.res.def_id())
    }

    // Take apart the path: leading crate, a sequence of modules, and potentially a final item.
    let (&crate_name, path) = path.split_first().expect("paths must have at least one segment");
    let (modules, item) = if let Some(namespace) = namespace {
        let (&item_name, modules) =
            path.split_last().expect("non-module paths must have at least 2 segments");
        (modules, Some((item_name, namespace)))
    } else {
        (path, None)
    };

    // There may be more than one crate with this name. We try them all.
    // (This is particularly relevant when running `std` tests as then there are two `std` crates:
    // the one in the sysroot and the one locally built by `cargo test`.)
    // FIXME: can we prefer the one from the sysroot?
    'crates: for krate in
        tcx.crates(()).iter().filter(|&&krate| tcx.crate_name(krate).as_str() == crate_name)
    {
        let mut cur_item = DefId { krate: *krate, index: CRATE_DEF_INDEX };
        // Go over the modules.
        for &segment in modules {
            let Some(next_item) = find_children(tcx, cur_item, segment)
                .find(|&item| tcx.def_kind(item) == DefKind::Mod)
            else {
                continue 'crates;
            };
            cur_item = next_item;
        }
        // Finally, look up the desired item in this module, if any.
        match item {
            Some((item_name, namespace)) => {
                let Some(item) = find_children(tcx, cur_item, item_name)
                    .find(|&item| tcx.def_kind(item).ns() == Some(namespace))
                else {
                    continue 'crates;
                };
                return Some(item);
            }
            None => {
                // Just return the module.
                return Some(cur_item);
            }
        }
    }
    // Item not found in any of the crates with the right name.
    None
}

/// Gets an instance for a path; fails gracefully if the path does not exist.
pub fn try_resolve_path<'tcx>(
    tcx: TyCtxt<'tcx>,
    path: &[&str],
    namespace: Namespace,
) -> Option<ty::Instance<'tcx>> {
    let did = try_resolve_did(tcx, path, Some(namespace))?;
    Some(ty::Instance::mono(tcx, did))
}

/// Gets an instance for a path.
#[track_caller]
pub fn resolve_path<'tcx>(
    tcx: TyCtxt<'tcx>,
    path: &[&str],
    namespace: Namespace,
) -> ty::Instance<'tcx> {
    try_resolve_path(tcx, path, namespace)
        .unwrap_or_else(|| panic!("failed to find required Rust item: {path:?}"))
}

/// Gets the layout of a type at a path.
#[track_caller]
pub fn path_ty_layout<'tcx>(cx: &impl LayoutOf<'tcx>, path: &[&str]) -> TyAndLayout<'tcx> {
    use rustc_middle::ty::layout::MaybeResult;

    let ty = resolve_path(cx.tcx(), path, Namespace::TypeNS).ty(cx.tcx(), cx.typing_env());
    cx.layout_of(ty).to_result().ok().unwrap()
}

/// Call `f` for each exported symbol.
pub fn iter_exported_symbols<'tcx>(
    tcx: TyCtxt<'tcx>,
    mut f: impl FnMut(CrateNum, DefId, /* used */ bool) -> InterpResult<'tcx>,
) -> InterpResult<'tcx> {
    // First, the symbols in the local crate. We can't use `exported_symbols` here as that skips
    // `#[used]` statics (since `reachable_set` does not specifically include them in binary crates,
    // only in library crates). So we walk all HIR items ourselves instead.
    let crate_items = tcx.hir_crate_items(());
    for def_id in crate_items.definitions() {
        if !tcx.def_kind(def_id).has_codegen_attrs() || tcx.is_foreign_item(def_id) {
            continue;
        }
        let codegen_attrs = tcx.codegen_fn_attrs(def_id);
        let used = codegen_attrs.flags.contains(CodegenFnAttrFlags::USED_COMPILER)
            || codegen_attrs.flags.contains(CodegenFnAttrFlags::USED_LINKER);
        if !(used || codegen_attrs.contains_extern_indicator()) {
            continue;
        }
        f(LOCAL_CRATE, def_id.into(), used)?;
    }

    // Next, all our dependencies.
    // `dependency_formats` includes all the transitive information needed to link a crate, which is
    // what we need to dig out `exported_symbols` from all transitive dependencies.
    let dependency_formats = tcx.dependency_formats(());
    // Find the dependencies of the executable we are running.
    let dependency_format = dependency_formats
        .get(&CrateType::Executable)
        .expect("interpreting a non-executable crate");
    for cnum in dependency_format
        .iter_enumerated()
        .filter_map(|(num, &linkage)| (linkage != Linkage::NotLinked).then_some(num))
    {
        if cnum == LOCAL_CRATE {
            continue; // Already handled above
        }

        for &(symbol, export_info) in tcx.exported_non_generic_symbols(cnum) {
            if let ExportedSymbol::NonGeneric(def_id) = symbol
                // Sometimes Rust has to re-export FFI imports; skip those.
                && !tcx.is_foreign_item(def_id)
            {
                f(cnum, def_id, export_info.used)?;
            }
        }
    }
    interp_ok(())
}

/// Returns whether the current target OS is part of the Unix family of OSes.
pub fn target_os_is_unix<'tcx>(tcx: TyCtxt<'tcx>) -> bool {
    tcx.sess.target.families.iter().any(|f| f == "unix")
}

impl<'tcx> EvalContextExt<'tcx> for crate::MiriInterpCx<'tcx> {}
pub trait EvalContextExt<'tcx>: crate::MiriInterpCxExt<'tcx> {
    /// Checks if the given crate/module exists.
    fn have_module(&self, path: &[&str]) -> bool {
        try_resolve_did(*self.eval_context_ref().tcx, path, None).is_some()
    }

    /// Evaluates the scalar at the specified path.
    fn eval_path(&self, path: &[&str]) -> MPlaceTy<'tcx> {
        let ecx = self.eval_context_ref();
        let instance = resolve_path(*ecx.tcx, path, Namespace::ValueNS);
        // We don't give a span -- this isn't actually used directly by the program anyway.
        ecx.eval_global(instance).unwrap_or_else(|err| {
            panic!("failed to evaluate required Rust item: {path:?}\n{err:?}")
        })
    }
    fn eval_path_scalar(&self, path: &[&str]) -> Scalar {
        let ecx = self.eval_context_ref();
        let val = ecx.eval_path(path);
        ecx.read_scalar(&val)
            .unwrap_or_else(|err| panic!("failed to read required Rust item: {path:?}\n{err:?}"))
    }

    /// Helper function to get a `libc` constant as a `Scalar`.
    fn eval_libc(&self, name: &str) -> Scalar {
        if self.eval_context_ref().tcx.sess.target.os == Os::Windows {
            panic!(
                "`libc` crate is not reliably available on Windows targets; Miri should not use it there"
            );
        }
        // TODO: Cache the result.
        self.eval_path_scalar(&["libc", name])
    }

    /// Helper function to get a `libc` constant as an integer, when the actual underlying type
    /// differs across targets.
    fn eval_libc_int<T: TryFrom<i128>>(&self, name: &str) -> T {
        let ecx = self.eval_context_ref();
        if ecx.tcx.sess.target.os == Os::Windows {
            panic!(
                "`libc` crate is not reliably available on Windows targets; Miri should not use it there"
            );
        }
        // TODO: Cache the result.
        let path = &["libc", name];
        let val = self.eval_path(path);
        ecx.read_int::<T>(&val)
            .unwrap_or_else(|err| panic!("failed to read required Rust item: {path:?}\n{err:?}"))
    }

    /// Helper function to get a `libc` constant as an `i16`.
    fn eval_libc_i16(&self, name: &str) -> i16 {
        self.eval_libc(name).to_i16().unwrap_or_else(|_err| {
            panic!("required libc item has unexpected type (not `i16`): {name}")
        })
    }

    /// Helper function to get a `libc` constant as an `u16`.
    fn eval_libc_u16(&self, name: &str) -> u16 {
        self.eval_libc(name).to_u16().unwrap_or_else(|_err| {
            panic!("required libc item has unexpected type (not `u16`): {name}")
        })
    }

    /// Helper function to get a `libc` constant as an `i32`.
    fn eval_libc_i32(&self, name: &str) -> i32 {
        self.eval_libc(name).to_i32().unwrap_or_else(|_err| {
            panic!("required libc item has unexpected type (not `i32`): {name}")
        })
    }

    /// Helper function to get a `libc` constant as an `u32`.
    fn eval_libc_u32(&self, name: &str) -> u32 {
        self.eval_libc(name).to_u32().unwrap_or_else(|_err| {
            panic!("required libc item has unexpected type (not `u32`): {name}")
        })
    }

    /// Helper function to get a `libc` constant as an `u64`.
    fn eval_libc_u64(&self, name: &str) -> u64 {
        // TODO: Cache the result.
        self.eval_libc(name).to_u64().unwrap_or_else(|_err| {
            panic!("required libc item has unexpected type (not `u64`): {name}")
        })
    }

    /// Helper function to get a `windows` constant as a `Scalar`.
    fn eval_windows(&self, module: &str, name: &str) -> Scalar {
        self.eval_context_ref().eval_path_scalar(&["std", "sys", "pal", "windows", module, name])
    }

    /// Helper function to get a `windows` constant as a `u32`.
    fn eval_windows_u32(&self, module: &str, name: &str) -> u32 {
        // TODO: Cache the result.
        self.eval_windows(module, name).to_u32().unwrap_or_else(|_err| {
            panic!("required Windows item has unexpected type (not `u32`): {module}::{name}")
        })
    }

    /// Helper function to get a `windows` constant as a `u64`.
    fn eval_windows_u64(&self, module: &str, name: &str) -> u64 {
        // TODO: Cache the result.
        self.eval_windows(module, name).to_u64().unwrap_or_else(|_err| {
            panic!("required Windows item has unexpected type (not `u64`): {module}::{name}")
        })
    }

    /// Helper function to get the `TyAndLayout` of a `libc` type
    fn libc_ty_layout(&self, name: &str) -> TyAndLayout<'tcx> {
        let ecx = self.eval_context_ref();
        if ecx.tcx.sess.target.os == Os::Windows {
            panic!(
                "`libc` crate is not reliably available on Windows targets; Miri should not use it there"
            );
        }
        path_ty_layout(ecx, &["libc", name])
    }

    /// Helper function to get the `TyAndLayout` of a `windows` type
    fn windows_ty_layout(&self, name: &str) -> TyAndLayout<'tcx> {
        let ecx = self.eval_context_ref();
        path_ty_layout(ecx, &["std", "sys", "pal", "windows", "c", name])
    }

    /// Project to the given *named* field (which must be a struct or union type).
    fn try_project_field_named<P: Projectable<'tcx, Provenance>>(
        &self,
        base: &P,
        name: &str,
    ) -> InterpResult<'tcx, Option<P>> {
        let ecx = self.eval_context_ref();
        let adt = base.layout().ty.ty_adt_def().unwrap();
        for (idx, field) in adt.non_enum_variant().fields.iter_enumerated() {
            if field.name.as_str() == name {
                return interp_ok(Some(ecx.project_field(base, idx)?));
            }
        }
        interp_ok(None)
    }

    /// Project to the given *named* field (which must be a struct or union type).
    fn project_field_named<P: Projectable<'tcx, Provenance>>(
        &self,
        base: &P,
        name: &str,
    ) -> InterpResult<'tcx, P> {
        interp_ok(
            self.try_project_field_named(base, name)?
                .unwrap_or_else(|| bug!("no field named {} in type {}", name, base.layout().ty)),
        )
    }

    /// Assuming `base` is the beginning of a C array (i.e., the already-dereferenced pointer),
    /// returns the element at position `idx`.
    fn project_c_array_field<P: Projectable<'tcx, Provenance>>(
        &self,
        base: &P,
        idx: u64,
    ) -> InterpResult<'tcx, P> {
        let ecx = self.eval_context_ref();
        let offset = base.layout().size * idx; // `Size` multiplication
        base.offset(offset, base.layout(), ecx)
    }

    /// Write an int of the appropriate size to `dest`. The target type may be signed or unsigned,
    /// we try to do the right thing anyway. `i128` can fit all integer types except for `u128` so
    /// this method is fine for almost all integer types.
    #[track_caller]
    fn write_int(
        &mut self,
        i: impl Into<i128>,
        dest: &impl Writeable<'tcx, Provenance>,
    ) -> InterpResult<'tcx> {
        assert!(
            dest.layout().backend_repr.is_scalar(),
            "write_int on non-scalar type {}",
            dest.layout().ty
        );
        let val = if dest.layout().backend_repr.signedness().is_signed() {
            Scalar::from_int(i, dest.layout().size)
        } else {
            Scalar::from_uint(
                u128::try_from(i.into())
                    .expect("should not store a negative value in an unsigned type"),
                dest.layout().size,
            )
        };
        self.eval_context_mut().write_scalar(val, dest)
    }

    /// Write the first N fields of the given place.
    fn write_int_fields(
        &mut self,
        values: &[i128],
        dest: &impl Writeable<'tcx, Provenance>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();
        for (idx, &val) in values.iter().enumerate() {
            let idx = FieldIdx::from_usize(idx);
            let field = ecx.project_field(dest, idx)?;
            ecx.write_int(val, &field)?;
        }
        interp_ok(())
    }

    /// Write the given fields of the given place.
    fn write_int_fields_named(
        &mut self,
        values: &[(&str, i128)],
        dest: &impl Writeable<'tcx, Provenance>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();
        for &(name, val) in values.iter() {
            let field = ecx.project_field_named(dest, name)?;
            ecx.write_int(val, &field)?;
        }
        interp_ok(())
    }

    /// Read `val` as an integer at the type given in its layout, then convert the result to `T`.
    #[track_caller]
    fn read_int<T: TryFrom<i128>>(
        &self,
        val: &impl Projectable<'tcx, Provenance>,
    ) -> InterpResult<'tcx, T> {
        let ecx = self.eval_context_ref();
        let scalar = ecx.read_scalar(val)?;

        let size = val.layout().size;
        // Sanity-check that T is big enough, so we catch too-small Miri host types without having
        // to actually pass in an extreme value. If the sizes are the same then the signendess
        // must also match to ensure all values carry over.
        let host_type_signed = T::try_from(-1).is_ok();
        if size_of::<T>() < size.bytes_usize()
            || (size_of::<T>() == size.bytes_usize()
                && host_type_signed != val.layout().backend_repr.signedness().is_signed())
        {
            panic!(
                "reading value of machine type {} which does not fit into the chosen host type",
                val.layout().ty
            );
        }
        let int = match val.layout().backend_repr.signedness() {
            Signedness::Signed => scalar.to_int(size)?,
            // Can only fail for values beyond i128::MAX
            Signedness::Unsigned => i128::try_from(scalar.to_uint(size)?).unwrap(),
        };
        // Based on the size check above, this cannot fail.
        interp_ok(int.try_into().ok().unwrap())
    }

    /// Test if this pointer equals 0.
    fn ptr_is_null(&self, ptr: Pointer) -> InterpResult<'tcx, bool> {
        interp_ok(ptr.addr().bytes() == 0)
    }

    /// Generate some random bytes, and write them to `dest`.
    fn gen_random(&mut self, ptr: Pointer, len: u64) -> InterpResult<'tcx> {
        // Some programs pass in a null pointer and a length of 0
        // to their platform's random-generation function (e.g. getrandom())
        // on Linux. For compatibility with these programs, we don't perform
        // any additional checks - it's okay if the pointer is invalid,
        // since we wouldn't actually be writing to it.
        if len == 0 {
            return interp_ok(());
        }
        let ecx = self.eval_context_mut();

        let mut data = vec![0; usize::try_from(len).unwrap()];

        if ecx.machine.communicate() {
            // Fill the buffer using the host's rng.
            getrandom::fill(&mut data)
                .map_err(|err| err_unsup_format!("host getrandom failed: {}", err))?;
        } else {
            let rng = ecx.machine.rng.get_mut();
            rng.fill_bytes(&mut data);
        }

        ecx.write_bytes_ptr(ptr, data.iter().copied())
    }

    /// Call a function: Push the stack frame and pass the arguments.
    /// For now, arguments must be scalars (so that the caller does not have to know the layout).
    ///
    /// If you do not provide a return place, a dangling zero-sized place will be created
    /// for your convenience. This is only valid if the return type is `()`.
    fn call_function(
        &mut self,
        f: ty::Instance<'tcx>,
        caller_abi: ExternAbi,
        args: &[ImmTy<'tcx>],
        dest: Option<&MPlaceTy<'tcx>>,
        cont: ReturnContinuation,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        // Get MIR.
        let mir = ecx.load_mir(f.def, None)?;
        let dest = match dest {
            Some(dest) => dest.clone(),
            None => MPlaceTy::fake_alloc_zst(ecx.machine.layouts.unit),
        };

        let with_caller_location = f.def.requires_caller_location(*ecx.tcx);

        // Construct a function pointer type representing the caller perspective.
        let sig = ecx.tcx.mk_fn_sig(
            args.iter()
                .map(|a| a.layout.ty)
                .chain(with_caller_location.then(|| ecx.tcx.caller_location_ty())),
            dest.layout.ty,
            // FIXME(splat): Do we need to set splatted here?
            // (Currently this also ignores c_variadic)
            FnSigKind::default().set_abi(caller_abi).set_safety(rustc_hir::Safety::Safe),
        );
        let caller_fn_abi = ecx.fn_abi_of_fn_ptr(ty::Binder::dummy(sig), ty::List::empty())?;

        // This will also show proper errors if there is any ABI mismatch.
        ecx.init_stack_frame(
            f,
            mir,
            caller_fn_abi,
            &args.iter().map(|a| FnArg::Copy(a.clone().into())).collect::<Vec<_>>(),
            with_caller_location,
            &dest.into(),
            cont,
        )
    }

    /// Call a function in an "empty" thread.
    fn call_thread_root_function(
        &mut self,
        f: ty::Instance<'tcx>,
        caller_abi: ExternAbi,
        args: &[ImmTy<'tcx>],
        dest: Option<&MPlaceTy<'tcx>>,
        span: Span,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();
        assert!(ecx.active_thread_stack().is_empty());
        assert!(ecx.active_thread_ref().origin_span.is_dummy());
        ecx.active_thread_mut().origin_span = span;
        ecx.call_function(f, caller_abi, args, dest, ReturnContinuation::Stop { cleanup: true })
    }

    /// Visits the memory covered by `place`, sensitive to freezing: the 2nd parameter
    /// of `action` will be true if this is frozen, false if this is in an `UnsafeCell`.
    /// The range is relative to `place`.
    fn visit_freeze_sensitive(
        &self,
        place: &MPlaceTy<'tcx>,
        size: Size,
        mut action: impl FnMut(AllocRange, bool) -> InterpResult<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_ref();
        trace!("visit_frozen(place={:?}, size={:?})", *place, size);
        debug_assert_eq!(
            size,
            ecx.size_and_align_of_val(place)?
                .map(|(size, _)| size)
                .unwrap_or_else(|| place.layout.size)
        );
        // Store how far we proceeded into the place so far. Everything to the left of
        // this offset has already been handled, in the sense that the frozen parts
        // have had `action` called on them.
        let start_addr = place.ptr().addr();
        let mut cur_addr = start_addr;
        // Called when we detected an `UnsafeCell` at the given offset and size.
        // Calls `action` and advances `cur_ptr`.
        let mut unsafe_cell_action = |unsafe_cell_ptr: &Pointer, unsafe_cell_size: Size| {
            // We assume that we are given the fields in increasing offset order,
            // and nothing else changes.
            let unsafe_cell_addr = unsafe_cell_ptr.addr();
            assert!(unsafe_cell_addr >= cur_addr);
            let frozen_size = unsafe_cell_addr - cur_addr;
            // Everything between the cur_ptr and this `UnsafeCell` is frozen.
            if frozen_size != Size::ZERO {
                action(alloc_range(cur_addr - start_addr, frozen_size), /*frozen*/ true)?;
            }
            cur_addr += frozen_size;
            // This `UnsafeCell` is NOT frozen.
            if unsafe_cell_size != Size::ZERO {
                action(
                    alloc_range(cur_addr - start_addr, unsafe_cell_size),
                    /*frozen*/ false,
                )?;
            }
            cur_addr += unsafe_cell_size;
            // Done
            interp_ok(())
        };
        // Run a visitor
        {
            let mut visitor = UnsafeCellVisitor {
                ecx,
                unsafe_cell_action: |place| {
                    trace!("unsafe_cell_action on {:?}", place.ptr());
                    // We need a size to go on.
                    let unsafe_cell_size = ecx
                        .size_and_align_of_val(place)?
                        .map(|(size, _)| size)
                        // for extern types, just cover what we can
                        .unwrap_or_else(|| place.layout.size);
                    // Now handle this `UnsafeCell`, unless it is empty.
                    if unsafe_cell_size != Size::ZERO {
                        unsafe_cell_action(&place.ptr(), unsafe_cell_size)
                    } else {
                        interp_ok(())
                    }
                },
            };
            visitor.visit_value(place)?;
        }
        // The part between the end_ptr and the end of the place is also frozen.
        // So pretend there is a 0-sized `UnsafeCell` at the end.
        unsafe_cell_action(&place.ptr().wrapping_offset(size, ecx), Size::ZERO)?;
        // Done!
        return interp_ok(());

        /// Visiting the memory covered by a `MemPlace`, being aware of
        /// whether we are inside an `UnsafeCell` or not.
        struct UnsafeCellVisitor<'ecx, 'tcx, F>
        where
            F: FnMut(&MPlaceTy<'tcx>) -> InterpResult<'tcx>,
        {
            ecx: &'ecx MiriInterpCx<'tcx>,
            unsafe_cell_action: F,
        }

        impl<'ecx, 'tcx, F> ValueVisitor<'tcx, MiriMachine<'tcx>> for UnsafeCellVisitor<'ecx, 'tcx, F>
        where
            F: FnMut(&MPlaceTy<'tcx>) -> InterpResult<'tcx>,
        {
            type V = MPlaceTy<'tcx>;

            #[inline(always)]
            fn ecx(&self) -> &MiriInterpCx<'tcx> {
                self.ecx
            }

            // Hook to detect `UnsafeCell`.
            fn visit_value(&mut self, v: &MPlaceTy<'tcx>) -> InterpResult<'tcx> {
                trace!("UnsafeCellVisitor: {:?} {:?}", *v, v.layout.ty);
                let is_unsafe_cell = match v.layout.ty.kind() {
                    ty::Adt(adt, _) =>
                        Some(adt.did()) == self.ecx.tcx.lang_items().unsafe_cell_type(),
                    _ => false,
                };
                if is_unsafe_cell {
                    // We do not have to recurse further, this is an `UnsafeCell`.
                    (self.unsafe_cell_action)(v)
                } else if self.ecx.type_is_freeze(v.layout.ty) {
                    // This is `Freeze`, there cannot be an `UnsafeCell`
                    interp_ok(())
                } else if matches!(v.layout.fields, FieldsShape::Union(..)) {
                    // A (non-frozen) union. We fall back to whatever the type says.
                    (self.unsafe_cell_action)(v)
                } else {
                    // We want to not actually read from memory for this visit. So, before
                    // walking this value, we have to make sure it is not a
                    // `Variants::Multiple`.
                    // FIXME: the current logic here is layout-dependent, so enums with
                    // multiple variants where all but 1 are uninhabited will be recursed into.
                    // Is that truly what we want?
                    match v.layout.variants {
                        Variants::Multiple { .. } => {
                            // A multi-variant enum, or coroutine, or so.
                            // Treat this like a union: without reading from memory,
                            // we cannot determine the variant we are in. Reading from
                            // memory would be subject to Stacked Borrows rules, leading
                            // to all sorts of "funny" recursion.
                            // We only end up here if the type is *not* freeze, so we just call the
                            // `UnsafeCell` action.
                            (self.unsafe_cell_action)(v)
                        }
                        Variants::Single { .. } | Variants::Empty | Variants::Opaque => {
                            // Proceed further, try to find where exactly that `UnsafeCell`
                            // is hiding.
                            self.walk_value(v)
                        }
                    }
                }
            }

            fn visit_union(
                &mut self,
                _v: &MPlaceTy<'tcx>,
                _fields: NonZero<usize>,
            ) -> InterpResult<'tcx> {
                bug!("we should have already handled unions in `visit_value`")
            }
        }
    }

    /// Helper function used inside the shims of foreign functions to check that isolation is
    /// disabled. It returns an error using the `name` of the foreign function if this is not the
    /// case.
    fn check_no_isolation(&self, name: &str) -> InterpResult<'tcx> {
        if !self.eval_context_ref().machine.communicate() {
            self.reject_in_isolation(name, RejectOpWith::Abort)?;
        }
        interp_ok(())
    }

    /// Helper function used inside the shims of foreign functions which reject the op
    /// when isolation is enabled. It is used to print a warning/backtrace about the rejection.
    fn reject_in_isolation(&self, op_name: &str, reject_with: RejectOpWith) -> InterpResult<'tcx> {
        let ecx = self.eval_context_ref();
        match reject_with {
            RejectOpWith::Abort => isolation_abort_error(op_name),
            RejectOpWith::WarningWithoutBacktrace => {
                // Deduplicate these warnings *by shim* (not by span)
                static DEDUP: Mutex<FxHashSet<String>> =
                    Mutex::new(FxHashSet::with_hasher(FxBuildHasher));
                let mut emitted_warnings = DEDUP.lock().unwrap();
                if !emitted_warnings.contains(op_name) {
                    // First time we are seeing this.
                    emitted_warnings.insert(op_name.to_owned());
                    ecx.tcx
                        .dcx()
                        .warn(format!("{op_name} was made to return an error due to isolation"));
                }

                interp_ok(())
            }
            RejectOpWith::Warning => {
                ecx.emit_diagnostic(NonHaltingDiagnostic::RejectedIsolatedOp(op_name.to_string()));
                interp_ok(())
            }
            RejectOpWith::NoWarning => interp_ok(()), // no warning
        }
    }

    /// Helper function used inside the shims of foreign functions to assert that the target OS
    /// is `target_os`. It panics showing a message with the `name` of the foreign function
    /// if this is not the case.
    fn assert_target_os(&self, target_os: Os, name: &str) {
        assert_eq!(
            self.eval_context_ref().tcx.sess.target.os,
            target_os,
            "`{name}` is only available on the `{target_os}` target OS",
        )
    }

    fn assert_target_os_is_linux_like(&self, name: &str) {
        assert_matches!(
            self.eval_context_ref().tcx.sess.target.os,
            Os::Linux | Os::Android,
            "`{name}` is only available on Linux-like targets",
        )
    }

    /// Helper function used inside shims of foreign functions to check that the target OS
    /// is one of `target_oses`. It returns an error containing the `name` of the foreign function
    /// in a message if this is not the case.
    fn check_target_os(&self, target_oses: &[Os], name: Symbol) -> InterpResult<'tcx> {
        let target_os = &self.eval_context_ref().tcx.sess.target.os;
        if !target_oses.contains(target_os) {
            throw_unsup_format!("`{name}` is not supported on {target_os}");
        }
        interp_ok(())
    }

    /// Helper function used inside the shims of foreign functions to assert that the target OS
    /// is part of the UNIX family. It panics showing a message with the `name` of the foreign function
    /// if this is not the case.
    fn assert_target_os_is_unix(&self, name: &str) {
        assert!(self.target_os_is_unix(), "`{name}` is only available for unix targets",);
    }

    fn target_os_is_unix(&self) -> bool {
        target_os_is_unix(*self.eval_context_ref().tcx)
    }

    /// Read bytes from a byte slice.
    fn read_byte_slice<'a>(&'a self, slice: &ImmTy<'tcx>) -> InterpResult<'tcx, &'a [u8]>
    where
        'tcx: 'a,
    {
        let ecx = self.eval_context_ref();
        let (ptr, len) = slice.to_scalar_pair();
        let ptr = ptr.to_pointer(ecx);
        let len = len.to_target_usize(ecx)?;
        let bytes = ecx.read_bytes_ptr_strip_provenance(ptr, Size::from_bytes(len))?;
        interp_ok(bytes)
    }

    /// Read a sequence of bytes until the first null terminator.
    fn read_c_str<'a>(&'a self, ptr: Pointer) -> InterpResult<'tcx, &'a [u8]>
    where
        'tcx: 'a,
    {
        let ecx = self.eval_context_ref();
        let size1 = Size::from_bytes(1);

        // Step 1: determine the length.
        let mut len = Size::ZERO;
        loop {
            // FIXME: We are re-getting the allocation each time around the loop.
            // Would be nice if we could somehow "extend" an existing AllocRange.
            let place = ecx.ptr_to_mplace(ptr.wrapping_offset(len, ecx), ecx.machine.layouts.u8);
            let byte = ecx.read_scalar(&place)?.to_u8()?;
            if byte == 0 {
                break;
            } else {
                len += size1;
            }
        }

        // Step 2: get the bytes.
        ecx.read_bytes_ptr_strip_provenance(ptr, len)
    }

    /// Helper function to write a sequence of bytes with an added null-terminator, which is what
    /// the Unix APIs usually handle. This function returns `Ok((false, length))` without trying
    /// to write if `size` is not large enough to fit the contents of `c_str` plus a null
    /// terminator. It returns `Ok((true, length))` if the writing process was successful. The
    /// string length returned does include the null terminator.
    fn write_c_str(
        &mut self,
        c_str: &[u8],
        ptr: Pointer,
        size: u64,
    ) -> InterpResult<'tcx, (bool, u64)> {
        // If `size` is smaller or equal than `bytes.len()`, writing `bytes` plus the required null
        // terminator to memory using the `ptr` pointer would cause an out-of-bounds access.
        let string_length = u64::try_from(c_str.len()).unwrap();
        let string_length = string_length.strict_add(1);
        if size < string_length {
            return interp_ok((false, string_length));
        }
        self.eval_context_mut()
            .write_bytes_ptr(ptr, c_str.iter().copied().chain(iter::once(0u8)))?;
        interp_ok((true, string_length))
    }

    /// Helper function to read a sequence of unsigned integers of the given size and alignment
    /// until the first null terminator.
    fn read_c_str_with_char_type<T>(
        &self,
        mut ptr: Pointer,
        char_type: TyAndLayout<'tcx>,
    ) -> InterpResult<'tcx, Vec<T>>
    where
        T: TryFrom<i128> + From<u8> + PartialEq,
    {
        let ecx = self.eval_context_ref();

        ecx.check_ptr_align(ptr, char_type.align)?;

        let mut wchars = Vec::new();
        loop {
            // FIXME: We are re-getting the allocation each time around the loop.
            // Would be nice if we could somehow "extend" an existing AllocRange.
            let place = ecx.ptr_to_mplace(ptr, char_type);
            let wchar = ecx.read_int::<T>(&place)?;
            if wchar == 0u8.into() {
                break;
            } else {
                wchars.push(wchar);
                // Maintains alignment because `size` is a multiple of `align`.
                ptr = ptr.wrapping_offset(char_type.size, ecx);
            }
        }

        interp_ok(wchars)
    }

    /// Read a sequence of u16 until the first null terminator.
    fn read_wide_str(&self, ptr: Pointer) -> InterpResult<'tcx, Vec<u16>> {
        let ecx = self.eval_context_ref();
        ecx.read_c_str_with_char_type(ptr, ecx.machine.layouts.u16)
    }

    /// Helper function to write a sequence of u16 with an added 0x0000-terminator, which is what
    /// the Windows APIs usually handle. This function returns `Ok((false, length))` without trying
    /// to write if `size` is not large enough to fit the contents of `os_string` plus a null
    /// terminator. It returns `Ok((true, length))` if the writing process was successful. The
    /// string length returned does include the null terminator. Length is measured in units of
    /// `u16.`
    fn write_wide_str(
        &mut self,
        wide_str: &[u16],
        ptr: Pointer,
        size: u64,
    ) -> InterpResult<'tcx, (bool, u64)> {
        // If `size` is smaller or equal than `bytes.len()`, writing `bytes` plus the required
        // 0x0000 terminator to memory would cause an out-of-bounds access.
        let string_length = u64::try_from(wide_str.len()).unwrap();
        let string_length = string_length.strict_add(1);
        if size < string_length {
            return interp_ok((false, string_length));
        }

        // Store the UTF-16 string.
        let size2 = Size::from_bytes(2);
        let ecx = self.eval_context_mut();
        ecx.check_ptr_align(ptr, Align::from_bytes(2).unwrap())?;
        let mut alloc = ecx.get_ptr_alloc_mut(ptr, size2 * string_length)?.unwrap(); // not a ZST, so we will get a result
        for (offset, wchar) in wide_str.iter().copied().chain(iter::once(0x0000)).enumerate() {
            let offset = u64::try_from(offset).unwrap();
            alloc.write_scalar(alloc_range(size2 * offset, size2), Scalar::from_u16(wchar))?;
        }
        interp_ok((true, string_length))
    }

    /// Read a sequence of wchar_t until the first null terminator.
    /// Always returns a `Vec<u32>` no matter the size of `wchar_t`.
    fn read_wchar_t_str(&self, ptr: Pointer) -> InterpResult<'tcx, Vec<u32>> {
        let ecx = self.eval_context_ref();
        let wchar_t = if ecx.tcx.sess.target.os == Os::Windows {
            // We don't have libc on Windows so we have to hard-code the type ourselves.
            ecx.machine.layouts.u16
        } else {
            // We always read as unsigned no matter the actual signedness.
            let real_type = ecx.libc_ty_layout("wchar_t");
            assert_eq!(real_type.size.bytes(), 4);
            ecx.machine.layouts.u32
        };
        self.read_c_str_with_char_type(ptr, wchar_t)
    }

    fn frame_in_std(&self) -> bool {
        let ecx = self.eval_context_ref();
        let frame = ecx.frame();
        // Make an attempt to get at the instance of the function this is inlined from.
        let instance: Option<_> = try {
            let scope = frame.current_source_info()?.scope;
            let inlined_parent = frame.body().source_scopes[scope].inlined_parent_scope?;
            let source = &frame.body().source_scopes[inlined_parent];
            source.inlined.expect("inlined_parent_scope points to scope without inline info").0
        };
        // Fall back to the instance of the function itself.
        let instance = instance.unwrap_or(frame.instance());
        // Now check the crate it is in. We could try to be clever here and e.g. check if this is
        // the same crate as `start_fn`, but that would not work for running std tests in Miri, so
        // we'd need some more hacks anyway. So we just check the name of the crate. If someone
        // calls their crate `std` then we'll just let them keep the pieces.
        let frame_crate = ecx.tcx.def_path(instance.def_id()).krate;
        let crate_name = ecx.tcx.crate_name(frame_crate);
        let crate_name = crate_name.as_str();
        crate_name == "std"
    }

    /// Mark a machine allocation that was just created as immutable.
    fn mark_immutable(&mut self, mplace: &MPlaceTy<'tcx>) {
        let ecx = self.eval_context_mut();
        // This got just allocated, so there definitely is a pointer here.
        let provenance = mplace.ptr().into_pointer_or_addr().unwrap().provenance;
        ecx.alloc_mark_immutable(provenance.get_alloc_id().unwrap()).unwrap();
    }

    /// Returns an integer type that is twice wide as `ty`
    fn get_twice_wide_int_ty(&self, ty: Ty<'tcx>) -> Ty<'tcx> {
        let ecx = self.eval_context_ref();
        match ty.kind() {
            // Unsigned
            ty::Uint(UintTy::U8) => ecx.tcx.types.u16,
            ty::Uint(UintTy::U16) => ecx.tcx.types.u32,
            ty::Uint(UintTy::U32) => ecx.tcx.types.u64,
            ty::Uint(UintTy::U64) => ecx.tcx.types.u128,
            // Signed
            ty::Int(IntTy::I8) => ecx.tcx.types.i16,
            ty::Int(IntTy::I16) => ecx.tcx.types.i32,
            ty::Int(IntTy::I32) => ecx.tcx.types.i64,
            ty::Int(IntTy::I64) => ecx.tcx.types.i128,
            _ => span_bug!(ecx.cur_span(), "unexpected type: {ty:?}"),
        }
    }

    /// Checks that target feature `target_feature` is enabled.
    ///
    /// If not enabled, emits an UB error that states that the feature is
    /// required by `intrinsic`.
    fn expect_target_feature_for_intrinsic(
        &self,
        intrinsic: Symbol,
        target_feature: &str,
    ) -> InterpResult<'tcx, ()> {
        let ecx = self.eval_context_ref();
        if !ecx.tcx.sess.rust_target_features.contains(&Symbol::intern(target_feature)) {
            throw_ub_format!(
                "attempted to call intrinsic `{intrinsic}` that requires missing target feature {target_feature}"
            );
        }
        interp_ok(())
    }

    /// Lookup an array of immediates from any linker sections matching the provided predicate,
    /// with the spans of where they were found.
    fn lookup_link_section(
        &self,
        include_name: impl Fn(&str) -> bool,
    ) -> InterpResult<'tcx, Vec<(ImmTy<'tcx>, Span)>> {
        let ecx = self.eval_context_ref();
        let tcx = ecx.tcx.tcx;

        let mut array = vec![];

        iter_exported_symbols(tcx, |_cnum, def_id, used| {
            let attrs = tcx.codegen_fn_attrs(def_id);
            if !used {
                // We don't know if the symbol is actually going to be in the final binary,
                // so we conservatively skip it.
                return interp_ok(());
            }
            let Some(link_section) = attrs.link_section else {
                return interp_ok(());
            };
            if include_name(link_section.as_str()) {
                let instance = ty::Instance::mono(tcx, def_id);
                let span = tcx.def_span(def_id);
                let const_val = ecx.eval_global(instance).unwrap_or_else(|err| {
                    panic!(
                        "failed to evaluate static in required link_section: {def_id:?}\n{err:?}"
                    )
                });
                match const_val.layout.ty.kind() {
                    ty::FnPtr(..) => {
                        array.push((ecx.read_immediate(&const_val)?, span));
                    }
                    ty::Array(elem_ty, _) if matches!(elem_ty.kind(), ty::FnPtr(..)) => {
                        let mut elems = ecx.project_array_fields(&const_val)?;
                        while let Some((_idx, elem)) = elems.next(ecx)? {
                            array.push((ecx.read_immediate(&elem)?, span));
                        }
                    }
                    _ =>
                        throw_unsup_format!(
                            "only function pointers and arrays of function pointers are supported in well-known linker sections"
                        ),
                }
            }
            interp_ok(())
        })?;

        interp_ok(array)
    }

    fn mangle_internal_symbol<'a>(&'a mut self, name: &'static str) -> &'a str
    where
        'tcx: 'a,
    {
        let ecx = self.eval_context_mut();
        let tcx = *ecx.tcx;
        ecx.machine
            .mangle_internal_symbol_cache
            .entry(name)
            .or_insert_with(|| mangle_internal_symbol(tcx, name))
    }
}

impl<'tcx> MiriMachine<'tcx> {
    /// Get the current span in the topmost function which is workspace-local and not
    /// `#[track_caller]`.
    /// This function is backed by a cache, and can be assumed to be very fast.
    /// It will work even when the stack is empty.
    pub fn current_user_relevant_span(&self) -> Span {
        self.threads.active_thread_ref().current_user_relevant_span()
    }

    /// Returns the span of the *caller* of the current operation, again
    /// walking down the stack to find the closest frame in a local crate, if the caller of the
    /// current operation is not in a local crate.
    /// This is useful when we are processing something which occurs on function-entry and we want
    /// to point at the call to the function, not the function definition generally.
    pub fn caller_span(&self) -> Span {
        // We need to go down at least to the caller (len - 2), or however
        // far we have to go to find a frame in a local crate which is also not #[track_caller].
        let frame_idx = self.top_user_relevant_frame().unwrap();
        let frame_idx = cmp::min(frame_idx, self.stack().len().saturating_sub(2));
        self.stack()[frame_idx].current_span()
    }

    fn stack(&self) -> &[Frame<'tcx, Provenance, machine::FrameExtra<'tcx>>] {
        self.threads.active_thread_stack()
    }

    fn top_user_relevant_frame(&self) -> Option<usize> {
        self.threads.active_thread_ref().top_user_relevant_frame()
    }

    /// This is the source of truth for the `user_relevance` flag in our `FrameExtra`.
    pub fn user_relevance(&self, frame: &Frame<'tcx, Provenance>) -> u8 {
        if frame.instance().def.requires_caller_location(self.tcx) {
            return 0;
        }
        if self.is_local(frame.instance()) {
            u8::MAX
        } else {
            // A non-relevant frame, but at least it doesn't require a caller location, so
            // better than nothing.
            1
        }
    }
}

pub fn isolation_abort_error<'tcx>(name: &str) -> InterpResult<'tcx> {
    throw_machine_stop!(TerminationInfo::UnsupportedInIsolation(format!(
        "{name} not available when isolation is enabled",
    )))
}

pub(crate) fn bool_to_simd_element(b: bool, size: Size) -> Scalar {
    // SIMD uses all-1 as pattern for "true". In two's complement,
    // -1 has all its bits set to one and `from_int` will truncate or
    // sign-extend it to `size` as required.
    let val = if b { -1 } else { 0 };
    Scalar::from_int(val, size)
}

/// Check whether an operation that writes to a target buffer was successful.
/// Accordingly select return value.
/// Local helper function to be used in Windows shims.
pub(crate) fn windows_check_buffer_size((success, len): (bool, u64)) -> u32 {
    if success {
        // If the function succeeds, the return value is the number of characters stored in the target buffer,
        // not including the terminating null character.
        u32::try_from(len.strict_sub(1)).unwrap()
    } else {
        // If the target buffer was not large enough to hold the data, the return value is the buffer size, in characters,
        // required to hold the string and its terminating null character.
        u32::try_from(len).unwrap()
    }
}

/// Check whether the local crate has the `#![no_core]` attribute.
pub fn is_no_core(tcx: TyCtxt<'_>) -> bool {
    rustc_attr_ir::find_attr!(tcx, crate, NoCore)
}

/// We don't support 16-bit systems, so let's have ergonomic conversion from `u32` to `usize`.
pub trait ToUsize {
    fn to_usize(self) -> usize;
}

impl ToUsize for u32 {
    fn to_usize(self) -> usize {
        self.try_into().unwrap()
    }
}

/// Similarly, a maximum address size of `u64` is assumed widely here, so let's have ergonomic
/// conversion from `usize` to `u64`.
pub trait ToU64 {
    fn to_u64(self) -> u64;
}

impl ToU64 for usize {
    fn to_u64(self) -> u64 {
        self.try_into().unwrap()
    }
}

/// Enters a [tracing::info_span] only if the "tracing" feature is enabled, otherwise does nothing.
/// This calls [rustc_const_eval::enter_trace_span] with [MiriMachine] as the first argument, which
/// will in turn call [MiriMachine::enter_trace_span], which takes care of determining at compile
/// time whether to trace or not (and supposedly the call is compiled out if tracing is disabled).
/// Look at [rustc_const_eval::enter_trace_span] for complete documentation, examples and tips.
#[macro_export]
macro_rules! enter_trace_span {
    ($($tt:tt)*) => {
        rustc_const_eval::enter_trace_span!($crate::MiriMachine<'static>, $($tt)*)
    };
}

pub trait OptionExt<T> {
    fn try_map<'tcx, U>(
        self,
        f: impl FnOnce(T) -> InterpResult<'tcx, U>,
    ) -> InterpResult<'tcx, Option<U>>;
}
impl<T> OptionExt<T> for Option<T> {
    fn try_map<'tcx, U>(
        self,
        f: impl FnOnce(T) -> InterpResult<'tcx, U>,
    ) -> InterpResult<'tcx, Option<U>> {
        match self {
            None => interp_ok(None),
            Some(x) => interp_ok(Some(f(x)?)),
        }
    }
}

/// A helper type for processing the bits of a flag one-by-one and checking whether
/// any unsupported bits are present.
pub struct Flags<T>(pub T);
impl<T> Flags<T>
where
    T: ops::BitAnd<Output = T> + ops::Not<Output = T> + PartialEq + Copy + From<u8> + fmt::LowerHex,
{
    // Remove the given `mask` from `self`, and return whether it was set.
    pub fn take(&mut self, mask: T) -> bool {
        if self.0 & mask == mask {
            self.0 = self.0 & !mask;
            true
        } else {
            false
        }
    }
    // Remove all bits in `mask` from `self` and return them.
    pub fn take_bits(&mut self, mask: T) -> T {
        let mask_set = self.0 & mask;
        self.0 = self.0 & !mask;
        mask_set
    }
    /// Check that all bits have been taken. Throws "unsupported" if there are still flags left.
    pub fn check_empty(self, name: &str) -> InterpResult<'_, ()> {
        if self.0 != T::from(0u8) {
            throw_unsup_format!("unsupported flags for {name}: {:#x}", self.0);
        }
        interp_ok(())
    }
    /// Return the remaining flags.
    pub fn into_inner(self) -> T {
        self.0
    }
}
