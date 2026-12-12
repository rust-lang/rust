use std::ffi::CString;

use bitflags::Flags;
use llvm::Linkage::*;
use rustc_abi::{Align, HasDataLayout, Integer, Primitive, Signedness, Size};
use rustc_codegen_ssa::MemFlags;
use rustc_codegen_ssa::mir::operand::{OperandRef, OperandValue};
use rustc_codegen_ssa::mir::place::PlaceValue;
use rustc_codegen_ssa::traits::{
    BaseTypeCodegenMethods, BuilderMethods, ConstCodegenMethods, ReturnSlot, UsedCodegenMethods,
};
use rustc_middle::ty::offload_meta::{MappingFlags, OffloadMetadata, OffloadSize};
use rustc_span::bug;

use crate::attributes;
use crate::builder::Builder;
use crate::common::CodegenCx;
use crate::context::SimpleCx;
use crate::llvm::AttributePlace::Function;
use crate::llvm::{self, FunctionSignature, Linkage, Type, TypeKind, Value};

// LLVM kernel-independent globals required for offloading
pub(crate) struct OffloadGlobals<'ll> {
    pub launcher_fn: llvm::Value<'ll>,
    pub launcher_ty: llvm::FunctionSignature<'ll>,

    pub kernel_args_ty: KernelArgsTy,

    pub offload_entry_ty: llvm::Type<'ll>,

    pub begin_mapper: llvm::Value<'ll>,
    pub end_mapper: llvm::Value<'ll>,
    pub mapper_fn_ty: llvm::FunctionSignature<'ll>,

    pub ident_t_global: llvm::Value<'ll>,
}

impl<'ll> OffloadGlobals<'ll> {
    pub(crate) fn declare(cx: &CodegenCx<'ll, '_>) -> Self {
        let (launcher_fn, launcher_ty) = generate_launcher(cx);
        let kernel_args_ty = KernelArgsTy::new_decl(cx);
        let offload_entry_ty = TgtOffloadEntry::new_decl(cx);
        let (begin_mapper, _, end_mapper, mapper_fn_ty) = gen_tgt_data_mappers(cx);
        let ident_t_global = generate_at_one(cx);

        // We want LLVM's openmp-opt pass to pick up and optimize this module, since it covers both
        // openmp and offload optimizations.
        llvm::add_module_flag_u32(cx.llmod(), llvm::ModuleFlagMergeBehavior::Max, "openmp", 51);

        OffloadGlobals {
            launcher_fn,
            launcher_ty,
            kernel_args_ty,
            offload_entry_ty,
            begin_mapper,
            end_mapper,
            mapper_fn_ty,
            ident_t_global,
        }
    }
}

pub(crate) struct OffloadKernelDims<'ll> {
    num_workgroups: Value<'ll>,
    threads_per_block: Value<'ll>,
    workgroup_dims: [Value<'ll>; 3],
    thread_dims: [Value<'ll>; 3],
}

impl<'ll> OffloadKernelDims<'ll> {
    pub(crate) fn from_operands<'tcx>(
        builder: &mut Builder<'_, 'll, 'tcx>,
        workgroup_op: &OperandRef<'tcx, llvm::Value<'ll>>,
        thread_op: &OperandRef<'tcx, llvm::Value<'ll>>,
    ) -> Self {
        fn load_3_u32<'ll>(
            builder: &mut Builder<'_, 'll, '_>,
            place: PlaceValue<Value<'ll>>,
        ) -> [Value<'ll>; 3] {
            let ty = builder.type_i32();
            let size = 4;
            let v0 = builder.load(ty, place.llval, place.align);
            let p1 = builder.inbounds_ptradd(place.llval, builder.const_usize(size));
            let v1 = builder.load(ty, p1, place.align.restrict_for_offset(Size::from_bytes(size)));
            let p2 = builder.inbounds_ptradd(place.llval, builder.const_usize(size * 2));
            let v2 =
                builder.load(ty, p2, place.align.restrict_for_offset(Size::from_bytes(size * 2)));
            [v0, v1, v2]
        }

        let OperandValue::Ref(place) = workgroup_op.val else {
            bug!("expected array operand by reference");
        };
        let workgroup_val = load_3_u32(builder, place);

        let OperandValue::Ref(place) = thread_op.val else {
            bug!("expected array operand by reference");
        };
        let thread_val = load_3_u32(builder, place);

        fn mul_dim3<'ll, 'tcx>(
            builder: &mut Builder<'_, 'll, 'tcx>,
            [x, y, z]: [Value<'ll>; 3],
        ) -> Value<'ll> {
            let xy = builder.mul(x, y);
            builder.mul(xy, z)
        }

        let num_workgroups = mul_dim3(builder, workgroup_val);
        let threads_per_block = mul_dim3(builder, thread_val);

        OffloadKernelDims {
            workgroup_dims: workgroup_val,
            thread_dims: thread_val,
            num_workgroups,
            threads_per_block,
        }
    }
}

// ; Function Attrs: nounwind
// declare i32 @__tgt_target_kernel(ptr, i64, i32, i32, ptr, ptr) #2
fn generate_launcher<'ll>(
    cx: &CodegenCx<'ll, '_>,
) -> (llvm::Value<'ll>, llvm::FunctionSignature<'ll>) {
    let tptr = cx.type_ptr();
    let ti64 = cx.type_i64();
    let ti32 = cx.type_i32();
    let args = vec![tptr, ti64, ti32, ti32, tptr, tptr];
    let tgt_fn_ty = cx.type_func(&args, ti32);
    let name = "__tgt_target_kernel";
    let tgt_decl = declare_offload_fn(cx, name, tgt_fn_ty);
    let nounwind = llvm::AttributeKind::NoUnwind.create_attr(cx.llcx);
    attributes::apply_to_llfn(tgt_decl, Function, &[nounwind]);
    (tgt_decl, tgt_fn_ty)
}

/// Declares the `omp_get_num_devices` runtime function and returns the
/// declaration together with its type.
pub(crate) fn declare_omp_get_num_devices<'ll>(
    cx: &CodegenCx<'ll, '_>,
) -> (llvm::Value<'ll>, llvm::FunctionSignature<'ll>) {
    let ti32 = cx.type_i32();
    let tgt_fn_ty = cx.type_func(&[], ti32);
    let name = "omp_get_num_devices";
    let tgt_decl = declare_offload_fn(cx, name, tgt_fn_ty);
    let nounwind = llvm::AttributeKind::NoUnwind.create_attr(cx.llcx);
    attributes::apply_to_llfn(tgt_decl, Function, &[nounwind]);
    (tgt_decl, tgt_fn_ty)
}

// What is our @1 here? A magic global, used in our data_{begin/update/end}_mapper:
// @0 = private unnamed_addr constant [23 x i8] c";unknown;unknown;0;0;;\00", align 1
// @1 = private unnamed_addr constant %struct.ident_t { i32 0, i32 2, i32 0, i32 22, ptr @0 }, align 8
// FIXME(offload): @0 should include the file name (e.g. lib.rs) in which the function to be
// offloaded was defined.
pub(crate) fn generate_at_one<'ll>(cx: &CodegenCx<'ll, '_>) -> llvm::Value<'ll> {
    let unknown_txt = ";unknown;unknown;0;0;;";
    let c_entry_name = CString::new(unknown_txt).unwrap();
    let c_val = c_entry_name.as_bytes_with_nul();
    let initializer = crate::common::bytes_in_context(cx.llcx, c_val);
    let at_zero = add_unnamed_global(cx, "", initializer, PrivateLinkage);
    llvm::set_alignment(at_zero, Align::ONE);

    // @1 = private unnamed_addr constant %struct.ident_t { i32 0, i32 2, i32 0, i32 22, ptr @0 }, align 8
    let struct_elems = vec![
        cx.get_const_i32(0),
        cx.get_const_i32(2),
        cx.get_const_i32(0),
        cx.get_const_i32(22),
        at_zero,
    ];
    let struct_elems_ty: Vec<_> = struct_elems.iter().map(|&x| cx.val_ty(x)).collect();
    let struct_ident_ty = cx.type_named_struct("struct.ident_t", &struct_elems_ty);
    let initializer = crate::common::named_struct(struct_ident_ty, &struct_elems);
    let at_one = add_unnamed_global(cx, "", initializer, PrivateLinkage);
    llvm::set_alignment(at_one, Align::EIGHT);
    at_one
}

pub(crate) struct TgtOffloadEntry {
    //   uint64_t Reserved;
    //   uint16_t Version;
    //   uint16_t Kind;
    //   uint32_t Flags; Flags associated with the entry (see Target Region Entry Flags)
    //   void *Address; Address of global symbol within device image (function or global)
    //   char *SymbolName;
    //   uint64_t Size; Size of the entry info (0 if it is a function)
    //   uint64_t Data;
    //   void *AuxAddr;
}

impl TgtOffloadEntry {
    pub(crate) fn new_decl<'ll>(cx: &CodegenCx<'ll, '_>) -> llvm::Type<'ll> {
        let tptr = cx.type_ptr();
        let ti64 = cx.type_i64();
        let ti32 = cx.type_i32();
        let ti16 = cx.type_i16();
        // For each kernel to run on the gpu, we will later generate one entry of this type.
        // copied from LLVM
        let offload_entry_ty = cx.type_named_struct(
            "struct.__tgt_offload_entry",
            &[ti64, ti16, ti16, ti32, tptr, tptr, ti64, ti64, tptr],
        );
        offload_entry_ty
    }

    fn new<'ll>(
        cx: &CodegenCx<'ll, '_>,
        region_id: Value<'ll>,
        llglobal: Value<'ll>,
    ) -> [Value<'ll>; 9] {
        let reserved = cx.get_const_i64(0);
        let version = cx.get_const_i16(1);
        let kind = cx.get_const_i16(1);
        let flags = cx.get_const_i32(0);
        let size = cx.get_const_i64(0);
        let data = cx.get_const_i64(0);
        let aux_addr = cx.const_null(cx.type_ptr());
        [reserved, version, kind, flags, region_id, llglobal, size, data, aux_addr]
    }
}

// Taken from the LLVM APITypes.h declaration:
pub(crate) struct KernelArgsTy {
    pub field_offsets: [(&'static str, Size); Self::FIELD_COUNT],
    pub size: Size,
    pub align: Align,
    //  uint32_t Version = 0; // Version of this struct for ABI compatibility.
    //  uint32_t NumArgs = 0; // Number of arguments in each input pointer.
    //  void **ArgBasePtrs =
    //      nullptr;                 // Base pointer of each argument (e.g. a struct).
    //  void **ArgPtrs = nullptr;    // Pointer to the argument data.
    //  int64_t *ArgSizes = nullptr; // Size of the argument data in bytes.
    //  int64_t *ArgTypes = nullptr; // Type of the data (e.g. to / from).
    //  void **ArgNames = nullptr;   // Name of the data for debugging, possibly null.
    //  void **ArgMappers = nullptr; // User-defined mappers, possibly null.
    //  uint64_t Tripcount =
    // 0; // Tripcount for the teams / distribute loop, 0 otherwise.
    // struct {
    //    uint64_t NoWait : 1; // Was this kernel spawned with a `nowait` clause.
    //    uint64_t IsCUDA : 1; // Was this kernel spawned via CUDA.
    //    uint64_t Unused : 62;
    //  } Flags = {0, 0, 0}; // totals to 64 Bit, 8 Byte
    //  // The number of teams (for x,y,z dimension).
    //  uint32_t NumTeams[3] = {0, 0, 0};
    //  // The number of threads (for x,y,z dimension).
    //  uint32_t ThreadLimit[3] = {0, 0, 0};
    //  uint32_t DynCGroupMem = 0; // Amount of dynamic cgroup memory requested.
}

impl KernelArgsTy {
    const FIELD_COUNT: usize = 17;
    const OFFLOAD_VERSION: u64 = 3;
    const FLAGS: u64 = 1 << 6; // Enable StrictBlocksAndThreads
    const TRIPCOUNT: u64 = 0;

    fn new_decl<'ll>(cx: &CodegenCx<'ll, '_>) -> Self {
        let uint32_t = Primitive::Int(Integer::I32, Signedness::Unsigned);
        let ptr = Primitive::Pointer(cx.data_layout().default_address_space);
        let uint64_t = Primitive::Int(Integer::I64, Signedness::Unsigned);
        let mut current_offset = Size::ZERO;
        let mut max_align = Align::ONE;
        let field_offsets = [
            ("Version", uint32_t),
            ("NumArgs", uint32_t),
            ("ArgBasePtrs", ptr),
            ("ArgPtrs", ptr),
            ("ArgSizes", ptr),
            ("ArgTypes", ptr),
            ("ArgNames", ptr),
            ("ArgMappers", ptr),
            ("Tripcount", uint64_t),
            ("Flags", uint64_t),
            ("NumTeamsX", uint32_t),
            ("NumTeamsY", uint32_t),
            ("NumTeamsZ", uint32_t),
            ("ThreadLimitX", uint32_t),
            ("ThreadLimitY", uint32_t),
            ("ThreadLimitZ", uint32_t),
            ("DynCGroupMem", uint32_t),
        ]
        .map(|(name, ty)| {
            let align = ty.default_align(cx);
            let this_offset = current_offset.align_to(align);
            current_offset = this_offset + ty.size(cx);
            max_align = max_align.max(align);
            (name, this_offset)
        });
        Self { field_offsets, size: current_offset.align_to(max_align), align: max_align }
    }

    fn new<'ll, 'tcx>(
        cx: &CodegenCx<'ll, 'tcx>,
        num_args: u64,
        memtransfer_types: Value<'ll>,
        geps: [Value<'ll>; 3],
        workgroup_dims: [Value<'ll>; 3],
        thread_dims: [Value<'ll>; 3],
        dyn_cache: Value<'ll>,
    ) -> [Value<'ll>; Self::FIELD_COUNT] {
        [
            // Version
            cx.get_const_i32(KernelArgsTy::OFFLOAD_VERSION),
            // NumArgs
            cx.get_const_i32(num_args),
            // ArgBasePtrs
            geps[0],
            // ArgPtrs
            geps[1],
            // ArgSizes
            geps[2],
            // ArgTypes
            memtransfer_types,
            // The next two are debug infos. FIXME(offload): set them
            // ArgNames
            cx.const_null(cx.type_ptr()), // dbg
            // ArgMappers
            cx.const_null(cx.type_ptr()), // dbg
            // Tripcount
            cx.get_const_i64(KernelArgsTy::TRIPCOUNT),
            // Flags
            cx.get_const_i64(KernelArgsTy::FLAGS),
            // NumTeams
            workgroup_dims[0],
            workgroup_dims[1],
            workgroup_dims[2],
            // ThreadLimit
            thread_dims[0],
            thread_dims[1],
            thread_dims[2],
            // DynCGroupMem
            dyn_cache,
        ]
    }
}

// Contains LLVM values needed to manage offloading for a single kernel.
#[derive(Copy, Clone)]
pub(crate) struct OffloadKernelGlobals<'ll> {
    pub offload_sizes: llvm::Value<'ll>,
    pub memtransfer_begin: llvm::Value<'ll>,
    pub memtransfer_kernel: llvm::Value<'ll>,
    pub memtransfer_end: llvm::Value<'ll>,
    pub region_id: llvm::Value<'ll>,
}

fn gen_tgt_data_mappers<'ll>(
    cx: &CodegenCx<'ll, '_>,
) -> (llvm::Value<'ll>, llvm::Value<'ll>, llvm::Value<'ll>, llvm::FunctionSignature<'ll>) {
    let tptr = cx.type_ptr();
    let ti64 = cx.type_i64();
    let ti32 = cx.type_i32();

    let args = vec![tptr, ti64, ti32, tptr, tptr, tptr, tptr, tptr, tptr];
    let mapper_fn_ty = cx.type_func(&args, cx.type_void());
    let mapper_begin = "__tgt_target_data_begin_mapper";
    let mapper_update = "__tgt_target_data_update_mapper";
    let mapper_end = "__tgt_target_data_end_mapper";
    let begin_mapper_decl = declare_offload_fn(cx, mapper_begin, mapper_fn_ty);
    let update_mapper_decl = declare_offload_fn(cx, mapper_update, mapper_fn_ty);
    let end_mapper_decl = declare_offload_fn(cx, mapper_end, mapper_fn_ty);

    let nounwind = llvm::AttributeKind::NoUnwind.create_attr(cx.llcx);
    attributes::apply_to_llfn(begin_mapper_decl, Function, &[nounwind]);
    attributes::apply_to_llfn(update_mapper_decl, Function, &[nounwind]);
    attributes::apply_to_llfn(end_mapper_decl, Function, &[nounwind]);

    (begin_mapper_decl, update_mapper_decl, end_mapper_decl, mapper_fn_ty)
}

fn add_priv_unnamed_arr<'ll>(cx: &SimpleCx<'ll>, name: &str, vals: &[u64]) -> llvm::Value<'ll> {
    let ti64 = cx.type_i64();
    let mut size_val = Vec::with_capacity(vals.len());
    for &val in vals {
        size_val.push(cx.get_const_i64(val));
    }
    let initializer = cx.const_array(ti64, &size_val);
    add_unnamed_global(cx, name, initializer, PrivateLinkage)
}

pub(crate) fn add_unnamed_global<'ll>(
    cx: &SimpleCx<'ll>,
    name: &str,
    initializer: llvm::Value<'ll>,
    l: Linkage,
) -> llvm::Value<'ll> {
    let llglobal = add_global(cx, name, initializer, l);
    llvm::LLVMSetUnnamedAddress(llglobal, llvm::UnnamedAddr::Global);
    llglobal
}

pub(crate) fn add_global<'ll>(
    cx: &SimpleCx<'ll>,
    name: &str,
    initializer: llvm::Value<'ll>,
    l: Linkage,
) -> llvm::Value<'ll> {
    let c_name = CString::new(name).unwrap();
    let llglobal: llvm::Value<'ll> = llvm::add_global(cx.llmod, cx.val_ty(initializer), &c_name);
    llvm::set_global_constant(llglobal, true);
    llvm::set_linkage(llglobal, l);
    llvm::set_initializer(llglobal, initializer);
    llglobal
}

// This function returns a memtransfer value which encodes how arguments to this kernel shall be
// mapped to/from the gpu. It also returns a region_id with the name of this kernel, to be
// concatenated into the list of region_ids.
pub(crate) fn gen_define_handling<'ll>(
    cx: &CodegenCx<'ll, '_>,
    metadata: &[OffloadMetadata],
    symbol: String,
    offload_globals: &OffloadGlobals<'ll>,
) -> OffloadKernelGlobals<'ll> {
    if let Some(entry) = cx.offload_kernel_cache.borrow().get(&symbol) {
        return *entry;
    }

    let offload_entry_ty = offload_globals.offload_entry_ty;

    let (sizes, transfer): (Vec<_>, Vec<_>) =
        metadata.iter().map(|m| (m.payload_size, m.mode)).unzip();
    // Our begin mapper should only see simplified information about which args have to be
    // transferred to the device, the end mapper only about which args should be transferred back.
    // Any information beyond that makes it harder for LLVM's opt pass to evaluate whether it can
    // safely move (=optimize) the LLVM-IR location of this data transfer. Only the mapping types
    // mentioned below are handled, so make sure that we don't generate any other ones.
    let handled_mappings = MappingFlags::TO
        | MappingFlags::FROM
        | MappingFlags::TARGET_PARAM
        | MappingFlags::LITERAL
        | MappingFlags::IMPLICIT;
    for arg in &transfer {
        debug_assert!(!arg.contains_unknown_bits());
        debug_assert!(handled_mappings.contains(*arg));
    }

    let valid_begin_mappings = MappingFlags::TO | MappingFlags::LITERAL | MappingFlags::IMPLICIT;
    let transfer_to: Vec<u64> =
        transfer.iter().map(|m| m.intersection(valid_begin_mappings).bits()).collect();
    let transfer_from: Vec<u64> =
        transfer.iter().map(|m| m.intersection(MappingFlags::FROM).bits()).collect();
    let valid_kernel_mappings = MappingFlags::LITERAL | MappingFlags::IMPLICIT;
    // FIXME(offload): add `OMP_MAP_TARGET_PARAM = 0x20` only if necessary
    let transfer_kernel: Vec<u64> = transfer
        .iter()
        .map(|m| (m.intersection(valid_kernel_mappings) | MappingFlags::TARGET_PARAM).bits())
        .collect();

    let actual_sizes = sizes
        .iter()
        .map(|s| match s {
            OffloadSize::Static(sz) => *sz,
            // NOTE(Sa4dUs): set `.offload_sizes` entry to 0 for sizes that we determine at runtime, just like clang
            _ => 0,
        })
        .collect::<Vec<_>>();
    let offload_sizes =
        add_priv_unnamed_arr(cx, &format!(".offload_sizes.{symbol}"), &actual_sizes);
    let memtransfer_begin =
        add_priv_unnamed_arr(cx, &format!(".offload_maptypes.{symbol}.begin"), &transfer_to);
    let memtransfer_kernel =
        add_priv_unnamed_arr(cx, &format!(".offload_maptypes.{symbol}.kernel"), &transfer_kernel);
    let memtransfer_end =
        add_priv_unnamed_arr(cx, &format!(".offload_maptypes.{symbol}.end"), &transfer_from);

    // Next: For each function, generate these three entries. A weak constant,
    // the llvm.rodata entry name, and  the llvm_offload_entries value

    let name = format!(".{symbol}.region_id");
    let initializer = cx.get_const_i8(0);
    let region_id = add_global(cx, &name, initializer, WeakAnyLinkage);

    let c_entry_name = CString::new(symbol.clone()).unwrap();
    let c_val = c_entry_name.as_bytes_with_nul();
    let offload_entry_name = format!(".offloading.entry_name.{symbol}");

    let initializer = crate::common::bytes_in_context(cx.llcx, c_val);
    let llglobal = add_unnamed_global(cx, &offload_entry_name, initializer, InternalLinkage);
    llvm::set_alignment(llglobal, Align::ONE);
    llvm::set_section(llglobal, c".llvm.rodata.offloading");

    let name = format!(".offloading.entry.{symbol}");

    // See the __tgt_offload_entry documentation above.
    let elems = TgtOffloadEntry::new(cx, region_id, llglobal);

    let initializer = crate::common::named_struct(offload_entry_ty, &elems);
    let c_name = CString::new(name).unwrap();
    let offload_entry = llvm::add_global(cx.llmod, offload_entry_ty, &c_name);
    llvm::set_global_constant(offload_entry, true);
    llvm::set_linkage(offload_entry, WeakAnyLinkage);
    llvm::set_initializer(offload_entry, initializer);
    llvm::set_alignment(offload_entry, Align::EIGHT);
    let c_section_name = CString::new("llvm_offload_entries").unwrap();
    llvm::set_section(offload_entry, &c_section_name);

    cx.mark_compiler_used_global(offload_entry);

    let result = OffloadKernelGlobals {
        offload_sizes,
        memtransfer_begin,
        memtransfer_kernel,
        memtransfer_end,
        region_id,
    };

    cx.offload_kernel_cache.borrow_mut().insert(symbol, result);

    result
}

fn declare_offload_fn<'ll>(
    cx: &CodegenCx<'ll, '_>,
    name: &str,
    ty: llvm::FunctionSignature<'ll>,
) -> llvm::Value<'ll> {
    crate::declare::declare_simple_fn(
        cx,
        name,
        llvm::CallConv::CCallConv,
        llvm::UnnamedAddr::No,
        llvm::Visibility::Default,
        ty,
    )
}

pub(crate) fn scalar_width<'ll>(cx: &SimpleCx<'ll>, ty: Type<'ll>) -> u64 {
    if let Some(float) = cx.float_type(ty) {
        float.size().bits()
    } else if let Some(width) = cx.int_width(ty) {
        width
    } else if cx.type_kind(ty) == TypeKind::Pointer {
        bug!("scalar_width doesn't support pointer type {ty:?}")
    } else {
        bug!("scalar_width was called on a non scalar type {ty:?}")
    }
}

fn get_runtime_size<'ll, 'tcx>(
    builder: &mut Builder<'_, 'll, 'tcx>,
    args: &[Value<'ll>],
    index: usize,
    meta: &OffloadMetadata,
) -> Value<'ll> {
    match meta.payload_size {
        OffloadSize::Slice { element_size } => {
            let length_idx = index + 1;
            let length = args[length_idx];
            let length_i64 = builder.intcast(length, builder.cx.type_i64(), Signedness::Unsigned);
            builder.mul(length_i64, builder.cx.get_const_i64(element_size))
        }
        _ => bug!("unexpected offload size {:?}", meta.payload_size),
    }
}

// For each kernel *call*, we now use some of our previous declared globals to move data to and from
// the gpu. For now, we only handle the data transfer part of it.
// If two consecutive kernels use the same memory, we still move it to the host and back to the gpu.
// Since in our frontend users (by default) don't have to specify data transfer, this is something
// we should optimize in the future! In some cases we can directly zero-allocate on the device and
// only move data back, or if something is immutable, we might only copy it to the device.
//
// Current steps:
// 0. Alloca some variables for the following steps
// 1. set insert point before kernel call.
// 2. generate all the GEPS and stores, to be used in 3)
// 3. generate __tgt_target_data_begin calls to move data to the GPU
//
// unchanged: keep kernel call. Later move the kernel to the GPU
//
// 4. set insert point after kernel call.
// 5. generate all the GEPS and stores, to be used in 6)
// 6. generate __tgt_target_data_end calls to move data from the GPU
pub(crate) fn gen_call_handling<'ll, 'tcx>(
    builder: &mut Builder<'_, 'll, 'tcx>,
    offload_data: &OffloadKernelGlobals<'ll>,
    args: &[Value<'ll>],
    types: &[Type<'ll>],
    metadata: &[OffloadMetadata],
    offload_globals: &OffloadGlobals<'ll>,
    offload_dims: &OffloadKernelDims<'ll>,
    dyn_cache: Value<'ll>,
    device_id: Value<'ll>,
) {
    let cx = builder.cx;
    let &OffloadKernelGlobals {
        offload_sizes,
        memtransfer_begin,
        memtransfer_kernel,
        memtransfer_end,
        region_id,
    } = offload_data;
    let &OffloadKernelDims { num_workgroups, threads_per_block, workgroup_dims, thread_dims } =
        offload_dims;

    let has_dynamic = metadata.iter().any(|m| !matches!(m.payload_size, OffloadSize::Static(_)));

    let tgt_decl = offload_globals.launcher_fn;
    let tgt_target_kernel_ty = offload_globals.launcher_ty;

    let tgt_kernel_decl = &offload_globals.kernel_args_ty;
    let begin_mapper_decl = offload_globals.begin_mapper;
    let end_mapper_decl = offload_globals.end_mapper;
    let fn_ty = offload_globals.mapper_fn_ty;

    let num_args = types.len() as u64;
    // `codegen_offload` builds `metadata` and `types` together from the callee's ABI arguments, so
    // they always have one entry each. `args` is built by `get_args_from_tuple` from the same ABI,
    // and the loop below indexes it with `num_args`, so the three must agree: if they ever diverge,
    // it would read past the end of `args` or pair a value with another argument's mapping.
    assert_eq!(
        args.len(),
        metadata.len(),
        "offload argument list and metadata disagree; `get_args_from_tuple` and `handle_abi` must \
         produce one value and one metadata entry per kernel argument"
    );
    assert_eq!(
        args.len(),
        types.len(),
        "offload argument list and type list disagree; `get_args_from_tuple` and `handle_abi` must \
         produce one value and one type per kernel argument"
    );
    let bb = builder.llbb();

    // Step 0)
    unsafe {
        llvm::LLVMRustPositionBuilderPastAllocas(builder.llbuilder(), builder.llfn());
    }

    let pointer_array_size = cx.data_layout().pointer_size() * num_args;
    // Baseptr are just the input pointer to the kernel, stored in a local alloca
    let a1 = builder.direct_alloca(pointer_array_size, Align::EIGHT, ".offload_baseptrs");
    // Ptrs are the result of a gep into the baseptr, at least for our trivial types.
    let a2 = builder.direct_alloca(pointer_array_size, Align::EIGHT, ".offload_ptrs");
    // These represent the sizes in bytes, e.g. the entry for `&[f64; 16]` will be 8*16.
    let size_array_size = Size::from_bytes(8) * num_args;

    let a4 = if has_dynamic {
        let alloc = builder.direct_alloca(size_array_size, Align::EIGHT, ".offload_sizes");

        builder.memcpy(
            alloc,
            Align::EIGHT,
            offload_sizes,
            Align::EIGHT,
            cx.get_const_i64(8 * args.len() as u64),
            MemFlags::empty(),
            None,
        );

        alloc
    } else {
        offload_sizes
    };

    //%kernel_args = alloca %struct.__tgt_kernel_arguments, align 8
    let a5 = builder.direct_alloca(tgt_kernel_decl.size, tgt_kernel_decl.align, "kernel_args");

    // Step 1)
    unsafe {
        llvm::LLVMPositionBuilderAtEnd(builder.llbuilder(), bb);
    }

    // Now we allocate once per function param, a copy to be passed to one of our maps.
    let mut vals = vec![];
    let mut geps = vec![];
    for &v in args {
        let ty = cx.val_ty(v);
        let ty_kind = cx.type_kind(ty);
        let (base_val, gep_base) = match ty_kind {
            TypeKind::Pointer => (v, v),
            TypeKind::Half | TypeKind::Float | TypeKind::Double | TypeKind::Integer => {
                // FIXME(Sa4dUs): check for `f128` support, latest NVIDIA cards support it
                let num_bits = scalar_width(cx, ty);

                let bb = builder.llbb();
                unsafe {
                    llvm::LLVMRustPositionBuilderPastAllocas(builder.llbuilder(), builder.llfn());
                }
                let addr = builder.direct_alloca(Size::from_bytes(8), Align::EIGHT, "addr");
                unsafe {
                    llvm::LLVMPositionBuilderAtEnd(builder.llbuilder(), bb);
                }

                let cast = builder.bitcast(v, cx.type_ix(num_bits));
                let value = builder.zext(cast, cx.type_i64());
                builder.store(value, addr, Align::EIGHT);
                (value, addr)
            }
            other => bug!("offload does not support {other:?}"),
        };

        vals.push(base_val);
        geps.push(gep_base);
    }

    for i in 0..num_args {
        let pointer_offset = cx.const_usize((cx.data_layout().pointer_size() * i).bytes());
        let gep1 = builder.inbounds_ptradd(a1, pointer_offset);
        builder.store(vals[i as usize], gep1, Align::EIGHT);
        let gep2 = builder.inbounds_ptradd(a2, pointer_offset);
        builder.store(geps[i as usize], gep2, Align::EIGHT);

        if !matches!(metadata[i as usize].payload_size, OffloadSize::Static(_)) {
            let gep3 = builder.inbounds_ptradd(a4, cx.const_usize(8 * i));
            let size_val = get_runtime_size(builder, args, i as usize, &metadata[i as usize]);
            builder.store(size_val, gep3, Align::EIGHT);
        }
    }

    // For now we have a very simplistic indexing scheme into our
    // offload_{baseptrs,ptrs,sizes}. We will probably improve this along with our gpu frontend pr.
    fn get_geps<'ll, 'tcx>(
        _builder: &mut Builder<'_, 'll, 'tcx>,
        a1: Value<'ll>,
        a2: Value<'ll>,
        a4: Value<'ll>,
        _is_dynamic: bool,
    ) -> [Value<'ll>; 3] {
        [a1, a2, a4]
    }

    fn generate_mapper_call<'ll, 'tcx>(
        builder: &mut Builder<'_, 'll, 'tcx>,
        geps: [Value<'ll>; 3],
        o_type: Value<'ll>,
        fn_to_call: Value<'ll>,
        fn_ty: FunctionSignature<'ll>,
        num_args: u64,
        s_ident_t: Value<'ll>,
    ) {
        let cx = builder.cx;
        let nullptr = cx.const_null(cx.type_ptr());
        let i64_max = cx.get_const_i64(u64::MAX);
        let num_args = cx.get_const_i32(num_args);
        let args =
            vec![s_ident_t, i64_max, num_args, geps[0], geps[1], geps[2], o_type, nullptr, nullptr];
        builder.call(fn_ty, None, None, fn_to_call, ReturnSlot::Direct, &args, None, None);
    }

    // Step 2)
    let s_ident_t = offload_globals.ident_t_global;
    let geps = get_geps(builder, a1, a2, a4, has_dynamic);
    generate_mapper_call(
        builder,
        geps,
        memtransfer_begin,
        begin_mapper_decl,
        fn_ty,
        num_args,
        s_ident_t,
    );
    let values = KernelArgsTy::new(
        cx,
        num_args,
        memtransfer_kernel,
        geps,
        workgroup_dims,
        thread_dims,
        dyn_cache,
    );

    // Step 3)
    // Here we fill the KernelArgsTy, see the documentation above
    for ((name, offset), value) in tgt_kernel_decl.field_offsets.into_iter().zip(values) {
        let ptr = if offset.bytes() == 0 {
            a5
        } else {
            let ptr = builder.inbounds_ptradd(a5, cx.const_usize(offset.bytes()));
            llvm::set_value_name(ptr, name.as_bytes());
            ptr
        };

        builder.store(value, ptr, tgt_kernel_decl.align.restrict_for_offset(offset));
    }

    let device_id = builder.sext(device_id, cx.type_i64());
    let args = vec![s_ident_t, device_id, num_workgroups, threads_per_block, region_id, a5];
    builder.call(tgt_target_kernel_ty, None, None, tgt_decl, ReturnSlot::Direct, &args, None, None);
    // %41 = call i32 @__tgt_target_kernel(ptr @1, i64 -1, i32 2097152, i32 256, ptr @.kernel_1.region_id, ptr %kernel_args)

    // Step 4)
    let geps = get_geps(builder, a1, a2, a4, has_dynamic);
    generate_mapper_call(
        builder,
        geps,
        memtransfer_end,
        end_mapper_decl,
        fn_ty,
        num_args,
        s_ident_t,
    );
}
