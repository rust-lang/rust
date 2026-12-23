pub(crate) mod liboffload;
pub(crate) mod openmp;

use std::ffi::CString;

use llvm::Linkage::*;
use rustc_abi::{Align, Size};
use rustc_codegen_ssa::mir::operand::{OperandRef, OperandValue};
use rustc_codegen_ssa::mir::place::PlaceValue;
use rustc_codegen_ssa::traits::{BaseTypeCodegenMethods, BuilderMethods, ConstCodegenMethods};
use rustc_session::config::Offload;
use rustc_span::bug;

use crate::builder::Builder;
use crate::common::CodegenCx;
use crate::context::SimpleCx;
use crate::llvm::{self, Linkage, Type, TypeKind, Value};

// LLVM kernel-independent globals of the offload runtime in use.
pub(crate) enum OffloadGlobals<'ll> {
    OpenMp(openmp::OpenMpGlobals<'ll>),
    LibOffload(liboffload::LibOffloadGlobals<'ll>),
}

impl<'ll> OffloadGlobals<'ll> {
    pub(crate) fn declare(cx: &CodegenCx<'ll, '_>) -> Self {
        if cx.tcx.sess.opts.unstable_opts.offload.contains(&Offload::LibOffload) {
            Self::LibOffload(liboffload::LibOffloadGlobals::declare(cx))
        } else {
            Self::OpenMp(openmp::OpenMpGlobals::declare(cx))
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

// Emits the offload entry of a kernel: its name and the address of its `region_id`, in the
// `llvm_offload_entries` section. Both runtimes use it.
pub(crate) fn gen_offload_entry<'ll>(
    cx: &CodegenCx<'ll, '_>,
    offload_entry_ty: Type<'ll>,
    symbol: &str,
    region_id: Value<'ll>,
) {
    let c_entry_name = CString::new(symbol).unwrap();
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

    cx.add_compiler_used_global(offload_entry);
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
