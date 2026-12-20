use llvm::Linkage::WeakAnyLinkage;
use rustc_abi::{Align, Size};
use rustc_codegen_ssa::traits::{
    BaseTypeCodegenMethods, BuilderMethods, ConstCodegenMethods, ReturnSlot,
};

use super::{
    OffloadKernelDims, TgtOffloadEntry, add_global, declare_offload_fn, gen_offload_entry,
};
use crate::attributes;
use crate::builder::Builder;
use crate::common::CodegenCx;
use crate::llvm::AttributePlace::Function;
use crate::llvm::{self, FunctionSignature, Type, Value};

type OlFn<'ll> = (Value<'ll>, FunctionSignature<'ll>);

/// Globals shared by every liboffload launch. The constructor added after LTO fills `queue` and
/// `device` before `main`, and defines `check`.
pub(crate) struct LibOffloadGlobals<'ll> {
    launch: OlFn<'ll>,
    sync: OlFn<'ll>,
    /// Aborts with the error message of a non-null `ol_result_t`.
    check: OlFn<'ll>,
    offload_entry_ty: Type<'ll>,
    queue: Value<'ll>,
    device: Value<'ll>,
}

impl<'ll> LibOffloadGlobals<'ll> {
    pub(crate) fn declare(cx: &CodegenCx<'ll, '_>) -> Self {
        let ptr = cx.type_ptr();
        let queue = add_handle_slot(cx, ".rust_offload.queue");
        let device = add_handle_slot(cx, ".rust_offload.device");
        // Only the constructor, added after optimization, stores into them. Without this, LLVM
        // folds their loads to null.
        cx.add_compiler_used_global(queue);
        cx.add_compiler_used_global(device);

        LibOffloadGlobals {
            launch: declare_ol_fn(
                cx,
                "olLaunchKernel",
                &[ptr, ptr, ptr, ptr, ptr, cx.type_i64(), ptr, ptr],
                ptr,
            ),
            sync: declare_ol_fn(cx, "olSyncQueue", &[ptr], ptr),
            check: declare_ol_fn(cx, ".rust_offload.check", &[ptr], cx.type_void()),
            offload_entry_ty: TgtOffloadEntry::new_decl(cx),
            queue,
            device,
        }
    }
}

/// A pointer-sized global, null until the constructor stores a liboffload handle into it.
fn add_handle_slot<'ll>(cx: &CodegenCx<'ll, '_>, name: &str) -> Value<'ll> {
    let slot = add_global(cx, name, cx.const_null(cx.type_ptr()), WeakAnyLinkage);
    llvm::set_global_constant(slot, false);
    slot
}

fn declare_ol_fn<'ll>(
    cx: &CodegenCx<'ll, '_>,
    name: &str,
    args: &[Type<'ll>],
    ret: Type<'ll>,
) -> OlFn<'ll> {
    let ty = cx.type_func(args, ret);
    let decl = declare_offload_fn(cx, name, ty);
    let nounwind = llvm::AttributeKind::NoUnwind.create_attr(cx.llcx);
    attributes::apply_to_llfn(decl, Function, &[nounwind]);
    (decl, ty)
}

/// Emits a synchronous kernel launch. The kernel handle is in the kernel's `region_id`, where the
/// constructor stores it.
pub(crate) fn gen_call_handling<'ll>(
    builder: &mut Builder<'_, 'll, '_>,
    symbol: &str,
    globals: &LibOffloadGlobals<'ll>,
    dims: &OffloadKernelDims<'ll>,
    dyn_cache: Value<'ll>,
) {
    let cx = builder.cx;
    let region_id = gen_region_id(cx, symbol, globals);
    let ptr = cx.type_ptr();
    let align = builder.tcx.data_layout.pointer_align();
    let [queue, device, kernel] =
        [globals.queue, globals.device, region_id].map(|slot| builder.load(ptr, slot, align));
    let size_args = gen_launch_size_args(builder, dims, dyn_cache);
    let null = cx.const_null(ptr);

    // No launch properties and no kernel arguments yet.
    let args = [queue, device, kernel, size_args, null, cx.get_const_i64(0), null, null];
    let launched = call(builder, globals.launch, &args);
    call(builder, globals.check, &[launched]);
    let synced = call(builder, globals.sync, &[queue]);
    call(builder, globals.check, &[synced]);
}

/// The `region_id` of a kernel and its offload entry, emitted once per kernel.
fn gen_region_id<'ll>(
    cx: &CodegenCx<'ll, '_>,
    symbol: &str,
    globals: &LibOffloadGlobals<'ll>,
) -> Value<'ll> {
    let name = format!(".{symbol}.region_id");
    if let Some(region_id) = cx.get_declared_value(&name) {
        return region_id;
    }
    let region_id = add_handle_slot(cx, &name);
    gen_offload_entry(cx, globals.offload_entry_ty, symbol, region_id);
    region_id
}

/// Fills an `ol_kernel_launch_size_args_t` on the stack: `Dimensions`, `NumGroups`, `GroupSize`
/// and `DynSharedMemory`.
fn gen_launch_size_args<'ll>(
    builder: &mut Builder<'_, 'll, '_>,
    dims: &OffloadKernelDims<'ll>,
    dyn_cache: Value<'ll>,
) -> Value<'ll> {
    let args = builder.alloca(Size::from_bytes(40), Align::EIGHT);
    builder.store(builder.const_usize(3), args, Align::EIGHT);

    let mut ptr = builder.inbounds_ptradd(args, builder.const_usize(8));
    let stride = builder.const_usize(4);

    for dim in dims.workgroup_dims.into_iter().chain(dims.thread_dims) {
        builder.store(dim, ptr, Align::FOUR);
        ptr = builder.inbounds_ptradd(ptr, stride);
    }

    let dync = builder.zext(dyn_cache, builder.type_isize());

    builder.store(dync, ptr, Align::EIGHT);

    args
}

fn call<'ll>(
    builder: &mut Builder<'_, 'll, '_>,
    (f, ty): OlFn<'ll>,
    args: &[Value<'ll>],
) -> Value<'ll> {
    builder.call(ty, None, None, f, ReturnSlot::Direct, args, None, None)
}
