use rustc_hir::def_id::DefId;
use rustc_middle::mir::interpret::ConstAllocation;

use super::BackendTypes;

pub trait StaticCodegenMethods: BackendTypes {
    fn static_addr_of(&self, alloc: ConstAllocation<'_>, kind: Option<&str>) -> Self::Value;
    fn codegen_static(&mut self, def_id: DefId);
}

pub trait StaticBuilderMethods: BackendTypes {
    fn get_static(&mut self, def_id: DefId) -> Self::Value;
}

pub trait UsedCodegenMethods: BackendTypes {
    type Global;

    /// Ensure this global is not elided by the linker even if it appears unused.
    ///
    /// This corresponds to `#[used(linker)]`.
    fn mark_linker_used_global(&self, global: Self::Global);

    /// Ensure this global is not elided by the compiler even if it appears unused.
    ///
    /// This corresponds to `#[used(compiler)]`.
    fn mark_compiler_used_global(&self, global: Self::Global);

    /// Ensure this function is not elided by the compiler even if it appears unused.
    fn mark_compiler_used_function(&self, function: Self::Function);
}
