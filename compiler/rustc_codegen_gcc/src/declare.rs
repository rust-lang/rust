#[cfg(feature = "master")]
use gccjit::{FnAttribute, ToRValue, VarAttribute};
use gccjit::{Function, FunctionType, GlobalKind, LValue, RValue, Type};
use rustc_codegen_ssa::traits::BaseTypeCodegenMethods;
use rustc_middle::ty::{Instance, Ty};
use rustc_span::{Symbol, bug};
use rustc_target::callconv::FnAbi;
use rustc_target::spec::Arch;

use crate::abi::FnAbiGccExt;
use crate::context::CodegenCx;

/// The global declared under a symbol name in this codegen unit.
#[derive(Clone, Copy)]
pub struct NamedGlobal<'gcc> {
    pub global: LValue<'gcc>,
    pub is_definition: bool,
}

impl<'gcc, 'tcx> CodegenCx<'gcc, 'tcx> {
    /// The symbol name of `instance`, as GCC must spell it.
    #[expect(clippy::disallowed_methods)]
    pub fn symbol_name(&self, instance: Instance<'tcx>) -> &'tcx str {
        self.gcc_symbol_name(self.tcx.symbol_name(instance).name)
    }

    /// Removes the leading `\x01` with which rustc, like LLVM, marks a symbol name to emit
    /// verbatim. Every name rustc hands over goes through here, so the backend never sees it.
    pub fn gcc_symbol_name<'name>(&self, name: &'name str) -> &'name str {
        let Some(verbatim_name) = name.strip_prefix('\x01') else {
            return name;
        };
        // GCC adds a `_` to every symbol on these targets and libgccjit cannot opt out of it.
        let target = &self.tcx.sess.target;
        if target.is_like_darwin || (target.is_like_windows && target.arch == Arch::X86) {
            self.tcx.dcx().fatal(format!(
                "the GCC backend cannot emit the symbol `{verbatim_name}` verbatim on this target"
            ));
        }
        verbatim_name
    }

    #[expect(clippy::disallowed_methods)]
    pub fn declare_unnamed_global(&self, ty: Type<'gcc>) -> LValue<'gcc> {
        let name = self.generate_local_symbol_name("global");
        self.context.new_global(None, GlobalKind::Internal, ty, name)
    }

    #[expect(clippy::disallowed_methods)]
    pub fn declare_global_with_linkage(
        &self,
        name: &str,
        ty: Type<'gcc>,
        linkage: GlobalKind,
    ) -> LValue<'gcc> {
        if let Some(named) = self.globals.borrow().get(name) {
            return named.global;
        }
        let global = self.context.new_global(None, linkage, ty, name);
        let is_definition = !matches!(linkage, GlobalKind::Imported);
        self.globals.borrow_mut().insert(name.to_string(), NamedGlobal { global, is_definition });
        global
    }

    pub fn declare_func(
        &self,
        name: &str,
        return_type: Type<'gcc>,
        params: &[Type<'gcc>],
        variadic: bool,
    ) -> Function<'gcc> {
        self.linkage.set(FunctionType::Extern);
        declare_raw_fn(self, name, None, return_type, params, variadic)
    }

    /// Returns the global already declared as `name`, if any: two GCC declarations of one symbol
    /// would be two objects to the optimizer.
    #[expect(clippy::disallowed_methods)]
    pub fn declare_global(
        &self,
        name: &str,
        ty: Type<'gcc>,
        global_kind: GlobalKind,
        is_tls: bool,
        link_section: Option<Symbol>,
    ) -> LValue<'gcc> {
        if let Some(named) = self.globals.borrow().get(name) {
            return named.global;
        }
        let is_definition = !matches!(global_kind, GlobalKind::Imported);
        let global = self.context.new_global(None, global_kind, ty, name);
        if is_tls {
            global.set_tls_model(self.tls_model);
        }
        if let Some(link_section) = link_section {
            #[cfg(feature = "master")]
            global.add_attribute(VarAttribute::Section(link_section.as_str()));
            #[cfg(not(feature = "master"))]
            global.set_link_section(link_section.as_str());
        }
        self.globals.borrow_mut().insert(name.to_string(), NamedGlobal { global, is_definition });
        global
    }

    #[expect(clippy::disallowed_methods)]
    pub fn declare_private_global(&self, name: &str, ty: Type<'gcc>) -> LValue<'gcc> {
        let global = self.context.new_global(None, GlobalKind::Internal, ty, name);
        let named = NamedGlobal { global, is_definition: true };
        self.globals.borrow_mut().insert(name.to_string(), named);
        global
    }

    pub fn declare_entry_fn(
        &self,
        name: &str,
        _fn_type: Type<'gcc>,
        #[cfg(feature = "master")] callconv: Option<FnAttribute<'gcc>>,
        #[cfg(not(feature = "master"))] callconv: Option<()>,
    ) -> Function<'gcc> {
        // FIXME(antoyo): use the fn_type parameter.
        let const_string = self.context.new_type::<u8>().make_pointer().make_pointer();
        let return_type = self.type_i32();
        let variadic = false;
        self.linkage.set(FunctionType::Exported);
        declare_raw_fn(
            self,
            name,
            callconv,
            return_type,
            &[self.type_i32(), const_string],
            variadic,
        )
    }

    pub fn declare_fn(&self, name: &str, fn_abi: &FnAbi<'tcx, Ty<'tcx>>) -> Function<'gcc> {
        let fn_abi_gcc = fn_abi.gcc_type(self);
        #[cfg(feature = "master")]
        let conv = fn_abi.gcc_cconv(self);
        #[cfg(not(feature = "master"))]
        let conv = None;
        let func = declare_raw_fn(
            self,
            name,
            conv,
            fn_abi_gcc.return_type,
            &fn_abi_gcc.arguments_type,
            fn_abi_gcc.is_c_variadic,
        );
        self.on_stack_function_params.borrow_mut().insert(func, fn_abi_gcc.on_stack_param_indices);
        #[cfg(feature = "master")]
        if fn_abi_gcc.has_indirect_return {
            // Return in memory even where the target ABI would use registers, as cg_llvm does for
            // `PassMode::Indirect`.
            func.set_indirect_return();
            // `get_param(0)` hands out this local's address and `ret_void` returns it. As the named
            // return value, it lives in the caller's return slot instead of being copied there.
            if self.linkage.get() != FunctionType::Extern {
                self.functions_with_indirect_return.borrow_mut().entry(func).or_insert_with(|| {
                    let return_value =
                        func.new_local(None, fn_abi_gcc.return_type, "indirectReturn");
                    func.set_named_return_value(return_value);
                    return_value
                });
            }
        }
        #[cfg(feature = "master")]
        for fn_attr in fn_abi_gcc.fn_attributes {
            func.add_attribute(fn_attr);
        }
        func
    }

    /// Returns `None` if the symbol `name` is already defined in this codegen unit.
    pub fn define_global(
        &self,
        name: &str,
        ty: Type<'gcc>,
        global_kind: GlobalKind,
        is_tls: bool,
        link_section: Option<Symbol>,
    ) -> Option<LValue<'gcc>> {
        if let Some(named) = self.globals.borrow().get(name) {
            if named.is_definition {
                return None;
            }
            // libgccjit cannot turn an imported global into a definition.
            bug!("the symbol `{name}` is defined after a declaration of it");
        }
        Some(self.declare_global(name, ty, global_kind, is_tls, link_section))
    }

    pub fn get_declared_value(&self, name: &str) -> Option<RValue<'gcc>> {
        // FIXME(antoyo): use a different field than globals, because this seems to return a function?
        self.globals.borrow().get(name).map(|named| named.global.get_address(None))
    }
}

/// Declare a function.
///
/// If there’s a value with the same name already declared, the function will
/// update the declaration and return existing Value instead.
fn declare_raw_fn<'gcc>(
    cx: &CodegenCx<'gcc, '_>,
    name: &str,
    #[cfg(feature = "master")] callconv: Option<FnAttribute<'gcc>>,
    #[cfg(not(feature = "master"))] _callconv: Option<()>,
    return_type: Type<'gcc>,
    param_types: &[Type<'gcc>],
    variadic: bool,
) -> Function<'gcc> {
    let func = if cx.functions.borrow().contains_key(name) {
        cx.functions.borrow()[name]
    } else {
        let params: Vec<_> = param_types
            .iter()
            .enumerate()
            .map(|(index, param)| cx.context.new_parameter(None, *param, format!("param{}", index))) // FIXME(antoyo): set name.
            .collect();
        #[cfg(not(feature = "master"))]
        let name = &mangle_name(name);
        let func =
            cx.context.new_function(None, cx.linkage.get(), return_type, &params, name, variadic);
        #[cfg(feature = "master")]
        if let Some(attribute) = callconv {
            func.add_attribute(attribute);
        }
        cx.functions.borrow_mut().insert(name.to_string(), func);

        #[cfg(feature = "master")]
        if name.ends_with("rust_eh_personality") {
            // NOTE: GCC will sometimes change the personality function set on a function from
            // rust_eh_personality to __gcc_personality_v0 as an optimization.
            // As such, we need to create a weak alias from __gcc_personality_v0 to
            // rust_eh_personality in order to avoid a linker error.
            // This needs to be weak in order to still allow using the standard
            // __gcc_personality_v0 when the linking to it.
            // Since aliases don't work (maybe because of a bug in LTO partitioning?), we
            // create a wrapper function that calls rust_eh_personality.

            let params: Vec<_> = param_types
                .iter()
                .enumerate()
                .map(|(index, param)| {
                    cx.context.new_parameter(None, *param, format!("param{}", index))
                }) // FIXME(antoyo): set name.
                .collect();
            let gcc_func = cx.context.new_function(
                None,
                FunctionType::Exported,
                return_type,
                &params,
                "__gcc_personality_v0",
                variadic,
            );

            // We need a normal extern function for the crates that access rust_eh_personality
            // without defining it, otherwise we'll get a compiler error.
            //
            // For the crate defining it, that needs to be a weak alias instead.
            gcc_func.add_attribute(FnAttribute::Weak);

            #[expect(
                clippy::disallowed_methods,
                reason = "this function has a single block, so it does not need a builder"
            )]
            let block = gcc_func.new_block("start");
            let mut args = vec![];
            for param in &params {
                args.push(param.to_rvalue());
            }
            let call = cx.context.new_call(None, func, &args);
            if return_type == cx.type_void() {
                block.add_eval(None, call);
                block.end_with_void_return(None);
            } else {
                block.end_with_return(None, call);
            }
        }

        func
    };

    // FIXME(antoyo): set function calling convention.
    // FIXME(antoyo): set unnamed address.
    // FIXME(antoyo): set no red zone function attribute.
    // FIXME(antoyo): set attributes for optimisation.
    // FIXME(antoyo): set attributes for non lazy bind.

    // FIXME(antoyo): invalid cast.
    func
}

// FIXME(antoyo): this is a hack because libgccjit currently only supports alpha, num and _.
// Unsupported characters: `$`, `.` and `*`.
// FIXME(antoyo): `*` might not be expected: https://github.com/rust-lang/rust/issues/116979#issuecomment-1840926865
#[cfg(not(feature = "master"))]
fn mangle_name(name: &str) -> String {
    name.replace(
        |char: char| {
            if !char.is_alphanumeric() && char != '_' {
                debug_assert!(
                    "$.*".contains(char),
                    "Unsupported char in function name {}: {}",
                    name,
                    char
                );
                true
            } else {
                false
            }
        },
        "_",
    )
}
