use rustc_ast::expand::allocator::{
    ALLOCATOR_METHODS, AllocatorMethod, AllocatorMethodInput, AllocatorTy, global_fn_name,
};
use rustc_ast::{
    self as ast, Expr, FnHeader, FnSig, Generics, ItemKind, Mutability, Safety, Stmt, StmtKind, Ty,
};
use rustc_expand::base::{Annotatable, ExtCtxt};
use rustc_span::{Ident, Span, Symbol, sym};
use thin_vec::{ThinVec, thin_vec};

use crate::diagnostics;
use crate::util::check_builtin_macro_attribute;

pub(crate) fn expand(
    ecx: &mut ExtCtxt<'_>,
    _span: Span,
    meta_item: &ast::MetaItem,
    item: Annotatable,
) -> Vec<Annotatable> {
    check_builtin_macro_attribute(ecx, meta_item, sym::global_allocator);

    let orig_item = item.clone();

    // Allow using `#[global_allocator]` on an item statement
    // FIXME - if we get deref patterns, use them to reduce duplication here
    let (item, ident, is_stmt, ty_span) = if let Annotatable::Item(item) = &item
        && let ItemKind::Static(ast::StaticItem { ident, ty, .. }) = &item.kind
    {
        (item, *ident, false, ecx.with_def_site_ctxt(ty.span))
    } else if let Annotatable::Stmt(stmt) = &item
        && let StmtKind::Item(item) = &stmt.kind
        && let ItemKind::Static(ast::StaticItem { ident, ty, .. }) = &item.kind
    {
        (item, *ident, true, ecx.with_def_site_ctxt(ty.span))
    } else {
        ecx.dcx().emit_err(diagnostics::AllocMustStatics { span: item.span() });
        return vec![orig_item];
    };

    // Forbid `#[thread_local]` attributes on the item
    if let Some(attr) = item.attrs.iter().find(|x| x.has_name(sym::thread_local)) {
        ecx.dcx()
            .emit_err(diagnostics::AllocCannotThreadLocal { span: item.span, attr: attr.span });
        return vec![orig_item];
    }

    let span = ecx.with_def_site_ctxt(item.span);

    // Generate item statements for the allocator methods.
    let stmts = ALLOCATOR_METHODS
        .iter()
        .map(|method| allocator_fn(ecx, span, ty_span, ident, method))
        .collect();

    // Generate anonymous constant serving as container for the allocator methods.
    let const_item = ecx.item_const_underscore(span, ecx.block(span, stmts));
    let const_item = if is_stmt {
        Annotatable::Stmt(ecx.stmt_item(span, const_item))
    } else {
        Annotatable::Item(const_item)
    };

    // Return the original item and the new methods.
    vec![orig_item, const_item]
}

fn allocator_fn(
    cx: &ExtCtxt<'_>,
    span: Span,
    ty_span: Span,
    global: Ident,
    method: &AllocatorMethod,
) -> Stmt {
    // The parameters we receive.
    let mut params: ThinVec<(Symbol, Box<Ty>)> = ThinVec::new();
    // The arguments we are passing to the underlying allocator method.
    let mut args: ThinVec<Box<Expr>> =
        method.inputs.iter().map(|input| arg_ty(cx, span, input, &mut params)).collect();
    // If `dealloc` is being generated, we replace the `ptr` argument with the result
    // of `core::intrinsics::abstract_allocator_child_dealloc`.
    if method.name == sym::dealloc {
        let intrinsic_arg =
            call_abstract_allocator_child_dealloc(cx, span, ty_span, &params, method.name);
        args[0] = intrinsic_arg;
    }
    let mut result = call_allocator(cx, ty_span, global, method.name, args);
    // If either `alloc` or `alloc_zeroed` is generated, we need to wrap the allocator call
    // in `core::intrinsics::abstract_allocator_child_alloc`.
    if method.name == sym::alloc || method.name == sym::alloc_zeroed {
        result =
            call_abstract_allocator_child_alloc(cx, span, ty_span, &params, method.name, result);
    }
    let output_ty = match method.output {
        AllocatorTy::ResultPtr => ptr_u8(cx, span),
        AllocatorTy::Unit => cx.ty_unit(span),
        AllocatorTy::Layout | AllocatorTy::Never | AllocatorTy::Usize | AllocatorTy::Ptr => {
            panic!("can't convert `AllocatorTy` to an output")
        }
    };
    let params = params.into_iter().map(|(name, ty)| cx.param(span, name, ty)).collect();
    let decl = cx.fn_decl(params, ast::FnRetTy::Ty(output_ty));
    let header = FnHeader { safety: Safety::Unsafe(span), ..FnHeader::default() };
    let sig = FnSig { decl, header, span };
    let body = Some(cx.block_expr(result));
    let kind = ItemKind::Fn(cx.item_fn(
        sig,
        Ident::from_str_and_span(&global_fn_name(method.name), span),
        Generics::default(),
        body,
    ));
    let alloc_attr = match method.name {
        sym::alloc => sym::rustc_allocator,
        sym::dealloc => sym::rustc_deallocator,
        sym::realloc => sym::rustc_reallocator,
        sym::alloc_zeroed => sym::rustc_allocator_zeroed,
        _ => unreachable!("Unknown allocator method!"),
    };
    let attrs = thin_vec![
        cx.attr_word(sym::rustc_std_internal_symbol, span),
        cx.attr_word(alloc_attr, span),
        cx.attr_nested_word(sym::allow, sym::unsafe_op_in_unsafe_fn, span),
    ];
    let item = cx.item(span, attrs, kind);
    cx.stmt_item(ty_span, item)
}

fn call_allocator(
    cx: &ExtCtxt<'_>,
    ty_span: Span,
    global: Ident,
    method: Symbol,
    mut args: ThinVec<Box<Expr>>,
) -> Box<Expr> {
    let method = cx.std_path(ty_span, &[sym::alloc, sym::GlobalAlloc, method]);
    let method = cx.expr_path(method);
    let allocator = cx.path_ident(ty_span, global);
    let allocator = cx.expr_path(allocator);
    let allocator = cx.expr_ref(ty_span, allocator);
    args.insert(0, allocator);

    cx.expr_call(ty_span, method, args)
}

/// Builds the expression for the call to `core::intrinsics::abstract_allocator_child_alloc`.
/// Arguments:
/// - `cx` : the expansion context.
/// - `span` : span of the whole item being generated.
/// - `ty_span` : span pointing at the type of the const being generated.
/// - `params` : list holding the symbols and types of the parameters to the allocation function being generated.
/// - `method` : symbol of the allocation function being generated.
/// - `alloc_expr` : call expression to the actual allocation method
fn call_abstract_allocator_child_alloc(
    cx: &ExtCtxt<'_>,
    span: Span,
    ty_span: Span,
    params: &ThinVec<(Symbol, Box<Ty>)>,
    method: Symbol,
    alloc_expr: Box<Expr>,
) -> Box<Expr> {
    let (size, align) = intrinsic_size_align(cx, span, params, method);
    let intrinsic = cx.std_path(ty_span, &[sym::intrinsics, sym::abstract_allocator_child_alloc]);
    let intrinsic = cx.expr_path(intrinsic);
    let zeroed = cx.expr_bool(span, method == sym::alloc_zeroed);

    cx.expr_call(ty_span, intrinsic, thin_vec![alloc_expr, size, align, zeroed])
}

/// Builds the expression for the call to `core::intrinsics::abstract_allocator_child_dealloc`.
/// Arguments:
/// - `cx` : the expansion context.
/// - `span` : the span of the whole item being generated.
/// - `ty_span` : span pointing at the type of the const being generated.
/// - `params` : list holding the symbols and types of the parameters of the allocation function being generated.
/// - `method` : symbol of the allocation function being generated.
fn call_abstract_allocator_child_dealloc(
    cx: &ExtCtxt<'_>,
    span: Span,
    ty_span: Span,
    params: &ThinVec<(Symbol, Box<Ty>)>,
    method: Symbol,
) -> Box<Expr> {
    // For `dealloc`, the first parameter is the `ptr` argument to `core::intrinsics::abstract_allocator_child_dealloc`.
    let (ptr, _) = params[0];
    let ptr = cx.expr_name(span, ptr);
    let (size, align) = intrinsic_size_align(cx, span, params, method);
    let intrinsic = cx.std_path(ty_span, &[sym::intrinsics, sym::abstract_allocator_child_dealloc]);
    let intrinsic = cx.expr_path(intrinsic);

    cx.expr_call(ty_span, intrinsic, thin_vec![ptr, size, align])
}

/// Returns the size and align arguments for the intrinsics.
/// Arguments:
/// - `cx` Expansion Context
/// - `span` span of the whole item
/// - `params` List holding the symbol and type of each parameter to the allocation function.
/// Returns tuple containing the size and align arguments to either intrinsic call.
fn intrinsic_size_align(
    cx: &ExtCtxt<'_>,
    span: Span,
    params: &ThinVec<(Symbol, Box<Ty>)>,
    method: Symbol,
) -> (Box<Expr>, Box<Expr>) {
    // Determine start index of `size` param
    // `dealloc`'s first parameter is `ptr` and not size
    // `alloc` and `alloc_zeroed`'s first parameter is size
    let (size_index, align_index) = if method == sym::dealloc { (1, 2) } else { (0, 1) };
    // The symbol used to generate the param is the first element of the tuple.
    let (size, _) = params[size_index];
    let size = cx.expr_name(span, size);
    let (align, _) = params[align_index];
    // `align` has type `mem::Alignment`; convert that to `usize`.
    let align = cx.expr_method_call(
        span,
        cx.expr_name(span, align),
        Ident::new(sym::as_usize, span),
        thin_vec![],
    );

    (size, align)
}

fn arg_ty(
    cx: &ExtCtxt<'_>,
    span: Span,
    input: &AllocatorMethodInput,
    args: &mut ThinVec<(Symbol, Box<Ty>)>,
) -> Box<Expr> {
    match input.ty {
        AllocatorTy::Layout => {
            // If an allocator method is ever introduced having multiple
            // Layout arguments, these argument names need to be
            // disambiguated somehow. Currently the generated code would
            // fail to compile with "identifier is bound more than once in
            // this parameter list".

            let ty_usize = cx.ty_name(span, sym::usize);
            args.push((sym::size, ty_usize));
            let ty_align = cx.ty_path(cx.std_path(span, &[sym::mem, sym::Alignment]));
            args.push((sym::align, ty_align));

            let layout_new =
                cx.std_path(span, &[sym::alloc, sym::Layout, sym::from_size_alignment_unchecked]);
            let layout_new = cx.expr_path(layout_new);
            let size = cx.expr_name(span, sym::size);
            let align = cx.expr_name(span, sym::align);

            cx.expr_call(span, layout_new, thin_vec![size, align])
        }
        AllocatorTy::Ptr => {
            let name = Symbol::intern(input.name);
            args.push((name, ptr_u8(cx, span)));
            cx.expr_name(span, name)
        }
        AllocatorTy::Usize => {
            let name = Symbol::intern(input.name);
            args.push((name, cx.ty_name(span, sym::usize)));
            cx.expr_name(span, name)
        }
        AllocatorTy::Never | AllocatorTy::ResultPtr | AllocatorTy::Unit => {
            panic!("can't convert AllocatorTy to an argument")
        }
    }
}

fn ptr_u8(cx: &ExtCtxt<'_>, span: Span) -> Box<Ty> {
    let ty_u8 = cx.ty_name(span, sym::u8);
    cx.ty_ptr(span, ty_u8, Mutability::Mut)
}
