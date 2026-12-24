use std::fmt;

use askama::Template;
use rustc_hir::def_id::DefId;
use rustc_middle::ty;
use rustc_middle::ty::layout::{LayoutCx, LayoutError};
use rustc_span::span_bug;
use rustc_span::symbol::Symbol;

use crate::html::render::Context;

#[derive(Template)]
#[template(path = "type_layout.html")]
struct TypeLayout<'cx> {
    variants: Vec<(Symbol, TypeLayoutSize)>,
    type_layout_size: Result<TypeLayoutSize, &'cx LayoutError<'cx>>,
}

#[derive(Template)]
#[template(path = "type_layout_size.html")]
struct TypeLayoutSize {
    is_unsized: bool,
    is_uninhabited: bool,
    size: u64,
}

pub(crate) fn document_type_layout(cx: &Context<'_>, ty_def_id: DefId) -> impl fmt::Display {
    fmt::from_fn(move |f| {
        if !cx.show_type_layout {
            return Ok(());
        }

        let tcx = cx.tcx;
        let typing_env = ty::TypingEnv::post_analysis_no_rigid_aliases(tcx, ty_def_id);
        let ty = tcx.type_of(ty_def_id).instantiate_identity().skip_norm_wip();
        let type_layout = tcx.layout_of(typing_env.as_query_input(ty));

        let variants = if let Ok(type_layout) = type_layout
            && let Some(variants) =
                type_layout.variant_sizes_without_trailing_padding(&LayoutCx::new(tcx, typing_env))
        {
            variants
                .map(|(variant_idx, size, variant_layout)| {
                    let ty::Adt(adt, _) = type_layout.ty.kind() else {
                        span_bug!(tcx.def_span(ty_def_id), "not an adt")
                    };
                    let name = adt.variant(variant_idx).name;
                    let is_unsized = type_layout.backend_repr.is_unsized();
                    let is_uninhabited = variant_layout.is_uninhabited();
                    let type_layout_size =
                        TypeLayoutSize { is_unsized, is_uninhabited, size: size.bytes() };
                    (name, type_layout_size)
                })
                .collect()
        } else {
            Vec::new()
        };

        let type_layout_size = tcx.layout_of(typing_env.as_query_input(ty)).map(|layout| {
            let is_unsized = layout.is_unsized();
            let is_uninhabited = layout.is_uninhabited();
            let size = layout.size.bytes();
            TypeLayoutSize { is_unsized, is_uninhabited, size }
        });

        TypeLayout { variants, type_layout_size }.render_into(f).unwrap();
        Ok(())
    })
}
