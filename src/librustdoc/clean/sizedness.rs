use rustc_attr_ir::LangItem;
use rustc_data_structures::thin_vec::thin_vec;
use rustc_hir as hir;
use rustc_hir::def::{DefKind, Res};
use rustc_hir::def_id::DefId;
use rustc_middle::ty::TyCtxt;

use crate::clean;
use crate::core::DocContext;

#[derive(PartialEq, Eq, PartialOrd, Ord, Clone, Copy)]
pub(super) enum Sizedness {
    PointeeSized,
    MetaSized,
    Sized,
}

impl Sizedness {
    pub(super) fn from_bound(bound: &clean::GenericBound, cx: &DocContext<'_>) -> Option<Self> {
        let clean::GenericBound::TraitBound(trait_ref, modifiers) = bound else { return None };
        let hir::TraitBoundModifiers::NONE = *modifiers else { return None };
        Self::from_trait_def_id(trait_ref.trait_.def_id(), cx.tcx)
    }

    pub(super) fn from_trait_def_id(def_id: DefId, tcx: TyCtxt<'_>) -> Option<Self> {
        // NOTE: We're intentionally not using `TyCtxt::as_lang_item` for perf reasons.

        if tcx.is_lang_item(def_id, LangItem::Sized) {
            Some(Self::Sized)
        } else if tcx.is_lang_item(def_id, LangItem::MetaSized) {
            Some(Self::MetaSized)
        } else if tcx.is_lang_item(def_id, LangItem::PointeeSized) {
            Some(Self::PointeeSized)
        } else {
            None
        }
    }

    pub(super) fn add(&mut self, other: Self) {
        if *self < other {
            *self = other;
        }
    }

    pub(super) fn to_bound_unless_default(
        self,
        default: Option<Self>,
        cx: &DocContext<'_>,
    ) -> Option<clean::GenericBound> {
        // NOTE(#157247): If there's ever a need to disguise the sized hierarchy in a crate that
        // *does* enable `sized_hierarchy` (e.g., `std`), please simply introduce a new internal
        // attribute called `#![doc(disguise_sized_hierarchy)]`.
        let sized_hierarchy = cx.tcx.features().sized_hierarchy();

        // If the sized hierarchy isn't enabled `PointeeSized` and `MetaSized` need to be
        // indistinguishable.
        let adjusted_self =
            if !sized_hierarchy && let Self::PointeeSized = self { Self::MetaSized } else { self };

        if default == Some(adjusted_self) {
            return None;
        }

        // If the sized hierarchy is not enabled we want to "disguise" `PointeeSized` and `MetaSized`
        // `MetaSized` as `?Sized` where possible. However, relaxed bound `?Sized` cannot be placed
        // everywhere: It can only be written in places where the default is `Sized`.
        if !sized_hierarchy && let (Some(Self::Sized), Self::MetaSized) = (default, adjusted_self) {
            return Some(clean::GenericBound::maybe_sized(cx));
        }

        Some(self.to_bound(cx))
    }

    pub(super) fn to_bound(self, cx: &DocContext<'_>) -> clean::GenericBound {
        clean::GenericBound::TraitBound(self.to_poly_trait_ref(cx), hir::TraitBoundModifiers::NONE)
    }

    pub(super) fn to_poly_trait_ref(self, cx: &DocContext<'_>) -> clean::PolyTrait {
        let def_id = cx.tcx.require_lang_item(self.to_lang_item(), rustc_span::DUMMY_SP);
        let name = cx.tcx.item_name(def_id);
        let seg = clean::PathSegment { name, args: clean::GenericArgs::empty_angle_bracketed() };
        let trait_ =
            clean::Path { res: Res::Def(DefKind::Trait, def_id), segments: thin_vec![seg] };
        clean::PolyTrait { trait_, generic_params: Vec::new() }
    }

    fn to_lang_item(self) -> LangItem {
        match self {
            Self::PointeeSized => LangItem::PointeeSized,
            Self::MetaSized => LangItem::MetaSized,
            Self::Sized => LangItem::Sized,
        }
    }
}

// FIXME(fmease): Possible perf improvement: Don't do the sizedness stuff on the cleaned AST but
//                directly on the middle::ty IR.
pub(super) fn clean_middle_sizedness_bounds(
    cx: &DocContext<'_>,
    bounds: &mut Vec<clean::GenericBound>,
    default_sizedness: Sizedness,
) {
    let mut sizedness = Sizedness::PointeeSized;
    bounds.retain(|bound| {
        Sizedness::from_bound(bound, cx).inspect(|&sz| sizedness.add(sz)).is_none()
    });
    bounds.extend(sizedness.to_bound_unless_default(Some(default_sizedness), cx));
}
