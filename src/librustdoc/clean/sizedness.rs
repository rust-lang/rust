use std::debug_assert_matches;

use rustc_attr_ir::LangItem;
use rustc_data_structures::fx::FxIndexMap;
use rustc_data_structures::thin_vec::thin_vec;
use rustc_hir as hir;
use rustc_hir::def::{DefKind, Res};
use rustc_hir::def_id::DefId;
use rustc_middle::ty::TyCtxt;

use crate::clean;
use crate::core::DocContext;

#[derive(PartialEq, Eq, PartialOrd, Ord, Clone, Copy, Debug)]
pub(super) enum Sizedness {
    PointeeSized,
    MetaSized,
    Sized,
}

impl Sizedness {
    pub(super) fn from_bound(bound: &clean::GenericBound, cx: &DocContext<'_>) -> Option<Self> {
        let clean::GenericBound::TraitBound(trait_ref, modifiers) = bound else { return None };
        Self::from_trait_bound(trait_ref.trait_.def_id(), *modifiers, cx.tcx)
    }

    pub(super) fn from_trait_bound(
        def_id: DefId,
        hir::TraitBoundModifiers { constness, polarity }: hir::TraitBoundModifiers,
        tcx: TyCtxt<'_>,
    ) -> Option<Self> {
        let sizedness = Self::from_trait_def_id(def_id, tcx)?;

        debug_assert_matches!(constness, hir::BoundConstness::Never);

        Some(match polarity {
            hir::BoundPolarity::Positive => sizedness,
            hir::BoundPolarity::Negative(_) => return None,
            hir::BoundPolarity::Maybe(_) => {
                debug_assert_matches!(sizedness, Self::Sized);
                Self::MetaSized
            }
        })
    }

    pub(super) fn from_trait_def_id(def_id: DefId, tcx: TyCtxt<'_>) -> Option<Self> {
        match tcx.as_lang_item(def_id)? {
            LangItem::Sized => Some(Self::Sized),
            LangItem::MetaSized => Some(Self::MetaSized),
            LangItem::PointeeSized => Some(Self::PointeeSized),
            _ => None,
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

/// Reconstruct all sizedness bounds as they appear in the surface assuming they were cleaned from
/// the middle::ty IR.
// FIXME: Possible performance improvement: Don't reconstruct surface-language sizedness on the
//        cleaned AST but directly on the middle::ty IR.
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

/// Reconstruct all sizedness bounds on non-`Self` type parameters as they appear in the surface
/// language given generics that were cleaned from the middle::ty IR.
///
/// For example, assuming `T` is a type parameter of the owner of `generics`,
/// `T: Sized` gets dropped and `T: MetaSized` gets rewritten to `T: ?Sized`.
pub(crate) fn clean_middle_sizedness_bounds_on_params(
    cx: &DocContext<'_>,
    generics: &mut clean::Generics,
) {
    let mut type_params: FxIndexMap<_, _> = generics
        .params
        .iter()
        .filter(|param| matches!(param.kind, clean::GenericParamDefKind::Type { .. }))
        .map(|param| (param.name, Sizedness::PointeeSized))
        .collect();

    generics.where_predicates.retain(|pred| {
        let clean::WherePredicate::BoundPredicate { ty, bounds, .. } = pred else { return true };
        let clean::Generic(param) = ty else { return true };
        // We require the caller to pass generics that were cleaned from the middle::ty IR.
        // We know that that cleaning process never generates more than one bound per predicate.
        let [bound] = &*bounds else { unreachable!() };

        // This transformation is only valid on type parameters defined on the closest item.
        // If the parameter was defined by the parent item we know that the sizedness bound
        // *has* to be user-written in which case we have to preserve it as is.
        let Some(sizedness) = type_params.get_mut(param) else { return true };

        Sizedness::from_bound(bound, cx).inspect(|&sz| sizedness.add(sz)).is_none()
    });

    for (param, sizedness) in type_params {
        if let Some(bound) = sizedness.to_bound_unless_default(Some(Sizedness::Sized), cx) {
            generics.where_predicates.push(clean::WherePredicate::BoundPredicate {
                ty: clean::Type::Generic(param),
                bounds: vec![bound],
                bound_params: Vec::new(),
            });
        }
    }
}
