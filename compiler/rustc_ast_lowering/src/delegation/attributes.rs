use rustc_attr_ir::{AttributeKind, InlineAttr};
use rustc_hir as hir;
use rustc_span::Span;
use rustc_span::def_id::DefId;

use crate::LoweringContext;
use crate::delegation::DelegationResolution;

struct AdditionInfo {
    pub equals: fn(&rustc_attr_ir::Attribute) -> bool,
    pub kind: AdditionKind,
}

enum AdditionKind {
    Default { factory: fn(Span) -> rustc_attr_ir::Attribute },
    Inherit { factory: fn(Span, &rustc_attr_ir::Attribute) -> rustc_attr_ir::Attribute },
}

static ADDITIONS: &[AdditionInfo] = &[
    AdditionInfo {
        equals: |a| matches!(a, rustc_attr_ir::Attribute::Parsed(AttributeKind::MustUse { .. })),
        kind: AdditionKind::Inherit {
            factory: |span, original_attr| {
                let reason = match original_attr {
                    rustc_attr_ir::Attribute::Parsed(AttributeKind::MustUse { reason, .. }) => {
                        *reason
                    }
                    _ => None,
                };

                rustc_attr_ir::Attribute::Parsed(AttributeKind::MustUse { span, reason })
            },
        },
    },
    AdditionInfo {
        equals: |a| matches!(a, rustc_attr_ir::Attribute::Parsed(AttributeKind::Inline(..))),
        kind: AdditionKind::Default {
            factory: |span| {
                rustc_attr_ir::Attribute::Parsed(AttributeKind::Inline(InlineAttr::Hint, span))
            },
        },
    },
];

impl<'hir> LoweringContext<'_, 'hir> {
    pub(super) fn add_attrs_if_needed(&mut self, resolution: &DelegationResolution) {
        let &DelegationResolution { span, sig_id, .. } = resolution;

        const PARENT_ID: hir::ItemLocalId = hir::ItemLocalId::ZERO;
        let new_attrs = self.create_new_attrs(span, sig_id, self.curr_owner.attrs.get(&PARENT_ID));

        if !new_attrs.is_empty() {
            let new_attrs = new_attrs.alloc_prepend(self.curr_owner.attrs.get(&PARENT_ID), |it| {
                self.arena.alloc_from_iter(it)
            });

            if let Some(new_attrs) = new_attrs {
                self.curr_owner.attrs.insert(PARENT_ID, new_attrs);
            }
        }
    }

    fn create_new_attrs(
        &self,
        span: Span,
        sig_id: DefId,
        existing: Option<&rustc_attr_ir::AttributesList<'hir>>,
    ) -> rustc_attr_ir::AttributesListBuilder {
        ADDITIONS
            .iter()
            .filter_map(|addition| {
                existing
                    .is_none_or(|attrs| !attrs.iter().any(|a| (addition.equals)(a)))
                    .then(|| match addition.kind {
                        AdditionKind::Default { factory } => Some(factory(span)),
                        AdditionKind::Inherit { factory, .. } =>
                        {
                            #[allow(deprecated)]
                            self.tcx
                                .get_all_attrs(sig_id)
                                .into_flat_iter()
                                .find_map(|a| (addition.equals)(a).then(|| factory(span, a)))
                        }
                    })
                    .flatten()
            })
            .collect()
    }
}
