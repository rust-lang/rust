use rustc_ast::Const;
use rustc_attr_ir::diagnostic::Directive;
use rustc_feature::AttributeStability;
use rustc_lint_defs::builtin::MISPLACED_DIAGNOSTIC_ATTRIBUTES;

use crate::attributes::diagnostic::*;
use crate::attributes::prelude::*;
use crate::diagnostics::DiagnosticOnConstOnlyForNonConstTraitImpls;

#[derive(Default)]
pub(crate) struct OnConstParser {
    path_span: Option<Span>,
    directive: Option<(Span, Directive)>,
}

impl AttributeParser for OnConstParser {
    const ATTRIBUTES: AcceptMapping<Self> = &[(
        &[sym::diagnostic, sym::on_const],
        template!(List: &[r#"/*opt*/ message = "...", /*opt*/ label = "...", /*opt*/ note = "...""#]),
        AttributeStability::Stable, // Unstable, stability checked manually below
        |this, cx, args| {
            gate_diagnostic_attr!(diagnostic_on_const);

            let path_span = cx.attr_path.span;
            this.path_span = Some(path_span);

            if let AstTarget::Impl(impl_) = cx.ast_target
                && impl_.of_trait.is_some()
                && matches!(impl_.constness, Const::Yes(_))
            {
                let item_span = impl_
                    .generics
                    .where_clause
                    .span
                    .find_ancestor_inside(cx.target_span)
                    .map_or(cx.target_span, |end| cx.target_span.with_hi(end.hi()));
                cx.emit_lint(
                    MISPLACED_DIAGNOSTIC_ATTRIBUTES,
                    DiagnosticOnConstOnlyForNonConstTraitImpls { item_span },
                    path_span,
                );
            }

            let mode = Mode::DiagnosticOnConst;

            let Some(items) = parse_list(cx, args, mode) else { return };

            let Some(directive) = parse_directive_items(cx, mode, items.mixed(), true) else {
                return;
            };
            merge_directives(cx, &mut this.directive, (path_span, directive));
        },
    )];

    // "Allowed" on all targets; noop on anything but non-const trait impls;
    // this is linted on in the parser.
    const ALLOWED_TARGETS: AllowedTargets<'_> =
        AllowedTargets::AllowList(&[Allow(Target::Impl { of_trait: true })]);

    fn finalize(self, _cx: &mut FinalizeContext<'_, '_>) -> Option<AttributeKind> {
        if let Some(path_span) = self.path_span {
            Some(AttributeKind::OnConst {
                span: path_span,
                directive: self.directive.map(|d| Box::new(d.1)),
            })
        } else {
            None
        }
    }
}
