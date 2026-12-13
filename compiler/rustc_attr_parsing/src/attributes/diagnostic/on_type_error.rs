use rustc_attr_ir::AttributeKind;
use rustc_span::sym;

use crate::attributes::AttributeStability;
use crate::attributes::diagnostic::*;
use crate::attributes::prelude::*;
use crate::diagnostics::OnTypeErrorNotExactlyOneGeneric;
use crate::target_checking::AllowedTargets;
use crate::template;

#[derive(Default)]
pub(crate) struct OnTypeErrorParser {
    span: Option<Span>,
    directive: Option<(Span, Directive)>,
}

impl AttributeParser for OnTypeErrorParser {
    const ATTRIBUTES: AcceptMapping<Self> = &[(
        &[sym::diagnostic, sym::on_type_error],
        template!(List: &[r#"note = "...""#]),
        AttributeStability::Stable, // Unstable, stability checked manually below
        |this, cx, args| {
            gate_diagnostic_attr!(diagnostic_on_type_error);

            let span = cx.attr_span;
            this.span = Some(span);
            let mode = Mode::DiagnosticOnTypeError;
            let Some(items) = parse_list(cx, args, mode) else { return };

            if let Some(directive) = parse_directive_items(cx, mode, items.mixed(), true) {
                if this.directive.is_none() {
                    check_generic_count(cx);
                }
                merge_directives(cx, &mut this.directive, (span, directive));
            }
        },
    )];

    const ALLOWED_TARGETS: AllowedTargets<'_> = AllowedTargets::AllowList(&[
        Allow(Target::Enum),
        Allow(Target::Struct),
        Allow(Target::Union),
    ]);

    fn finalize(self, _cx: &FinalizeContext<'_, '_>) -> Option<AttributeKind> {
        if let Some(span) = self.span {
            Some(AttributeKind::OnTypeError {
                span,
                directive: self.directive.map(|d| Box::new(d.1)),
            })
        } else {
            None
        }
    }
}

fn check_generic_count(cx: &mut AcceptContext<'_, '_>) {
    if let AstTarget::Struct(_, generics, _)
    | AstTarget::Enum(_, generics, _)
    | AstTarget::Union(_, generics, _) = cx.ast_target
    {
        let generic_count = generics
            .params
            .iter()
            .filter(|param| !matches!(param.kind, GenericParamKind::Lifetime))
            .count();

        if generic_count != 1 {
            cx.emit_lint(
                MALFORMED_DIAGNOSTIC_ATTRIBUTES,
                OnTypeErrorNotExactlyOneGeneric { count: generic_count },
                generics.span,
            );
        }
    }
}
