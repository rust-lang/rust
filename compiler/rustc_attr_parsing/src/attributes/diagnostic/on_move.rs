use rustc_ast::GenericParamKind;
use rustc_attr_ir::target::AstTarget;
use rustc_attr_ir::{AttributeKind, find_attr};
use rustc_feature::AttributeStability;
use rustc_lint_defs::builtin::MALFORMED_DIAGNOSTIC_FORMAT_LITERALS;
use rustc_span::sym;

use crate::attributes::diagnostic::*;
use crate::attributes::prelude::*;
use crate::context::FinalizeCheckFn;
use crate::diagnostics::OnMoveMalformedFormatLiterals;
use crate::target_checking::AllowedTargets;
use crate::template;

#[derive(Default)]
pub(crate) struct OnMoveParser {
    span: Option<Span>,
    directive: Option<(Span, Directive)>,
}

impl AttributeParser for OnMoveParser {
    const ATTRIBUTES: AcceptMapping<Self> = &[(
        &[sym::diagnostic, sym::on_move],
        template!(List: &[r#"/*opt*/ message = "...", /*opt*/ label = "...", /*opt*/ note = "...""#]),
        AttributeStability::Stable, // Unstable, stability checked manually below
        |this, cx, args| {
            gate_diagnostic_attr!(diagnostic_on_move);

            let span = cx.attr_span;
            this.span = Some(span);
            let mode = Mode::DiagnosticOnMove;

            let Some(items) = parse_list(cx, args, mode) else { return };

            if let Some(directive) = parse_directive_items(cx, mode, items.mixed(), true) {
                merge_directives(cx, &mut this.directive, (span, directive));
            }
        },
    )];

    const ALLOWED_TARGETS: AllowedTargets<'_> = AllowedTargets::AllowListWarnRest(&[
        Allow(Target::Enum),
        Allow(Target::Struct),
        Allow(Target::Union),
    ]);

    fn finalize(self, _cx: &FinalizeContext<'_, '_>) -> Option<AttributeKind> {
        if let Some(_span) = self.span {
            Some(AttributeKind::OnMove { directive: self.directive.map(|d| Box::new(d.1)) })
        } else {
            None
        }
    }

    fn deferred_finalize_check(&self) -> Option<(FinalizeCheckFn, Span)> {
        Some((check_format_params, self.span?))
    }
}

/// Checks use of generic formatting parameters in `#[diagnostic::on_move]`
///
/// This runs once all attributes on the item have been merged, so options that are ignored
/// because of a duplicate attribute are not checked.
fn check_format_params(cx: &mut FinalizeCheckContext<'_, '_>, _attr_span: Span) {
    let (AstTarget::Struct(_, generics, _)
    | AstTarget::Enum(_, generics, _)
    | AstTarget::Union(_, generics, _)) = cx.ast_target
    else {
        // Other targets are already linted on by target checking.
        return;
    };
    let Some(directive) =
        find_attr!(cx.parsed_attrs, OnMove { directive: Some(directive) } => directive)
    else {
        return;
    };

    directive.visit_params(&mut |argument_name, span| {
        let has_generic = generics.params.iter().any(|param| {
            !matches!(param.kind, GenericParamKind::Lifetime) && param.ident.name == argument_name
        });
        if !has_generic {
            cx.emit_lint(
                MALFORMED_DIAGNOSTIC_FORMAT_LITERALS,
                OnMoveMalformedFormatLiterals { name: argument_name },
                span,
            );
        }
    });
}
