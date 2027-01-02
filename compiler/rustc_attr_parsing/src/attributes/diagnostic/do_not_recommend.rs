use rustc_attr_ir::AttributeKind;
use rustc_attr_ir::target::Target;
use rustc_feature::AttributeStability;
use rustc_lint_defs::builtin::MALFORMED_DIAGNOSTIC_ATTRIBUTES;
use rustc_span::{Ident, Span, sym};

use crate::attributes::AttributeParser;
use crate::attributes::prelude::Allow;
use crate::context::AcceptContext;
use crate::diagnostics::MalFormedDiagnosticAttributeLint;
use crate::parser::{ArgParser, MetaItemParser};
use crate::target_checking::AllowedTargets;
use crate::template;

#[derive(Default)]
pub(crate) struct DoNotRecommendParser {
    span: Option<Span>,
    hide_message: bool,
    hide_suggestion: bool,
}

impl AttributeParser for DoNotRecommendParser {
    const ATTRIBUTES: crate::attributes::prelude::AcceptMapping<Self> = &[(
        &[sym::diagnostic, sym::do_not_recommend],
        template!(List: &["/*opt*/ position = message | suggestion"]),
        AttributeStability::Stable,
        |this, cx, args| {
            let attr_span = cx.attr_span;
            this.span = Some(attr_span);
            match args {
                ArgParser::NoArgs => {}
                ArgParser::List(l) if l.is_empty() => malformed_attribute(cx, attr_span),
                ArgParser::List(list_items) => {
                    for list_item in list_items.mixed() {
                        let span = list_item.span();

                        macro or_malformed($($code:tt)*) {{
                            let Some(ret) = (
                                try {
                                    $($code)*
                                }
                            ) else {
                                malformed_attribute(cx, span);
                                continue;
                            };
                            ret
                        }}
                        let item: &MetaItemParser = or_malformed!(list_item.meta_item()?);
                        let name = or_malformed!(item.ident()?).name;

                        let value: Option<Ident> = match item.args().as_name_value() {
                            Some(nv) => Some(or_malformed!(nv.value_as_ident()?)),
                            None => None,
                        };

                        if name == sym::position
                            && let Some(value) = value
                        {
                            match value.name {
                                sym::suggestion => this.hide_suggestion = true,
                                sym::message => this.hide_message = true,
                                _ => {
                                    malformed_attribute(cx, span);
                                    continue;
                                }
                            };
                        } else {
                            malformed_attribute(cx, span);
                            continue;
                        }
                    }
                }
                ArgParser::NameValue(_) => {
                    malformed_attribute(cx, attr_span);
                }
            };
        },
    )];
    // "Allowed" on any target, noop on all but trait impls
    const ALLOWED_TARGETS: AllowedTargets<'_> =
        AllowedTargets::AllowList(&[Allow(Target::Impl { of_trait: true })]);

    fn finalize(
        mut self,
        _cx: &mut crate::context::FinalizeContext<'_, '_>,
    ) -> Option<AttributeKind> {
        if let Some(_span) = self.span {
            if !self.hide_suggestion && !self.hide_message {
                self.hide_suggestion = true;
                self.hide_message = true;
            }
            Some(AttributeKind::DoNotRecommend {
                hide_message: self.hide_message,
                hide_suggestion: self.hide_suggestion,
            })
        } else {
            None
        }
    }
}

fn malformed_attribute(cx: &mut AcceptContext<'_, '_>, span: Span) {
    cx.emit_lint(
        MALFORMED_DIAGNOSTIC_ATTRIBUTES,
        MalFormedDiagnosticAttributeLint {
            attribute: "diagnostic::do_not_recommend",
            options: "only no argument or at least one `position` argument is allowed as option for `diagnostic::do_not_recommend`",
            span,
        },
        span,
    );
}
