use rustc_attr_ir::AttributeKind;
use rustc_attr_ir::diagnostic::DoNotRecommendPosition;
use rustc_attr_ir::target::Target;
use rustc_feature::AttributeStability;
use rustc_lint_defs::builtin::MALFORMED_DIAGNOSTIC_ATTRIBUTES;
use rustc_span::{Ident, Span, sym};
use thin_vec::ThinVec;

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
    positions: ThinVec<DoNotRecommendPosition>,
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
                            let v = match value.name {
                                sym::suggestion => DoNotRecommendPosition::Suggestion,
                                sym::message => DoNotRecommendPosition::Message,
                                _ => {
                                    malformed_attribute(cx, span);
                                    continue;
                                }
                            };
                            this.positions.push(v);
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
        AllowedTargets::AllowListWarnRest(&[Allow(Target::Impl { of_trait: true })]);

    fn finalize(
        mut self,
        _cx: &crate::attributes::prelude::FinalizeContext<'_, '_>,
    ) -> Option<AttributeKind> {
        if let Some(_span) = self.span {
            if self.positions.is_empty() {
                self.positions.push(DoNotRecommendPosition::Suggestion);
                self.positions.push(DoNotRecommendPosition::Message);
            }
            Some(AttributeKind::DoNotRecommend { positions: self.positions })
        } else {
            None
        }
    }
}

fn malformed_attribute(cx: &mut AcceptContext<'_, '_>, span: Span) {
    cx.emit_lint(
        MALFORMED_DIAGNOSTIC_ATTRIBUTES,
        MalFormedDiagnosticAttributeLint {
            attribute: "#[diagnostic::do_not_recommend]",
            options: "only no argument or at least one `position` argument is allowed as option for `diagnostic::do_not_recommend`",
            span,
        },
        span,
    );
}
