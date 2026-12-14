use rustc_ast::join_path_syms;
use rustc_attr_ir::AttributeKind;
use rustc_attr_ir::lint::{LintCheck, LintCheckKind};
use rustc_attr_ir::target::{AssocCtxt, MethodKind, Target};
use rustc_lint_defs::builtin::{RENAMED_AND_REMOVED_LINTS, UNKNOWN_LINTS, UNUSED_ATTRIBUTES};
use rustc_lint_defs::{CheckLintNameResult, LintId, LintName};
use rustc_span::{Span, Symbol, sym};
use thin_vec::ThinVec;

use crate::attributes::{AcceptMapping, AttributeParser, AttributeStability};
use crate::context::{AcceptContext, ExpectStringLiteral, FinalizeContext};
use crate::diagnostics::{
    DeprecatedLintName, IgnoredUnlessCrateSpecified, MalformedLintAttributeInput,
    MalformedLintAttributeInputHelp, RemovedLint, RenamedLint, RenamedLintSuggestion, UnknownLint,
    UnknownLintSuggestion, UnknownToolInScopedLint,
};
use crate::parser::{ArgParser, MetaItemOrLitParser};
use crate::target_checking::AllowedTargets;
use crate::target_checking::Policy::{Allow, Warn};
use crate::{AttributeTemplate, diagnostics, template};

const LINT_TEMPLATE: AttributeTemplate = template!(
    List: &["lint1", "lint1, lint2, ...", r#"lint1, lint2, lint3, reason = "...""#],
    "https://doc.rust-lang.org/reference/attributes/diagnostics.html#lint-check-attributes"
);

#[derive(Default, Debug)]
pub(crate) struct LintParser {
    lints: ThinVec<LintCheck>,
}

impl LintParser {
    fn parse(&mut self, kind: LintCheckKind, cx: &mut AcceptContext<'_, '_>, args: &ArgParser) {
        let attr_span = cx.attr_span;
        let attr_id = cx.attr_id.expect("no `AttrId` for lint attribute");
        let mut has_invalid_reason_key = false;

        if let Some(list) = cx.expect_list(args, cx.attr_span) {
            let mut parsers = list.sub_parsers();
            // Optionally, the last (and only the last)
            // element can be `reason = "reason"`
            let reason = try {
                let p = parsers.last()?.meta_item()?;
                let nv = p.args().as_name_value()?;
                if !p.path().word_is(sym::reason) {
                    has_invalid_reason_key = true;
                    cx.emit_err(MalformedLintAttributeInput {
                        span: p.span(),
                        help: MalformedLintAttributeInputHelp::Reason {
                            reason_span: p.path().span(),
                        },
                        kind: kind.sym(),
                    });
                }
                parsers = &parsers[..(parsers.len() - 1)];
                let reason = nv.expect_string_literal(cx)?;
                reason
            };

            for item in parsers {
                match item {
                    MetaItemOrLitParser::MetaItemParser(p) => {
                        match p.args() {
                            ArgParser::NoArgs => {
                                let (tool, lint_name) = match &*p.path().0.segments {
                                    [] => unreachable!(),
                                    [lint_name] => (None, lint_name.ident.name),
                                    [tool, lint_name] => (Some(tool.ident), lint_name.ident.name),
                                    // Not reachable for any builtin lints,
                                    // but reachable using `register_tool`.
                                    [tool, multi_segment_lint_name @ ..] => (
                                        Some(tool.ident),
                                        Symbol::intern(&join_path_syms(
                                            multi_segment_lint_name
                                                .iter()
                                                .map(|seg| seg.ident.name),
                                        )),
                                    ),
                                };
                                let lint_name =
                                    LintName { tool: tool.map(|tool| tool.name), name: lint_name };

                                let (lint_ids, lint_name_normalized) = if let Some(res) =
                                    LintParser::check_lint_name(
                                        lint_name,
                                        tool.map(|tool| tool.span),
                                        p.span(),
                                        cx,
                                    ) {
                                    res
                                } else {
                                    // Discard lint attributes with unknown lints in them
                                    continue;
                                };

                                for lint in lint_ids {
                                    if lint.lint.crate_level_only && cx.target != Target::Crate {
                                        cx.emit_lint(
                                            UNUSED_ATTRIBUTES,
                                            IgnoredUnlessCrateSpecified {
                                                level: kind.sym(),
                                                lint_name: lint_name_normalized,
                                            },
                                            item.span(),
                                        );
                                        break;
                                    }
                                }

                                self.lints.push(LintCheck {
                                    lint_name_normalized,
                                    lint_span: p.span(),
                                    kind,
                                    attr_id,
                                    reason,
                                    attr_span,
                                })
                            }
                            // We've found a `reason = "reason"` but we're not the last element.
                            ArgParser::NameValue(nv) if p.path().word_is(sym::reason) => {
                                cx.emit_err(diagnostics::MalformedAttribute {
                                    span: p.span(),
                                    kind: diagnostics::MalformedAttributeKind::ReasonMustComeLast(
                                        item.span(),
                                    ),
                                });
                                nv.expect_string_literal(cx);
                            }
                            ArgParser::NameValue(_) | ArgParser::List(_) => {
                                cx.emit_err(MalformedLintAttributeInput {
                                    span: p.span(),
                                    help: MalformedLintAttributeInputHelp::Other {
                                        kind: kind.sym(),
                                    },
                                    kind: kind.sym(),
                                });
                            }
                        }
                    }
                    MetaItemOrLitParser::Lit(lit) => {
                        cx.emit_err(MalformedLintAttributeInput {
                            span: item.span(),
                            help: if lit.kind.is_str() {
                                MalformedLintAttributeInputHelp::StrLit {
                                    sym: lit.symbol,
                                    kind: kind.sym(),
                                }
                            } else {
                                MalformedLintAttributeInputHelp::Other { kind: kind.sym() }
                            },
                            kind: kind.sym(),
                        });
                    }
                }
            }

            // FIXME(164898) Lint attributes are unique because they're parsed twice with `ShouldEmit::ErrorsAndLints`
            // To avoid emitting the lint twice, we check `cx.parse_filter`, which will be `Some` during AST linting
            if parsers.is_empty() && cx.parse_filter.is_none() && !has_invalid_reason_key {
                cx.emit_lint(
                    UNUSED_ATTRIBUTES,
                    diagnostics::Unused {
                        attr_span,
                        note: if list.is_empty() {
                            diagnostics::UnusedNote::EmptyList { name: kind.sym() }
                        } else {
                            diagnostics::UnusedNote::NoLints { name: kind.sym() }
                        },
                    },
                    attr_span,
                );
            }
        }
    }

    fn check_lint_name<'sess>(
        lint_name: LintName,
        tool_span: Option<Span>,
        lint_span: Span,
        cx: &mut AcceptContext<'_, 'sess>,
    ) -> Option<(&'sess [LintId], LintName)> {
        let lint_result = cx
            .sess
            .lint_store
            .as_ref()
            .unwrap()
            .check_attribute_lint_name(lint_name, cx.lint_tools.unwrap());

        // FIXME(164898) Lint attributes are parsed twice, once on the AST and once on the HIR
        // Both times emit diagnostics, for historic reasons
        // We only want to emit these lints once, on the HIR.
        // On the AST the parse filter will be `Some` (since we're only parsing lint attributes then)
        // #164898 will fix this, after that PR this check can be removed
        let should_lint = cx.parse_filter.is_none();

        let (ids, name) = match lint_result {
            CheckLintNameResult::Ok(ids) => (ids, lint_name),

            CheckLintNameResult::Tool(ids, new_lint_name) => {
                let name = match new_lint_name {
                    None => lint_name,
                    Some(replacement) => {
                        if should_lint {
                            cx.emit_lint(
                                RENAMED_AND_REMOVED_LINTS,
                                DeprecatedLintName {
                                    lint_name,
                                    suggestion: lint_span,
                                    replacement,
                                },
                                lint_span,
                            );
                        }
                        replacement
                    }
                };
                (ids, name)
            }

            CheckLintNameResult::MissingTool => {
                // If `MissingTool` is returned, then either the lint does not
                // exist in the tool or the code was not compiled with the tool and
                // therefore the lint was never added to the `LintStore`. To detect
                // this is the responsibility of the lint tool.
                return None;
            }

            CheckLintNameResult::NoTool(tool_name) => {
                if should_lint {
                    cx.emit_err(UnknownToolInScopedLint {
                        span: Some(tool_span.unwrap()),
                        tool_name,
                        lint_name,
                        is_nightly_build: cx.sess.is_nightly_build(),
                    });
                }
                return None;
            }

            CheckLintNameResult::Renamed(replacement) => {
                if should_lint {
                    let suggestion =
                        RenamedLintSuggestion::WithSpan { suggestion: lint_span, replacement };
                    cx.emit_lint(
                        RENAMED_AND_REMOVED_LINTS,
                        RenamedLint { name: lint_name, replacement, suggestion },
                        lint_span,
                    );
                }

                // If this lint was renamed, apply the new lint instead of ignoring the
                // attribute. Ignore any errors or warnings that happen because the new
                // name is inaccurate.
                let replace_check = cx
                    .sess
                    .lint_store
                    .as_ref()
                    .unwrap()
                    .check_attribute_lint_name(replacement, cx.lint_tools.unwrap());
                let (CheckLintNameResult::Ok(ids) | CheckLintNameResult::Tool(ids, _)) =
                    replace_check
                else {
                    panic!(
                        "renamed lint does not exist: {lint_name} => {replacement}\n{replace_check:?}"
                    );
                };

                (ids, replacement)
            }

            CheckLintNameResult::Removed(reason) => {
                if should_lint {
                    cx.emit_lint(
                        RENAMED_AND_REMOVED_LINTS,
                        RemovedLint { name: lint_name, reason },
                        lint_span,
                    );
                }
                return None;
            }

            CheckLintNameResult::NoLint(suggestion) => {
                if should_lint {
                    let suggestion = suggestion.map(|(replacement, from_rustc)| {
                        UnknownLintSuggestion::WithSpan {
                            suggestion: lint_span,
                            replacement,
                            from_rustc,
                        }
                    });
                    cx.emit_lint(
                        UNKNOWN_LINTS,
                        UnknownLint { name: lint_name, suggestion },
                        lint_span,
                    );
                }
                return None;
            }
        };
        Some((ids, name))
    }
}

impl AttributeParser for LintParser {
    const ATTRIBUTES: AcceptMapping<Self> = &[
        (&[sym::allow], LINT_TEMPLATE, AttributeStability::Stable, |this, cx, args| {
            this.parse(LintCheckKind::Allow, cx, args)
        }),
        (&[sym::warn], LINT_TEMPLATE, AttributeStability::Stable, |this, cx, args| {
            this.parse(LintCheckKind::Warn, cx, args)
        }),
        (&[sym::deny], LINT_TEMPLATE, AttributeStability::Stable, |this, cx, args| {
            this.parse(LintCheckKind::Deny, cx, args)
        }),
        (&[sym::forbid], LINT_TEMPLATE, AttributeStability::Stable, |this, cx, args| {
            this.parse(LintCheckKind::Forbid, cx, args)
        }),
        (&[sym::expect], LINT_TEMPLATE, AttributeStability::Stable, |this, cx, args| {
            this.parse(LintCheckKind::Expect, cx, args)
        }),
    ];
    const ALLOWED_TARGETS: AllowedTargets<'_> = {
        AllowedTargets::AllowList(&[
            Allow(Target::ExternCrate),
            Allow(Target::Use),
            Allow(Target::Static),
            Allow(Target::Const),
            Allow(Target::Fn),
            Allow(Target::Closure),
            Allow(Target::Mod),
            Allow(Target::ForeignMod),
            Allow(Target::GlobalAsm),
            Allow(Target::TyAlias),
            Allow(Target::Enum),
            Allow(Target::Variant),
            Allow(Target::Struct),
            Allow(Target::Field),
            Allow(Target::Union),
            Allow(Target::Trait),
            Allow(Target::TraitAlias),
            Allow(Target::Impl { of_trait: false }),
            Allow(Target::Impl { of_trait: true }),
            Allow(Target::Expression),
            Allow(Target::Statement),
            Allow(Target::Arm),
            Allow(Target::AssocConst(AssocCtxt::Impl { of_trait: false })),
            Allow(Target::AssocConst(AssocCtxt::Trait)),
            Allow(Target::AssocConst(AssocCtxt::Impl { of_trait: true })),
            Allow(Target::Method(MethodKind::Inherent)),
            Allow(Target::Method(MethodKind::Trait { body: false })),
            Allow(Target::Method(MethodKind::Trait { body: true })),
            Allow(Target::Method(MethodKind::TraitImpl)),
            Allow(Target::AssocTy(AssocCtxt::Impl { of_trait: false })),
            Allow(Target::AssocTy(AssocCtxt::Trait)),
            Allow(Target::AssocTy(AssocCtxt::Impl { of_trait: true })),
            Allow(Target::ForeignFn),
            Allow(Target::ForeignStatic),
            Allow(Target::ForeignTy),
            Allow(Target::MacroDef),
            Allow(Target::Param),
            Allow(Target::PatField),
            Allow(Target::ExprField),
            Allow(Target::Crate),
            Allow(Target::Delegation { mac: false }),
            Allow(Target::Delegation { mac: true }),
            Allow(Target::ConstParam),
            Allow(Target::LifetimeParam),
            Allow(Target::TypeParam),
            Allow(Target::Loop),
            Allow(Target::ForLoop),
            Allow(Target::While),
            Allow(Target::Break),
            Warn(Target::MacroCall),
        ])
    };
    fn finalize(self, _cx: &FinalizeContext<'_, '_>) -> Option<AttributeKind> {
        if self.lints.is_empty() { None } else { Some(AttributeKind::LintCheck(self.lints)) }
    }
}
