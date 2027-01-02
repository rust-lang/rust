use rustc_attr_ir::target::AstTarget;
use rustc_attr_ir::{MacroUseArgs, find_attr};
use rustc_feature::AttributeStability;
use rustc_lint_defs::builtin::{DEPRECATED, INVALID_MACRO_EXPORT_ARGUMENTS, UNUSED_ATTRIBUTES};
use rustc_structures::CollapseMacroDebuginfo;

use super::prelude::*;
use crate::diagnostics::{MacroExportOnDeclMacro, MacroOnlyAttribute};
use crate::{ShouldEmit, diagnostics};
pub(crate) struct MacroEscapeParser;
impl SingleAttributeParser for MacroEscapeParser {
    const PATH: &[Symbol] = &[sym::macro_escape];
    const ON_DUPLICATE: OnDuplicate = OnDuplicate::Warn;
    const ALLOWED_TARGETS: AllowedTargets<'_> = MACRO_USE_ALLOWED_TARGETS;
    const STABILITY: AttributeStability = AttributeStability::Stable;
    const TEMPLATE: AttributeTemplate = template!(Word);
    fn convert(cx: &mut AcceptContext<'_, '_>, args: &ArgParser) -> Option<AttributeKind> {
        let attr_span = cx.attr_span;
        let macro_use_span =
            matches!(cx.target, Target::Mod | Target::Crate).then_some(cx.attr_path.span);

        cx.expect_no_args(args);

        cx.emit_lint(
            DEPRECATED,
            diagnostics::MacroExternDeprecated { attr_span, macro_use_span },
            attr_span,
        );
        Some(AttributeKind::MacroEscape)
    }
}

/// `#[macro_use]` attributes can either:
/// - Use all macros from a crate, if provided without arguments
/// - Use specific macros from a crate, if provided with arguments `#[macro_use(macro1, macro2)]`
/// A warning should be provided if an use all is combined with specific uses, or if multiple use-alls are used.
#[derive(Default)]
pub(crate) struct MacroUseParser {
    state: MacroUseArgs,

    /// Spans of all `#[macro_use]` arguments with arguments, used for linting
    uses_attr_spans: ThinVec<Span>,
    /// If `state` is `UseSpecific`, stores the span of the first `#[macro_use]` argument, used as the span for this attribute
    /// If `state` is `UseAll`, stores the span of the first `#[macro_use]` arguments without arguments
    first_span: Option<Span>,
    count: u32,
}

const MACRO_USE_TEMPLATE: AttributeTemplate = template!(
    Word, List: &["name1, name2, ..."],
    "https://doc.rust-lang.org/reference/macros-by-example.html#the-macro_use-attribute"
);
const MACRO_USE_ALLOWED_TARGETS: AllowedTargets<'_> = AllowedTargets::AllowList(&[
    // tidy-alphabetical-start
    Allow(Target::ExternCrate),
    Allow(Target::Mod),
    Warn(Target::Arm),
    Warn(Target::AssocConst(AssocCtxt::Impl { of_trait: false })),
    Warn(Target::AssocConst(AssocCtxt::Impl { of_trait: true })),
    Warn(Target::AssocConst(AssocCtxt::Trait)),
    Warn(Target::AssocTy(AssocCtxt::Impl { of_trait: false })),
    Warn(Target::AssocTy(AssocCtxt::Impl { of_trait: true })),
    Warn(Target::AssocTy(AssocCtxt::Trait)),
    Warn(Target::Break),
    Warn(Target::Closure),
    Warn(Target::Const),
    Warn(Target::ConstParam),
    Warn(Target::Crate),
    Warn(Target::Enum),
    Warn(Target::ExprField),
    Warn(Target::Expression),
    Warn(Target::Field),
    Warn(Target::Fn),
    Warn(Target::ForLoop),
    Warn(Target::ForeignFn),
    Warn(Target::ForeignMod),
    Warn(Target::ForeignStatic),
    Warn(Target::GlobalAsm),
    Warn(Target::Impl { of_trait: false }),
    Warn(Target::Impl { of_trait: true }),
    Warn(Target::LifetimeParam),
    Warn(Target::Loop),
    Warn(Target::MacroCall),
    Warn(Target::MacroDef),
    Warn(Target::Method(MethodKind::Inherent)),
    Warn(Target::Method(MethodKind::Trait { body: false })),
    Warn(Target::Method(MethodKind::Trait { body: true })),
    Warn(Target::Method(MethodKind::TraitImpl)),
    Warn(Target::PatField),
    Warn(Target::Statement),
    Warn(Target::Static),
    Warn(Target::Struct),
    Warn(Target::Trait),
    Warn(Target::TyAlias),
    Warn(Target::TypeParam),
    Warn(Target::Union),
    Warn(Target::Use),
    Warn(Target::Variant),
    Warn(Target::While),
    // tidy-alphabetical-end
]);

impl AttributeParser for MacroUseParser {
    const ATTRIBUTES: AcceptMapping<Self> = &[(
        &[sym::macro_use],
        MACRO_USE_TEMPLATE,
        AttributeStability::Stable,
        |group: &mut Self, cx: &mut AcceptContext<'_, '_>, args| {
            group.count += 1;
            let span = cx.attr_span;
            group.first_span.get_or_insert(span);
            match args {
                ArgParser::NoArgs => {
                    match group.state {
                        MacroUseArgs::UseAll => {
                            let first_span = group.first_span.expect(
                                "State is UseAll is some so this is not the first attribute",
                            );
                            // Since there is a `#[macro_use]` import already, give a warning
                            cx.warn_unused_duplicate(first_span, span, sym::macro_use, false);
                        }
                        MacroUseArgs::UseSpecific(_) => {
                            group.state = MacroUseArgs::UseAll;
                            group.first_span = Some(span);
                            // If there is a `#[macro_use]` attribute, warn on all `#[macro_use(...)]` attributes since everything is already imported
                            for specific_use in group.uses_attr_spans.drain(..) {
                                cx.warn_unused_duplicate(span, specific_use, sym::macro_use, false);
                            }
                        }
                    }
                }
                ArgParser::List(list) => {
                    if !matches!(cx.should_emit, ShouldEmit::Nothing { .. })
                        && matches!(cx.target, Target::Mod | Target::Crate)
                    {
                        let diag = diagnostics::ArgumentsMacroUseNotAllowed { span: list.span };
                        if group.count == 1 {
                            cx.emit_err(diag);
                        } else {
                            // FIXME accidentally allowed in the past
                            cx.emit_lint(UNUSED_ATTRIBUTES, diag, list.span)
                        }
                    }
                    if list.is_empty() {
                        cx.adcx().warn_empty_attribute(list.span, None);
                        return;
                    }

                    match &mut group.state {
                        MacroUseArgs::UseAll => {
                            let first_span = group.first_span.expect(
                                "State is UseAll is some so this is not the first attribute",
                            );
                            cx.warn_unused_duplicate(first_span, span, sym::macro_use, false);
                        }
                        MacroUseArgs::UseSpecific(arguments) => {
                            // Store here so if we encounter a `UseAll` later we can still lint this attribute
                            group.uses_attr_spans.push(cx.attr_span);

                            for item in list.mixed() {
                                let Some(item) = item.meta_item() else {
                                    cx.adcx().expected_identifier(item.span());
                                    continue;
                                };
                                let Some(()) = cx.expect_no_args(item.args()) else {
                                    continue;
                                };
                                let Some(item) = item.path().word() else {
                                    cx.adcx().expected_identifier(item.span());
                                    continue;
                                };
                                arguments.push(item);
                            }
                        }
                    }
                }
                ArgParser::NameValue(nv) => {
                    cx.adcx().expected_list_or_no_args(nv.args_span());
                }
            }
        },
    )];
    const ALLOWED_TARGETS: AllowedTargets<'_> = MACRO_USE_ALLOWED_TARGETS;

    fn finalize(self, _cx: &mut FinalizeContext<'_, '_>) -> Option<AttributeKind> {
        Some(AttributeKind::MacroUse { span: self.first_span?, arguments: self.state })
    }
}

/// `#[allow_internal_unsafe]` and `#[allow_internal_unstable]` may only be applied to macros.
/// Applying them to a function is only allowed if that function is a procedural macro, i.e. it
/// also carries `#[proc_macro]`, `#[proc_macro_attribute]`, or `#[proc_macro_derive]`.
pub(crate) fn check_macro_only(cx: &FinalizeCheckContext<'_, '_>, attr_span: Span) {
    if cx.target == Target::Fn
        && !find_attr!(cx.parsed_attrs, ProcMacro | ProcMacroAttribute | ProcMacroDerive { .. })
    {
        cx.emit_err(MacroOnlyAttribute { attr_span, span: cx.target_span });
    }
}

pub(crate) struct AllowInternalUnsafeParser;

impl NoArgsAttributeParser for AllowInternalUnsafeParser {
    const PATH: &[Symbol] = &[sym::allow_internal_unsafe];
    const ALLOWED_TARGETS: AllowedTargets<'_> =
        AllowedTargets::AllowList(&[Allow(Target::Fn), Allow(Target::MacroDef)]);
    const STABILITY: AttributeStability = unstable!(allow_internal_unsafe);
    const CREATE: fn(Span) -> AttributeKind = |span| AttributeKind::AllowInternalUnsafe(span);

    fn finalize_check(cx: &mut FinalizeCheckContext<'_, '_>, attr_span: Span) {
        check_macro_only(cx, attr_span);
    }
}

pub(crate) struct MacroExportParser;

impl SingleAttributeParser for MacroExportParser {
    const PATH: &[Symbol] = &[sym::macro_export];
    const ON_DUPLICATE: OnDuplicate = OnDuplicate::Warn;
    const TEMPLATE: AttributeTemplate = template!(Word, List: &["local_inner_macros"]);
    const ALLOWED_TARGETS: AllowedTargets<'_> = AllowedTargets::AllowList(&[
        // tidy-alphabetical-start
        Allow(Target::MacroDef),
        Warn(Target::Arm),
        Warn(Target::AssocConst(AssocCtxt::Impl { of_trait: false })),
        Warn(Target::AssocConst(AssocCtxt::Impl { of_trait: true })),
        Warn(Target::AssocConst(AssocCtxt::Trait)),
        Warn(Target::AssocTy(AssocCtxt::Impl { of_trait: false })),
        Warn(Target::AssocTy(AssocCtxt::Impl { of_trait: true })),
        Warn(Target::AssocTy(AssocCtxt::Trait)),
        Warn(Target::Break),
        Warn(Target::Closure),
        Warn(Target::Const),
        Warn(Target::ConstParam),
        Warn(Target::Enum),
        Warn(Target::ExprField),
        Warn(Target::Expression),
        Warn(Target::ExternCrate),
        Warn(Target::Field),
        Warn(Target::Fn),
        Warn(Target::ForLoop),
        Warn(Target::ForeignFn),
        Warn(Target::ForeignMod),
        Warn(Target::ForeignStatic),
        Warn(Target::GlobalAsm),
        Warn(Target::Impl { of_trait: false }),
        Warn(Target::Impl { of_trait: true }),
        Warn(Target::LifetimeParam),
        Warn(Target::Loop),
        Warn(Target::MacroCall),
        Warn(Target::Method(MethodKind::Inherent)),
        Warn(Target::Method(MethodKind::Trait { body: false })),
        Warn(Target::Method(MethodKind::Trait { body: true })),
        Warn(Target::Method(MethodKind::TraitImpl)),
        Warn(Target::Mod),
        Warn(Target::PatField),
        Warn(Target::Statement),
        Warn(Target::Static),
        Warn(Target::Struct),
        Warn(Target::Trait),
        Warn(Target::TyAlias),
        Warn(Target::TypeParam),
        Warn(Target::Union),
        Warn(Target::Use),
        Warn(Target::Variant),
        Warn(Target::While),
        // tidy-alphabetical-end
    ]);
    const STABILITY: AttributeStability = AttributeStability::Stable;

    fn convert(cx: &mut AcceptContext<'_, '_>, args: &ArgParser) -> Option<AttributeKind> {
        let local_inner_macros = match args {
            ArgParser::NoArgs => false,
            ArgParser::List(list) => {
                let Some(l) = list.as_single() else {
                    cx.adcx().warn_ill_formed_attribute_input(INVALID_MACRO_EXPORT_ARGUMENTS);
                    return None;
                };
                if l.meta_item_no_args().is_some_and(|m| m.path().word_is(sym::local_inner_macros))
                {
                    true
                } else {
                    cx.adcx().warn_ill_formed_attribute_input(INVALID_MACRO_EXPORT_ARGUMENTS);
                    return None;
                }
            }
            ArgParser::NameValue(nv) => {
                cx.adcx().expected_list_or_no_args(nv.args_span());
                return None;
            }
        };

        Some(AttributeKind::MacroExport { span: cx.attr_span, local_inner_macros })
    }

    fn finalize_check(cx: &mut FinalizeCheckContext<'_, '_>, attr_span: Span) {
        let AstTarget::MacroDef(_, macro_def) = cx.ast_target else {
            return;
        };

        if !macro_def.macro_rules {
            cx.emit_err(MacroExportOnDeclMacro { attr_span });
        }
    }
}

pub(crate) struct CollapseDebugInfoParser;

impl SingleAttributeParser for CollapseDebugInfoParser {
    const PATH: &[Symbol] = &[sym::collapse_debuginfo];
    const TEMPLATE: AttributeTemplate = template!(
        List: &["no", "external", "yes"],
        "https://doc.rust-lang.org/reference/attributes/debugger.html#the-collapse_debuginfo-attribute"
    );
    const ALLOWED_TARGETS: AllowedTargets<'_> =
        AllowedTargets::AllowList(&[Allow(Target::MacroDef)]);
    const STABILITY: AttributeStability = AttributeStability::Stable;

    fn convert(cx: &mut AcceptContext<'_, '_>, args: &ArgParser) -> Option<AttributeKind> {
        let single = cx.expect_single_element_list(args, cx.attr_span)?;
        let Some(mi) = single.meta_item() else {
            cx.adcx().expected_not_literal(single.span());
            return None;
        };
        let _ = cx.expect_no_args(mi.args());
        let path = mi.path().word_sym();
        let info = match path {
            Some(sym::yes) => CollapseMacroDebuginfo::Yes,
            Some(sym::no) => CollapseMacroDebuginfo::No,
            Some(sym::external) => CollapseMacroDebuginfo::External,
            _ => {
                cx.adcx()
                    .expected_specific_argument(mi.span(), &[sym::yes, sym::no, sym::external]);
                return None;
            }
        };

        Some(AttributeKind::CollapseDebugInfo(info))
    }
}

pub(crate) struct RustcProcMacroDeclsParser;

impl NoArgsAttributeParser for RustcProcMacroDeclsParser {
    const PATH: &[Symbol] = &[sym::rustc_proc_macro_decls];
    const ALLOWED_TARGETS: AllowedTargets<'_> = AllowedTargets::AllowList(&[Allow(Target::Static)]);
    const STABILITY: AttributeStability = unstable!(rustc_attrs);
    const CREATE: fn(Span) -> AttributeKind = |_| AttributeKind::RustcProcMacroDecls;
}
