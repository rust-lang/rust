use rustc_feature::AttributeStability;
use rustc_lint_defs::builtin::AMBIGUOUS_DERIVE_HELPERS;

use super::prelude::*;

const PROC_MACRO_ALLOWED_TARGETS: AllowedTargets<'_> =
    AllowedTargets::AllowList(&[Allow(Target::Fn), Warn(Target::Crate), Warn(Target::MacroCall)]);

pub(crate) struct ProcMacroParser;
impl NoArgsAttributeParser for ProcMacroParser {
    const PATH: &[Symbol] = &[sym::proc_macro];
    const ALLOWED_TARGETS: AllowedTargets<'_> = PROC_MACRO_ALLOWED_TARGETS;
    const STABILITY: AttributeStability = AttributeStability::Stable;
    const CREATE: fn(Span) -> AttributeKind = |_| AttributeKind::ProcMacro;
}

pub(crate) struct ProcMacroAttributeParser;
impl NoArgsAttributeParser for ProcMacroAttributeParser {
    const PATH: &[Symbol] = &[sym::proc_macro_attribute];
    const ALLOWED_TARGETS: AllowedTargets<'_> = PROC_MACRO_ALLOWED_TARGETS;
    const STABILITY: AttributeStability = AttributeStability::Stable;
    const CREATE: fn(Span) -> AttributeKind = |_| AttributeKind::ProcMacroAttribute;
}

pub(crate) struct ProcMacroDeriveParser;
impl SingleAttributeParser for ProcMacroDeriveParser {
    const PATH: &[Symbol] = &[sym::proc_macro_derive];
    const ALLOWED_TARGETS: AllowedTargets<'_> = PROC_MACRO_ALLOWED_TARGETS;
    const TEMPLATE: AttributeTemplate = template!(
        List: &["TraitName", "TraitName, attributes(name1, name2, ...)"],
        "https://doc.rust-lang.org/reference/procedural-macros.html#the-proc_macro_derive-attribute"
    );
    const STABILITY: AttributeStability = AttributeStability::Stable;

    fn convert(cx: &mut AcceptContext<'_, '_>, args: &ArgParser) -> Option<AttributeKind> {
        let (trait_name, helper_attrs) = parse_derive_like(cx, args, true)?;
        Some(AttributeKind::ProcMacroDerive {
            trait_name: trait_name.expect("Trait name is mandatory, so it is present"),
            helper_attrs,
        })
    }
}

pub(crate) struct RustcBuiltinMacroParser;
impl SingleAttributeParser for RustcBuiltinMacroParser {
    const PATH: &[Symbol] = &[sym::rustc_builtin_macro];
    const ALLOWED_TARGETS: AllowedTargets<'_> =
        AllowedTargets::AllowList(&[Allow(Target::MacroDef)]);
    const TEMPLATE: AttributeTemplate =
        template!(List: &["TraitName", "TraitName, attributes(name1, name2, ...)"]);
    const STABILITY: AttributeStability = unstable!(rustc_attrs);

    fn convert(cx: &mut AcceptContext<'_, '_>, args: &ArgParser) -> Option<AttributeKind> {
        let (builtin_name, helper_attrs) = parse_derive_like(cx, args, false)?;
        Some(AttributeKind::RustcBuiltinMacro { builtin_name, helper_attrs })
    }
}

fn parse_derive_like(
    cx: &mut AcceptContext<'_, '_>,
    args: &ArgParser,
    trait_name_mandatory: bool,
) -> Option<(Option<Symbol>, ThinVec<Symbol>)> {
    let Some(list) = args.as_list() else {
        // For #[rustc_builtin_macro], it is permitted to leave out the trait name
        if args.as_no_args().is_ok() && !trait_name_mandatory {
            return Some((None, ThinVec::new()));
        }
        let attr_span = cx.attr_span;
        cx.adcx().expected_list(attr_span, args);
        return None;
    };
    let mut items = list.mixed();

    // Parse the name of the trait that is derived.
    let Some(trait_attr) = items.next() else {
        cx.adcx().expected_at_least_one_argument(list.span);
        return None;
    };
    let Some(trait_attr) = trait_attr.meta_item() else {
        cx.adcx().expected_not_literal(trait_attr.span());
        return None;
    };
    let Some(trait_ident) = trait_attr.path().word() else {
        cx.adcx().expected_identifier(trait_attr.path().span());
        return None;
    };
    if !trait_ident.name.can_be_raw() {
        cx.adcx().expected_identifier(trait_ident.span);
        return None;
    }
    cx.expect_no_args(trait_attr.args())?;

    // Parse optional attributes
    let mut attributes = ThinVec::new();
    if let Some(attrs) = items.next() {
        let Some(attr_list) = attrs.meta_item() else {
            cx.adcx().expected_not_literal(attrs.span());
            return None;
        };
        if !attr_list.path().word_is(sym::attributes) {
            cx.adcx().expected_specific_argument(attrs.span(), &[sym::attributes]);
            return None;
        }
        let attr_list = cx.expect_list(attr_list.args(), attrs.span())?;

        // Parse item in `attributes(...)` argument
        for attr in attr_list.mixed() {
            let Some(attr) = attr.meta_item() else {
                cx.adcx().expected_identifier(attr.span());
                return None;
            };
            cx.expect_no_args(attr.args())?;
            let Some(ident) = attr.path().word() else {
                cx.adcx().expected_identifier(attr.path().span());
                return None;
            };
            if !ident.name.can_be_raw() {
                cx.adcx().expected_identifier(ident.span);
                return None;
            }
            if rustc_feature::is_builtin_attr_name(ident.name) {
                cx.emit_lint(
                    AMBIGUOUS_DERIVE_HELPERS,
                    crate::diagnostics::AmbiguousDeriveHelpers,
                    ident.span,
                );
            }
            attributes.push(ident.name);
        }
    }

    // If anything else is specified, we should reject it
    if let Some(next) = items.next() {
        cx.adcx().expected_no_args(next.span());
    }

    Some((Some(trait_ident.name), attributes))
}
