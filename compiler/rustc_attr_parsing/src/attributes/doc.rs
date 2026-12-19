use rustc_ast::ast::{
    AngleBracketedArg, AttrStyle, ConstBlockItem, GenericArg, GenericArgs, LitKind, MetaItemLit,
    Path, Ty, TyKind, UseTreeKind,
};
use rustc_attr_ir::target::{AssocCtxt, AstTarget, ConstTypeAstTarget, MethodKind, Target};
use rustc_attr_ir::{
    AttributeKind, CfgEntry, CfgHideShow, DocAttribute, DocCfgHideShow, DocCfgHideShowValue,
    DocInline, HideOrShow, NotableTraitColor,
};
use rustc_data_structures::fx::{FxHashSet, FxIndexMap, IndexEntry};
use rustc_errors::{Applicability, MultiSpan, msg};
use rustc_feature::AttributeStability;
use rustc_lint_defs::builtin::{INVALID_DOC_ATTRIBUTES, UNUSED_ATTRIBUTES};
use rustc_span::{Span, Symbol, edition, kw, sym};

use super::prelude::AllowedTargets;
use super::{AcceptMapping, AttributeParser, template};
use crate::DuplicateAttribute;
use crate::attributes::doc_comment::DOC_TARGETS;
use crate::context::{AcceptContext, FinalizeContext};
use crate::diagnostics::{
    DocAliasBadChar, DocAliasBadLocation, DocAliasDuplicated, DocAliasEmpty, DocAliasMalformed,
    DocAliasNotAnAlias, DocAliasStartEnd, DocAttrNotCrateLevel, DocAttrNotTraitLevel,
    DocAttributeNotAttribute, DocAutoCfgExpectsHideOrShow, DocAutoCfgHideShowExpectsList,
    DocAutoCfgHideShowNoIdentBeforeValues, DocAutoCfgHideShowUnexpectedItem,
    DocAutoCfgHideShowUnexpectedItemAfterValues, DocAutoCfgHideShowValuesMix,
    DocAutoCfgWrongLiteral, DocFakeVariadicNotValid, DocFakeVariadicOnlyImpl, DocInlineConflict,
    DocInlineOnlyUse, DocKeywordAttributeNotAnonConst, DocKeywordNotKeyword,
    DocMaskedNotExternCrateSelf, DocMaskedOnlyExternCrate, DocTestLiteral, DocTestTakesList,
    DocTestUnknown, DocUnknownAny, DocUnknownInclude, DocUnknownPasses, DocUnknownPlugins,
    DocUnknownSpotlight, DuplicateNotableTraitColor, ExpectedNameValue, ExpectedNoArgs,
    IllFormedAttributeInput, InvalidNotableTraitAttr, InvalidNotableTraitColor, MalformedDoc,
};
use crate::parser::{
    ArgParser, MetaItemListParser, MetaItemOrLitParser, MetaItemParser, OwnedPathParser,
};
use crate::target_checking::Policy::{Allow, Warn};

fn check_keyword(cx: &mut AcceptContext<'_, '_>, keyword: Symbol, span: Span) -> bool {
    // FIXME: Once rustdoc can handle URL conflicts on case insensitive file systems, we
    // can remove the `SelfTy` case here, remove `sym::SelfTy`, and update the
    // `#[doc(keyword = "SelfTy")` attribute in `library/std/src/keyword_docs.rs`.
    if keyword.is_reserved(|| edition::LATEST_STABLE_EDITION)
        || keyword.is_weak()
        || keyword == sym::SelfTy
    {
        return true;
    }
    cx.emit_err(DocKeywordNotKeyword { span, keyword });
    false
}

fn check_attribute(cx: &mut AcceptContext<'_, '_>, attribute: Symbol, span: Span) -> bool {
    // FIXME: This should support attributes with namespace like `diagnostic::do_not_recommend`.
    if rustc_feature::BUILTIN_ATTRIBUTE_SET.contains(&attribute) {
        return true;
    }
    cx.emit_err(DocAttributeNotAttribute { span, attribute });
    false
}

/// Checks that an attribute is *not* used at the crate level. Returns `true` if valid.
fn check_attr_not_crate_level(
    cx: &mut AcceptContext<'_, '_>,
    span: Span,
    attr_name: Symbol,
) -> bool {
    if cx.shared.target == Target::Crate {
        cx.emit_err(DocAttrNotCrateLevel { span, attr_name });
        return false;
    }
    true
}

fn check_doc_masked(cx: &mut AcceptContext<'_, '_>, span: Span) {
    let i_span = cx.target_span;
    if cx.shared.target != Target::ExternCrate {
        cx.emit_lint(
            INVALID_DOC_ATTRIBUTES,
            DocMaskedOnlyExternCrate { attr_span: span, item_span: i_span },
            span,
        );
        return;
    }

    if matches!(cx.ast_target, AstTarget::ExternCrate(Some(kw::SelfLower), _)) {
        cx.emit_lint(
            INVALID_DOC_ATTRIBUTES,
            DocMaskedNotExternCrateSelf { attr_span: span, item_span: i_span },
            span,
        );
    }
}

fn check_fake_variadic(cx: &mut AcceptContext<'_, '_>, span: Span) {
    let AstTarget::Impl(impl_) = cx.ast_target else {
        cx.emit_err(DocFakeVariadicOnlyImpl { span });
        return;
    };
    let is_valid = doc_fake_variadic_is_allowed_self_ty(&impl_.self_ty)
        || impl_
            .of_trait
            .as_ref()
            .and_then(|of_trait| single_type_arg(&of_trait.trait_ref.path))
            .is_some_and(|ty| matches!(&ty.kind, TyKind::Tup(tys) if tys.len() == 1));
    if !is_valid {
        cx.emit_err(DocFakeVariadicNotValid { span });
    }
}

fn check_alias_value(cx: &mut AcceptContext<'_, '_>, alias: Symbol, span: Span) -> bool {
    if let Some(location) = match cx.target {
        Target::AssocTy(AssocCtxt::Impl { .. }) => Some("type alias in implementation block"),
        Target::AssocConst(AssocCtxt::Impl { of_trait: true }) => {
            Some("associated constant in trait implementation block")
        }
        // we check the validity of params elsewhere
        Target::Param => return false,
        Target::Expression
        | Target::Statement
        | Target::Arm
        | Target::ForeignMod
        | Target::Closure
        | Target::Impl { .. }
        | Target::WherePredicate
        | Target::Loop
        | Target::ForLoop
        | Target::While
        | Target::Break => Some(cx.target.name()),
        Target::AssocTy(AssocCtxt::Trait)
        | Target::AssocConst(AssocCtxt::Trait | AssocCtxt::Impl { of_trait: false })
        | Target::ExternCrate
        | Target::Use
        | Target::Static
        | Target::Const
        | Target::Fn
        | Target::Mod
        | Target::GlobalAsm
        | Target::TyAlias
        | Target::Enum
        | Target::Variant
        | Target::Struct
        | Target::Field
        | Target::Union
        | Target::Trait
        | Target::TraitAlias
        | Target::Method(..)
        | Target::ForeignFn
        | Target::ForeignStatic
        | Target::ForeignTy
        | Target::TypeParam
        | Target::LifetimeParam
        | Target::ConstParam
        | Target::MacroDef
        | Target::PatField
        | Target::ExprField
        | Target::Crate
        | Target::MacroCall
        | Target::Delegation { .. } => None,
    } {
        cx.emit_err(DocAliasBadLocation { span, location });
        return false;
    }

    if ast_target_name(cx.ast_target) == Some(alias) {
        cx.emit_err(DocAliasNotAnAlias { span, attr_str: alias });
        return false;
    }

    true
}

fn ast_target_name(target: AstTarget<'_>) -> Option<Symbol> {
    match target {
        AstTarget::AssocConst(c, _) | AstTarget::Const(ConstTypeAstTarget::ConstItem(c)) => {
            Some(c.ident.name)
        }
        AstTarget::Const(ConstTypeAstTarget::ConstBlockItem(_)) => Some(ConstBlockItem::IDENT.name),
        AstTarget::Method(f, _) | AstTarget::Fn(f) | AstTarget::ForeignFn(f) => Some(f.ident.name),
        AstTarget::AssocTy(t, _) | AstTarget::TyAlias(t) | AstTarget::ForeignTy(t) => {
            Some(t.ident.name)
        }
        AstTarget::Static(s) | AstTarget::ForeignStatic(s) => Some(s.ident.name),
        AstTarget::ExternCrate(_, ident)
        | AstTarget::Mod(_, ident, _)
        | AstTarget::Enum(ident, _, _)
        | AstTarget::Struct(ident, _, _)
        | AstTarget::Union(ident, _, _)
        | AstTarget::MacroDef(ident, _) => Some(ident.name),
        AstTarget::Use(use_tree) => match use_tree.kind {
            UseTreeKind::Simple(Some(rename)) => Some(rename.name),
            UseTreeKind::Simple(None) => use_tree.prefix.segments.last().map(|s| s.ident.name),
            UseTreeKind::Glob(_) | UseTreeKind::Nested { .. } => None,
        },
        AstTarget::Trait(t) => Some(t.ident.name),
        AstTarget::TraitAlias(t) => Some(t.ident.name),
        AstTarget::Variant(v) => Some(v.ident.name),
        AstTarget::Field(f) => f.ident.map(|i| i.name),
        AstTarget::GenericParam(p) => Some(p.ident.name),
        AstTarget::ExprField(f) => Some(f.ident.name),
        AstTarget::Delegation { .. }
        | AstTarget::MacroCall
        | AstTarget::ForeignMod(_)
        | AstTarget::GlobalAsm(_)
        | AstTarget::Impl(_)
        | AstTarget::Closure(_)
        | AstTarget::Expression(_)
        | AstTarget::Arm(_)
        | AstTarget::Crate(_)
        | AstTarget::Param(_)
        | AstTarget::PatField(_)
        | AstTarget::Statement(_)
        | AstTarget::WherePredicate(_)
        | AstTarget::None(_) => None,
    }
}

fn doc_fake_variadic_is_allowed_self_ty(self_ty: &Ty) -> bool {
    match &self_ty.kind {
        TyKind::Tup(tys) => tys.len() == 1,
        TyKind::FnPtr(fn_ptr_ty) => fn_ptr_ty.decl.inputs.len() == 1,
        TyKind::Path(_, path) => {
            single_type_arg(path).is_some_and(doc_fake_variadic_is_allowed_self_ty)
        }
        _ => false,
    }
}

/// Returns the only generic argument of the last segment of `path` if it is a type, e.g. `T` in
/// `Wrapper<T>`.
fn single_type_arg(path: &Path) -> Option<&Ty> {
    let Some(GenericArgs::AngleBracketed(args)) = path.segments.last()?.args.as_deref() else {
        return None;
    };
    match &args.args[..] {
        [AngleBracketedArg::Arg(GenericArg::Type(ty))] => Some(ty),
        _ => None,
    }
}

// FIXME: To be removed once merged and replace with `cx.expected_name_value(span, _name)`.
fn expected_name_value(cx: &mut AcceptContext<'_, '_>, span: Span, _name: Option<Symbol>) {
    cx.emit_lint(INVALID_DOC_ATTRIBUTES, ExpectedNameValue, span);
}

// FIXME: remove this method once merged and use `cx.expected_no_args(span)` instead.
fn expected_no_args(cx: &mut AcceptContext<'_, '_>, span: Span) {
    cx.emit_lint(INVALID_DOC_ATTRIBUTES, ExpectedNoArgs, span);
}

// FIXME: remove this method once merged and use `cx.expected_no_args(span)` instead.
// cx.expected_string_literal(span, _actual_literal);
fn expected_string_literal(
    cx: &mut AcceptContext<'_, '_>,
    span: Span,
    _actual_literal: Option<&MetaItemLit>,
) {
    cx.emit_lint(INVALID_DOC_ATTRIBUTES, MalformedDoc, span);
}

fn parse_notable_trait(
    cx: &mut AcceptContext<'_, '_>,
    path: &OwnedPathParser,
    args: &ArgParser,
    attr_value: &mut Option<(Option<(NotableTraitColor, Span)>, Span)>,
    attr_name: Symbol,
) {
    let span = path.span();

    let notable_trait_color_attr = match args {
        ArgParser::NoArgs => None,
        ArgParser::List(meta_item_list_parser) => {
            if meta_item_list_parser.is_empty() {
                None
            } else if let Some(meta_item) = meta_item_list_parser.as_single() {
                Some(meta_item)
            } else {
                let color_spans: Option<Vec<_>> = meta_item_list_parser
                    .mixed()
                    .map(|item| {
                        let meta = item.meta_item()?;
                        meta.path().word_is(sym::color).then(|| meta.path().span())
                    })
                    .collect();

                if let Some(color_spans) = color_spans {
                    let first_span = color_spans[0];
                    let duplicate_spans = &color_spans[1..];

                    let mut spans = MultiSpan::from_spans(duplicate_spans.to_vec());
                    spans.push_span_label(first_span, "");

                    for &duplicate_span in duplicate_spans {
                        spans.push_span_label(duplicate_span, msg!("multiple colors specified"));
                    }

                    cx.emit_lint(INVALID_DOC_ATTRIBUTES, DuplicateNotableTraitColor, spans);
                } else {
                    let spans = meta_item_list_parser
                        .mixed()
                        .map(|item| match item.meta_item() {
                            Some(meta) => meta.path().span(),
                            None => item.span(),
                        })
                        .collect();

                    cx.emit_lint(
                        INVALID_DOC_ATTRIBUTES,
                        InvalidNotableTraitAttr,
                        MultiSpan::from_spans(spans),
                    );
                }

                return;
            }
        }
        ArgParser::NameValue(_) => {
            // FIXME(164728): every invalid notable trait attribute lint produces exactly
            // the same warning and we should switch to more specific diagnostics
            cx.emit_lint(INVALID_DOC_ATTRIBUTES, InvalidNotableTraitAttr, span);
            return;
        }
    };

    let notable_trait_color_and_span = if let Some(notable_trait_color_attr) =
        notable_trait_color_attr
    {
        let Some(notable_trait_color_attr) = notable_trait_color_attr.meta_item() else {
            cx.emit_lint(INVALID_DOC_ATTRIBUTES, InvalidNotableTraitAttr, span);
            return;
        };
        if !notable_trait_color_attr.path().word_is(sym::color) {
            cx.emit_lint(INVALID_DOC_ATTRIBUTES, InvalidNotableTraitAttr, span);
            return;
        }
        let Some(notable_trait_color) = notable_trait_color_attr.args().as_name_value() else {
            cx.emit_lint(
                INVALID_DOC_ATTRIBUTES,
                InvalidNotableTraitAttr,
                notable_trait_color_attr.path().span(),
            );
            return;
        };

        let color_value_span = notable_trait_color.value_span;

        let Some(notable_trait_color) = notable_trait_color.value_as_str() else {
            cx.emit_lint(INVALID_DOC_ATTRIBUTES, InvalidNotableTraitAttr, span);
            return;
        };

        let notable_trait_color = match notable_trait_color.as_str() {
            "grey" | "gray" => NotableTraitColor::Grey,
            "red" => NotableTraitColor::Red,
            "green" => NotableTraitColor::Green,
            "yellow" => NotableTraitColor::Yellow,
            "blue" => NotableTraitColor::Blue,
            "magenta" => NotableTraitColor::Magenta,
            "cyan" => NotableTraitColor::Cyan,
            "transparent" => NotableTraitColor::Transparent,
            _ => {
                cx.emit_lint(INVALID_DOC_ATTRIBUTES, InvalidNotableTraitColor, color_value_span);
                return;
            }
        };
        Some((notable_trait_color, notable_trait_color_attr.span()))
    } else {
        None
    };

    if cx.shared.target != Target::Trait {
        cx.emit_lint(INVALID_DOC_ATTRIBUTES, DocAttrNotTraitLevel { span, attr_name }, span);
        return;
    }

    *attr_value = Some((notable_trait_color_and_span, span));
}

fn parse_keyword_and_attribute(
    cx: &mut AcceptContext<'_, '_>,
    path: &OwnedPathParser,
    args: &ArgParser,
    attr_value: &mut Option<(Symbol, Span)>,
    attr_name: Symbol,
) {
    let Some(nv) = args.as_name_value() else {
        expected_name_value(cx, args.span().unwrap_or(path.span()), path.word_sym());
        return;
    };

    let Some(value) = nv.value_as_str() else {
        expected_string_literal(cx, nv.value_span, Some(nv.value_as_lit()));
        return;
    };

    let ret = if attr_name == sym::keyword {
        check_keyword(cx, value, nv.value_span)
    } else {
        check_attribute(cx, value, nv.value_span)
    };
    if !ret {
        return;
    }

    let span = path.span();
    if attr_value.is_some() {
        cx.adcx().duplicate_key(span, path.word_sym().unwrap());
        return;
    }

    if !check_attr_not_crate_level(cx, span, attr_name) {
        return;
    }

    if !matches!(
        cx.ast_target,
        AstTarget::Const(ConstTypeAstTarget::ConstItem(item))
        if item.ident.name == kw::Underscore)
    {
        cx.emit_err(DocKeywordAttributeNotAnonConst { span, attr_name });
        return;
    }

    *attr_value = Some((value, span));
}

#[derive(Default, Debug)]
pub(crate) struct DocParser {
    attribute: DocAttribute,
    nb_doc_attrs: usize,
}

impl DocParser {
    fn parse_single_test_doc_attr_item(
        &mut self,
        cx: &mut AcceptContext<'_, '_>,
        mip: &MetaItemParser,
    ) {
        let path = mip.path();
        let args = mip.args();

        match path.word_sym() {
            Some(sym::no_crate_inject) => {
                if let Err(span) = args.as_no_args() {
                    expected_no_args(cx, span);
                    return;
                }

                if let Some(used_span) = self.attribute.no_crate_inject {
                    let unused_span = path.span();
                    cx.emit_lint(
                        INVALID_DOC_ATTRIBUTES,
                        DuplicateAttribute {
                            this: unused_span,
                            other: used_span,
                            name: sym::no_crate_inject,
                            warning: true,
                        },
                        unused_span,
                    );
                    return;
                }

                cx.check_target(sym::no_crate_inject.as_str(), &CRATE_DOC_TARGETS);

                self.attribute.no_crate_inject = Some(path.span())
            }
            Some(sym::attr) => {
                let Some(list) = args.as_list() else {
                    // FIXME(164728): remove this method once merged and uncomment the line
                    // below instead. cx.expected_list(cx.attr_span, args);
                    let span = cx.attr_span;
                    cx.emit_lint(INVALID_DOC_ATTRIBUTES, MalformedDoc, span);
                    return;
                };
                // FIXME(164728): remove this method once merged and uncomment the line
                // below instead. cx.expected_list(cx.attr_span, args);
                for attr in list.mixed() {
                    // Arguments of `attr` are checked via the span, so can be safely ignored
                    attr.ignore_args();
                    self.attribute.test_attrs.push(attr.span());
                }
            }
            Some(name) => {
                cx.emit_lint(INVALID_DOC_ATTRIBUTES, DocTestUnknown { name }, path.span());
            }
            None => {
                cx.emit_lint(INVALID_DOC_ATTRIBUTES, DocTestLiteral, path.span());
            }
        }
    }

    fn add_alias(&mut self, cx: &mut AcceptContext<'_, '_>, alias: Symbol, span: Span) {
        let attr_str = "`#[doc(alias = \"...\")]`";
        if alias == sym::empty {
            cx.emit_err(DocAliasEmpty { span, attr_str });
            return;
        }

        let alias_str = alias.as_str();
        if let Some(c) =
            alias_str.chars().find(|&c| c == '"' || c == '\'' || (c.is_whitespace() && c != ' '))
        {
            cx.emit_err(DocAliasBadChar { span, attr_str, char_: c });
            return;
        }
        if alias_str.starts_with(' ') || alias_str.ends_with(' ') {
            cx.emit_err(DocAliasStartEnd { span, attr_str });
            return;
        }
        if !check_attr_not_crate_level(cx, span, sym::alias) {
            return;
        }
        if !check_alias_value(cx, alias, span) {
            return;
        }

        if let Some(first_definition) = self.attribute.aliases.get(&alias).copied() {
            cx.emit_lint(UNUSED_ATTRIBUTES, DocAliasDuplicated { first_definition }, span);
        }

        self.attribute.aliases.insert(alias, span);
    }

    fn parse_alias(
        &mut self,
        cx: &mut AcceptContext<'_, '_>,
        path: &OwnedPathParser,
        args: &ArgParser,
    ) {
        match args {
            ArgParser::NoArgs => {
                cx.emit_err(DocAliasMalformed { span: args.span().unwrap_or(path.span()) });
            }
            ArgParser::List(list) => {
                for i in list.mixed() {
                    let Some(alias) = cx.expect_string_literal(i) else {
                        continue;
                    };

                    self.add_alias(cx, alias, i.span());
                }
            }
            ArgParser::NameValue(nv) => {
                let Some(alias) = cx.expect_string_literal(nv) else {
                    return;
                };
                self.add_alias(cx, alias, nv.value_span);
            }
        }
    }

    fn parse_inline(
        &mut self,
        cx: &mut AcceptContext<'_, '_>,
        path: &OwnedPathParser,
        args: &ArgParser,
        inline: DocInline,
    ) {
        if let Err(span) = args.as_no_args() {
            expected_no_args(cx, span);
            return;
        }

        let span = path.span();
        if let Some((previous_inline, previous_span)) = self.attribute.inline {
            if previous_inline != inline {
                let mut spans = MultiSpan::from_spans(vec![previous_span, span]);
                spans.push_span_label(previous_span, msg!("this attribute..."));
                spans.push_span_label(span, msg!("{\".\"}..conflicts with this attribute"));
                cx.emit_err(DocInlineConflict { spans });
            }
        } else {
            self.attribute.inline = Some((inline, span));
        }

        match cx.target {
            Target::Use | Target::ExternCrate | Target::Param => {} // Param has a custom error
            _ => {
                let item_span = cx.target_span;
                cx.emit_lint(
                    INVALID_DOC_ATTRIBUTES,
                    DocInlineOnlyUse { attr_span: span, item_span },
                    span,
                );
            }
        }
    }

    fn parse_cfg(&mut self, cx: &mut AcceptContext<'_, '_>, args: &ArgParser) {
        // This function replaces cases like `cfg(all())` with `true`.
        fn simplify_cfg(cfg_entry: &mut CfgEntry) {
            match cfg_entry {
                CfgEntry::All(cfgs, span) if cfgs.is_empty() => {
                    *cfg_entry = CfgEntry::Bool(true, *span)
                }
                CfgEntry::Any(cfgs, span) if cfgs.is_empty() => {
                    *cfg_entry = CfgEntry::Bool(false, *span)
                }
                CfgEntry::Not(cfg, _) => simplify_cfg(cfg),
                _ => {}
            }
        }
        if let Some(mut cfg_entry) = super::cfg::parse_cfg(cx, args) {
            simplify_cfg(&mut cfg_entry);
            self.attribute.cfg.push(cfg_entry);
        }
    }

    // Parses the `doc(auto_cfg(hide/show(..., values())))` attribute.
    fn parse_auto_cfg_values(
        &self,
        cx: &mut AcceptContext<'_, '_>,
        list: &MetaItemListParser,
        values: &mut Option<DocCfgHideShow>,
    ) {
        let mut cfg_values = DocCfgHideShow::new();

        let mut values_set = FxHashSet::default();
        for item in list.mixed() {
            match item {
                // If it's a string literal, all good.
                MetaItemOrLitParser::Lit(MetaItemLit {
                    kind: LitKind::Str(symbol, _),
                    span,
                    ..
                }) => match &mut cfg_values {
                    DocCfgHideShow::Any(any_span) => {
                        cx.emit_lint(
                            INVALID_DOC_ATTRIBUTES,
                            DocAutoCfgHideShowValuesMix { value_span: *span },
                            *any_span,
                        );
                    }
                    DocCfgHideShow::List(symbols) => {
                        if values_set.insert(symbol) {
                            symbols.push(DocCfgHideShowValue::new(*symbol, *span));
                        }
                    }
                },
                // If it's any other kind of literal, then it's wrong and we emit a lint.
                MetaItemOrLitParser::Lit(lit) => cx.emit_lint(
                    INVALID_DOC_ATTRIBUTES,
                    DocAutoCfgHideShowUnexpectedItem { attr_name: lit.symbol },
                    lit.span,
                ),
                // If it's a list, then only `any()` and `none()` are allowed and they must not
                // contain any item.
                MetaItemOrLitParser::MetaItemParser(sub_item) => {
                    let Some(ident) = sub_item.ident() else {
                        cx.adcx().expected_identifier(sub_item.path().span());
                        continue;
                    };
                    if [sym::any, sym::none].contains(&ident.name)
                        && let ArgParser::List(list) = sub_item.args()
                        && list.mixed().count() == 0
                    {
                        if ident.name == sym::any {
                            if let DocCfgHideShow::List(values) = &cfg_values
                                && let Some(value) = values.first()
                            {
                                cx.emit_lint(
                                    INVALID_DOC_ATTRIBUTES,
                                    DocAutoCfgHideShowValuesMix { value_span: value.span },
                                    sub_item.span(),
                                );
                            } else {
                                cfg_values.merge_with(&DocCfgHideShow::Any(sub_item.span()));
                            }
                        } else {
                            cfg_values.push_none(sub_item.span());
                        }
                    } else {
                        cx.emit_lint(
                            INVALID_DOC_ATTRIBUTES,
                            DocAutoCfgHideShowUnexpectedItem { attr_name: ident.name },
                            sub_item.span(),
                        );
                    }
                }
            }
        }
        *values = Some(cfg_values);
    }

    fn parse_auto_cfg(
        &mut self,
        cx: &mut AcceptContext<'_, '_>,
        path: &OwnedPathParser,
        args: &ArgParser,
    ) {
        match args {
            ArgParser::NoArgs => {
                self.attribute.auto_cfg_change.push((true, path.span()));
            }
            ArgParser::List(list) => {
                'main: for meta in list.mixed() {
                    let MetaItemOrLitParser::MetaItemParser(item) = meta else {
                        cx.emit_lint(
                            INVALID_DOC_ATTRIBUTES,
                            DocAutoCfgExpectsHideOrShow,
                            meta.span(),
                        );
                        continue;
                    };
                    // Only `hide` and `show` are allowed in `auto_cfg` if it's a list, and both
                    // must be a list.
                    let (kind, attr_name) = match item.path().word_sym() {
                        Some(sym::hide) => (HideOrShow::Hide, sym::hide),
                        Some(sym::show) => (HideOrShow::Show, sym::show),
                        _ => {
                            cx.emit_lint(
                                INVALID_DOC_ATTRIBUTES,
                                DocAutoCfgExpectsHideOrShow,
                                item.span(),
                            );
                            continue;
                        }
                    };
                    let ArgParser::List(list) = item.args() else {
                        cx.emit_lint(
                            INVALID_DOC_ATTRIBUTES,
                            DocAutoCfgHideShowExpectsList { attr_name },
                            item.span(),
                        );
                        continue;
                    };

                    let mut cfg_hide_show = CfgHideShow { kind, values: FxIndexMap::default() };

                    let mut cfg_names = FxHashSet::default();
                    let mut values = None;
                    for item in list.mixed() {
                        let MetaItemOrLitParser::MetaItemParser(sub_item) = item else {
                            cx.emit_lint(
                                INVALID_DOC_ATTRIBUTES,
                                DocAutoCfgHideShowUnexpectedItem { attr_name },
                                item.span(),
                            );
                            continue 'main;
                        };
                        match sub_item.args() {
                            ArgParser::NoArgs if values.is_none() => {
                                let Some(name) = sub_item.path().word_sym() else {
                                    cx.adcx().expected_identifier(sub_item.path().span());
                                    continue 'main;
                                };
                                cfg_names.insert(name);
                            }
                            // The only accepted list is `values()`.
                            ArgParser::List(list) if values.is_none() => {
                                let Some(sym::values) = sub_item.path().word_sym() else {
                                    cx.adcx().expected_identifier(sub_item.path().span());
                                    continue 'main;
                                };
                                if cfg_names.is_empty() {
                                    cx.emit_lint(
                                        INVALID_DOC_ATTRIBUTES,
                                        DocAutoCfgHideShowNoIdentBeforeValues,
                                        sub_item.span(),
                                    );
                                    continue 'main;
                                }
                                self.parse_auto_cfg_values(cx, list, &mut values);
                            }
                            // No `name = value` is allowed.
                            ArgParser::NameValue(_) => {
                                cx.emit_lint(
                                    INVALID_DOC_ATTRIBUTES,
                                    DocAutoCfgHideShowUnexpectedItem { attr_name },
                                    sub_item.span(),
                                );
                            }
                            // If `values()` was already used, no item should come after it.
                            _ => {
                                cx.emit_lint(
                                    INVALID_DOC_ATTRIBUTES,
                                    DocAutoCfgHideShowUnexpectedItemAfterValues,
                                    sub_item.span(),
                                );
                            }
                        }
                    }

                    let values = values.unwrap_or(DocCfgHideShow::new_with_only_key(item.span()));
                    #[allow(rustc::potential_query_instability)]
                    for cfg_name in &cfg_names {
                        match cfg_hide_show.values.entry(*cfg_name) {
                            IndexEntry::Vacant(v) => {
                                v.insert(values.clone());
                            }
                            IndexEntry::Occupied(mut o) => {
                                o.get_mut().merge_with(&values);
                            }
                        }
                    }
                    self.attribute.auto_cfg.push((cfg_hide_show, path.span()));
                }
            }
            ArgParser::NameValue(nv) => {
                let MetaItemLit { kind: LitKind::Bool(bool_value), span, .. } = nv.value_as_lit()
                else {
                    cx.emit_lint(INVALID_DOC_ATTRIBUTES, DocAutoCfgWrongLiteral, nv.value_span);
                    return;
                };
                self.attribute.auto_cfg_change.push((*bool_value, *span));
            }
        }
    }

    fn parse_single_doc_attr_item(&mut self, cx: &mut AcceptContext<'_, '_>, mip: &MetaItemParser) {
        let path = mip.path();
        let args = mip.args();

        macro_rules! no_args {
            ($ident: ident) => {{
                if let Err(span) = args.as_no_args() {
                    expected_no_args(cx, span);
                    return;
                }

                // FIXME: It's errorring when the attribute is passed multiple times on the command
                // line.
                // The right fix for this would be to only check this rule if the attribute is
                // not set on the command line but directly in the code.
                // if self.attribute.$ident.is_some() {
                //     cx.duplicate_key(path.span(), path.word_sym().unwrap());
                //     return;
                // }

                self.attribute.$ident = Some(path.span());
            }};
        }
        macro_rules! no_args_and_not_crate_level {
            ($ident: ident) => {{
                if let Err(span) = args.as_no_args() {
                    expected_no_args(cx, span);
                    return;
                }
                let span = path.span();
                if !check_attr_not_crate_level(cx, span, sym::$ident) {
                    return;
                }
                self.attribute.$ident = Some(span);
            }};
        }
        macro_rules! no_args_and_crate_level {
            ($ident: ident) => {{
                if let Err(span) = args.as_no_args() {
                    expected_no_args(cx, span);
                    return;
                }
                let span = path.span();
                cx.check_target(concat!("(", stringify!($ident), ")"), &CRATE_DOC_TARGETS);
                self.attribute.$ident = Some(span);
            }};
        }
        macro_rules! string_arg_and_crate_level {
            ($ident: ident) => {{
                let Some(nv) = args.as_name_value() else {
                    expected_name_value(cx, args.span().unwrap_or(path.span()), path.word_sym());
                    return;
                };

                let Some(s) = nv.value_as_str() else {
                    expected_string_literal(cx, nv.value_span, Some(nv.value_as_lit()));
                    return;
                };

                cx.check_target(s.as_str(), &CRATE_DOC_TARGETS);

                // FIXME: It's errorring when the attribute is passed multiple times on the command
                // line.
                // The right fix for this would be to only check this rule if the attribute is
                // not set on the command line but directly in the code.
                // if self.attribute.$ident.is_some() {
                //     cx.duplicate_key(path.span(), path.word_sym().unwrap());
                //     return;
                // }

                self.attribute.$ident = Some((s, path.span()));
            }};
        }
        macro_rules! gated {
            ($feature:ident $(,$notes:expr)*) => {
                let stability = $crate::unstable!($feature $(, $notes)*);
                cx.shared.cx.check_attribute_stability(&cx.attr_path, path.span(), stability);
            };
        }

        match path.word_sym() {
            Some(sym::alias) => self.parse_alias(cx, path, args),
            Some(sym::hidden) => no_args!(hidden),
            Some(sym::html_favicon_url) => string_arg_and_crate_level!(html_favicon_url),
            Some(sym::html_logo_url) => string_arg_and_crate_level!(html_logo_url),
            Some(sym::html_no_source) => no_args_and_crate_level!(html_no_source),
            Some(sym::html_playground_url) => string_arg_and_crate_level!(html_playground_url),
            Some(sym::html_root_url) => string_arg_and_crate_level!(html_root_url),
            Some(sym::issue_tracker_base_url) => {
                string_arg_and_crate_level!(issue_tracker_base_url)
            }
            Some(sym::inline) => self.parse_inline(cx, path, args, DocInline::Inline),
            Some(sym::no_inline) => self.parse_inline(cx, path, args, DocInline::NoInline),
            Some(sym::masked) => {
                gated!(doc_masked);
                no_args!(masked);
                check_doc_masked(cx, path.span());
            }
            Some(sym::cfg) => {
                gated!(doc_cfg);
                self.parse_cfg(cx, args)
            }
            Some(sym::notable_trait) => {
                gated!(doc_notable_trait);
                parse_notable_trait(
                    cx,
                    path,
                    args,
                    &mut self.attribute.notable_trait,
                    sym::notable_trait,
                )
            }
            Some(sym::keyword) => {
                gated!(rustdoc_internals);
                parse_keyword_and_attribute(
                    cx,
                    path,
                    args,
                    &mut self.attribute.keyword,
                    sym::keyword,
                )
            }
            Some(sym::attribute) => {
                gated!(rustdoc_internals);
                parse_keyword_and_attribute(
                    cx,
                    path,
                    args,
                    &mut self.attribute.attribute,
                    sym::attribute,
                )
            }
            Some(sym::fake_variadic) => {
                gated!(rustdoc_internals);
                no_args_and_not_crate_level!(fake_variadic);
                check_fake_variadic(cx, path.span());
            }
            Some(sym::search_unbox) => {
                gated!(rustdoc_internals);
                no_args_and_not_crate_level!(search_unbox)
            }
            Some(sym::rust_logo) => {
                gated!(
                    rustdoc_internals,
                    "the `#[doc(rust_logo)]` attribute is used for Rust branding"
                );

                no_args!(rust_logo);
                cx.check_target("", &AllowedTargets::AllowList(&[Allow(Target::Crate)]));
            }
            Some(sym::auto_cfg) => {
                gated!(doc_cfg);
                self.parse_auto_cfg(cx, path, args)
            }
            Some(sym::test) => {
                let Some(list) = args.as_list() else {
                    cx.emit_lint(
                        INVALID_DOC_ATTRIBUTES,
                        DocTestTakesList,
                        args.span().unwrap_or(path.span()),
                    );
                    return;
                };

                for i in list.mixed() {
                    match i {
                        MetaItemOrLitParser::MetaItemParser(mip) => {
                            self.parse_single_test_doc_attr_item(cx, mip);
                        }
                        MetaItemOrLitParser::Lit(lit) => {
                            // FIXME: remove this method once merged and uncomment the line
                            // below instead.
                            // cx.unexpected_literal(lit.span);
                            cx.emit_lint(INVALID_DOC_ATTRIBUTES, MalformedDoc, lit.span);
                        }
                    }
                }
            }
            Some(sym::spotlight) => {
                let span = path.span();
                cx.emit_lint(INVALID_DOC_ATTRIBUTES, DocUnknownSpotlight { sugg_span: span }, span);
            }
            Some(sym::include) if let Some(nv) = args.as_name_value() => {
                let inner = match cx.attr_style {
                    AttrStyle::Outer => "",
                    AttrStyle::Inner => "!",
                };
                let value = nv.value_as_lit().symbol;
                let span = path.span();
                cx.emit_lint(
                    INVALID_DOC_ATTRIBUTES,
                    DocUnknownInclude { inner, value, sugg: (span, Applicability::MaybeIncorrect) },
                    span,
                );
            }
            Some(name @ (sym::passes | sym::no_default_passes)) => {
                let span = path.span();
                cx.emit_lint(
                    INVALID_DOC_ATTRIBUTES,
                    DocUnknownPasses { name, note_span: span },
                    span,
                );
            }
            Some(sym::plugins) => {
                let span = path.span();
                cx.emit_lint(INVALID_DOC_ATTRIBUTES, DocUnknownPlugins { label_span: span }, span);
            }
            Some(name) => {
                cx.emit_lint(INVALID_DOC_ATTRIBUTES, DocUnknownAny { name }, path.span());
            }
            None => {
                let full_name =
                    path.segments().map(|s| s.as_str()).intersperse("::").collect::<String>();
                let name = Symbol::intern(&full_name);
                cx.emit_lint(INVALID_DOC_ATTRIBUTES, DocUnknownAny { name }, path.span());
            }
        }
    }

    fn accept_single_doc_attr(&mut self, cx: &mut AcceptContext<'_, '_>, args: &ArgParser) {
        match args {
            ArgParser::List(items) if !items.is_empty() => {
                for i in items.mixed() {
                    match i {
                        MetaItemOrLitParser::MetaItemParser(mip) => {
                            if self.nb_doc_attrs == 0 {
                                self.attribute.first_span = cx.attr_span;
                            }
                            self.nb_doc_attrs += 1;
                            self.parse_single_doc_attr_item(cx, mip);
                        }
                        MetaItemOrLitParser::Lit(lit) => {
                            expected_name_value(cx, lit.span, None);
                        }
                    }
                }
            }
            ArgParser::NameValue(nv) => {
                if nv.value_as_str().is_none() {
                    expected_string_literal(cx, nv.value_span, Some(nv.value_as_lit()));
                } else {
                    unreachable!(
                        "Should have been handled at the same time as sugar-syntaxed doc comments"
                    );
                }
            }
            _ => {
                let suggestions = cx.adcx().suggestions();
                let span = cx.inner_span;
                cx.emit_lint(
                    INVALID_DOC_ATTRIBUTES,
                    IllFormedAttributeInput::new(&suggestions, None, None),
                    span,
                );
            }
        }
    }
}

impl AttributeParser for DocParser {
    const ATTRIBUTES: AcceptMapping<Self> = &[(
        &[sym::doc],
        template!(
            List: &[
                "alias",
                "hidden",
                "html_favicon_url",
                "html_logo_url",
                "html_no_source",
                "html_playground_url",
                "html_root_url",
                "issue_tracker_base_url",
                "inline",
                "no_inline",
                "masked",
                "cfg",
                "notable_trait",
                "auto_cfg",
                "test",
            ],
            NameValueStr: "doc comment"
        ),
        AttributeStability::Stable, // Some parts of the attribute are unstable, manually checked in parser
        |this, cx, args| {
            this.accept_single_doc_attr(cx, args);
        },
    )];
    const ALLOWED_TARGETS: AllowedTargets<'_> = DOC_TARGETS;

    fn finalize(self, _cx: &mut FinalizeContext<'_, '_>) -> Option<AttributeKind> {
        if self.nb_doc_attrs != 0 {
            Some(AttributeKind::Doc(Box::new(self.attribute)))
        } else {
            None
        }
    }
}

const CRATE_DOC_TARGETS: AllowedTargets<'static> = {
    AllowedTargets::AllowList(&[
        // tidy-alphabetical-start
        Allow(Target::Crate),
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
        Warn(Target::ForeignTy),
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
        Warn(Target::Mod),
        Warn(Target::PatField),
        Warn(Target::Statement),
        Warn(Target::Static),
        Warn(Target::Struct),
        Warn(Target::Trait),
        Warn(Target::TraitAlias),
        Warn(Target::TyAlias),
        Warn(Target::TypeParam),
        Warn(Target::Union),
        Warn(Target::Use),
        Warn(Target::Variant),
        Warn(Target::While),
        // tidy-alphabetical-end
    ])
};
