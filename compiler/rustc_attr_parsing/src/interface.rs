//! API for other crates to parse attributes themselves.
use std::convert::identity;
#[cfg(debug_assertions)]
use std::sync::atomic::{AtomicBool, Ordering};

use rustc_ast::token::DocFragmentKind;
use rustc_ast::{self as ast, AttrStyle, CRATE_NODE_ID, NodeId, Safety};
use rustc_attr_ir::target::{AstTarget, Target};
use rustc_attr_ir::{
    AttrArgs, AttrErrorGuaranteed, AttrItem, AttrPath, Attribute, AttributeKind, HashIgnoredAttrId,
};
use rustc_data_structures::sync::{DynSend, DynSync};
use rustc_errors::{Diag, DiagCtxtHandle, Diagnostic, Level, MultiSpan};
use rustc_feature::{BUILTIN_ATTRIBUTE_SET, Features};
use rustc_lint_defs::Reflectiveness::NonReflective;
use rustc_lint_defs::{LintId, RegisteredTools, ToolOptions};
use rustc_session::Session;
use rustc_span::{DUMMY_SP, Ident, Span, Symbol, sym};

use crate::attributes::AttributeSafety;
use crate::attributes::doc_comment::target_check_doc_comment;
use crate::context::{
    ATTRIBUTE_PARSERS, AcceptContext, FinalizeCheckContext, FinalizeCheckFn, FinalizeContext,
    FinalizeFn, FinalizeOutput, SharedContext,
};
use crate::diagnostics::ParsedDescription;
use crate::generated::GeneratedAttrState;
use crate::parser::{AllowExprMetavar, ArgParser, PathParser, RefPathParser};
use crate::synthetic::SyntheticAttrState;
use crate::validate_attr::parse_meta;
use crate::{AttributeTemplate, ShouldEmit, diagnostics};

pub struct EmitAttribute(
    pub  Box<
        dyn for<'a> FnOnce(DiagCtxtHandle<'a>, Level, &Session) -> Diag<'a>
            + DynSend
            + DynSync
            + 'static,
    >,
);

/// Context created once, for example as part of the ast lowering
/// context, through which all attributes can be lowered.
pub struct AttributeParser<'sess> {
    pub(crate) attr_tools: Option<&'sess RegisteredTools>,
    pub(crate) lint_tools: Option<&'sess RegisteredTools>,
    pub(crate) features: Option<&'sess Features>,
    pub(crate) sess: &'sess Session,
    pub(crate) should_emit: ShouldEmit,

    /// *Only* parse attributes that passes this filter.
    ///
    /// Used in cases where we want the lowering infrastructure for parse just limited attributes.
    pub(crate) parse_filter: Option<&'sess dyn Fn(&ast::Attribute) -> bool>,
}

impl<'sess> AttributeParser<'sess> {
    /// This method allows you to parse attributes *before* you have access to features or tools.
    /// One example where this is necessary, is to parse `feature` attributes themselves for
    /// example.
    ///
    /// Try to use this as little as possible. Attributes *should* be lowered during
    /// `rustc_ast_lowering`. Some attributes require access to features to parse, which would
    /// crash if you tried to do so through [`parse_limited`](Self::parse_limited).
    ///
    /// To make sure use is limited, supply a filter. Only attributes that passes the filter are
    /// picked out of the list of instructions and parsed. Those are returned.
    ///
    /// No diagnostics will be emitted when parsing limited. Lints are not emitted at all, while
    /// errors will be emitted as a delayed bugs. in other words, we *expect* attributes parsed
    /// with `parse_limited` to be reparsed later during ast lowering where we *do* emit the errors
    ///
    /// Due to this function not taking in `RegisteredTools`, *do not* use this for parsing any lint attributes
    #[inline]
    pub fn parse_limited(
        sess: &'sess Session,
        attrs: &[ast::Attribute],
        parse_filter: &dyn Fn(&ast::Attribute) -> bool,
    ) -> Option<Attribute> {
        Self::parse_limited_should_emit(
            sess,
            attrs,
            parse_filter,
            // Because we're not emitting warnings/errors, the target should not matter
            DUMMY_SP,
            None,
            ShouldEmit::Nothing { no_bug: None },
        )
    }

    /// This does the same as `parse_limited`, except that it takes a fixed symbol instead of a
    /// filter.
    #[inline]
    pub fn parse_limited_sym(
        sess: &'sess Session,
        attrs: &[ast::Attribute],
        sym: &'static [Symbol],
    ) -> Option<Attribute> {
        Self::parse_limited(sess, attrs, &|attr| attr.path_matches(sym))
    }

    /// This does the same as `parse_limited`, except it has a `should_emit` parameter which allows it to emit errors.
    /// Usually you want `parse_limited`, which emits no errors.
    ///
    /// Due to this function not taking in `RegisteredTools`, *do not* use this for parsing any lint attributes
    #[inline]
    pub fn parse_limited_should_emit(
        sess: &'sess Session,
        attrs: &[ast::Attribute],
        parse_filter: &dyn Fn(&ast::Attribute) -> bool,
        target_span: Span,
        features: Option<&'sess Features>,
        should_emit: ShouldEmit,
    ) -> Option<Attribute> {
        let mut parsed = Self::parse_limited_all(
            sess,
            attrs,
            Some(parse_filter),
            AstTarget::None(Target::Crate),
            target_span,
            CRATE_NODE_ID,
            features,
            should_emit,
            None,
            None,
        );
        assert!(parsed.len() <= 1);
        parsed.pop()
    }

    /// This does the same as `parse_limited_should_emit`, except that it takes a fixed symbol
    /// instead of a filter.
    #[inline]
    pub fn parse_limited_sym_should_emit(
        sess: &'sess Session,
        attrs: &[ast::Attribute],
        sym: &'static [Symbol],
        target_span: Span,
        features: Option<&'sess Features>,
        should_emit: ShouldEmit,
    ) -> Option<Attribute> {
        Self::parse_limited_should_emit(
            sess,
            attrs,
            &|attr| attr.path_matches(sym),
            target_span,
            features,
            should_emit,
        )
    }

    /// This method allows you to parse a list of attributes *before* `rustc_ast_lowering`.
    /// This can be used for attributes that would be removed before `rustc_ast_lowering`, such as attributes on macro calls.
    ///
    /// Try to use this as little as possible. Attributes *should* be lowered during
    /// `rustc_ast_lowering`.
    #[inline]
    pub fn parse_limited_all(
        sess: &'sess Session,
        attrs: &[ast::Attribute],
        parse_filter: Option<&dyn Fn(&ast::Attribute) -> bool>,
        ast_target: AstTarget<'_>,
        target_span: Span,
        target_node_id: NodeId,
        features: Option<&'sess Features>,
        should_emit: ShouldEmit,
        attr_tools: Option<&'sess RegisteredTools>,
        lint_tools: Option<&'sess RegisteredTools>,
    ) -> Vec<Attribute> {
        if attrs.len() == 0 {
            return vec![];
        }

        // Some attributes require access to features to parse.
        // Therefore, if `parse_filter` is None, then features *must* be provided.
        assert!(parse_filter.is_some() || features.is_some());

        let mut p =
            AttributeParser { features, attr_tools, lint_tools, parse_filter, sess, should_emit };
        p.parse_attribute_list(
            attrs,
            target_span,
            ast_target,
            std::convert::identity,
            |lint_id, span, kind| {
                sess.psess.dyn_buffer_lint_sess(lint_id.lint, span, target_node_id, kind.0)
            },
        )
    }

    /// This method parses a single attribute, using `parse_fn`.
    /// This is useful if you already know what exact attribute this is, and want to parse it.
    #[inline]
    pub fn parse_single<T>(
        sess: &'sess Session,
        attr: &ast::Attribute,
        target_span: Span,
        target_node_id: NodeId,
        ast_target: AstTarget<'_>,
        features: Option<&'sess Features>,
        emit_errors: ShouldEmit,
        parse_fn: fn(cx: &mut AcceptContext<'_, '_>, item: &ArgParser) -> Option<T>,
        template: &AttributeTemplate,
        allow_expr_metavar: AllowExprMetavar,
        expected_safety: AttributeSafety,
    ) -> Option<T> {
        let attr_item = attr.get_normal_item();
        let path = AttrPath::from_ast(&attr_item.path, identity);
        let args = ArgParser::from_attr_args(
            &attr_item.args,
            &path.segments,
            &sess.psess,
            emit_errors,
            allow_expr_metavar,
        )?;
        Self::parse_single_args(
            sess,
            attr.span,
            attr_item.span,
            attr.style,
            path,
            Some(attr_item.unsafety),
            expected_safety,
            ParsedDescription::Attribute,
            target_span,
            target_node_id,
            ast_target,
            features,
            emit_errors,
            &args,
            parse_fn,
            template,
        )
    }

    /// This method is equivalent to `parse_single`, but parses arguments using `parse_fn` using manually created `args`.
    /// This is useful when you want to parse other things than attributes using attribute parsers.
    #[inline]
    pub fn parse_single_args<T, I>(
        sess: &'sess Session,
        attr_span: Span,
        inner_span: Span,
        attr_style: AttrStyle,
        attr_path: AttrPath,
        attr_safety: Option<Safety>,
        expected_safety: AttributeSafety,
        parsed_description: ParsedDescription,
        target_span: Span,
        target_node_id: NodeId,
        ast_target: AstTarget<'_>,
        features: Option<&'sess Features>,
        should_emit: ShouldEmit,
        args: &I,
        parse_fn: fn(cx: &mut AcceptContext<'_, '_>, item: &I) -> T,
        template: &AttributeTemplate,
    ) -> T {
        let mut parser = Self {
            features,
            attr_tools: None,
            lint_tools: None,
            parse_filter: None,
            sess,
            should_emit,
        };
        let mut emit_lint = |lint_id: LintId, span: MultiSpan, kind: EmitAttribute| {
            sess.psess.dyn_buffer_lint_sess(lint_id.lint, span, target_node_id, kind.0)
        };
        if let Some(safety) = attr_safety {
            parser.check_attribute_safety(
                &attr_path,
                inner_span,
                safety,
                expected_safety,
                &mut emit_lint,
            );
        }
        let mut cx: AcceptContext<'_, 'sess> = AcceptContext {
            shared: SharedContext {
                cx: &mut parser,
                target_span,
                target: Target::from_ast_target(&ast_target),
                emit_lint: &mut emit_lint,
                #[cfg(debug_assertions)]
                has_lint_been_emitted: AtomicBool::new(false),
                ast_target,
            },
            attr_span,
            inner_span,
            attr_style,
            parsed_description,
            template,
            attr_safety: attr_safety.unwrap_or(Safety::Default),
            attr_path,
            #[cfg(debug_assertions)]
            has_target_been_checked: false,
            attr_id: None,
        };
        parse_fn(&mut cx, args)
    }
}

impl<'sess> AttributeParser<'sess> {
    pub fn new(
        sess: &'sess Session,
        features: &'sess Features,
        attr_tools: &'sess RegisteredTools,
        lint_tools: &'sess RegisteredTools,
        should_emit: ShouldEmit,
    ) -> Self {
        Self {
            features: Some(features),
            attr_tools: Some(attr_tools),
            lint_tools: Some(lint_tools),
            parse_filter: None,
            sess,
            should_emit,
        }
    }

    pub(crate) fn sess(&self) -> &'sess Session {
        self.sess
    }

    #[track_caller]
    pub(crate) fn features(&self) -> &'sess Features {
        self.features.expect("features not available at this point in the compiler")
    }

    pub(crate) fn features_option(&self) -> Option<&'sess Features> {
        self.features
    }

    pub(crate) fn dcx(&self) -> DiagCtxtHandle<'sess> {
        self.sess().dcx()
    }

    #[track_caller]
    pub(crate) fn emit_err(&self, diag: impl for<'x> Diagnostic<'x>) -> AttrErrorGuaranteed {
        self.should_emit.emit_err(self.sess.dcx().create_err(diag))
    }

    /// Parse a list of attributes.
    ///
    /// `target_span` is the span of the thing this list of attributes is applied to.
    pub fn parse_attribute_list(
        &mut self,
        attrs: &[ast::Attribute],
        target_span: Span,
        ast_target: AstTarget<'_>,
        lower_span: impl Copy + Fn(Span) -> Span,
        mut emit_lint: impl FnMut(LintId, MultiSpan, EmitAttribute),
    ) -> Vec<Attribute> {
        let mut attributes = Vec::new();
        let mut attr_paths: Vec<RefPathParser<'_>> = Vec::new();
        let mut synthetic_attr_state = SyntheticAttrState::default();
        let mut generated_attr_state = GeneratedAttrState::default();
        let mut has_target_checked_doc_comment = false;

        let mut finalizers: Vec<FinalizeFn> = Vec::with_capacity(attrs.len());

        for attr in attrs {
            // If we're only looking for a single attribute, skip all the ones we don't care about.
            if let Some(filter) = self.parse_filter {
                if !filter(attr) {
                    continue;
                }
            }

            let attr_span = lower_span(attr.span);
            match &attr.kind {
                ast::AttrKind::DocComment(comment_kind, symbol) => {
                    target_check_doc_comment(
                        &self,
                        attr,
                        &ast_target,
                        target_span,
                        &mut emit_lint,
                        &mut has_target_checked_doc_comment,
                    );
                    attributes.push(Attribute::Parsed(AttributeKind::DocComment {
                        style: attr.style,
                        kind: DocFragmentKind::Sugared(*comment_kind),
                        span: attr_span,
                        comment: *symbol,
                    }));
                }
                ast::AttrKind::Synthetic(synthetic) => {
                    synthetic_attr_state.accept_synthetic_attr(attr_span, lower_span, synthetic);
                }
                ast::AttrKind::Generated(generated) => {
                    generated_attr_state.accept_generated_attr(attr_span, generated)
                }
                ast::AttrKind::Normal(n) => {
                    attr_paths.push(PathParser(&n.item.path));
                    let attr_path = AttrPath::from_ast(&n.item.path, lower_span);
                    let parts: &[Symbol] = &attr_path.segments;
                    let inner_span = lower_span(n.item.span);

                    let accepter = ATTRIBUTE_PARSERS.accepters.get(parts);

                    self.check_attribute_safety(
                        &attr_path,
                        inner_span,
                        n.item.unsafety,
                        if let Some(accept) = accepter {
                            accept.safety
                        } else {
                            AttributeSafety::Normal
                        },
                        &mut emit_lint,
                    );

                    if let Some(accept) = accepter {
                        self.check_attribute_stability(&attr_path, attr_span, accept.stability);
                        if let [part] = parts {
                            debug_assert!(BUILTIN_ATTRIBUTE_SET.contains(part));
                        }

                        // The arguments are parsed from the AST, so their spans are lowered first, to
                        // be relative to the owner like the other spans of the HIR.
                        let lowered_args;
                        let item_args = if attr_span != attr.span {
                            lowered_args = lower_attr_args_spans(&n.item.args, lower_span);
                            &lowered_args
                        } else {
                            &n.item.args
                        };
                        let Some(args) = ArgParser::from_attr_args(
                            item_args,
                            parts,
                            &self.sess.psess,
                            self.should_emit,
                            AllowExprMetavar::No,
                        ) else {
                            continue;
                        };

                        // Special-case handling for `#[doc = "..."]`: if we go through with
                        // `DocParser`, the order of doc comments will be messed up because `///`
                        // doc comments are added into `attributes` whereas attributes parsed with
                        // `DocParser` are added into `parsed_attributes` which are then appended
                        // to `attributes`. So if you have:
                        //
                        // /// bla
                        // #[doc = "a"]
                        // /// blob
                        //
                        // You would get:
                        //
                        // bla
                        // blob
                        // a
                        if attr.has_name(sym::doc)
                            && let ArgParser::NameValue(nv) = &args
                            // If not a string key/value, it should emit an error, but to make
                            // things simpler, it's handled in `DocParser` because it's simpler to
                            // emit an error with `AcceptContext`.
                            && let Some(comment) = nv.value_as_str()
                        {
                            target_check_doc_comment(
                                &self,
                                attr,
                                &ast_target,
                                target_span,
                                &mut emit_lint,
                                &mut false, // always linted
                            );
                            attributes.push(Attribute::Parsed(AttributeKind::DocComment {
                                style: attr.style,
                                kind: DocFragmentKind::Raw(nv.value_span),
                                span: attr_span,
                                comment,
                            }));
                            continue;
                        }

                        let mut cx: AcceptContext<'_, 'sess> = AcceptContext {
                            shared: SharedContext {
                                cx: self,
                                target_span,
                                target: Target::from_ast_target(&ast_target),
                                emit_lint: &mut emit_lint,
                                #[cfg(debug_assertions)]
                                has_lint_been_emitted: AtomicBool::new(false),
                                ast_target,
                            },
                            attr_span,
                            inner_span,
                            attr_style: attr.style,
                            parsed_description: ParsedDescription::Attribute,
                            template: &accept.template,
                            attr_safety: n.item.unsafety,
                            attr_path,
                            #[cfg(debug_assertions)]
                            has_target_been_checked: false,
                            attr_id: Some(HashIgnoredAttrId { attr_id: attr.id }),
                        };

                        (accept.accept_fn)(&mut cx, &args);
                        finalizers.push(accept.finalizer);

                        Self::check_target(&accept.allowed_targets, "", &mut cx);
                        #[cfg(debug_assertions)]
                        if !cx.shared.has_lint_been_emitted.load(Ordering::Relaxed) {
                            cx.shared.cx.check_args_used(attr, &args)
                        }
                    } else if let [sym::diagnostic, _unknown, ..] = parts {
                        self.unknown_diagnostic_attr(&n.item.path.segments[1], &mut emit_lint);
                    } else if let [sym::lint, unknown, ..] = parts {
                        // Avoid cascading errors. If the `lint` tool has not been registered,
                        // we could be here in the `#[lint::attribute_macro] not found` case,
                        // which recovers with a `NonMacroAttr` res.
                        if let Some(tools) = self.attr_tools
                            && tools.iter().any(|(i, _)| i.name == sym::lint)
                        {
                            self.emit_err(diagnostics::UnknownLintHelper {
                                span: n.item.span,
                                unknown: *unknown,
                            });
                        } else {
                            self.dcx().span_delayed_bug(
                                n.item.span,
                                "encountered `lint` tool attribute but error not reported",
                            );
                        }
                    } else {
                        let attr = AttrItem {
                            path: attr_path,
                            args: self.lower_attr_args(&n.item.args, lower_span),
                            style: attr.style,
                            span: attr_span,
                        };

                        if !matches!(self.should_emit, ShouldEmit::Nothing { .. })
                            && Target::from_ast_target(&ast_target) == Target::Crate
                        {
                            self.check_invalid_crate_level_attr_item(&attr, inner_span);
                        }

                        let attr = match attr.path.segments.len() {
                            0 => unreachable!("no path for {attr:?}"),
                            1 => Attribute::DeriveHelper(Box::new(attr)),
                            _ => {
                                if let Some(tools) = self.attr_tools
                                    && let Some(opts) =
                                        tools.get(&Ident::with_dummy_span(attr.path.segments[0]))
                                {
                                    Attribute::Tool { item: Box::new(attr), opts: opts.clone() }
                                } else {
                                    Attribute::Tool {
                                        item: Box::new(attr),
                                        opts: ToolOptions { reflectiveness: NonReflective },
                                    }
                                }
                            }
                        };

                        attributes.push(attr);
                    };

                    if accepter.is_none()
                        && let rustc_ast::AttrArgs::Eq { .. } = n.item.args
                    {
                        // All key-value attributes are restricted to meta-item syntax.
                        match parse_meta(&self.sess.psess, &attr) {
                            Ok(_) => {}
                            Err(err) => {
                                err.emit();
                            }
                        }
                    }
                }
            }
        }

        synthetic_attr_state.finalize_synthetic_attrs(&mut attributes);
        generated_attr_state.finalize_generated_attrs(&mut attributes);

        // First, run all finalizers to produce the parsed attributes. Cross-attribute
        // checks that need to inspect the fully parsed attributes are deferred until all
        // finalizers have run (see below), since the parsed attributes are not yet all
        // available here.
        let mut deferred_checks: Vec<(FinalizeCheckFn, Span)> = Vec::new();
        for f in &finalizers {
            let FinalizeOutput { attr, deferred_check } = f(&mut FinalizeContext {
                shared: SharedContext {
                    cx: self,
                    target_span,
                    target: Target::from_ast_target(&ast_target),
                    ast_target,
                    emit_lint: &mut emit_lint,
                    #[cfg(debug_assertions)]
                    has_lint_been_emitted: AtomicBool::new(false),
                },
                all_attrs: &attr_paths,
            });
            if let Some(attr) = attr {
                attributes.push(Attribute::Parsed(attr));
            }
            if let Some(deferred_check) = deferred_check {
                deferred_checks.push(deferred_check);
            }
        }

        // Now that all attributes have been parsed, run the deferred checks. These can
        // inspect the fully parsed attributes via `FinalizeCheckContext::parsed_attrs`.
        if !matches!(self.should_emit, ShouldEmit::Nothing { .. }) {
            for (check, attr_span) in deferred_checks {
                check(
                    &mut FinalizeCheckContext {
                        shared: SharedContext {
                            cx: self,
                            target_span,
                            target: Target::from_ast_target(&ast_target),
                            ast_target,
                            emit_lint: &mut emit_lint,
                            #[cfg(debug_assertions)]
                            has_lint_been_emitted: AtomicBool::new(false),
                        },
                        all_attrs: &attr_paths,
                        parsed_attrs: &attributes,
                    },
                    attr_span,
                );
            }
        }

        if !matches!(self.should_emit, ShouldEmit::Nothing { .. })
            && Target::from_ast_target(&ast_target) == Target::WherePredicate
        {
            self.check_invalid_where_predicate_attrs(attributes.iter());
        }

        attributes
    }

    #[cfg(debug_assertions)]
    /// Checks whether all `ArgParser`s were observed by an attribute parser at least once
    /// This check exists because otherwise it is too easy to accidentally ignore the arguments of an attribute
    fn check_args_used(&self, attr: &ast::Attribute, args: &ArgParser) {
        if let ArgParser::List(items) = args {
            for item in items.mixed() {
                if let crate::parser::MetaItemOrLitParser::MetaItemParser(item) = item {
                    if !item.are_args_checked() {
                        let mut diag = self.dcx().struct_span_err(
                            item.span(),
                            "attribute args were not properly checked",
                        );
                        diag.downgrade_to_delayed_bug();
                        self.should_emit.emit_err(diag);
                        return;
                    }
                    self.check_args_used(attr, item.args());
                }
            }
        }
    }

    /// Returns whether there is a parser for an attribute with this name
    pub fn is_parsed_attribute(path: &[Symbol]) -> bool {
        /// The list of attributes that are parsed attributes,
        /// even though they don't have a parser in `Late::parsers()`
        const SPECIAL_ATTRIBUTES: &[&[Symbol]] = &[
            // Cfg attrs are removed after being converted into synthetic attrs and don't need to
            // be in the parser list.
            &[sym::cfg],
            &[sym::cfg_attr],
        ];

        ATTRIBUTE_PARSERS.accepters.contains_key(path) || SPECIAL_ATTRIBUTES.contains(&path)
    }

    fn lower_attr_args(&self, args: &ast::AttrArgs, lower_span: impl Fn(Span) -> Span) -> AttrArgs {
        match args {
            ast::AttrArgs::Empty => AttrArgs::Empty,
            ast::AttrArgs::Delimited(args) => AttrArgs::Delimited(args.clone()),
            // This is an inert key-value attribute - it will never be visible to macros
            // after it gets lowered to HIR. Therefore, we can extract literals to handle
            // nonterminals in `#[doc]` (e.g. `#[doc = $e]`).
            ast::AttrArgs::Eq { eq_span, expr } => {
                // We perform error handling elsewhere, not here, so we only delay bugs.

                if let Err(diag) =
                    crate::validate_attr::check_attrs_on_rhs_expr(&self.sess.psess, expr)
                {
                    diag.delay_as_bug();
                }

                let lit = if let ast::ExprKind::Lit(token_lit) = expr.kind
                    && let Ok(lit) =
                        ast::MetaItemLit::from_token_lit(token_lit, lower_span(expr.span))
                {
                    lit
                } else {
                    let span = args.span().unwrap_or(DUMMY_SP);
                    let guar =
                        self.dcx().span_delayed_bug(span, "non-literal expr in key-value attr");
                    ast::MetaItemLit {
                        symbol: sym::dummy,
                        suffix: None,
                        kind: ast::LitKind::Err(guar),
                        span: DUMMY_SP,
                    }
                };
                AttrArgs::Eq { eq_span: lower_span(*eq_span), expr: lit }
            }
        }
    }
}

/// `args` with all spans passed through `lower_span`.
fn lower_attr_args_spans(
    args: &ast::AttrArgs,
    lower_span: impl Copy + Fn(Span) -> Span,
) -> ast::AttrArgs {
    use rustc_ast::token::{Token, TokenKind};
    use rustc_ast::tokenstream::{DelimSpan, TokenStream, TokenTree};
    fn lower_stream(stream: &TokenStream, lower_span: impl Copy + Fn(Span) -> Span) -> TokenStream {
        TokenStream::new(
            stream
                .iter()
                .map(|tree| match tree {
                    TokenTree::Token(token, spacing) => {
                        let kind = match token.kind {
                            TokenKind::NtIdent(ident, raw) => TokenKind::NtIdent(
                                Ident::new(ident.name, lower_span(ident.span)),
                                raw,
                            ),
                            TokenKind::NtLifetime(ident, raw) => TokenKind::NtLifetime(
                                Ident::new(ident.name, lower_span(ident.span)),
                                raw,
                            ),
                            ref kind => kind.clone(),
                        };
                        TokenTree::Token(Token::new(kind, lower_span(token.span)), *spacing)
                    }
                    TokenTree::Delimited(dspan, spacing, delim, inner) => TokenTree::Delimited(
                        DelimSpan::from_pair(lower_span(dspan.open), lower_span(dspan.close)),
                        *spacing,
                        *delim,
                        lower_stream(inner, lower_span),
                    ),
                })
                .collect(),
        )
    }
    match args {
        ast::AttrArgs::Empty => ast::AttrArgs::Empty,
        ast::AttrArgs::Delimited(d) => ast::AttrArgs::Delimited(ast::DelimArgs {
            dspan: DelimSpan::from_pair(lower_span(d.dspan.open), lower_span(d.dspan.close)),
            delim: d.delim,
            tokens: lower_stream(&d.tokens, lower_span),
        }),
        ast::AttrArgs::Eq { eq_span, expr } => {
            let mut expr = expr.clone();
            expr.span = lower_span(expr.span);
            ast::AttrArgs::Eq { eq_span: lower_span(*eq_span), expr }
        }
    }
}
