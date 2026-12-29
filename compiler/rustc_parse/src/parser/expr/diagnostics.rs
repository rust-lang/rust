use std::mem;

use rustc_ast::parser::AssocOp;
use rustc_ast::{BinOpKind, Block, Expr, ExprKind, Path, QSelf, StmtKind, UnOp, token};
use rustc_ast_pretty::pprust;
use rustc_errors::{Applicability, Diag, PResult};
use rustc_span::{ErrorGuaranteed, Ident, ParentlessSpan, Span, Spanned, respan, sym};

use crate::parser::{AttrWrapper, Parser, Restrictions, SeqSep, token_descr};
use crate::{diagnostics, exp};

impl<'a> Parser<'a> {
    /// Recover from numeric literals with leading plus as found in many C-style languages.
    pub(super) fn recover_from_leading_plus_on_expr_lit(
        &mut self,
        lo: Span,
    ) -> PResult<'a, Box<Expr>> {
        let mut err = diagnostics::LeadingPlusNotSupported {
            span: lo,
            remove_plus: None,
            add_parentheses: None,
        };
        // A block on the LHS might have been intended to be an expression instead.
        if let Some((sp, op)) = self
            .psess
            .complete_stmt_exprs_before_bin_op_lookalike
            .borrow()
            .get(&ParentlessSpan::new(lo))
        {
            err.add_parentheses =
                Some(diagnostics::ExprParenthesesNeeded::surrounding(*sp, op.article(), op.name()));
        } else {
            err.remove_plus = Some(lo);
        }

        self.bump(); // `+`
        let _ = self.parse_expr_prefix_common(lo).map(|(_, expr)| expr).map_err(|err| err.emit());
        Err(self.dcx().create_err(err))
    }

    pub(super) fn is_mistaken_alpha_logic_un_op(&self) -> bool {
        self.may_recover()
            && self.token.is_ident_named(sym::not)
            && self.look_ahead(1, |t: &token::Token| match t.uninterpolate().kind {
                // These tokens can start an expression after `!`, but
                // can't continue an expression after an ident
                token::Ident(name, kind) => token::ident_can_begin_expr(name, t.span, kind),
                token::Literal(..) | token::Pound => true,
                _ => t.is_metavar_expr(),
            })
    }

    /// Recover from alphabetic logic operator `not` as found in e.g., Python.
    pub(super) fn recover_from_alpha_logic_un_op(
        &mut self,
        lo: Span,
    ) -> PResult<'a, (Span, ExprKind)> {
        let negated_token = self.look_ahead(1, |t| *t);

        let sub_diag = if negated_token.is_numeric_lit() {
            diagnostics::NotAsNegationOperatorSub::SuggestNotBitwise
        } else if negated_token.is_bool_lit() {
            diagnostics::NotAsNegationOperatorSub::SuggestNotLogical
        } else {
            diagnostics::NotAsNegationOperatorSub::SuggestNotDefault
        };

        self.dcx().emit_err(diagnostics::NotAsNegationOperator {
            negated: negated_token.span,
            negated_desc: token_descr(&negated_token),
            // Span the `not` plus trailing whitespace to avoid
            // trailing whitespace after the `!` in our suggestion
            sub: sub_diag(
                self.psess.source_map().span_until_non_whitespace(lo.to(negated_token.span)),
            ),
        });

        self.parse_expr_unary(lo, UnOp::Not)
    }

    /// Recover from bitwise negation operator `~` as found in many C-style languages.
    pub(super) fn recover_from_tilde_bitwise_neg_op(
        &mut self,
        lo: Span,
    ) -> PResult<'a, (Span, ExprKind)> {
        self.dcx().emit_err(diagnostics::TildeAsUnaryOperator(lo));
        self.parse_expr_unary(lo, UnOp::Not)
    }

    /// Recover from arrow operators as found in C like `ptr->field`.
    pub(super) fn recover_from_c_arrow_op(
        &mut self,
        lo: Span,
        base: &mut Box<Expr>,
    ) -> Option<PResult<'a, Box<Expr>>> {
        if self.may_recover() && self.eat_noexpect(&token::RArrow) {
            let guar =
                self.dcx().emit_err(diagnostics::ExprRArrowCall { span: self.prev_token.span });
            let base = mem::replace(base, self.mk_expr_err(base.span, guar));
            return Some(self.parse_dot_suffix_expr(lo, base));
        }
        None
    }

    /// Recover from a binary operator after complete statement expression as in `{ 4 } / 2`.
    pub(super) fn recover_from_bin_op_after_complete_stmt_expr(&self, lhs: &Expr) -> bool {
        use BinOpKind::*;

        // Starting point: We've just parsed a *complete* stmt expr (e.g., a block like `{ 4 }`).

        let Some(op) = AssocOp::from_token(&self.token) else { return false };

        // We've now encountered a token that could(!) be interpreted as a binary operator. This
        // could mean that the user intended to write a binary operation where the left operand is
        // block-like. In that case they would need to parenthesize the LHS or the entire operation
        // (e.g., `{ 4 } / 2` -> `({ 4 }) / 2` or `({ 4 } / 2)`).

        if op_can_continue_stmt_expr_unambiguously(op) {
            // We know that the token (e.g., `/`) can't possibly begin a new statement or pattern.
            // Instead of letting the stmt/pat parser emit a generic & rather confusing diagnostic,
            // let's emit a more targeted one, and continue parsing the expression.

            let (an, op) = match op {
                AssocOp::Binary(op) => (op.article(), op.name()),
                AssocOp::Assign | AssocOp::AssignOp(_) => ("an", "assignment"),
                AssocOp::Cast => ("a", "cast"),
                AssocOp::Range(_) => ("a", "range"),
            };
            self.dcx().emit_err(diagnostics::FoundExprWouldBeStmt {
                span: self.token.span,
                token: pprust::token_to_string(&self.token),
                suggestion: diagnostics::ExprParenthesesNeeded::surrounding(lhs.span, an, op),
            });
            return true;
        }

        // The token can begin a new statement or pattern; this means we're on the happy path!
        // Still, the user might've meant to write a bin op here but we can't tell at this stage of
        // compilation. So if it's a "common lookalike" let's proactively register it somewhere for
        // later stages of compilation to potentially retrieve (e.g., in typeck).
        //
        // We've left out `BitAnd` because guessing its intent is hard. We can make suggestions
        // based on the assumption that double-refs are rarely intentional, and closures are
        // distinct enough that they don't get mixed up with their return value.
        if let AssocOp::Binary(binop @ (Add | And | BitOr | Mul | Or | Sub)) = op {
            let sp = ParentlessSpan::new(self.psess.source_map().start_point(self.token.span));
            self.psess
                .complete_stmt_exprs_before_bin_op_lookalike
                .borrow_mut()
                .insert(sp, (lhs.span, binop));
        }

        false
    }

    /// Recover from alphabetic logic operators `and` and `or` as found in e.g., Python and PHP.
    pub(super) fn recover_from_alpha_logic_bin_op(&self) -> Option<Spanned<AssocOp>> {
        if self.may_recover()
            && let Some(ident) = self.token.non_raw_ident()
        {
            let (op, sub): (_, fn(_) -> _) = match ident.name {
                sym::and => (BinOpKind::And, diagnostics::InvalidLogicalOperatorSub::Conjunction),
                sym::or => (BinOpKind::Or, diagnostics::InvalidLogicalOperatorSub::Disjunction),
                _ => return None,
            };

            self.dcx().emit_err(diagnostics::InvalidLogicalOperator {
                span: self.token.span,
                incorrect: ident.name,
                sub: sub(self.token.span),
            });

            Some(respan(self.token.span, AssocOp::Binary(op)))
        } else {
            None
        }
    }

    /// Reject `...` being used as an expression operator.
    pub(super) fn reject_dotdotdot_expr_op(&self) {
        if self.token == token::DotDotDot {
            self.dcx().emit_err(diagnostics::DotDotDotExprOp { span: self.token.span });
        }
    }

    /// Reject `<-` being used as an expression operator.
    pub(super) fn reject_larrow_expr_op(&self) {
        if self.token == token::LArrow {
            self.dcx().emit_err(diagnostics::LArrowExprOp { span: self.token.span });
        }
    }

    /// Recover from strict equality operators `===` and `!==` as found in e.g., JS and PHP.
    pub(super) fn recover_from_strict_eq_op(&mut self, op: Spanned<AssocOp>) {
        if let AssocOp::Binary(bop @ BinOpKind::Eq | bop @ BinOpKind::Ne) = op.node
            && self.token == token::Eq
            && self.prev_token.span.hi() == self.token.span.lo()
        {
            let sp = op.span.to(self.token.span);
            let sugg = bop.as_str().into();
            let invalid = format!("{sugg}=");
            self.dcx().emit_err(diagnostics::InvalidComparisonOperator {
                span: sp,
                invalid: invalid.clone(),
                sub: diagnostics::InvalidComparisonOperatorSub::Correctable {
                    span: sp,
                    invalid,
                    correct: sugg,
                },
            });
            self.bump();
        }
    }

    /// Recover from inequality operator `<>` ("diamond") as found in e.g., PHP.
    pub(super) fn recover_from_diamond_ne_op(&mut self) {
        if let (token::Lt, token::Gt) = (self.prev_token.kind, self.token.kind)
            && self.prev_token.span.hi() == self.token.span.lo()
        {
            let sp = self.prev_token.span.to(self.token.span);
            self.dcx().emit_err(diagnostics::InvalidComparisonOperator {
                span: sp,
                invalid: "<>".into(),
                sub: diagnostics::InvalidComparisonOperatorSub::Correctable {
                    span: sp,
                    invalid: "<>".into(),
                    correct: "!=".into(),
                },
            });
            self.bump();
        }
    }

    /// Recover from comparison operator `<=>` ("spaceship") as found in e.g., C++.
    pub(super) fn recover_from_spaceship_cmp_op(&mut self) {
        if let (token::Le, token::Gt) = (self.prev_token.kind, self.token.kind)
            && self.prev_token.span.hi() == self.token.span.lo()
        {
            let sp = self.prev_token.span.to(self.token.span);
            self.dcx().emit_err(diagnostics::InvalidComparisonOperator {
                span: sp,
                invalid: "<=>".into(),
                sub: diagnostics::InvalidComparisonOperatorSub::Spaceship(sp),
            });
            self.bump();
        }
    }

    /// Recover from prefix increment operator `++` as found in many C-style languages.
    pub(super) fn recover_from_prefix_inc_op(
        &mut self,
        attrs: AttrWrapper,
    ) -> PResult<'a, Box<Expr>> {
        let starts_stmt = self.prev_token == token::Semi || self.prev_token == token::CloseBrace;
        let pre_span = self.token.span.to(self.look_ahead(1, |t| t.span));
        // Eat both `+`s.
        self.bump();
        self.bump();

        let operand = self.parse_expr_dot_or_call(attrs)?;

        Err(self.report_inc_dec_op(
            &operand,
            starts_stmt,
            IncOrDec::Inc,
            UnaryFixity::Pre,
            pre_span,
        ))
    }

    /// Recover from postfix increment operator `++` as found in many C-style languages.
    pub(super) fn recover_from_postfix_inc_op(
        &mut self,
        lhs: &Expr,
        starts_stmt: bool,
    ) -> PResult<'a, ()> {
        if let (token::Plus, token::Plus) = (self.prev_token.kind, self.token.kind)
            && self.prev_token.span.hi() == self.token.span.lo()
        {
            let op_span = self.prev_token.span.to(self.token.span);
            self.bump(); // eat the second `+`
            Err(self.report_inc_dec_op(lhs, starts_stmt, IncOrDec::Inc, UnaryFixity::Post, op_span))
        } else {
            Ok(())
        }
    }

    /// Recover from postfix decrement operator `--` as found in many C-style languages.
    pub(super) fn recover_from_postfix_dec_op(
        &mut self,
        lhs: &Expr,
        starts_stmt: bool,
    ) -> PResult<'a, ()> {
        if let (token::Minus, token::Minus) = (self.prev_token.kind, self.token.kind)
            && self.prev_token.span.hi() == self.token.span.lo()
            && !self.look_ahead(1, |tok| tok.can_begin_expr())
        {
            let op_span = self.prev_token.span.to(self.token.span);
            self.bump(); // eat the second `-`
            Err(self.report_inc_dec_op(lhs, starts_stmt, IncOrDec::Dec, UnaryFixity::Post, op_span))
        } else {
            Ok(())
        }
    }

    /// Report increment operator `++` & decrement operator `--` as found in many C-style languages.
    fn report_inc_dec_op(
        &mut self,
        base: &Expr,
        starts_stmt: bool,
        op: IncOrDec,
        fixity: UnaryFixity,
        op_span: Span,
    ) -> Diag<'a> {
        // FIXME: Don't return an error diag, emit the diag here *and* return a new expr of the form
        //        `$base += 1` / `$base -= 1` (taking `base: Expr` by value) for *proper* recovery.
        //        (Just emitting the diag would be insufficient since callers would most likely just
        //        use `$base` as the recovered AST node which would lead to annoying follow-up diags
        //        like "variable doesn't need to be mutable" getting emitted in some cases.)

        let mut err = {
            let fixity = match fixity {
                UnaryFixity::Pre => "prefix",
                UnaryFixity::Post => "postfix",
            };
            let op = match op {
                IncOrDec::Inc => "increment",
                IncOrDec::Dec => "decrement",
            };
            self.dcx()
                .struct_span_err(op_span, format!("Rust has no {fixity} {op} operator"))
                .with_span_label(op_span, format!("not a valid {fixity} operator"))
        };

        let op = match op {
            IncOrDec::Inc => "+= 1",
            IncOrDec::Dec => "-= 1",
        };
        let (pre_span, post_span) = match fixity {
            UnaryFixity::Pre => (op_span, base.span.shrink_to_hi()),
            UnaryFixity::Post => (base.span.shrink_to_lo(), op_span),
        };

        if starts_stmt {
            let mut patches = Vec::new();
            if !pre_span.is_empty() {
                patches.push((pre_span, String::new()));
            }
            patches.push((post_span, format!(" {op}")));
            err.multipart_suggestion(
                format!("use `{op}` instead"),
                patches,
                Applicability::MachineApplicable,
            );
        } else {
            let Ok(base_src) = self.span_to_snippet(base.span) else {
                err.help(format!("use `{op}` instead"));
                return err;
            };
            match fixity {
                UnaryFixity::Pre => {
                    err.multipart_suggestion(
                        format!("use `{op}` instead"),
                        vec![(pre_span, "{ ".into()), (post_span, format!(" {op}; {base_src} }}"))],
                        Applicability::MachineApplicable,
                    );
                }
                UnaryFixity::Post => {
                    // won't suggest since we can not handle the precedences
                    // for example: `a + b++` has been parsed (a + b)++ and we can not suggest here
                    if !matches!(base.kind, ExprKind::Binary(..)) {
                        let tmp_var = if base_src.trim() == "tmp" { "tmp_" } else { "tmp" };
                        err.multipart_suggestion(
                            format!("use `{op}` instead"),
                            vec![
                                (pre_span, format!("{{ let {tmp_var} = ")),
                                (post_span, format!("; {base_src} {op}; {tmp_var} }}")),
                            ],
                            Applicability::HasPlaceholders,
                        );
                    }
                }
            }
        }
        err
    }

    /// Recover from array expressions as found in C like `{0, 1, 2, 3}`.
    pub(super) fn recover_from_c_array(&mut self, lo: Span) -> Option<Box<Expr>> {
        if !self.may_recover()
            || self.token.kind != token::OpenBrace
            || self.look_ahead(1, |t| !matches!(t.kind, token::Literal(_)))
            || self.look_ahead(2, |t| t != &token::Comma)
            || self.look_ahead(3, |t| !t.can_begin_expr())
        {
            return None;
        }

        let mut snapshot = self.create_snapshot_for_diagnostic();
        match snapshot.parse_expr_array_or_repeat(exp!(CloseBrace)) {
            Ok(arr) => {
                let guar = self.dcx().emit_err(diagnostics::ArrayBracketsInsteadOfBraces {
                    span: arr.span,
                    sub: diagnostics::ArrayBracketsInsteadOfBracesSugg {
                        left: lo,
                        right: snapshot.prev_token.span,
                    },
                });

                self.restore_snapshot(snapshot);
                Some(self.mk_expr_err(arr.span, guar))
            }
            Err(e) => {
                e.cancel();
                None
            }
        }
    }

    pub(super) fn recover_from_missing_semicolon_before_array(
        &self,
        prev_span: Span,
        open_delim_span: Span,
    ) -> PResult<'a, ()> {
        if !self.may_recover()
            || self.token != token::Comma
            // Only make this suggestion if the `[` is not on the same line as the last token of
            // the expression preceding it, which is a sign that it is not intended as an
            // index expression.
            || !self.psess.source_map().is_multiline(prev_span.until(open_delim_span))
        {
            return Ok(());
        }

        let mut snapshot = self.create_snapshot_for_diagnostic();
        snapshot.bump();
        match snapshot.parse_seq_to_before_end(
            exp!(CloseBracket),
            SeqSep::trailing_allowed(exp!(Comma)),
            |p| p.parse_expr(),
        ) {
            Ok(_)
                // When the close delim is `)`, `token.kind` is expected to be `token::CloseParen`,
                // but the actual `token.kind` is `token::CloseBracket`. This is because the
                // `token.kind` of the close delim is treated as the same as that of the open delim
                // in `TokenTreesReader::parse_token_tree`, even if the delimiters of them are
                // different. Therefore, `token.kind` should not be compared here.
                if snapshot
                    .span_to_snippet(snapshot.token.span)
                    .is_ok_and(|snippet| snippet == "]") =>
            {
                // FIXME: This is way to assertive for a diagnostic with so many false positives!
                //        Just `expect(Comma)` and modify the diagnostic with a note that says sth.
                //        along the lines of "consider adding a `;` here if you meant the `[...]` to
                //        denote an array instead of an index".
                // FIXME: In most cases there certainly isn't a "missing `;`". E.g., if we're nested
                //        in an expression like `(x[y, z])` or `match x[y, z] {}`. Requiring that
                //        we're not under `Restriction::STMT_EXPR` isn't sufficient by the way since
                //        we could still be part of a match arm body *and* it would prevent us from
                //        suggesting a `;` in cases like `let x = y[z, w];`.
                Err(self.dcx().create_err(diagnostics::MissingSemicolonBeforeArray {
                    open_delim: open_delim_span,
                    semicolon: prev_span.shrink_to_hi(),
                }))
            }
            Ok(_) => Ok(()),
            Err(err) => {
                err.cancel();
                Ok(())
            }
        }
    }

    /// Error for a struct literal appearing where struct literals aren't allowed, suggesting
    /// parentheses around it: `if foo == Foo { x } {` -> `if foo == (Foo { x }) {`.
    fn struct_literal_not_allowed_here_err(&self, path_span: Span, lit_span: Span) -> Diag<'a> {
        self.dcx().create_err(diagnostics::StructLiteralNotAllowedHere {
            span: lit_span,
            sub: diagnostics::StructLiteralNotAllowedHereSugg {
                left: path_span.shrink_to_lo(),
                right: lit_span.shrink_to_hi(),
            },
        })
    }

    /// Recover from `if cond Path { field } { ... }` and the `while` equivalent, where `{ field }`
    /// is a valid block, so the ambiguity can only be resolved by the `{` following the "body".
    ///
    /// The complementary half of this recovery covers the `Path { ident: … }` / `Path { ident, … }`
    /// shapes, whose brace cannot start a block; see `recover_from_non_shorthand_struct_literal`.
    pub(super) fn recover_from_shorthand_struct_literal(
        &self,
        head: &Expr,
        body: &Block,
    ) -> PResult<'a, ()> {
        // In `if value == Foo { field } { ... }`, the parser initially treats `{ field }` as the
        // `if` body. A following `{` suggests that `Foo { field }` was the intended condition and
        // that the second block was meant to be the body.
        if !self.may_recover()
            || self.restrictions.contains(Restrictions::STMT_EXPR)
            || self.token != token::OpenBrace
        {
            return Ok(());
        }

        let tail = match &head.kind {
            ExprKind::Binary(_, _, rhs) => rhs.peel_parens_and_refs(),
            _ => head.peel_parens_and_refs(),
        };

        if let ExprKind::Path(..) = tail.kind
            && let [stmt] = body.stmts.as_slice()
            && let StmtKind::Expr(field) = &stmt.kind
            && let ExprKind::Path(None, field) = &field.kind
            && field.is_single_argless_ident()
        {
            let span = tail.span.to(body.span);
            return Err(self.struct_literal_not_allowed_here_err(tail.span, span));
        }

        Ok(())
    }

    /// Recover from `Path { ident: … }` / `Path { ident, … }` in a position that doesn't allow
    /// struct literals, e.g. `match foo { bar:` or `if foo == Foo { x: 1 } {`. The brace cannot
    /// start a block, so this needs no lookahead past the literal, unlike the shorthand
    /// `Path { ident }` shape handled by `recover_from_shorthand_struct_literal`.
    pub(super) fn recover_from_non_shorthand_struct_literal(
        &mut self,
        qself: &Option<Box<QSelf>>,
        path: &Path,
    ) -> Option<PResult<'a, Box<Expr>>> {
        let snapshot = self.create_snapshot_for_diagnostic();
        if let Err(err) = self.expect(exp!(OpenBrace)) {
            return Some(Err(err));
        }
        match self.parse_expr_struct(qself.clone(), path.clone(), false) {
            Ok(expr) => {
                // This is a struct literal, but we don't accept them here.
                self.struct_literal_not_allowed_here_err(path.span, expr.span).emit();
                Some(Ok(expr))
            }
            Err(err) => {
                // We couldn't parse a valid struct, rollback and let the parser emit an error
                // elsewhere.
                err.cancel();
                self.restore_snapshot(snapshot);
                None
            }
        }
    }

    pub(super) fn deny_named_args(&self, args: &[Argument]) -> Option<ErrorGuaranteed> {
        let named_args: Vec<_> = args
            .iter()
            .filter_map(|arg| match arg {
                Argument::Named(ident, arg) => Some(ident.span.to(arg.span)),
                _ => None,
            })
            .collect();
        if named_args.is_empty() {
            return None;
        }
        Some(
            self.dcx().emit_err(diagnostics::NamedArguments {
                span: named_args.into(),
                sugg: diagnostics::NamedArgumentRemoval {
                    spans: args
                        .iter()
                        .filter_map(|arg| match arg {
                            Argument::Named(ident, arg) => Some(ident.span.until(arg.span)),
                            _ => None,
                        })
                        .collect(),
                },
            }),
        )
    }

    pub(super) fn deny_named_args_in_fn_call(
        &self,
        args: &[Argument],
        fun: &Expr,
        lo: Span,
        open_paren: Span,
    ) -> Option<ErrorGuaranteed> {
        let close_paren = self.prev_token.span;
        let span = lo.to(self.prev_token.span);
        let named_args: Vec<_> = args
            .iter()
            .filter_map(|arg| match arg {
                Argument::Named(ident, arg) => Some(ident.span.to(arg.span)),
                _ => None,
            })
            .collect();
        if named_args.is_empty() {
            return None;
        }
        let struct_spans: Vec<Span> = args
            .iter()
            .filter_map(|arg| match arg {
                Argument::Named(ident, arg) => Some(ident.span.to(arg.span)),
                Argument::Positional(arg)
                    if let ExprKind::Path(None, path) = &arg.kind
                        && path.segments.len() == 1 =>
                {
                    Some(arg.span)
                }
                _ => None,
            })
            .collect();
        if struct_spans.len() == args.len()
            && let ExprKind::Path(None, path) = &fun.kind
        {
            let name =
                path.segments.iter().map(|s| s.ident.to_string()).collect::<Vec<_>>().join("::");
            Some(
                self.dcx().emit_err(diagnostics::ParenthesesWithStructFields {
                    span,
                    braces_for_struct: diagnostics::BracesForStructLiteral {
                        first: open_paren,
                        second: close_paren,
                        r#type: name.clone(),
                    },
                    no_fields_for_fn: diagnostics::NoFieldsForFnCall {
                        r#type: name,
                        fields: args
                            .iter()
                            .filter_map(|arg| match arg {
                                Argument::Named(ident, arg) => Some(ident.span.until(arg.span)),
                                _ => None,
                            })
                            .collect(),
                    },
                }),
            )
        } else {
            self.deny_named_args(args)
        }
    }
}

/// Whether this operator could be used to follow a complete statement expression unambiguously
/// during parse error recovery.
pub(in crate::parser) fn op_can_continue_stmt_expr_unambiguously(op: AssocOp) -> bool {
    // NOTE: At the time of writing, it's only safe to return `true` for tokens that don't share a
    //       prefix with statements or patterns. For context, statement lists and match arm bodies
    //       are (the only two) places that use `Restriction::STMT_EXPR` (in the happy path).

    use BinOpKind::*;
    match op {
        AssocOp::Assign | AssocOp::AssignOp(_) | AssocOp::Cast => true,
        AssocOp::Binary(bin_op) => match bin_op {
            | BitXor | Div | Ge | Gt | Le | Rem | Shr => true,
            | Add // unambiguous but would inhibit our recovery from unary plus
            | And // `&&` starts repeated borrow (e.g., `&&x`)
            | BitAnd // `&` starts borrow (e.g., `&x`)
            | BitOr // `|` starts closure (e.g., `|_| ()`) or leading vert (e.g., `| Some(_)`)
            | Eq | Ne // unambiguous but would inhibit our recovery from bad struct literals
            | Lt // `<` starts qualified path (e.g., `<T as X>::P`)
            | Mul // `*` starts unary deref (e.g., `*x`, `*x = 0`)
            | Or // `||` starts parameterless closure (e.g. `|| 0`)
            | Shl // `<<` starts repeated qualified path (e.g., `<<T>::Q as X>::P`)
            | Sub => false, // `-` starts unary negation (e.g, `-x`)
        },
        AssocOp::Range(_) => false, // `..`/`..=` start ranges w/o lower bound (e.g., `..`, `..=1`)
    }
}

#[derive(Copy, Clone)]
pub(super) enum IncOrDec {
    Inc,
    Dec,
}

#[derive(Copy, Clone)]
pub(super) enum UnaryFixity {
    Pre,
    Post,
}

/// Function and method call argument expression, accounting for *unsupported* named parameters.
pub(super) enum Argument {
    Positional(Box<Expr>),
    Named(Ident, Box<Expr>),
}
