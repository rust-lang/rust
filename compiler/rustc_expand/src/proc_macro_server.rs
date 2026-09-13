use std::ops::{Bound, Range};

use rustc_ast as ast;
use rustc_ast::literal::escape_byte_str_symbol;
use rustc_ast::token as tk;
use rustc_ast::token::Token;
use rustc_ast::tokenarena::{
    ArenaTokenStream, ArenaTokenStreamBuilder, ArenaTokenTree, DelimitedData,
};
use rustc_ast::tokenstream::{self, DelimSpacing, Spacing};
use rustc_ast_pretty::pprust;
use rustc_data_structures::fx::FxHashMap;
use rustc_errors::{Diag, ErrorGuaranteed, MultiSpan};
use rustc_parse::lexer::{StripTokens, nfc_normalize};
use rustc_parse::parser::Parser;
use rustc_parse::{exp, new_parser_from_source_str, source_str_to_stream};
use rustc_proc_macro::bridge::{
    DelimSpan, Diagnostic, ExpnGlobals, Group, Ident, IdentKind, LitKind, Literal, Punct,
    TokenTree, server,
};
use rustc_proc_macro::{Delimiter, Level};
use rustc_session::Session;
use rustc_session::parse::ParseSess;
use rustc_span::def_id::CrateNum;
use rustc_span::{BytePos, FileName, Pos, Span, Symbol, sym};

use crate::base::ExtCtxt;

trait FromInternal<T> {
    fn from_internal(x: T) -> Self;
}

trait ToInternal<T> {
    fn to_internal(self) -> T;
}

impl FromInternal<tk::Delimiter> for Delimiter {
    fn from_internal(delim: tk::Delimiter) -> Delimiter {
        match delim {
            tk::Delimiter::Parenthesis => Delimiter::Parenthesis,
            tk::Delimiter::Brace => Delimiter::Brace,
            tk::Delimiter::Bracket => Delimiter::Bracket,
            tk::Delimiter::Invisible(_) => Delimiter::None,
        }
    }
}

impl ToInternal<tk::Delimiter> for Delimiter {
    fn to_internal(self) -> tk::Delimiter {
        match self {
            Delimiter::Parenthesis => tk::Delimiter::Parenthesis,
            Delimiter::Brace => tk::Delimiter::Brace,
            Delimiter::Bracket => tk::Delimiter::Bracket,
            Delimiter::None => tk::Delimiter::Invisible(tk::InvisibleOrigin::ProcMacro),
        }
    }
}

impl FromInternal<tk::LitKind> for LitKind {
    fn from_internal(kind: tk::LitKind) -> Self {
        match kind {
            tk::Byte => LitKind::Byte,
            tk::Char => LitKind::Char,
            tk::Integer => LitKind::Integer,
            tk::Float => LitKind::Float,
            tk::Str => LitKind::Str,
            tk::StrRaw(n) => LitKind::StrRaw(n),
            tk::ByteStr => LitKind::ByteStr,
            tk::ByteStrRaw(n) => LitKind::ByteStrRaw(n),
            tk::CStr => LitKind::CStr,
            tk::CStrRaw(n) => LitKind::CStrRaw(n),
            tk::Err(_guar) => {
                // This is the only place a `rustc_proc_macro::bridge::LitKind::ErrWithGuar`
                // is constructed. Note that an `ErrorGuaranteed` is available,
                // as required. See the comment in `to_internal`.
                LitKind::ErrWithGuar
            }
            tk::Bool => unreachable!(),
        }
    }
}

impl ToInternal<tk::LitKind> for LitKind {
    fn to_internal(self) -> tk::LitKind {
        match self {
            LitKind::Byte => tk::Byte,
            LitKind::Char => tk::Char,
            LitKind::Integer => tk::Integer,
            LitKind::Float => tk::Float,
            LitKind::Str => tk::Str,
            LitKind::StrRaw(n) => tk::StrRaw(n),
            LitKind::ByteStr => tk::ByteStr,
            LitKind::ByteStrRaw(n) => tk::ByteStrRaw(n),
            LitKind::CStr => tk::CStr,
            LitKind::CStrRaw(n) => tk::CStrRaw(n),
            LitKind::ErrWithGuar => {
                // This is annoying but valid. `LitKind::ErrWithGuar` would
                // have an `ErrorGuaranteed` except that type isn't available
                // in that crate. So we have to fake one. And we don't want to
                // use a delayed bug because there might be lots of these,
                // which would be expensive.
                #[allow(deprecated)]
                let guar = ErrorGuaranteed::unchecked_error_guaranteed();
                tk::Err(guar)
            }
        }
    }
}

impl FromInternal<tk::IdentKind> for IdentKind {
    fn from_internal(kind: tk::IdentKind) -> Self {
        match kind {
            tk::IdentKind::Normal => IdentKind::Normal,
            tk::IdentKind::Raw => IdentKind::Raw,
            tk::IdentKind::ForcedKeyword => IdentKind::ForcedKeyword,
        }
    }
}

impl ToInternal<tk::IdentKind> for IdentKind {
    fn to_internal(self) -> tk::IdentKind {
        match self {
            IdentKind::Normal => tk::IdentKind::Normal,
            IdentKind::Raw => tk::IdentKind::Raw,
            IdentKind::ForcedKeyword => tk::IdentKind::ForcedKeyword,
        }
    }
}

impl FromInternal<ArenaTokenStream> for Vec<TokenTree<ArenaTokenStream, Span, Symbol>> {
    fn from_internal(stream: ArenaTokenStream) -> Self {
        // Estimate the capacity as `stream.len()` rounded up to the next power
        // of two to limit the number of required reallocations.
        // FIXME: try to estimate the allocation size without iterating through the whole thing
        let mut trees =
            Vec::with_capacity(stream.iter_top_level_trees().count().next_power_of_two());

        for tree in stream.iter_top_level_trees() {
            let (tk::Token { kind, span }, joint) = match *tree {
                ArenaTokenTree::DelimitedStart(mut bounds, data) => {
                    let span = data.span;
                    let mut delim = data.delimiter;

                    // In `mk_delimited` we avoid nesting invisible delimited
                    // of the same `MetaVarKind`. Here we do the same but
                    // ignore the `MetaVarKind` because it is discarded when we
                    // convert it to a `Group`.
                    while let tk::Delimiter::Invisible(tk::InvisibleOrigin::MetaVar(_)) = delim {
                        let mut iter = stream.iter_delimited_contents(&bounds);
                        let tree = iter.next();
                        let Some(ArenaTokenTree::DelimitedStart(bounds2, data2)) = tree else {
                            break;
                        };
                        if iter.next().is_some() {
                            break;
                        }
                        let tk::Delimiter::Invisible(tk::InvisibleOrigin::MetaVar(_)) =
                            data2.delimiter
                        else {
                            break;
                        };

                        delim = data2.delimiter;
                        bounds = *bounds2;
                    }

                    trees.push(TokenTree::Group(Group {
                        delimiter: Delimiter::from_internal(delim),
                        stream: Some(ArenaTokenStream::separate_delimited_inner(bounds, &stream)),
                        span: DelimSpan {
                            open: span.open,
                            close: span.close,
                            entire: span.entire(),
                        },
                    }));
                    continue;
                }
                ArenaTokenTree::Token(token, spacing) => {
                    // Do not be tempted to check here that the `spacing`
                    // values are "correct" w.r.t. the token stream (e.g. that
                    // `Spacing::Joint` is actually followed by a `Punct` token
                    // tree). Because the problem in #76399 was introduced that
                    // way.
                    //
                    // This is where the `Hidden` in `JointHidden` applies,
                    // because the jointness is effectively hidden from proc
                    // macros.
                    let joint = match spacing {
                        Spacing::Alone | Spacing::JointHidden => false,
                        Spacing::Joint => true,
                    };
                    (token, joint)
                }
            };

            // Split the operator into one or more `Punct`s, one per character.
            // The final one inherits the jointness of the original token. Any
            // before that get `joint = true`.
            let mut op = |s: &str| {
                assert!(s.is_ascii());
                trees.extend(s.bytes().enumerate().map(|(i, ch)| {
                    let is_final = i == s.len() - 1;
                    // Split the token span into single chars. Unless the span
                    // is an unusual one, e.g. due to proc macro expansion. We
                    // determine this by assuming any span with a length that
                    // matches the operator length is a normal one, and any
                    // span with a different length is an unusual one.
                    let span = if (span.hi() - span.lo()).to_usize() == s.len() {
                        let lo = span.lo() + BytePos::from_usize(i);
                        let hi = lo + BytePos::from_usize(1);
                        span.with_lo(lo).with_hi(hi)
                    } else {
                        span
                    };
                    let joint = if is_final { joint } else { true };
                    TokenTree::Punct(Punct { ch, joint, span })
                }));
            };

            match kind {
                tk::Eq => op("="),
                tk::Lt => op("<"),
                tk::Le => op("<="),
                tk::EqEq => op("=="),
                tk::Ne => op("!="),
                tk::Ge => op(">="),
                tk::Gt => op(">"),
                tk::AndAnd => op("&&"),
                tk::OrOr => op("||"),
                tk::Bang => op("!"),
                tk::Tilde => op("~"),
                tk::Plus => op("+"),
                tk::Minus => op("-"),
                tk::Star => op("*"),
                tk::Slash => op("/"),
                tk::Percent => op("%"),
                tk::Caret => op("^"),
                tk::And => op("&"),
                tk::Or => op("|"),
                tk::Shl => op("<<"),
                tk::Shr => op(">>"),
                tk::PlusEq => op("+="),
                tk::MinusEq => op("-="),
                tk::StarEq => op("*="),
                tk::SlashEq => op("/="),
                tk::PercentEq => op("%="),
                tk::CaretEq => op("^="),
                tk::AndEq => op("&="),
                tk::OrEq => op("|="),
                tk::ShlEq => op("<<="),
                tk::ShrEq => op(">>="),
                tk::At => op("@"),
                tk::Dot => op("."),
                tk::DotDot => op(".."),
                tk::DotDotDot => op("..."),
                tk::DotDotEq => op("..="),
                tk::Comma => op(","),
                tk::Semi => op(";"),
                tk::Colon => op(":"),
                tk::PathSep => op("::"),
                tk::RArrow => op("->"),
                tk::LArrow => op("<-"),
                tk::FatArrow => op("=>"),
                tk::Pound => op("#"),
                tk::Dollar => op("$"),
                tk::Question => op("?"),
                tk::SingleQuote => op("'"),

                tk::Ident(sym, kind) => trees.push(TokenTree::Ident(Ident {
                    sym,
                    kind: IdentKind::from_internal(kind),
                    span,
                })),
                tk::NtIdent(ident, kind) => trees.push(TokenTree::Ident(Ident {
                    sym: ident.name,
                    kind: IdentKind::from_internal(kind),
                    span: ident.span,
                })),

                tk::Lifetime(name, kind) => {
                    let ident = rustc_span::Ident::new(name, span).without_first_quote();
                    trees.extend([
                        TokenTree::Punct(Punct { ch: b'\'', joint: true, span }),
                        TokenTree::Ident(Ident {
                            sym: ident.name,
                            kind: IdentKind::from_internal(kind),
                            span,
                        }),
                    ]);
                }
                tk::NtLifetime(ident, kind) => {
                    let stream =
                        ArenaTokenStream::token_alone(tk::Lifetime(ident.name, kind), ident.span);
                    trees.push(TokenTree::Group(Group {
                        delimiter: Delimiter::None,
                        stream: Some(stream),
                        span: DelimSpan::from_single(span),
                    }))
                }

                tk::Literal(tk::Lit { kind, symbol, suffix }) => {
                    trees.push(TokenTree::Literal(self::Literal {
                        kind: FromInternal::from_internal(kind),
                        symbol,
                        suffix,
                        span,
                    }));
                }
                tk::DocComment(_, attr_style, data) => {
                    let mut escaped = String::new();
                    for ch in data.as_str().chars() {
                        escaped.extend(ch.escape_debug());
                    }
                    let tokens = [
                        tk::Ident(sym::doc, tk::IdentKind::Normal),
                        tk::Eq,
                        tk::TokenKind::lit(tk::Str, Symbol::intern(&escaped), None),
                    ]
                    .into_iter()
                    .map(|kind| (Token::new(kind, span), Spacing::Alone));
                    trees.push(TokenTree::Punct(Punct { ch: b'#', joint: false, span }));
                    if attr_style == ast::AttrStyle::Inner {
                        trees.push(TokenTree::Punct(Punct { ch: b'!', joint: false, span }));
                    }
                    trees.push(TokenTree::Group(Group {
                        delimiter: Delimiter::Bracket,
                        stream: Some(ArenaTokenStream::from_token_iter(tokens)),
                        span: DelimSpan::from_single(span),
                    }));
                }

                tk::OpenParen
                | tk::CloseParen
                | tk::OpenBrace
                | tk::CloseBrace
                | tk::OpenBracket
                | tk::CloseBracket
                | tk::OpenInvisible(_)
                | tk::CloseInvisible(_)
                | tk::Eof => unreachable!(),
            }
        }
        trees
    }
}

fn push_tree_to_internal<F>(
    tree: TokenTree<ArenaTokenStream, Span, Symbol>,
    rustc: &mut Rustc<'_, '_>,
    builder: &mut ArenaTokenStreamBuilder,
    push_token: F,
) where
    F: Fn(&mut ArenaTokenStreamBuilder, Token, Spacing),
{
    // The code below is conservative, using `token_alone`/`Spacing::Alone`
    // in most places. It's hard in general to do better when working at
    // the token level. When the resulting code is pretty-printed by
    // `print_tts` the `space_between` function helps avoid a lot of
    // unnecessary whitespace, so the results aren't too bad.
    match tree {
        TokenTree::Punct(Punct { ch, joint, span }) => {
            let kind = match ch {
                b'=' => tk::Eq,
                b'<' => tk::Lt,
                b'>' => tk::Gt,
                b'!' => tk::Bang,
                b'~' => tk::Tilde,
                b'+' => tk::Plus,
                b'-' => tk::Minus,
                b'*' => tk::Star,
                b'/' => tk::Slash,
                b'%' => tk::Percent,
                b'^' => tk::Caret,
                b'&' => tk::And,
                b'|' => tk::Or,
                b'@' => tk::At,
                b'.' => tk::Dot,
                b',' => tk::Comma,
                b';' => tk::Semi,
                b':' => tk::Colon,
                b'#' => tk::Pound,
                b'$' => tk::Dollar,
                b'?' => tk::Question,
                b'\'' => tk::SingleQuote,
                _ => unreachable!(),
            };
            // We never produce `tk::Spacing::JointHidden` here, which
            // means the pretty-printing of code produced by proc macros is
            // ugly, with lots of whitespace between tokens. This is
            // unavoidable because `proc_macro::Spacing` only applies to
            // `Punct` token trees.
            let spacing = if joint { Spacing::Joint } else { Spacing::Alone };
            push_token(builder, Token::new(kind, span), spacing);
        }
        TokenTree::Group(Group { delimiter, stream, span: DelimSpan { open, close, .. } }) => {
            builder.push_delimited(
                |builder| {
                    if let Some(stream) = stream {
                        // Note that we don't call push_token here for the tokens created inside
                        // `push_stream`. Glueing only happens if the top-level tree is a token, but here
                        // all tokens will be nested.
                        builder.push_stream(stream);
                    }
                },
                DelimitedData {
                    span: tokenstream::DelimSpan { open, close },
                    spacing: DelimSpacing::new(Spacing::Alone, Spacing::Alone),
                    delimiter: delimiter.to_internal(),
                },
            );
        }
        TokenTree::Ident(Ident { sym, kind, span }) => {
            rustc.psess().symbol_gallery.insert(sym, span);
            push_token(builder, Token::new(
                    tk::Ident(sym, kind.to_internal()),
                    span
                ), Spacing::Alone);
        }
        TokenTree::Literal(self::Literal {
            kind: LitKind::Integer,
            symbol,
            suffix,
            span})
         if let Some(symbol) = symbol.as_str().strip_prefix('-') => {
            let symbol = Symbol::intern(symbol);
            let integer = tk::TokenKind::lit(tk::Integer, symbol, suffix);
            push_token(builder, Token::new(tk::Minus, span), Spacing::JointHidden);
            push_token(builder, Token::new(integer, span), Spacing::Alone);
        }
        TokenTree::Literal(self::Literal { kind: self::LitKind::Float, symbol, suffix, span })
            if let Some(symbol) = symbol.as_str().strip_prefix('-') =>
        {
            let symbol = Symbol::intern(symbol);
            let float = tk::TokenKind::lit(tk::Float, symbol, suffix);
            push_token(builder, Token::new(tk::Minus, span), Spacing::JointHidden);
            push_token(builder, Token::new(float, span), Spacing::Alone);
        }
        TokenTree::Literal(self::Literal { kind, symbol, suffix, span }) => {
            push_token(
                builder,
                Token::new(tk::TokenKind::lit(kind.to_internal(), symbol, suffix), span),
                Spacing::Alone,
            );
        }
    }
}

impl ToInternal<rustc_errors::Level> for Level {
    fn to_internal(self) -> rustc_errors::Level {
        match self {
            Level::Error => rustc_errors::Level::Error,
            Level::Warning => rustc_errors::Level::Warning(None),
            Level::Note => rustc_errors::Level::Note,
            Level::Help => rustc_errors::Level::Help,
            _ => unreachable!("unknown proc_macro::Level variant: {:?}", self),
        }
    }
}

impl ToInternal<rustc_errors::Sublevel> for Level {
    fn to_internal(self) -> rustc_errors::Sublevel {
        match self {
            Level::Error => rustc_errors::Sublevel::Error,
            Level::Warning => rustc_errors::Sublevel::Warning,
            Level::Note => rustc_errors::Sublevel::Note,
            Level::Help => rustc_errors::Sublevel::Help,
            _ => unreachable!("unknown proc_macro::Level variant: {:?}", self),
        }
    }
}

fn cancel_diags_into_string(diags: Vec<Diag<'_>>, fallback_msg: &str) -> String {
    let mut messages = diags.into_iter().flat_map(Diag::cancel_into_message);
    let msg = messages.next().unwrap_or_else(|| fallback_msg.to_string());
    messages.for_each(|_| ()); // consume iterator to cancel the remaining diagnostics
    msg
}

pub(crate) struct Rustc<'a, 'b> {
    ecx: &'a mut ExtCtxt<'b>,
    def_site: Span,
    call_site: Span,
    mixed_site: Span,
    krate: CrateNum,
    rebased_spans: FxHashMap<usize, Span>,
}

impl<'a, 'b> Rustc<'a, 'b> {
    pub(crate) fn new(ecx: &'a mut ExtCtxt<'b>) -> Self {
        let expn_data = ecx.current_expansion.id.expn_data();
        Rustc {
            def_site: ecx.with_def_site_ctxt(expn_data.def_site),
            call_site: ecx.with_call_site_ctxt(expn_data.call_site),
            mixed_site: ecx.with_mixed_site_ctxt(expn_data.call_site),
            krate: expn_data.macro_def_id.unwrap().krate,
            rebased_spans: FxHashMap::default(),
            ecx,
        }
    }

    fn sess(&self) -> &Session {
        &self.ecx.sess
    }

    fn psess(&self) -> &ParseSess {
        self.ecx.psess()
    }
}

impl server::Server for Rustc<'_, '_> {
    type TokenStream = ArenaTokenStream;
    type Span = Span;
    type Symbol = Symbol;

    fn globals(&mut self) -> ExpnGlobals<Self::Span> {
        ExpnGlobals {
            def_site: self.def_site,
            call_site: self.call_site,
            mixed_site: self.mixed_site,
        }
    }

    fn intern_symbol(string: &str) -> Self::Symbol {
        Symbol::intern(string)
    }

    fn with_symbol_string(symbol: &Self::Symbol, f: impl FnOnce(&str)) {
        f(symbol.as_str())
    }

    fn track_env_var(&mut self, var: &str, value: Option<&str>) {
        self.ecx
            .sess
            .env_depinfo
            .borrow_mut()
            .insert((Symbol::intern(var), value.map(Symbol::intern)));
    }

    fn track_path(&mut self, path: &str) {
        self.ecx.sess.file_depinfo.borrow_mut().insert(Symbol::intern(path));
    }

    fn literal_from_str(&mut self, s: &str) -> Result<Literal<Self::Span, Self::Symbol>, String> {
        let msg = "failed to parse to literal";
        let name = FileName::proc_macro_source_code(s);

        let mut parser = rustc_errors::catch_fatal_errors(|| {
            new_parser_from_source_str(self.psess(), name, s.to_owned(), StripTokens::Nothing)
        })
        .map_err(|_| String::from(msg))?
        .map_err(|diags| cancel_diags_into_string(diags, msg))?;

        let (first_span_lo, first_span_hi) = parser.token.span.lo_hi();
        let minus_present = parser.eat(exp!(Minus));

        let (lit_span_lo, lit_span_hi) = parser.token.span.lo_hi();
        let tk::Literal(mut lit) = parser.token.kind else {
            return Err("not a literal".to_string());
        };

        // Check no comment or whitespace surrounding the (possibly negative)
        // literal, or more tokens after it.
        if (lit_span_hi.0 - first_span_lo.0) as usize != s.len() {
            return Err("comment or whitespace around literal".to_string());
        }

        if minus_present {
            // If minus is present, check no comment or whitespace in between it
            // and the literal token.
            if first_span_hi.0 != lit_span_lo.0 {
                return Err("comment or whitespace after minus".to_string());
            }

            // Check literal is a kind we allow to be negated in a proc macro token.
            match lit.kind {
                tk::LitKind::Bool
                | tk::LitKind::Byte
                | tk::LitKind::Char
                | tk::LitKind::Str
                | tk::LitKind::StrRaw(_)
                | tk::LitKind::ByteStr
                | tk::LitKind::ByteStrRaw(_)
                | tk::LitKind::CStr
                | tk::LitKind::CStrRaw(_)
                | tk::LitKind::Err(_) => {
                    return Err("non-numeric literal may not be negated".to_string());
                }
                tk::LitKind::Integer | tk::LitKind::Float => {}
            }

            // Synthesize a new symbol that includes the minus sign.
            let symbol = Symbol::intern(&s[..1 + lit.symbol.as_str().len()]);
            lit = tk::Lit::new(lit.kind, symbol, lit.suffix);
        }
        let tk::Lit { kind, symbol, suffix } = lit;
        Ok(Literal {
            kind: FromInternal::from_internal(kind),
            symbol,
            suffix,
            span: self.call_site,
        })
    }

    fn emit_diagnostic(&mut self, diagnostic: Diagnostic<Self::Span>) {
        let message = rustc_errors::DiagMessage::from(diagnostic.message);
        let mut diag = Diag::new(self.psess().dcx(), diagnostic.level.to_internal(), message);
        diag.span(MultiSpan::from_spans(diagnostic.spans));
        for child in diagnostic.children {
            diag.sub(child.level.to_internal(), child.message, MultiSpan::from_spans(child.spans));
        }
        diag.emit();
    }

    fn ts_drop(&mut self, stream: Self::TokenStream) {
        drop(stream);
    }

    fn ts_clone(&mut self, stream: &Self::TokenStream) -> Self::TokenStream {
        stream.clone()
    }

    fn ts_is_empty(&mut self, stream: &Self::TokenStream) -> bool {
        stream.is_empty()
    }

    fn ts_from_str(&mut self, src: &str) -> Result<Self::TokenStream, String> {
        let msg = "failed to parse to tokenstream";
        rustc_errors::catch_fatal_errors(|| {
            source_str_to_stream(
                self.psess(),
                FileName::proc_macro_source_code(src),
                src.to_string(),
                Some(self.call_site),
            )
        })
        .map_err(|_| String::from(msg))?
        .map_err(|diags| cancel_diags_into_string(diags, msg))
    }

    fn ts_to_string(&mut self, stream: &Self::TokenStream) -> String {
        pprust::tts_to_string(stream)
    }

    fn ts_expand_expr(&mut self, stream: &Self::TokenStream) -> Result<Self::TokenStream, ()> {
        // Parse the expression from our tokenstream.
        let expr = try {
            let mut p = Parser::new(self.psess(), stream.clone(), Some("proc_macro expand expr"));
            let expr = p.parse_expr()?;
            if p.token != tk::Eof {
                p.unexpected()?;
            }
            expr
        };
        let expr = expr.map_err(|err| {
            err.emit();
        })?;

        // Perform eager expansion on the expression.
        let expr = self
            .ecx
            .expander()
            .fully_expand_fragment(crate::expand::AstFragment::Expr(expr))
            .make_expr();

        // NOTE: For now, limit `expand_expr` to exclusively expand to literals.
        // This may be relaxed in the future.
        // We don't use `TokenStream::from_ast` as the tokenstream currently cannot
        // be recovered in the general case.
        match &expr.kind {
            ast::ExprKind::Lit(token_lit) if token_lit.kind == tk::Bool => {
                Ok(ArenaTokenStream::token_alone(
                    tk::Ident(token_lit.symbol, tk::IdentKind::Normal),
                    expr.span,
                ))
            }
            ast::ExprKind::Lit(token_lit) => {
                Ok(ArenaTokenStream::token_alone(tk::Literal(*token_lit), expr.span))
            }
            ast::ExprKind::IncludedBytes(byte_sym) => {
                let lit =
                    tk::Lit::new(tk::ByteStr, escape_byte_str_symbol(byte_sym.as_byte_str()), None);
                Ok(ArenaTokenStream::token_alone(tk::TokenKind::Literal(lit), expr.span))
            }
            ast::ExprKind::Unary(ast::UnOp::Neg, e) => match &e.kind {
                ast::ExprKind::Lit(token_lit) => match token_lit {
                    tk::Lit { kind: tk::Integer | tk::Float, .. } => {
                        Ok(Self::TokenStream::from_token_iter([
                            // FIXME: The span of the `-` token is lost when
                            // parsing, so we cannot faithfully recover it here.
                            (Token::new(tk::Minus, e.span), Spacing::JointHidden),
                            (Token::new(tk::Literal(*token_lit), e.span), Spacing::Alone),
                        ]))
                    }
                    _ => Err(()),
                },
                _ => Err(()),
            },
            _ => Err(()),
        }
    }

    fn ts_from_token_tree(
        &mut self,
        tree: TokenTree<Self::TokenStream, Self::Span, Self::Symbol>,
    ) -> Self::TokenStream {
        let mut builder = ArenaTokenStreamBuilder::default();
        push_tree_to_internal(tree, self, &mut builder, |builder, token, spacing| {
            builder.push_token(token, spacing);
        });
        builder.finish()
    }

    fn ts_concat_trees(
        &mut self,
        base: Option<Self::TokenStream>,
        trees: Vec<TokenTree<Self::TokenStream, Self::Span, Self::Symbol>>,
    ) -> Self::TokenStream {
        let mut builder = if let Some(base) = base {
            base.into_builder()
        } else {
            ArenaTokenStreamBuilder::default()
        };
        for tree in trees {
            push_tree_to_internal(tree, self, &mut builder, |builder, token, spacing| {
                if !builder.try_glue_to_last_top_level_token(&token, spacing) {
                    builder.push_token(token, spacing);
                }
            });
        }
        builder.finish()
    }

    fn ts_concat_streams(
        &mut self,
        base: Option<Self::TokenStream>,
        streams: Vec<Self::TokenStream>,
    ) -> Self::TokenStream {
        let mut builder = if let Some(base) = base {
            base.into_builder()
        } else {
            ArenaTokenStreamBuilder::default()
        };
        for s in streams {
            let mut iter = s.iter_top_level_trees();
            if let Some(ArenaTokenTree::Token(token, spacing)) = iter.peek()
                && builder.try_glue_to_last_top_level_token(&token, *spacing)
            {
                // Skip the first token, as it was glued
                iter.next();
            }
            builder.push_iter(iter);
        }
        builder.finish()
    }

    fn ts_into_trees(
        &mut self,
        stream: Self::TokenStream,
    ) -> Vec<TokenTree<Self::TokenStream, Self::Span, Self::Symbol>> {
        FromInternal::from_internal(stream)
    }

    fn span_debug(&mut self, span: Self::Span) -> String {
        if self.ecx.ecfg.span_debug {
            format!("{span:?}")
        } else {
            format!("{:?} bytes({}..{})", span.ctxt(), span.lo().0, span.hi().0)
        }
    }

    fn span_file(&mut self, span: Self::Span) -> String {
        self.psess()
            .source_map()
            .lookup_source_file(span.lo())
            .name
            .prefer_remapped_unconditionally()
            .to_string()
    }

    fn span_local_file(&mut self, span: Self::Span) -> Option<String> {
        self.psess().source_map().lookup_source_file(span.lo()).name.clone().into_local_path().map(
            |p| {
                p.to_str()
                    .expect("non-UTF8 file path in `proc_macro::SourceFile::path`")
                    .to_string()
            },
        )
    }

    fn span_parent(&mut self, span: Self::Span) -> Option<Self::Span> {
        span.parent_callsite()
    }

    fn span_source(&mut self, span: Self::Span) -> Self::Span {
        span.source_callsite()
    }

    fn span_byte_range(&mut self, span: Self::Span) -> Range<usize> {
        let source_map = self.psess().source_map();

        let relative_start_pos = source_map.lookup_byte_offset(span.lo()).pos;
        let relative_end_pos = source_map.lookup_byte_offset(span.hi()).pos;

        Range { start: relative_start_pos.0 as usize, end: relative_end_pos.0 as usize }
    }
    fn span_start(&mut self, span: Self::Span) -> Self::Span {
        span.shrink_to_lo()
    }

    fn span_end(&mut self, span: Self::Span) -> Self::Span {
        span.shrink_to_hi()
    }

    fn span_line(&mut self, span: Self::Span) -> usize {
        let loc = self.psess().source_map().lookup_char_pos(span.lo());
        loc.line
    }

    fn span_column(&mut self, span: Self::Span) -> usize {
        let loc = self.psess().source_map().lookup_char_pos(span.lo());
        loc.col.to_usize() + 1
    }

    fn span_join(&mut self, first: Self::Span, second: Self::Span) -> Option<Self::Span> {
        let self_loc = self.psess().source_map().lookup_char_pos(first.lo());
        let other_loc = self.psess().source_map().lookup_char_pos(second.lo());

        if self_loc.file.stable_id != other_loc.file.stable_id {
            return None;
        }

        Some(first.to(second))
    }

    fn span_subspan(
        &mut self,
        span: Self::Span,
        start: Bound<usize>,
        end: Bound<usize>,
    ) -> Option<Self::Span> {
        let length = span.hi().to_usize() - span.lo().to_usize();

        let start = match start {
            Bound::Included(lo) => lo,
            Bound::Excluded(lo) => lo.checked_add(1)?,
            Bound::Unbounded => 0,
        };

        let end = match end {
            Bound::Included(hi) => hi.checked_add(1)?,
            Bound::Excluded(hi) => hi,
            Bound::Unbounded => length,
        };

        // Bounds check the values, preventing addition overflow and OOB spans.
        if start > u32::MAX as usize
            || end > u32::MAX as usize
            || (u32::MAX - start as u32) < span.lo().to_u32()
            || (u32::MAX - end as u32) < span.lo().to_u32()
            || start >= end
            || end > length
        {
            return None;
        }

        let new_lo = span.lo() + BytePos::from_usize(start);
        let new_hi = span.lo() + BytePos::from_usize(end);
        Some(span.with_lo(new_lo).with_hi(new_hi))
    }

    fn span_resolved_at(&mut self, span: Self::Span, at: Self::Span) -> Self::Span {
        span.with_ctxt(at.ctxt())
    }

    fn span_source_text(&mut self, span: Self::Span) -> Option<String> {
        self.psess().source_map().span_to_snippet(span).ok()
    }

    /// Saves the provided span into the metadata of
    /// *the crate we are currently compiling*, which must
    /// be a proc-macro crate. This id can be passed to
    /// `recover_proc_macro_span` when our current crate
    /// is *run* as a proc-macro.
    ///
    /// Let's suppose that we have two crates - `my_client`
    /// and `my_proc_macro`. The `my_proc_macro` crate
    /// contains a procedural macro `my_macro`, which
    /// is implemented as: `quote! { "hello" }`
    ///
    /// When we *compile* `my_proc_macro`, we will execute
    /// the `quote` proc-macro. This will save the span of
    /// "hello" into the metadata of `my_proc_macro`. As a result,
    /// the body of `my_proc_macro` (after expansion) will end
    /// up containing a call that looks like this:
    /// `proc_macro::Ident::new("hello", proc_macro::Span::recover_proc_macro_span(0))`
    ///
    /// where `0` is the id returned by this function.
    /// When `my_proc_macro` *executes* (during the compilation of `my_client`),
    /// the call to `recover_proc_macro_span` will load the corresponding
    /// span from the metadata of `my_proc_macro` (which we have access to,
    /// since we've loaded `my_proc_macro` from disk in order to execute it).
    /// In this way, we have obtained a span pointing into `my_proc_macro`
    fn span_save_span(&mut self, span: Self::Span) -> usize {
        self.sess().save_proc_macro_span(span)
    }

    fn span_recover_proc_macro_span(&mut self, id: usize) -> Self::Span {
        let (resolver, krate, def_site) = (&*self.ecx.resolver, self.krate, self.def_site);
        *self.rebased_spans.entry(id).or_insert_with(|| {
            // FIXME: `SyntaxContext` for spans from proc macro crates is lost during encoding,
            // replace it with a def-site context until we are encoding it properly.
            resolver.get_proc_macro_quoted_span(krate, id).with_ctxt(def_site.ctxt())
        })
    }

    fn symbol_normalize_and_validate_ident(&mut self, string: &str) -> Result<Self::Symbol, ()> {
        let sym = nfc_normalize(string);
        if rustc_lexer::is_ident(sym.as_str()) { Ok(sym) } else { Err(()) }
    }
}
