use std::borrow::Cow;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, LazyLock};

use rustc_data_structures::stable_hash::{StableHash, StableHashCtxt, StableHasher};
use rustc_index::static_assert_size;
use rustc_macros::{Decodable, Encodable, StableHash};
use rustc_serialize::{Decodable, Encodable};
use rustc_span::{Span, SpanDecoder, SpanEncoder};

use crate::token::{Delimiter, Token, TokenKind};
use crate::tokenstream::{
    ConfigureFn, DelimSpacing, DelimSpan, FlatToken, LazyTokenStream, Spacing, TokenStream,
    TokenTree,
};
use crate::{Attribute, HasTokens};

/// Part of a `TokenArena`.
#[derive(Debug, Copy, Clone)]
pub enum ArenaTokenTree {
    /// A single token. Should never be `OpenDelim` or `CloseDelim`, because
    /// delimiters are implicitly represented by `DelimitedStart`/`DelimitedEnd`.
    Token(Token, Spacing),
    /// A delimited sequence of token trees.
    DelimitedStart(DelimitedBounds, DelimitedData),
}

impl ArenaTokenTree {
    /// Create a `TokenTree::Token` with alone spacing.
    pub fn token_alone(kind: TokenKind, span: Span) -> ArenaTokenTree {
        ArenaTokenTree::Token(Token::new(kind, span), Spacing::Alone)
    }

    /// Create a `TokenTree::Token` with joint spacing.
    pub fn token_joint(kind: TokenKind, span: Span) -> ArenaTokenTree {
        ArenaTokenTree::Token(Token::new(kind, span), Spacing::Joint)
    }

    pub fn uninterpolate(&self) -> Cow<'_, ArenaTokenTree> {
        match self {
            ArenaTokenTree::Token(token, spacing) => match token.uninterpolate() {
                Cow::Owned(token) => Cow::Owned(ArenaTokenTree::Token(token, *spacing)),
                Cow::Borrowed(_) => Cow::Borrowed(self),
            },
            _ => Cow::Borrowed(self),
        }
    }

    /// Convert an arena token tree to the tree-shaped token tree.
    pub fn to_token_tree(&self, arena: &ArenaTokenStream) -> TokenTree {
        match self {
            ArenaTokenTree::Token(token, spacing) => TokenTree::Token(*token, *spacing),
            ArenaTokenTree::DelimitedStart(bounds, data) => {
                let tts = arena
                    .iter_delimited_contents(bounds)
                    .map(|tt| tt.to_token_tree(arena))
                    .collect();
                TokenTree::Delimited(data.span, data.spacing, data.delimiter, TokenStream::new(tts))
            }
        }
    }

    /// Retrieves the `TokenTree`'s span.
    pub fn span(&self) -> Span {
        match self {
            Self::Token(token, _) => token.span,
            Self::DelimitedStart(_, data) => data.span.entire(),
        }
    }

    pub fn to_delimited_data(&self) -> Option<&DelimitedData> {
        match self {
            ArenaTokenTree::Token(_, _) => None,
            ArenaTokenTree::DelimitedStart(_, data) => Some(data),
        }
    }

    pub fn to_delimited_bounds(&self) -> Option<&DelimitedBounds> {
        match self {
            ArenaTokenTree::Token(_, _) => None,
            ArenaTokenTree::DelimitedStart(bounds, _) => Some(bounds),
        }
    }
}

static_assert_size!(ArenaTokenTree, 40);

#[derive(Debug, Default)]
pub struct ArenaTokenStreamBuilder {
    tokens: Vec<ArenaTokenTree>,
    /// Index of the current delimited sequence
    current_delimited_sequence: Option<usize>,
    /// This is only useful to optimize glueing
    last_top_level_delimited_sequence: Option<usize>,
}

impl ArenaTokenStreamBuilder {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            tokens: Vec::with_capacity(capacity),
            current_delimited_sequence: None,
            last_top_level_delimited_sequence: None,
        }
    }

    pub fn tokens(&self) -> &[ArenaTokenTree] {
        &self.tokens
    }

    pub fn push_token(&mut self, token: Token, spacing: Spacing) {
        self.tokens.push(ArenaTokenTree::Token(token, spacing));
    }

    pub fn push_token_alone(&mut self, token: Token) {
        self.tokens.push(ArenaTokenTree::Token(token, Spacing::Alone));
    }

    pub fn push_token_tree(&mut self, tt: &ArenaTokenTree, stream: &ArenaTokenStream) {
        match tt {
            token @ ArenaTokenTree::Token(..) => {
                self.tokens.push(*token);
            }
            ArenaTokenTree::DelimitedStart(bounds, data) => {
                self.push_delimited(
                    |builder| {
                        builder.fill_stream(stream.iter_delimited_contents(bounds));
                    },
                    *data,
                );
            }
        }
    }

    pub fn push_iter(&mut self, iter: ArenaTokenTreeIter<'_>) {
        self.fill_stream(iter);
    }

    pub fn push_stream(&mut self, stream: ArenaTokenStream) {
        self.tokens.reserve(stream.length());
        self.fill_stream(stream.iter_top_level_trees());
    }

    pub fn push_token_stream(&mut self, stream: &TokenStream) {
        for token in stream.iter() {
            match token {
                TokenTree::Token(token, spacing) => {
                    self.push_token(*token, *spacing);
                }
                TokenTree::Delimited(span, spacing, delimiter, tts) => {
                    let group = self.start_delimited();
                    self.push_token_stream(tts);
                    self.close_delimited(
                        group,
                        DelimitedData { span: *span, spacing: *spacing, delimiter: *delimiter },
                    );
                }
            }
        }
    }

    pub fn pop(&mut self) -> Option<ArenaTokenTree> {
        // Note: calling this function is fine even if we are within a delimited sequence.
        let tree = self.tokens.pop();
        if let Some(tree) = &tree {
            assert!(matches!(tree, ArenaTokenTree::Token(..)));
        }
        tree
    }

    // If `self` is not empty, try to glue `tt` onto its last top-level token. The return
    // value indicates if gluing took place.
    pub fn try_glue_to_last_top_level_token(&mut self, token: &Token, spacing: Spacing) -> bool {
        assert!(self.current_delimited_sequence.is_none());
        if let Some(ArenaTokenTree::Token(last_tok, Spacing::Joint | Spacing::JointHidden)) =
            self.tokens.last()
            // We can only do this if the last tree is a top-level token
            // If there is no last top-level sequence, then the last token has to be top-level
            && self.last_top_level_delimited_sequence.map(|index| {
            let ArenaTokenTree::DelimitedStart(bounds, _) = self.tokens.get(index).expect("Invalid last top level delimited sequence index") else {
                panic!("Invalid last top level delimited sequence type");
            };
            // The last top-level delimited sequence DOES NOT contain the last token
            bounds.index_of_next_token_tree() <= self.tokens.len() - 1
        }).unwrap_or(true)
            && let Some(glued_tok) = last_tok.glue(&token)
        {
            // ...then overwrite the last token tree in `vec` with the glued token.
            *self.tokens.last_mut().unwrap() = ArenaTokenTree::Token(glued_tok, spacing);
            true
        } else {
            false
        }
    }

    pub fn push_delimited<F, R>(&mut self, func: F, data: DelimitedData) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        let start = self.start_delimited();
        let ret = func(self);
        self.close_delimited(start, data);
        ret
    }

    pub fn start_delimited(&mut self) -> OpenDelimited {
        let index = self.length();
        let parent = self.current_delimited_sequence.replace(index);

        self.tokens.push(ArenaTokenTree::DelimitedStart(
            DelimitedBounds { start: index as u32, length: 0, parent: parent.map(|v| v as u32) },
            DelimitedData {
                span: DelimSpan { open: Default::default(), close: Default::default() },
                spacing: DelimSpacing { open: Spacing::Alone, close: Spacing::Alone },
                delimiter: Delimiter::Parenthesis,
            },
        ));
        OpenDelimited { start: index }
    }

    pub fn close_delimited(&mut self, open: OpenDelimited, delimited_data: DelimitedData) {
        let length = self.length();
        match &mut self.tokens[open.start] {
            ArenaTokenTree::Token(..) => {
                unreachable!("Called close_delimited on a token");
            }
            ArenaTokenTree::DelimitedStart(bounds, data) => {
                let len = length.saturating_sub(open.start);
                bounds.length = len as u32;
                *data = delimited_data;
                self.current_delimited_sequence = bounds.parent.map(|v| v as usize);
                if bounds.parent.is_none() {
                    self.last_top_level_delimited_sequence = Some(bounds.start());
                }
            }
        }
    }

    /// Close a delimited sequence that was never properly closed, as an *empty* sequence.
    /// Any trees that were pushed after it was opened become its following siblings.
    /// `open` has to be the innermost currently open delimited sequence.
    pub fn close_unclosed_delimited_as_empty(
        &mut self,
        open: OpenDelimited,
        delimited_data: DelimitedData,
    ) {
        assert_eq!(self.current_delimited_sequence, Some(open.start));
        let parent = match &mut self.tokens[open.start] {
            ArenaTokenTree::Token(..) => {
                unreachable!("Called close_unclosed_delimited_as_empty on a token");
            }
            ArenaTokenTree::DelimitedStart(bounds, data) => {
                bounds.length = 1;
                *data = delimited_data;
                bounds.parent
            }
        };
        self.current_delimited_sequence = parent.map(|v| v as usize);

        // The direct children of the sequence now belong to its parent.
        let start = open.start as u32;
        for tree in &mut self.tokens[open.start + 1..] {
            if let ArenaTokenTree::DelimitedStart(bounds, _) = tree
                && bounds.parent == Some(start)
            {
                bounds.parent = parent;
            }
        }
    }

    /// Pops the last tree of the builder, if it is a token that is a sibling of the tree at
    /// index `first_sibling` (i.e. it is not nested inside of a delimited sequence that starts
    /// at or after `first_sibling`).
    /// All delimited sequences starting at or after `first_sibling` have to be closed.
    pub fn pop_last_sibling_token(&mut self, first_sibling: usize) -> Option<(Token, Spacing)> {
        let last = self.tokens.len().checked_sub(1)?;
        let mut index = first_sibling;
        while index < last {
            index = match &self.tokens[index] {
                ArenaTokenTree::Token(..) => index + 1,
                ArenaTokenTree::DelimitedStart(bounds, _) => bounds.index_of_next_token_tree(),
            };
        }
        if index != last {
            // The last element is nested inside of a delimited sequence.
            return None;
        }
        let ArenaTokenTree::Token(token, spacing) = self.tokens[last] else { return None };
        self.tokens.pop();
        Some((token, spacing))
    }

    pub fn empty_delimited(&mut self, data: DelimitedData) {
        self.push_delimited(|_builder| {}, data);
    }

    /// Copy `stream` into this builder, while possibly adding additional tokens or skipping
    /// existing tokens.
    pub fn build_from_stream<F>(&mut self, stream: &ArenaTokenStream, mut func: F)
    where
        F: FnMut(&mut Self, &ArenaTokenTree) -> PerTreeOp,
    {
        fn fill(
            builder: &mut ArenaTokenStreamBuilder,
            func: &mut dyn FnMut(&mut ArenaTokenStreamBuilder, &ArenaTokenTree) -> PerTreeOp,
            tree: &ArenaTokenTree,
            stream: &ArenaTokenStream,
        ) {
            match func(builder, tree) {
                PerTreeOp::Continue => {}
                PerTreeOp::Skip => {
                    return;
                }
            }
            match tree {
                ArenaTokenTree::Token(token, spacing) => {
                    builder.push_token(*token, *spacing);
                }
                ArenaTokenTree::DelimitedStart(bounds, data) => {
                    builder.push_delimited(
                        |builder| {
                            fill_iter(builder, func, stream.iter_delimited_contents(bounds));
                        },
                        *data,
                    );
                }
            }
        }
        fn fill_iter(
            builder: &mut ArenaTokenStreamBuilder,
            func: &mut dyn FnMut(&mut ArenaTokenStreamBuilder, &ArenaTokenTree) -> PerTreeOp,
            iter: ArenaTokenTreeIter<'_>,
        ) {
            let stream = iter.stream().clone();
            for tree in iter {
                fill(builder, func, tree, &stream);
            }
        }
        fill_iter(self, &mut func, stream.iter_top_level_trees());
    }

    /// Insert trees from `builder` at the start of a delimited sequence specified by
    /// `bounds`.
    pub fn insert_at_start_of_delimited(
        &mut self,
        bounds: DelimitedBounds,
        builder: ArenaTokenStreamBuilder,
    ) {
        let start = bounds.start as usize;
        let Some(ArenaTokenTree::DelimitedStart(..)) = self.get_innermost_elem_at(start) else {
            panic!("insert_at_start_of_delimited called with invalid bounds");
        };
        // Insert the trees
        let inserted_len = builder.tokens.len() as u32;
        let after_insertion = bounds.start + 1 + inserted_len;
        self.tokens.splice(start + 1..start + 1, builder.tokens);

        // Fix-up the start indices and parents after what was inserted
        for tree in &mut self.tokens[after_insertion as usize..] {
            match tree {
                ArenaTokenTree::Token(_, _) => {}
                ArenaTokenTree::DelimitedStart(b, _) => {
                    b.start += inserted_len;
                    b.parent =
                        b.parent.map(|p| if p > start as u32 { p + inserted_len } else { p });
                }
            }
        }

        // Fix-up the length of trees before what was inserted, including the current delimited
        // sequence.
        // FIXME: do not iterate all the way to the beginning of the builder, we can probably stop
        // sooner.
        for tree in self.tokens[..start + 1].iter_mut().rev() {
            match tree {
                ArenaTokenTree::Token(_, _) => {}
                ArenaTokenTree::DelimitedStart(b, _) => {
                    if b.index_of_next_token_tree() > start {
                        b.length += inserted_len;
                    }
                }
            }
        }

        // Fix-up the start indices and parents in what was inserted
        let offset = bounds.start + 1;
        for tree in &mut self.tokens[start + 1..after_insertion as usize] {
            match tree {
                ArenaTokenTree::Token(_, _) => {}
                ArenaTokenTree::DelimitedStart(b, _) => {
                    b.start += offset;
                    b.parent = Some(match b.parent {
                        Some(p) => p + offset,
                        None => {
                            // Reparent the inserted top-level delimited sequences to the current
                            // delimited sequence
                            bounds.start
                        }
                    });
                }
            }
        }
    }

    pub fn get_innermost_elem_at(&self, index: usize) -> Option<&ArenaTokenTree> {
        self.tokens.get(index)
    }

    pub fn finish(self) -> ArenaTokenStream {
        assert!(self.current_delimited_sequence.is_none());
        if self.tokens.is_empty() {
            ArenaTokenStream::default()
        } else {
            ArenaTokenStream { tokens: Arc::new(self.tokens) }
        }
    }

    pub fn length(&self) -> usize {
        self.tokens.len()
    }

    fn fill_stream(&mut self, iter: ArenaTokenTreeIter<'_>) {
        let stream = iter.stream().clone();
        for tt in iter {
            self.push_token_tree(tt, &stream);
        }
    }
}

pub enum PerTreeOp {
    /// Continue processing the tree as normally.
    Continue,
    /// Skip the tree, do not insert it.
    Skip,
}

/// A shared empty token stream, used to avoid an unnecessary `Arc` allocation for every empty
/// token stream.
static EMPTY_TOKEN_STREAM: LazyLock<ArenaTokenStream> =
    LazyLock::new(|| ArenaTokenStream { tokens: Arc::new(Vec::new()) });

#[derive(Clone, Debug)]
pub struct ArenaTokenStream {
    tokens: Arc<Vec<ArenaTokenTree>>,
}

impl ArenaTokenStream {
    /// Note: using this function is potentially dangerous, because the caller has to ensure that
    /// if `tokens` contains any delimited sequences, their indices are lined up and do not refer
    /// to anything existing outside of the passed set of tokens.
    /// That is why the function is private.
    pub fn from_token_iter<I>(tokens: I) -> Self
    where
        I: IntoIterator<Item = (Token, Spacing)>,
    {
        // FIXME: solve this in a better way
        Self {
            tokens: Arc::new(
                tokens
                    .into_iter()
                    .map(|(token, spacing)| ArenaTokenTree::Token(token, spacing))
                    .collect(),
            ),
        }
    }

    /// Create a new stream out of the token trees.
    /// We might need to copy out children trees out of `stream`, if `tokens` contains any
    /// delimited sequences.
    /// We also need to reparent those to fix-up the parent indices.
    pub fn new_reparented(trees: &[ArenaTokenTree], stream: &ArenaTokenStream) -> Self {
        let mut builder = ArenaTokenStreamBuilder::with_capacity(trees.len());
        // FIXME: implement this in a more performant way
        for tree in trees {
            builder.push_token_tree(tree, stream);
        }
        builder.finish()
    }

    pub fn from_ast(node: &(impl HasTokens + fmt::Debug)) -> Self {
        let tokens = node.tokens().unwrap_or_else(|| panic!("missing tokens for node: {:?}", node));
        let mut builder = ArenaTokenStreamBuilder::default();
        attrs_and_tokens_to_token_trees_arena(node.attrs(), tokens, &mut |_| true, &mut builder, 0);
        builder.finish()
    }

    pub fn to_token_stream(&self) -> TokenStream {
        let mut tokens = vec![];
        for tt in self.iter_top_level_trees() {
            tokens.push(tt.to_token_tree(self));
        }
        TokenStream::new(tokens)
    }

    /// Try to reuse the tokens of this stream into a builder, if we are the only copy.
    /// If it is not the only copy, clones the inner tokens.
    pub fn into_builder(self) -> ArenaTokenStreamBuilder {
        // FIXME: try to optimize this
        let last_toplevel = self
            .tokens
            .iter()
            .rev()
            .find_map(|tree| match tree {
                ArenaTokenTree::DelimitedStart(bounds, _) if bounds.parent.is_none() => {
                    Some(bounds.start)
                }
                ArenaTokenTree::DelimitedStart(_, _) | ArenaTokenTree::Token(_, _) => None,
            })
            .map(|index| index as usize);
        ArenaTokenStreamBuilder {
            tokens: self.try_take_tokens(),
            current_delimited_sequence: None,
            last_top_level_delimited_sequence: last_toplevel,
        }
    }

    /// Try to reuse the tokens of this stream, if we are the only copy.
    /// If it is not the only copy, clones the inner tokens.
    fn try_take_tokens(mut self) -> Vec<ArenaTokenTree> {
        let tokens = Arc::make_mut(&mut self.tokens);
        std::mem::take(tokens)
    }

    /// Create a token stream containing a single token with alone spacing. The
    /// spacing used for the final token in a constructed stream doesn't matter
    /// because it's never used. In practice we arbitrarily use
    /// `Spacing::Alone`.
    pub fn token_alone(kind: TokenKind, span: Span) -> Self {
        Self { tokens: Arc::new(vec![ArenaTokenTree::token_alone(kind, span)]) }
    }

    /// Extract **the contents** of a delimited sequence out of this token stream.
    /// The delimited sequence start/end is **NOT** returend in the output.
    /// `stream` is the original token stream that contains the delimited sequence identified by
    /// `bounds`.
    pub fn separate_delimited_inner(
        bounds: DelimitedBounds,
        stream: &ArenaTokenStream,
    ) -> ArenaTokenStream {
        if bounds.is_empty() {
            return Self::default();
        }

        // FIXME: optimize this to avoid copying
        // This could be implemented in a smarter way by reusing the original allocation
        // and storing an index with "view" into it.
        let start = bounds.start as usize + 1;
        let length = (bounds.length as usize).saturating_sub(1);

        let mut tokens = stream.tokens[start..start + length].to_vec();
        let start = start as u32;

        for tree in &mut tokens {
            match tree {
                ArenaTokenTree::Token(_, _) => {}
                ArenaTokenTree::DelimitedStart(b, _) => {
                    b.start -= start;
                    b.parent = b.parent.and_then(|p| {
                        if p < start {
                            // Top-level, now we will have no parent
                            None
                        } else {
                            Some(p - start)
                        }
                    });
                }
            }
        }
        Self { tokens: Arc::new(tokens) }
    }

    pub fn length(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn get_parent_of(&self, bounds: DelimitedBounds) -> Option<DelimitedBounds> {
        let parent = bounds.parent?;
        match self.tokens.get(parent as usize).expect("Parent index was not found") {
            ArenaTokenTree::Token(..) => {
                panic!("DelimitedBounds parent index points to a token. This is a bug.");
            }
            ArenaTokenTree::DelimitedStart(bounds, _) => Some(*bounds),
        }
    }

    pub fn get_innermost_elem_at(&self, index: usize) -> Option<&ArenaTokenTree> {
        self.tokens.get(index)
    }

    /// Iterate top-level token trees of a delimited token sequence.
    /// Does not return the delimited sequence start itself.
    pub fn iter_delimited_contents(&self, bounds: &DelimitedBounds) -> ArenaTokenTreeIter<'_> {
        ArenaTokenTreeIter::new_delimited_contents(self, bounds)
    }

    /// Iterate over the delimited token sequence.
    /// Return the delimited sequence start itself.
    pub fn iter_delimited(&self, bounds: &DelimitedBounds) -> ArenaTokenTreeIter<'_> {
        ArenaTokenTreeIter::new_delimited(self, bounds)
    }

    /// Iterate over the top-level token trees of the whole stream.
    /// Does not recurse into delimited sequences.
    pub fn iter_top_level_trees(&self) -> ArenaTokenTreeIter<'_> {
        ArenaTokenTreeIter::new_top_level(self)
    }

    pub fn iter_all_trees(&self) -> impl Iterator<Item = &ArenaTokenTree> {
        self.tokens.as_slice().into_iter()
    }

    fn iter_flattened(&self) -> impl Iterator<Item = FlattenedTokenTree> {
        let mut index = 0;
        std::iter::from_fn(move || {
            let Some(tree) = self.tokens.get(index) else {
                return None;
            };
            index += 1;
            let item = match tree {
                ArenaTokenTree::Token(token, spacing) => {
                    FlattenedTokenTree::Token(*token, *spacing)
                }
                ArenaTokenTree::DelimitedStart(bounds, data) => {
                    // FIXME: is this correct? do we also have to take parents into account?
                    FlattenedTokenTree::Delimited { data: *data, length: bounds.length }
                }
            };
            Some(item)
        })
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Encodable, Decodable, StableHash)]
enum FlattenedTokenTree {
    Token(Token, Spacing),
    Delimited { data: DelimitedData, length: u32 },
}

/// Converts a flattened iterator of tokens (including open and close delimiter tokens) into a
/// sequence of `TokenTree` (appended to `res`), creating a `TokenTree::Delimited` for each
/// matching pair of open and close delims. Any `FlatToken::AttrsTarget` element will only be
/// appended if `configure` succeeds, and `configure` can also modify any such element.
pub fn append_flat_tokens_as_token_trees_to_arena(
    iter: impl Iterator<Item = FlatToken>,
    break_last_token: u32,
    configure: &mut ConfigureFn<'_>,
    builder: &mut ArenaTokenStreamBuilder,
) {
    // Index of the first tree appended by this function.
    let start = builder.length();
    // Stack of the delimited sequences that are currently open, together with the delimiter,
    // span and spacing of their open delimiter token.
    let mut stack: Vec<(OpenDelimited, Delimiter, Span, Spacing)> = vec![];
    for flat_token in iter {
        match flat_token {
            FlatToken::Token((token @ Token { kind, span }, spacing)) => {
                if let Some(delim) = kind.open_delim() {
                    let group = builder.start_delimited();
                    stack.push((group, delim, span, spacing));
                } else if let Some(delim) = kind.close_delim() {
                    // If there's no matching opening delimiter, the token stream is malformed,
                    // likely due to an improper delimiter position in the source code. It's not
                    // delimiter mismatch, and lexer can not detect it, so we just ignore it here.
                    let Some((group, open_delim, open_sp, open_spacing)) = stack.pop() else {
                        return;
                    };
                    assert!(
                        open_delim.eq_ignoring_invisible_origin(&delim),
                        "Mismatched open/close delims: open={open_delim:?} close={span:?}"
                    );
                    builder.close_delimited(
                        group,
                        DelimitedData {
                            span: DelimSpan::from_pair(open_sp, span),
                            spacing: DelimSpacing::new(open_spacing, spacing),
                            delimiter: delim,
                        },
                    );
                } else {
                    builder.push_token(token, spacing);
                }
            }
            FlatToken::AttrsTarget(mut target) => {
                if configure(&mut target) {
                    let target_start = builder.length();
                    attrs_and_tokens_to_token_trees_arena(
                        &target.attrs,
                        &target.tokens,
                        configure,
                        builder,
                        target_start,
                    );
                }
            }
            FlatToken::Empty => {}
        }
    }

    // If some delimiters were opened but never closed, the token stream is malformed. Close them
    // as empty delimited sequences (innermost first), so that the builder stays consistent; the
    // tokens that followed the open delimiters become their siblings.
    while let Some((group, delim, open_sp, open_spacing)) = stack.pop() {
        builder.close_unclosed_delimited_as_empty(
            group,
            DelimitedData {
                span: DelimSpan::from_single(open_sp),
                spacing: DelimSpacing::new(open_spacing, open_spacing),
                delimiter: delim,
            },
        );
    }

    if break_last_token > 0 {
        // The last tree appended by this function has to be a token, and not a delimited
        // sequence (whose last arena element might also be a token).
        let Some((last_token, spacing)) = builder.pop_last_sibling_token(start) else {
            panic!(
                "Unexpected last token tree, expected a token: {:?}",
                builder.get_innermost_elem_at(builder.length().wrapping_sub(1))
            )
        };
        let (unglued, _) = last_token.kind.break_two_token_op(break_last_token).unwrap();

        // Tokens are always ASCII chars, so we can use byte arithmetic here.
        let mut first_span = last_token.span.shrink_to_lo();
        first_span = first_span.with_hi(first_span.lo() + rustc_span::BytePos(break_last_token));

        builder.push_token(Token::new(unglued, first_span), spacing);
    }
}

impl Default for ArenaTokenStream {
    fn default() -> Self {
        EMPTY_TOKEN_STREAM.clone()
    }
}

impl PartialEq for ArenaTokenStream {
    fn eq(&self, other: &Self) -> bool {
        self.iter_flattened().eq(other.iter_flattened())
    }
}

impl Eq for ArenaTokenStream {}

impl Hash for ArenaTokenStream {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for tree in self.iter_flattened() {
            tree.hash(state);
        }
    }
}

impl StableHash for ArenaTokenStream {
    fn stable_hash<Hcx: StableHashCtxt>(&self, hcx: &mut Hcx, hasher: &mut StableHasher) {
        for tree in self.iter_flattened() {
            tree.stable_hash(hcx, hasher);
        }
    }
}

impl<S: SpanEncoder> Encodable<S> for ArenaTokenStream {
    fn encode(&self, encoder: &mut S) {
        let size = self.tokens.len();
        size.encode(encoder);
        for tree in self.iter_flattened() {
            tree.encode(encoder);
        }
    }
}

impl<D: SpanDecoder> Decodable<D> for ArenaTokenStream {
    fn decode(decoder: &mut D) -> Self {
        let mut remaining = usize::decode(decoder);
        if remaining == 0 {
            return Self::default();
        }

        let mut builder = ArenaTokenStreamBuilder::with_capacity(remaining);

        fn build<D: SpanDecoder>(
            decoder: &mut D,
            builder: &mut ArenaTokenStreamBuilder,
            remaining: &mut usize,
        ) {
            if *remaining == 0 {
                return;
            }
            let flattened = FlattenedTokenTree::decode(decoder);
            *remaining -= 1;
            match flattened {
                FlattenedTokenTree::Token(token, spacing) => {
                    builder.push_token(token, spacing);
                }
                FlattenedTokenTree::Delimited { data, length } => {
                    let mut remaining_children = length as usize - 1;
                    builder.push_delimited(
                        |builder| {
                            while remaining_children > 0 {
                                build(decoder, builder, &mut remaining_children);
                            }
                        },
                        data,
                    );
                    *remaining -= (length - 1) as usize;
                }
            }
        }

        while remaining > 0 {
            build(decoder, &mut builder, &mut remaining);
        }
        builder.finish()
    }
}

// Converts multiple attributes and the tokens for a target AST node into token trees, and appends
// them to `res`.
//
// Example: if the AST node is "fn f() { blah(); }", then:
// - Simple if no attributes are present, e.g. "fn f() { blah(); }"
// - Simple if only outer attribute are present, e.g. "#[outer1] #[outer2] fn f() { blah(); }"
// - Trickier if inner attributes are present, because they must be moved within the AST node's
//   tokens, e.g. "#[outer] fn f() { #![inner] blah() }"
pub fn attrs_and_tokens_to_token_trees_arena(
    attrs: &[Attribute],
    target_tokens: &LazyTokenStream,
    configure: &mut ConfigureFn<'_>,
    builder: &mut ArenaTokenStreamBuilder,
    start: usize,
) {
    let idx = attrs.partition_point(|attr| matches!(attr.style, crate::AttrStyle::Outer));
    let (outer_attrs, inner_attrs) = attrs.split_at(idx);

    // Add outer attribute tokens.
    for attr in outer_attrs {
        attr.push_token_trees(builder);
    }

    // Add target AST node tokens.
    target_tokens.append_configured_token_trees_to2(configure, builder);

    // Insert inner attribute tokens.
    if !inner_attrs.is_empty() {
        if let Some(bounds) = get_insertion_point(inner_attrs, start, builder.tokens.len(), builder)
        {
            // FIXME: implement this in a more efficient way
            let mut inner = ArenaTokenStreamBuilder::default();
            for attribute in inner_attrs {
                attribute.push_token_trees(&mut inner);
            }
            builder.insert_at_start_of_delimited(bounds, inner);
        } else {
            panic!("Failed to find trailing delimited group in: {builder:?}");
        }
    }

    // Inner attributes are only supported on blocks, functions, impls, and
    // modules. All of these have their inner attributes placed at the
    // beginning of the rightmost outermost braced group:
    // e.g. `fn foo() { #![my_attr] }`. (Note: the braces may be within
    // invisible delimiters.)
    //
    // Therefore, we can insert them back into the right location without
    // needing to do any extra position tracking.
    //
    // Note: Outline modules are an exception - they can have attributes like
    // `#![my_attr]` at the start of a file. Support for custom attributes in
    // this position is not properly implemented - we always synthesize fake
    // tokens, so we never reach this code.
    fn get_insertion_point(
        inner_attrs: &[Attribute],
        start: usize,
        end: usize,
        builder: &ArenaTokenStreamBuilder,
    ) -> Option<DelimitedBounds> {
        let is_top_level =
            |bounds: &DelimitedBounds| bounds.parent.map(|p| p < start as u32).unwrap_or(true);

        // We need to iterate backwards, only in the range given to us
        for tree in builder.tokens[start..end].iter().rev() {
            // We need to find only the "top-level" trees in the given range
            // We recognize those by them either having no parent, or having a parent that is outside
            // the range.
            if let ArenaTokenTree::DelimitedStart(
                bounds,
                DelimitedData { delimiter: Delimiter::Brace, .. },
            ) = tree
            {
                if !is_top_level(bounds) {
                    continue;
                }
                // Found it: the rightmost, outermost braced group.
                return Some(*bounds);
            } else if let ArenaTokenTree::DelimitedStart(
                bounds,
                DelimitedData { delimiter: Delimiter::Invisible(_), .. },
            ) = tree
            {
                if !is_top_level(bounds) {
                    continue;
                }
                // Recurse inside invisible delimiters.
                // We iterate from the first tree inside of this delimited sequence
                let end = bounds.index_of_next_token_tree();
                if let Some(bounds) =
                    get_insertion_point(inner_attrs, bounds.start() + 1, end, builder)
                {
                    return Some(bounds);
                }
            }
        }
        None
    }
}

#[derive(Clone)]
pub struct ArenaTokenTreeIter<'a> {
    index: usize,
    end: usize,
    stream: &'a ArenaTokenStream,
}

impl<'a> ArenaTokenTreeIter<'a> {
    fn new_top_level(stream: &'a ArenaTokenStream) -> Self {
        Self { index: 0, end: stream.tokens.len(), stream }
    }

    fn new_delimited(stream: &'a ArenaTokenStream, bounds: &DelimitedBounds) -> Self {
        let index = bounds.start();
        let end = bounds.index_of_next_token_tree();
        Self { index, end, stream }
    }

    fn new_delimited_contents(stream: &'a ArenaTokenStream, bounds: &DelimitedBounds) -> Self {
        let index = bounds.start() + 1;
        let end = bounds.index_of_next_token_tree();
        Self { index, end, stream }
    }

    pub fn stream(&self) -> &'a ArenaTokenStream {
        self.stream
    }

    // Peeking could be done via `Peekable`, but most iterators need peeking,
    // and this is simple and avoids the need to use `peekable` and `Peekable`
    // at all the use sites.
    pub fn peek(&self) -> Option<&'a ArenaTokenTree> {
        if self.index >= self.end {
            return None;
        }
        self.stream.get_innermost_elem_at(self.index)
    }

    /// Returns true if the iterator has exactly single tree in it.
    pub fn has_single_tree(&self) -> bool {
        let mut iter = self.clone();
        if iter.next().is_none() {
            return false;
        }
        iter.next().is_none()
    }
}

impl<'a> Iterator for ArenaTokenTreeIter<'a> {
    type Item = &'a ArenaTokenTree;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.end {
            return None;
        }
        let item = self.stream.get_innermost_elem_at(self.index)?;
        match item {
            token @ ArenaTokenTree::Token(..) => {
                self.index += 1;
                Some(token)
            }
            tree @ ArenaTokenTree::DelimitedStart(bounds, _) => {
                self.index = bounds.index_of_next_token_tree();
                Some(tree)
            }
        }
    }
}

#[must_use]
pub struct OpenDelimited {
    start: usize,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Encodable, Decodable, StableHash)]
pub struct DelimitedBounds {
    start: u32,
    /// The length includes both the start token.
    /// So an empty delimited sequence has length 1.
    length: u32,
    /// Index of the parent of the current delimited sequence.
    /// If this is the root delimited sequence, is `None`.
    parent: Option<u32>,
}

impl DelimitedBounds {
    pub fn start(&self) -> usize {
        self.start as usize
    }

    /// Return the index of the next token tree that follows this delimited token sequence.
    pub fn index_of_next_token_tree(&self) -> usize {
        (self.start + self.length) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.length == 1
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Encodable, Decodable, StableHash)]
pub struct DelimitedData {
    pub span: DelimSpan,
    pub spacing: DelimSpacing,
    pub delimiter: Delimiter,
}
