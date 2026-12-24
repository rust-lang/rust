use std::cmp::Ordering;
use std::hash::Hash;

use rustc_data_structures::fx::{FxIndexMap, FxIndexSet};
use rustc_data_structures::stable_hash::RawSpan;
use rustc_macros::StableHash;
// This code is very hot and uses lots of arithmetic, avoid overflow checks for performance.
// See https://github.com/rust-lang/rust/pull/119440#issuecomment-1874255727
use rustc_serialize::int_overflow::DebugStrictAdd;

use crate::def_id::{DefId, DefIndex, LocalDefId};
use crate::hygiene::SyntaxContext;
use crate::{BytePos, FOREIGN_SPAN_TRACK, SPAN_TRACK, SpanData};

/// A compressed span.
///
/// [`SpanData`] is 16 bytes, which is too big to stick everywhere. `Span` is
/// only 8 bytes. A large majority of `SpanData` instances can be made to fit
/// within those 8 bytes. Any `SpanData` whose fields don't fit into a `Span`
/// are stored in a separate interner table, and the `Span` will index into
/// that table.
///
/// An earlier version of this code used only 4 bytes for `Span`, but that was
/// slower because many fewer spans could be stored inline and the interner was
/// used a lot more. That version of the code also predated the storage of
/// parents.
///
/// Experiments with uncompressed spans yielded worse performance in most cases
/// because memory usage and cache miss rates are significantly higher without
/// compression.
///
/// There are four different span formats and each packs data into the 8 bytes
/// in a different way. A variable-length prefix in the high bits identifies
/// which format is being used. It is an invariant that we always use the first
/// listed format whose requirements are satisfied. `len` is `hi - lo`.
///
/// - Inline-context format (requires 15-bit length, 16-bit context, and no parent):
///
///     `[ prefix=0 | len:15 | ctxt:16 | lo:32 ]`
///
/// - Inline-parent format (requires 14-bit length, root context, and 15-bit parent):
///
///     `[ prefix=110 | len:14 | parent:15 | lo:32 ]`
///
/// - Inline-pair format (requires 24-bit lo, 7-bit length, 15-bit context, 16-bit parent):
///
///     `[ prefix=10 | len:7 | ctxt:15 | parent:16 | lo:24 ]`
///
/// - Interned format (all cases not covered above):
///
///     `[ prefix=1110 | ctxt:28 | index:32 ]`
///
/// - Foreign-root format (parent in another crate, requires 11-bit length, root context, and a
///   16-bit number of the parent in the table of foreign parents):
///
///     `[ prefix=11110 | len:11 | parent:16 | lo:32 ]`
///
/// - Foreign-pair format (parent in another crate, requires 24-bit lo, 7-bit length, 14-bit
///   context, and 14-bit parent number):
///
///     `[ prefix=11111 | len:7 | ctxt:14 | parent:14 | lo:24 ]`
///
/// The foreign formats are listed after the interned one because they come from the interned
/// prefix space, but they are tried before it.
///
/// Notes about this design.
///
/// - This configuration was the best one found after many measurements of
///   real-world crates, and replaced an earlier 8-byte design.
///
/// - The size of `lo` depends on the size of the crate and its dependencies.
///   Crates whose `lo` size exceeds 24-bits are extremely rare.
///
/// - The most common numbers of bits needed for `len` are from 0 to 7,
///   with a peak usually at 3 or 4, and then it drops off quickly from 8
///   onwards. Lengths larger than 14 bits are rare, but many crates will have
///   a small number of such lengths (sometimes 20+ bits).
///
/// - The number of bits needed for `ctxt` and `parent` values depend partly on
///   the crate size and partly on the form of the code. For both fields,
///   values needing more than 15 bits are very rare, and most crates won't hit
///   these limits.
///
/// - The ctxt is stored inline in every format (Every ctxt must fit in
///   28 bits; if we ever hit that we'd have many gigabytes of contexts, and
///   certainly would have OOM'd anyway.) This means reading the ctxt never
///   requires checking the interner. This is good because the ctxt is often
///   consulted by itself. It also means we don't need to store the ctxt in the
///   interner table, which we achieve by using `SpanDataNoCtxt`, which
///   minimizes the number of unique values that need to be interned.
///
/// - The interned format is typically used for < 1% of all spans in
///   incremental builds and < 0.1% of all spans in non-incremental builds.
///   The difference is because only incremental builds use the parent field.
///
/// - The use of `repr(packed(4))` means `Span` has an alignment of 4 bytes,
///   which keeps many types that contain spans (e.g. AST nodes) smaller.
///   `repr(packed(1))` isn't worth it; it only shrinks a few types and
///   performance is a tiny bit worse.
///
/// In order to reliably use parented spans in incremental compilation,
/// accesses to `lo` and `hi` must introduce a dependency to the parent definition's span.
/// This is performed using the callback `SPAN_TRACK` to access the query engine.
#[derive(Clone, Copy, Eq, PartialEq, Hash)]
#[lint::pass_by_value]
#[repr(packed(4))]
pub struct Span(u64);

// `SyntaxContext` (`SpanData::ctxt`) and `LocalDefId` (within `SpanData::parent`) aren't orderable.
// If you want to order spans just on `lo`/`hi`, use explicit comparisons involving `Span::lo_hi`.
// Or you can wrap your span within `OrdSpan` which impls `PartialOrd`/`Ord` via `Span::lo_hi`.
impl !PartialOrd for Span {}
impl !Ord for Span {}

/// Specifies a field within one of the span formats. Provides const operations that (a) let a span
/// format be fully specified, and (b) check/read/write the field for/from/to a span.
#[derive(Copy, Clone)]
struct SpanField {
    /// The field's bit position, where zero means it's in the lowest bits.
    shift: u32,
    /// The field's width, in bits.
    width: u32,
}

impl SpanField {
    /// Specifies the top field, i.e. the highest bits. Chained with `below`.
    #[inline]
    const fn top(width: u32) -> Self {
        SpanField { shift: 64 - width, width }
    }

    /// Specifies a field that comes below the field in `self`. Chainable.
    #[inline]
    const fn below(self, width: u32) -> Self {
        SpanField { shift: self.shift - width, width }
    }

    /// The mask for the (downshifted to 0..n) field.
    #[inline]
    const fn mask(self) -> u64 {
        (1 << self.width) - 1
    }

    /// Gets the field from a span-as-`u64` as a `u32`.
    #[inline]
    const fn get(self, u: u64) -> u32 {
        ((u >> self.shift) & self.mask()) as u32
    }

    /// Sets the field to `v` in an otherwise-zero span-as-`u64`.
    #[inline]
    const fn set(self, v: u32) -> u64 {
        debug_assert!(v <= self.mask() as u32);
        (v as u64) << self.shift
    }

    /// Returns non-zero if `v` is too big to fit in the field.
    #[inline]
    const fn too_big(self, v: u32) -> u32 {
        v & !(self.mask() as u32)
    }

    /// Asserts that a field uses the bottom-most bits.
    #[inline]
    const fn assert_is_bottom(self) {
        assert!(self.shift == 0);
    }
}

// Convenience structures for all span formats.
// InlineCtxt is public to allow inline-only fast paths.
#[derive(Clone, Copy)]
pub(crate) struct InlineCtxt {
    pub(crate) lo: u32,
    pub(crate) len: u32,
    pub(crate) ctxt: u32,
}

#[derive(Clone, Copy)]
struct InlineParent {
    lo: u32,
    len: u32,
    parent: u32,
}

#[derive(Clone, Copy)]
struct InlinePair {
    lo: u32,
    len: u32,
    ctxt: u32,
    parent: u32,
}

#[derive(Clone, Copy)]
struct Interned {
    ctxt: u32,
    index: u32,
}

#[derive(Clone, Copy)]
struct ForeignRoot {
    lo: u32,
    len: u32,
    parent: u32,
}

#[derive(Clone, Copy)]
struct ForeignPair {
    lo: u32,
    len: u32,
    ctxt: u32,
    parent: u32,
}

impl InlineCtxt {
    const PREFIX_VALUE: u32 = 0b0;
    const PREFIX: SpanField = SpanField::top(1);
    const LEN: SpanField = Self::PREFIX.below(15);
    const CTXT: SpanField = Self::LEN.below(16);
    const LO: SpanField = Self::CTXT.below(32);

    #[inline]
    pub(crate) const fn try_new_span(lo: u32, len: u32, ctxt: u32) -> Option<Span> {
        if Self::LEN.too_big(len) | Self::CTXT.too_big(ctxt) == 0 {
            Some(Span(
                Self::PREFIX.set(Self::PREFIX_VALUE)
                    | Self::LEN.set(len)
                    | Self::CTXT.set(ctxt)
                    | Self::LO.set(lo),
            ))
        } else {
            None
        }
    }

    #[inline]
    fn data(self) -> SpanData {
        SpanData {
            lo: BytePos(self.lo),
            hi: BytePos(self.lo.debug_strict_add(self.len)),
            ctxt: SyntaxContext::from_u32(self.ctxt),
            parent: None,
        }
    }

    #[inline]
    fn from_span(span: Span) -> InlineCtxt {
        let u = span.0;
        Self { lo: Self::LO.get(u), len: Self::LEN.get(u), ctxt: Self::CTXT.get(u) }
    }

    #[inline]
    pub(crate) fn try_from_span(span: Span) -> Option<InlineCtxt> {
        if Self::PREFIX.get(span.0) == Self::PREFIX_VALUE {
            Some(Self::from_span(span))
        } else {
            None
        }
    }
}
const _: () = InlineCtxt::LO.assert_is_bottom();

impl InlineParent {
    const PREFIX_VALUE: u32 = 0b110;
    const PREFIX: SpanField = SpanField::top(3);
    const LEN: SpanField = Self::PREFIX.below(14);
    const PARENT: SpanField = Self::LEN.below(15);
    const LO: SpanField = Self::PARENT.below(32);

    #[inline]
    fn try_new_span(lo: u32, len: u32, ctxt: u32, parent: u32) -> Option<Span> {
        if Self::LEN.too_big(len) | ctxt | Self::PARENT.too_big(parent) == 0 {
            Some(Span(
                Self::PREFIX.set(Self::PREFIX_VALUE)
                    | Self::LEN.set(len)
                    | Self::PARENT.set(parent)
                    | Self::LO.set(lo),
            ))
        } else {
            None
        }
    }

    #[inline]
    fn data(self) -> SpanData {
        SpanData {
            lo: BytePos(self.lo),
            hi: BytePos(self.lo.debug_strict_add(self.len)),
            ctxt: SyntaxContext::root(),
            parent: Some(SpanParent::from_u32(self.parent)),
        }
    }

    #[inline]
    fn from_span(span: Span) -> InlineParent {
        let u = span.0;
        Self { lo: Self::LO.get(u), len: Self::LEN.get(u), parent: Self::PARENT.get(u) }
    }
}
const _: () = InlineParent::LO.assert_is_bottom();

impl InlinePair {
    const PREFIX_VALUE: u32 = 0b10;
    const PREFIX: SpanField = SpanField::top(2);
    const LEN: SpanField = Self::PREFIX.below(7);
    const CTXT: SpanField = Self::LEN.below(15);
    const PARENT: SpanField = Self::CTXT.below(16);
    const LO: SpanField = Self::PARENT.below(24);

    #[inline]
    fn try_new_span(lo: u32, len: u32, ctxt: u32, parent: u32) -> Option<Span> {
        if Self::LO.too_big(lo)
            | Self::LEN.too_big(len)
            | Self::CTXT.too_big(ctxt)
            | Self::PARENT.too_big(parent)
            == 0
        {
            Some(Span(
                Self::PREFIX.set(Self::PREFIX_VALUE)
                    | Self::LEN.set(len)
                    | Self::CTXT.set(ctxt)
                    | Self::PARENT.set(parent)
                    | Self::LO.set(lo),
            ))
        } else {
            None
        }
    }

    #[inline]
    fn data(self) -> SpanData {
        SpanData {
            lo: BytePos(self.lo),
            hi: BytePos(self.lo.debug_strict_add(self.len)),
            ctxt: SyntaxContext::from_u32(self.ctxt),
            parent: Some(SpanParent::from_u32(self.parent)),
        }
    }

    #[inline]
    fn from_span(span: Span) -> InlinePair {
        let u = span.0;
        Self {
            lo: Self::LO.get(u),
            len: Self::LEN.get(u),
            ctxt: Self::CTXT.get(u),
            parent: Self::PARENT.get(u),
        }
    }
}
const _: () = InlinePair::LO.assert_is_bottom();

impl Interned {
    const PREFIX_VALUE: u32 = 0b1110;
    const PREFIX: SpanField = SpanField::top(4);
    const CTXT: SpanField = Self::PREFIX.below(28);
    const INDEX: SpanField = Self::CTXT.below(32);

    #[inline]
    fn new_span(ctxt: u32, index: u32) -> Span {
        Span(Self::PREFIX.set(Self::PREFIX_VALUE) | Self::CTXT.set(ctxt) | Self::INDEX.set(index))
    }

    #[inline]
    fn data(self) -> SpanData {
        #[cold]
        #[inline(never)]
        fn interned(index: u32) -> SpanDataNoCtxt {
            with_span_interner(|interner| interner.spans[index as usize])
        }

        let SpanDataNoCtxt { lo, hi, parent } = interned(self.index);
        SpanData { lo, hi, ctxt: SyntaxContext::from_u32(self.ctxt), parent }
    }

    #[inline]
    fn from_span(span: Span) -> Interned {
        let u = span.0;
        Self { ctxt: Self::CTXT.get(u), index: Self::INDEX.get(u) }
    }
}
const _: () = Interned::INDEX.assert_is_bottom();

impl ForeignRoot {
    const PREFIX_VALUE: u32 = 0b11110;
    const PREFIX: SpanField = SpanField::top(5);
    const LEN: SpanField = Self::PREFIX.below(11);
    const PARENT: SpanField = Self::LEN.below(16);
    const LO: SpanField = Self::PARENT.below(32);

    #[inline]
    fn try_new_span(lo: u32, len: u32, ctxt: u32, parent: u32) -> Option<Span> {
        if Self::LEN.too_big(len) | ctxt | Self::PARENT.too_big(parent) == 0 {
            Some(Span(
                Self::PREFIX.set(Self::PREFIX_VALUE)
                    | Self::LEN.set(len)
                    | Self::PARENT.set(parent)
                    | Self::LO.set(lo),
            ))
        } else {
            None
        }
    }

    #[inline]
    fn data(self) -> SpanData {
        SpanData {
            lo: BytePos(self.lo),
            hi: BytePos(self.lo.debug_strict_add(self.len)),
            ctxt: SyntaxContext::root(),
            parent: Some(SpanParent::from_foreign_number(self.parent)),
        }
    }

    #[inline]
    fn from_span(span: Span) -> ForeignRoot {
        let u = span.0;
        Self { lo: Self::LO.get(u), len: Self::LEN.get(u), parent: Self::PARENT.get(u) }
    }
}
const _: () = ForeignRoot::LO.assert_is_bottom();

impl ForeignPair {
    const PREFIX_VALUE: u32 = 0b11111;
    const PREFIX: SpanField = SpanField::top(5);
    const LEN: SpanField = Self::PREFIX.below(7);
    const CTXT: SpanField = Self::LEN.below(14);
    const PARENT: SpanField = Self::CTXT.below(14);
    const LO: SpanField = Self::PARENT.below(24);

    #[inline]
    fn try_new_span(lo: u32, len: u32, ctxt: u32, parent: u32) -> Option<Span> {
        if Self::LO.too_big(lo)
            | Self::LEN.too_big(len)
            | Self::CTXT.too_big(ctxt)
            | Self::PARENT.too_big(parent)
            == 0
        {
            Some(Span(
                Self::PREFIX.set(Self::PREFIX_VALUE)
                    | Self::LEN.set(len)
                    | Self::CTXT.set(ctxt)
                    | Self::PARENT.set(parent)
                    | Self::LO.set(lo),
            ))
        } else {
            None
        }
    }

    #[inline]
    fn data(self) -> SpanData {
        SpanData {
            lo: BytePos(self.lo),
            hi: BytePos(self.lo.debug_strict_add(self.len)),
            ctxt: SyntaxContext::from_u32(self.ctxt),
            parent: Some(SpanParent::from_foreign_number(self.parent)),
        }
    }

    #[inline]
    fn from_span(span: Span) -> ForeignPair {
        let u = span.0;
        Self {
            lo: Self::LO.get(u),
            len: Self::LEN.get(u),
            ctxt: Self::CTXT.get(u),
            parent: Self::PARENT.get(u),
        }
    }
}
const _: () = ForeignPair::LO.assert_is_bottom();

/// Values of this type should never actually be materialized, because they are just temporaries
/// and `Span::kind` is inlined.
enum SpanKind {
    InlineCtxt(InlineCtxt),
    InlineParent(InlineParent),
    InlinePair(InlinePair),
    Interned(Interned),
    ForeignRoot(ForeignRoot),
    ForeignPair(ForeignPair),
}

/// The dummy span has zero position, length, and context, and no parent.
pub const DUMMY_SP: Span = InlineCtxt::try_new_span(0, 0, 0).unwrap();

impl Span {
    /// Create a new `Span`, handling the invalid case where `lo > hi` by swapping.
    ///
    /// If possible, ensure that `lo <= hi`, and call `Span::new_ordered` instead.
    #[inline]
    pub fn new(
        mut lo: BytePos,
        mut hi: BytePos,
        ctxt: SyntaxContext,
        parent: Option<SpanParent>,
    ) -> Self {
        if lo > hi {
            std::mem::swap(&mut lo, &mut hi);
        }
        Span::new_ordered(lo, hi, ctxt, parent)
    }

    /// Create a new `Span`.
    ///
    /// This requires that `lo <= hi`.
    #[inline]
    pub fn new_ordered(
        lo: BytePos,
        hi: BytePos,
        ctxt: SyntaxContext,
        parent: Option<SpanParent>,
    ) -> Self {
        #[cold]
        #[inline(never)]
        fn interned(lo: BytePos, hi: BytePos, ctxt: u32, parent: Option<SpanParent>) -> Span {
            // Interned.
            assert_eq!(Interned::CTXT.too_big(ctxt), 0); // this is a hard limit, with no fallback
            let index =
                with_span_interner(|interner| interner.intern(&SpanDataNoCtxt { lo, hi, parent }));
            Interned::new_span(ctxt, index)
        }

        debug_assert!(lo <= hi);

        let lo32 = lo.0;
        let (len, ctxt32) = (hi.0 - lo32, ctxt.as_u32());
        if let Some(parent) = parent {
            // Parents in other crates have the top bit set and never fit.
            if let Some(span) = Span::try_new_span_with_parent(lo32, len, ctxt32, parent.as_u32()) {
                // InlineParent or InlinePair.
                return span;
            }
            if let Some(span) = Span::try_new_span_with_foreign_parent(lo32, len, ctxt32, parent) {
                // ForeignRoot or ForeignPair.
                return span;
            }
        } else if let Some(span) = InlineCtxt::try_new_span(lo32, len, ctxt32) {
            // InlineCtxt.
            return span;
        }

        interned(lo, hi, ctxt32, parent)
    }

    /// Tries to create an `InlineParent` or `InlinePair` format span. Returns `None` if the fields
    /// won't fit.
    #[inline]
    fn try_new_span_with_parent(lo: u32, len: u32, ctxt: u32, parent: u32) -> Option<Self> {
        InlineParent::try_new_span(lo, len, ctxt, parent)
            .or_else(|| InlinePair::try_new_span(lo, len, ctxt, parent))
    }

    /// Tries to create a `ForeignRoot` or `ForeignPair` format span.
    #[inline]
    fn try_new_span_with_foreign_parent(
        lo: u32,
        len: u32,
        ctxt: u32,
        parent: SpanParent,
    ) -> Option<Self> {
        let number = parent.foreign_number()?;
        ForeignRoot::try_new_span(lo, len, ctxt, number)
            .or_else(|| ForeignPair::try_new_span(lo, len, ctxt, number))
    }

    #[inline]
    fn kind(self) -> SpanKind {
        let span64 = self.0;
        if InlineCtxt::PREFIX.get(span64) == InlineCtxt::PREFIX_VALUE {
            SpanKind::InlineCtxt(InlineCtxt::from_span(self))
        } else if InlineParent::PREFIX.get(span64) == InlineParent::PREFIX_VALUE {
            SpanKind::InlineParent(InlineParent::from_span(self))
        } else if InlinePair::PREFIX.get(span64) == InlinePair::PREFIX_VALUE {
            SpanKind::InlinePair(InlinePair::from_span(self))
        } else if Interned::PREFIX.get(span64) == Interned::PREFIX_VALUE {
            SpanKind::Interned(Interned::from_span(self))
        } else if ForeignRoot::PREFIX.get(span64) == ForeignRoot::PREFIX_VALUE {
            SpanKind::ForeignRoot(ForeignRoot::from_span(self))
        } else {
            SpanKind::ForeignPair(ForeignPair::from_span(self))
        }
    }

    #[inline]
    pub fn data(self) -> SpanData {
        let data = self.data_untracked();
        if let Some(parent) = data.parent {
            track_parent(parent);
        }
        data
    }

    /// Internal function to translate between an encoded span and the expanded representation.
    /// This function must not be used outside the incremental engine.
    #[inline]
    pub fn data_untracked(self) -> SpanData {
        match self.kind() {
            SpanKind::InlineCtxt(span) => span.data(),
            SpanKind::InlineParent(span) => span.data(),
            SpanKind::InlinePair(span) => span.data(),
            SpanKind::Interned(span) => span.data(),
            SpanKind::ForeignRoot(span) => span.data(),
            SpanKind::ForeignPair(span) => span.data(),
        }
    }

    /// Returns `true` if this span comes from any kind of macro, desugaring or inlining.
    #[inline]
    pub fn from_expansion(self) -> bool {
        !self.ctxt().is_root()
    }

    /// Returns `true` if this is a dummy span with lo=0, hi=0. Any context value is allowed, which
    /// means it's not the same as an equality comparison with `DUMMY_SP`.
    #[inline]
    pub fn is_dummy(self) -> bool {
        match self.kind() {
            SpanKind::InlineCtxt(span) => span.lo == 0 && span.len == 0,
            SpanKind::InlineParent(span) => span.lo == 0 && span.len == 0,
            SpanKind::InlinePair(span) => span.lo == 0 && span.len == 0,
            SpanKind::Interned(span) => span.data().is_dummy(),
            SpanKind::ForeignRoot(span) => span.lo == 0 && span.len == 0,
            SpanKind::ForeignPair(span) => span.lo == 0 && span.len == 0,
        }
    }

    #[inline]
    pub fn map_ctxt(self, map: impl FnOnce(SyntaxContext) -> SyntaxContext) -> Span {
        let data = match self.kind() {
            SpanKind::InlineCtxt(span) => {
                // This format occurs 1-2 orders of magnitude more often than others (#125017),
                // so it makes sense to micro-optimize it to avoid `span.data()` and `Span::new()`.
                let new_ctxt = map(SyntaxContext::from_u32(span.ctxt));
                let new_ctxt32 = new_ctxt.as_u32();
                return if let Some(span) = InlineCtxt::try_new_span(span.lo, span.len, new_ctxt32) {
                    span
                } else {
                    span.data().with_ctxt(new_ctxt)
                };
            }
            SpanKind::InlineParent(span) => span.data(),
            SpanKind::InlinePair(span) => span.data(),
            SpanKind::Interned(span) => span.data(),
            SpanKind::ForeignRoot(span) => span.data(),
            SpanKind::ForeignPair(span) => span.data(),
        };

        data.with_ctxt(map(data.ctxt))
    }

    /// This function is used as a fast path when decoding the full `SpanData` is not necessary.
    /// It's a cut-down version of `data_untracked` and doesn't require taking the interner lock.
    #[inline]
    pub fn ctxt(self) -> SyntaxContext {
        SyntaxContext::from_u32(match self.kind() {
            SpanKind::InlineCtxt(span) => span.ctxt,
            SpanKind::InlineParent(_span) => return SyntaxContext::root(),
            SpanKind::InlinePair(span) => span.ctxt,
            SpanKind::Interned(span) => span.ctxt,
            SpanKind::ForeignRoot(_span) => return SyntaxContext::root(),
            SpanKind::ForeignPair(span) => span.ctxt,
        })
    }

    #[inline]
    pub fn with_parent(self, parent: Option<LocalDefId>) -> Span {
        let data = match self.kind() {
            SpanKind::InlineCtxt(span) => {
                // This format occurs 1-2 orders of magnitude more often than others (#126544),
                // so it makes sense to micro-optimize it to avoid `span.data()`.
                match parent {
                    None => return self,
                    Some(parent)
                        if let Some(span) = Span::try_new_span_with_parent(
                            span.lo,
                            span.len,
                            span.ctxt,
                            parent.local_def_index.as_u32(),
                        ) =>
                    {
                        return span;
                    }
                    _ => span.data(),
                }
            }
            SpanKind::InlineParent(span) => span.data(),
            SpanKind::InlinePair(span) => span.data(),
            SpanKind::Interned(span) => span.data(),
            SpanKind::ForeignRoot(span) => span.data(),
            SpanKind::ForeignPair(span) => span.data(),
        };

        if let Some(old_parent) = data.parent {
            track_parent(old_parent);
        }
        data.with_parent(parent.map(SpanParent::local))
    }

    #[inline]
    pub fn parent(self) -> Option<SpanParent> {
        let to_parent = |parent| Some(SpanParent::from_u32(parent));
        match self.kind() {
            SpanKind::InlineCtxt(_span) => None,
            SpanKind::InlineParent(span) => to_parent(span.parent),
            SpanKind::InlinePair(span) => to_parent(span.parent),
            SpanKind::Interned(span) => span.data().parent,
            SpanKind::ForeignRoot(span) => Some(SpanParent::from_foreign_number(span.parent)),
            SpanKind::ForeignPair(span) => Some(SpanParent::from_foreign_number(span.parent)),
        }
    }

    #[inline]
    pub(crate) fn to_raw_span(self) -> RawSpan {
        RawSpan(self.0)
    }

    #[inline]
    pub fn from_raw_span(RawSpan(a): RawSpan) -> Span {
        Span(a)
    }
}

/// Span wrapper that provides equality and ordering based only on the `lo`/`hi` fields. Exists
/// because `Span` doesn't impl `PartialOrd`/`Ord` due to the `ctxt` and `parent` fields being
/// unorderable. Useful when storing things in source code order, e.g. in a `BTreeMap<OrdSpan, T>`.
#[derive(Clone, Copy, Debug)]
pub struct OrdSpan(pub Span);

impl PartialEq for OrdSpan {
    fn eq(&self, rhs: &Self) -> bool {
        // Ignores `ctxt` and `parent` because they are unorderable.
        self.0.lo_hi() == rhs.0.lo_hi()
    }
}

impl Eq for OrdSpan {}

impl PartialOrd for OrdSpan {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.cmp(rhs))
    }
}

impl Ord for OrdSpan {
    fn cmp(&self, rhs: &Self) -> Ordering {
        // Ignores `ctxt` and `parent` because they are unorderable.
        self.0.lo_hi().cmp(&rhs.0.lo_hi())
    }
}

// `OrdSpan` is typically stored in types that rely on ordering, such as `BTreeMap` or `SortedMap`.
// Hashing shouldn't be necessary.
impl !Hash for OrdSpan {}

/// A span without a parent. It exists for cases where a span is used as a key before AST lowering
/// (when there are few parents) and then later is looked up after lowering (when most parents are
/// are added). It makes it impossible to forget to strip the parent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, StableHash)]
pub struct ParentlessSpan(Span);

impl ParentlessSpan {
    pub fn new(span: Span) -> ParentlessSpan {
        ParentlessSpan(span.with_parent(None))
    }

    /// Returns the parentless span as a `Span`.
    pub fn span(self) -> Span {
        self.0
    }
}

/// `SpanData` minus the `ctxt` field. This is what we actually intern, because we can always store
/// ctxt inline in `Span`.
#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct SpanDataNoCtxt {
    lo: BytePos,
    hi: BytePos,
    parent: Option<SpanParent>,
}

#[derive(Default)]
pub(crate) struct SpanInterner {
    spans: FxIndexSet<SpanDataNoCtxt>,
    /// Definitions of other crates that spans are relative to, with their start.
    foreign_parents: FxIndexMap<DefId, BytePos>,
}

/// Records a dependency on the position of the definition that a span is relative to.
#[inline]
fn track_parent(parent: SpanParent) {
    #[cold]
    #[inline(never)]
    fn foreign(parent: SpanParent) {
        (*FOREIGN_SPAN_TRACK)(parent.def_id())
    }

    match parent.as_local() {
        Some(parent) => (*SPAN_TRACK)(parent),
        None => foreign(parent),
    }
}

// `SpanData` is returned in registers by `Span::data`.
const _: () = assert!(size_of::<SpanData>() == 16);

rustc_index::newtype_index! {
    /// The definition that a span is relative to in incremental compilation. A local definition
    /// is its index. With the top bit set, it is the number of a definition of another crate in
    /// the table of the session. 4 bytes, so that `SpanData` stays 16 bytes.
    #[debug_format = "SpanParent({})"]
    pub struct SpanParent {}
}

impl SpanParent {
    const FOREIGN: u32 = 1 << 31;

    #[inline]
    pub fn local(def_id: LocalDefId) -> SpanParent {
        let index = def_id.local_def_index.as_u32();
        debug_assert!(index & Self::FOREIGN == 0);
        SpanParent::from_u32(index)
    }

    #[inline]
    fn from_foreign_number(number: u32) -> SpanParent {
        SpanParent::from_u32(number | Self::FOREIGN)
    }

    /// The number in the table of definitions of other crates.
    #[inline]
    fn foreign_number(self) -> Option<u32> {
        let value = self.as_u32();
        (value & Self::FOREIGN != 0).then_some(value & !Self::FOREIGN)
    }

    #[inline]
    pub fn as_local(self) -> Option<LocalDefId> {
        let index = self.as_u32();
        (index & Self::FOREIGN == 0)
            .then(|| LocalDefId { local_def_index: DefIndex::from_u32(index) })
    }

    pub fn def_id(self) -> DefId {
        match self.as_local() {
            Some(def_id) => def_id.to_def_id(),
            None => self.foreign().0,
        }
    }

    /// The definition of another crate and where it starts.
    pub fn foreign(self) -> (DefId, BytePos) {
        let number = (self.as_u32() & !Self::FOREIGN) as usize;
        with_span_interner(|interner| {
            let (&def_id, &lo) = interner.foreign_parents.get_index(number).unwrap();
            (def_id, lo)
        })
    }

    /// Records where a definition of another crate starts that spans are relative to.
    pub fn new_foreign(def_id: DefId, lo: BytePos) -> SpanParent {
        with_span_interner(|interner| {
            let (number, old) = interner.foreign_parents.insert_full(def_id, lo);
            debug_assert!(old.is_none_or(|old| old == lo));
            SpanParent::from_u32(number as u32 | Self::FOREIGN)
        })
    }

    /// A definition of another crate that spans were made relative to, and where it starts.
    pub fn find_foreign(def_id: DefId) -> Option<(SpanParent, BytePos)> {
        with_span_interner(|interner| {
            let (number, _, &lo) = interner.foreign_parents.get_full(&def_id)?;
            Some((SpanParent::from_u32(number as u32 | Self::FOREIGN), lo))
        })
    }
}

impl SpanInterner {
    fn intern(&mut self, span_data_no_ctxt: &SpanDataNoCtxt) -> u32 {
        let (index, _) = self.spans.insert_full(*span_data_no_ctxt);
        index as u32
    }
}

// If an interner exists, return it. Otherwise, prepare a fresh one.
#[inline]
fn with_span_interner<T, F: FnOnce(&mut SpanInterner) -> T>(f: F) -> T {
    crate::with_session_globals(|session_globals| f(&mut session_globals.span_interner.lock()))
}
