use rustc_hir::def::CtorOf;
use rustc_index::Idx;
use rustc_serialize::Encoder as _;

use crate::rmeta::decoder::MetaBlob;
use crate::rmeta::link::{CellKind, OldTables};
use crate::rmeta::remapped_def_id::RemappedRawDefId;
use crate::rmeta::*;

const SPARSE_BLOCK_LEN: usize = 64;
const SPARSE_INDEX_BYTES: usize = 12;

pub(super) trait IsDefault: Default {
    fn is_default(&self) -> bool;
}

impl<T> IsDefault for Option<T> {
    fn is_default(&self) -> bool {
        self.is_none()
    }
}

impl IsDefault for AttrFlags {
    fn is_default(&self) -> bool {
        self.is_empty()
    }
}

impl IsDefault for bool {
    fn is_default(&self) -> bool {
        !self
    }
}

impl IsDefault for u32 {
    fn is_default(&self) -> bool {
        *self == 0
    }
}

impl IsDefault for u64 {
    fn is_default(&self) -> bool {
        *self == 0
    }
}

impl<T> IsDefault for LazyArray<T> {
    fn is_default(&self) -> bool {
        self.num_elems == 0
    }
}

/// Helper trait, for encoding to, and decoding from, a fixed number of bytes.
/// Used mainly for Lazy positions and lengths.
///
/// Invariant: `Self::default()` should encode as `[0; BYTE_LEN]`,
/// but this has no impact on safety.
/// In debug builds, this invariant is checked in `[TableBuilder::set]`
pub(super) trait FixedSizeEncoding: IsDefault {
    /// This should be `[u8; BYTE_LEN]`;
    /// Cannot use an associated `const BYTE_LEN: usize` instead due to const eval limitations.
    type ByteArray;

    /// How the bytes have to be treated when they are moved to another metadata file.
    const KIND: CellKind = CellKind::Byte;

    fn from_bytes(b: &Self::ByteArray) -> Self;
    fn write_to_bytes(self, b: &mut Self::ByteArray);
}

impl FixedSizeEncoding for u64 {
    const KIND: CellKind = CellKind::U64;
    type ByteArray = [u8; 8];

    #[inline]
    fn from_bytes(b: &[u8; 8]) -> Self {
        Self::from_le_bytes(*b)
    }

    #[inline]
    fn write_to_bytes(self, b: &mut [u8; 8]) {
        *b = self.to_le_bytes();
    }
}

macro_rules! fixed_size_enum {
    ($ty:ty { $(($($pat:tt)*))* } $( unreachable { $(($($upat:tt)*))+ } )?) => {
        impl FixedSizeEncoding for Option<$ty> {
            type ByteArray = [u8;1];

            #[inline]
            fn from_bytes(b: &[u8;1]) -> Self {
                use $ty::*;
                if b[0] == 0 {
                    return None;
                }
                match b[0] - 1 {
                    $(${index()} => Some($($pat)*),)*
                    _ => panic!("Unexpected {} code: {:?}", stringify!($ty), b[0]),
                }
            }

            #[inline]
            fn write_to_bytes(self, b: &mut [u8;1]) {
                use $ty::*;
                b[0] = match self {
                    None => unreachable!(),
                    $(Some($($pat)*) => 1 + ${index()},)*
                    $(Some($($($upat)*)|+) => unreachable!(),)?
                }
            }
        }
    }
}

macro_rules! defaulted_enum {
    ($ty:ty { $(($($pat:tt)*))* } $( unreachable { $(($($upat:tt)*))+ } )?) => {
        impl FixedSizeEncoding for $ty {
            type ByteArray = [u8; 1];

            #[inline]
            fn from_bytes(b: &[u8; 1]) -> Self {
                use $ty::*;
                let val = match b[0] {
                    $(${index()} => $($pat)*,)*
                    _ => panic!("Unexpected {} code: {:?}", stringify!($ty), b[0]),
                };
                // Make sure the first entry is always the default value,
                // and none of the other values are the default value
                debug_assert_ne!((b[0] != 0), IsDefault::is_default(&val));
                val
            }

            #[inline]
            fn write_to_bytes(self, b: &mut [u8; 1]) {
                debug_assert!(!IsDefault::is_default(&self));
                use $ty::*;
                b[0] = match self {
                    $($($pat)* => ${index()},)*
                    $($($($upat)*)|+ => unreachable!(),)?
                };
                debug_assert_ne!(b[0], 0);
            }
        }
        impl IsDefault for $ty {
            fn is_default(&self) -> bool {
                <$ty as Default>::default() == *self
            }
        }
    }
}

// Ensure that we get a compilation error if MacroKinds gets extended without updating metadata.
const _: () = assert!(MacroKinds::DERIVE_ATTR_BANG.is_all());

fixed_size_enum! {
    DefKind {
        ( Mod                                      )
        ( Struct                                   )
        ( Union                                    )
        ( Enum                                     )
        ( Variant                                  )
        ( Trait                                    )
        ( TyAlias                                  )
        ( ForeignTy                                )
        ( TraitAlias                               )
        ( AssocTy                                  )
        ( TyParam                                  )
        ( Fn                                       )
        ( Const                                    )
        ( ConstParam                               )
        ( AssocFn                                  )
        ( AssocConst                               )
        ( ExternCrate                              )
        ( Use                                      )
        ( ForeignMod                               )
        ( AnonConst                                )
        ( OpaqueTy                                 )
        ( Field                                    )
        ( LifetimeParam                            )
        ( GlobalAsm                                )
        ( Impl { of_trait: false }                 )
        ( Impl { of_trait: true }                  )
        ( Closure                                  )
        ( Static { safety: hir::Safety::Unsafe, mutability: ast::Mutability::Not, nested: false } )
        ( Static { safety: hir::Safety::Safe, mutability: ast::Mutability::Not, nested: false } )
        ( Static { safety: hir::Safety::Unsafe, mutability: ast::Mutability::Mut, nested: false } )
        ( Static { safety: hir::Safety::Safe, mutability: ast::Mutability::Mut, nested: false } )
        ( Static { safety: hir::Safety::Unsafe, mutability: ast::Mutability::Not, nested: true } )
        ( Static { safety: hir::Safety::Safe, mutability: ast::Mutability::Not, nested: true } )
        ( Static { safety: hir::Safety::Unsafe, mutability: ast::Mutability::Mut, nested: true } )
        ( Static { safety: hir::Safety::Safe, mutability: ast::Mutability::Mut, nested: true } )
        ( Ctor(CtorOf::Struct, CtorKind::Fn)       )
        ( Ctor(CtorOf::Struct, CtorKind::Const)    )
        ( Ctor(CtorOf::Variant, CtorKind::Fn)      )
        ( Ctor(CtorOf::Variant, CtorKind::Const)   )
        ( Macro(MacroKinds::BANG)                  )
        ( Macro(MacroKinds::ATTR)                  )
        ( Macro(MacroKinds::DERIVE)                )
        ( Macro(MacroKinds::ATTR_BANG)             )
        ( Macro(MacroKinds::DERIVE_ATTR)           )
        ( Macro(MacroKinds::DERIVE_BANG)           )
        ( Macro(MacroKinds::DERIVE_ATTR_BANG)      )
        ( SyntheticCoroutineBody                   )
        ( TestBinderConstraints                    )
    } unreachable {
        ( Macro(_)                                 )
    }
}

defaulted_enum! {
    hir::Defaultness {
        ( Final                        )
        ( Default { has_value: false } )
        ( Default { has_value: true }  )
    }
}

defaulted_enum! {
    ty::Asyncness {
        ( No  )
        ( Yes )
    }
}

defaulted_enum! {
    hir::Constness {
        ( Const { always: false } )
        ( NotConst )
        ( Const { always: true } )
    }
}

defaulted_enum! {
    hir::Safety {
        ( Unsafe )
        ( Safe   )
    }
}

fixed_size_enum! {
    hir::CoroutineKind {
        ( Coroutine(hir::Movability::Movable)                                          )
        ( Coroutine(hir::Movability::Static)                                           )
        ( Desugared(hir::CoroutineDesugaring::Gen, hir::CoroutineSource::Block)        )
        ( Desugared(hir::CoroutineDesugaring::Gen, hir::CoroutineSource::Fn)           )
        ( Desugared(hir::CoroutineDesugaring::Gen, hir::CoroutineSource::Closure)      )
        ( Desugared(hir::CoroutineDesugaring::Async, hir::CoroutineSource::Block)      )
        ( Desugared(hir::CoroutineDesugaring::Async, hir::CoroutineSource::Fn)         )
        ( Desugared(hir::CoroutineDesugaring::Async, hir::CoroutineSource::Closure)    )
        ( Desugared(hir::CoroutineDesugaring::AsyncGen, hir::CoroutineSource::Block)   )
        ( Desugared(hir::CoroutineDesugaring::AsyncGen, hir::CoroutineSource::Fn)      )
        ( Desugared(hir::CoroutineDesugaring::AsyncGen, hir::CoroutineSource::Closure) )
    }
}

fixed_size_enum! {
    MacroKind {
        ( Attr   )
        ( Bang   )
        ( Derive )
    }
}

// We directly encode RawDefId because using a `LazyValue` would incur a 50% overhead in the worst case.
impl FixedSizeEncoding for Option<RemappedRawDefId> {
    const KIND: CellKind = CellKind::RawDefId;
    type ByteArray = [u8; 8];

    #[inline]
    fn from_bytes(encoded: &[u8; 8]) -> Self {
        let (index, krate) = decode_interleaved(encoded);
        let krate = u32::from_le_bytes(krate);
        if krate == 0 {
            return None;
        }
        let index = u32::from_le_bytes(index);

        Some(RemappedRawDefId::new_unchecked(krate - 1, index))
    }

    #[inline]
    fn write_to_bytes(self, dest: &mut [u8; 8]) {
        match self {
            None => unreachable!(),
            Some(id) => {
                let (krate, index) = id.decompose();
                debug_assert!(krate < u32::MAX);
                // CrateNum is less than `CrateNum::MAX_AS_U32`.
                let krate = (krate + 1).to_le_bytes();
                let index = index.to_le_bytes();

                // CrateNum is usually much smaller than the index within the crate, so put it in
                // the second slot.
                encode_interleaved(index, krate, dest);
            }
        }
    }
}

impl FixedSizeEncoding for AttrFlags {
    type ByteArray = [u8; 1];

    #[inline]
    fn from_bytes(b: &[u8; 1]) -> Self {
        AttrFlags::from_bits_truncate(b[0])
    }

    #[inline]
    fn write_to_bytes(self, b: &mut [u8; 1]) {
        debug_assert!(!self.is_default());
        b[0] = self.bits();
    }
}

impl FixedSizeEncoding for bool {
    type ByteArray = [u8; 1];

    #[inline]
    fn from_bytes(b: &[u8; 1]) -> Self {
        b[0] != 0
    }

    #[inline]
    fn write_to_bytes(self, b: &mut [u8; 1]) {
        debug_assert!(!self.is_default());
        b[0] = self as u8
    }
}

// NOTE(eddyb) there could be an impl for `usize`, which would enable a more
// generic `LazyValue<T>` impl, but in the general case we might not need / want
// to fit every `usize` in `u32`.
impl<T> FixedSizeEncoding for Option<LazyValue<T>> {
    const KIND: CellKind = CellKind::Position;
    type ByteArray = [u8; 8];

    #[inline]
    fn from_bytes(b: &[u8; 8]) -> Self {
        let position = NonZero::new(u64::from_bytes(b) as usize)?;
        Some(LazyValue::from_position(position))
    }

    #[inline]
    fn write_to_bytes(self, b: &mut [u8; 8]) {
        match self {
            None => unreachable!(),
            Some(lazy) => {
                let position = lazy.position.get();
                let position: u64 = position.try_into().unwrap();
                position.write_to_bytes(b)
            }
        }
    }
}

impl<T> LazyArray<T> {
    #[inline]
    fn write_to_bytes_impl(self, dest: &mut [u8; 16]) {
        // The position of an empty array does not matter, and it can be at the end of the block it
        // belongs to, which would make it look like a position in the next one.
        let position = if self.num_elems == 0 { 1 } else { self.position.get() as u64 };
        let position = position.to_le_bytes();
        let len = (self.num_elems as u64).to_le_bytes();

        encode_interleaved(position, len, dest)
    }

    fn from_bytes_impl(position: &[u8; 8], meta: &[u8; 8]) -> Option<LazyArray<T>> {
        let position = NonZero::new(u64::from_bytes(position) as usize)?;
        let len = u64::from_bytes(meta) as usize;
        Some(LazyArray::from_position_and_num_elems(position, len))
    }
}

// Interleaving the bytes of the two integers exposes trailing bytes in the first integer
// to the varint scheme that we use for tables.
#[inline]
fn decode_interleaved<const N: usize, const M: usize>(encoded: &[u8; N]) -> ([u8; M], [u8; M]) {
    assert_eq!(M * 2, N);
    let mut first = [0u8; M];
    let mut second = [0u8; M];
    for i in 0..M {
        first[i] = encoded[2 * i];
        second[i] = encoded[2 * i + 1];
    }
    (first, second)
}

// Element width is selected at runtime on a per-table basis by omitting trailing
// zero bytes in table elements. This works very naturally when table elements are
// simple numbers but sometimes we have a pair of integers. If naively encoded, the second element
// would shield the trailing zeroes in the first. Interleaving the bytes exposes trailing zeroes in
// both to the optimization.
//
// Prefer passing a and b such that `b` is usually smaller.
#[inline]
fn encode_interleaved<const N: usize, const M: usize>(a: [u8; M], b: [u8; M], dest: &mut [u8; N]) {
    assert_eq!(M * 2, N);
    for i in 0..M {
        dest[2 * i] = a[i];
        dest[2 * i + 1] = b[i];
    }
}

impl<T> FixedSizeEncoding for LazyArray<T> {
    const KIND: CellKind = CellKind::PositionAndLen;
    type ByteArray = [u8; 16];

    #[inline]
    fn from_bytes(b: &[u8; 16]) -> Self {
        let (position, meta) = decode_interleaved(b);

        if meta == [0; 8] {
            return Default::default();
        }
        LazyArray::from_bytes_impl(&position, &meta).unwrap()
    }

    #[inline]
    fn write_to_bytes(self, b: &mut [u8; 16]) {
        assert!(!self.is_default());
        self.write_to_bytes_impl(b)
    }
}

impl<T> FixedSizeEncoding for Option<LazyArray<T>> {
    const KIND: CellKind = CellKind::PositionAndLen;
    type ByteArray = [u8; 16];

    #[inline]
    fn from_bytes(b: &[u8; 16]) -> Self {
        let (position, meta) = decode_interleaved(b);

        LazyArray::from_bytes_impl(&position, &meta)
    }

    #[inline]
    fn write_to_bytes(self, b: &mut [u8; 16]) {
        match self {
            None => unreachable!(),
            Some(lazy) => lazy.write_to_bytes_impl(b),
        }
    }
}

/// Helper for constructing a table's serialization (also see `Table`).
pub(super) struct TableBuilder<IdxEncode: Idx, IdxDecode: Idx, T: FixedSizeEncoding> {
    width: usize,
    blocks: IndexVec<IdxEncode, T::ByteArray>,
    /// The cells that were set, if the rest comes from the previous session.
    changes: Option<Vec<(u32, T::ByteArray)>>,
    /// The finished table: its bytes, `width_and_sparse` and length.
    ready: Option<(Vec<u8>, usize, usize)>,
    _marker: PhantomData<(IdxDecode, T)>,
}

impl<Ie: Idx, Id: Idx, T: FixedSizeEncoding> Default for TableBuilder<Ie, Id, T> {
    fn default() -> Self {
        TableBuilder {
            width: 0,
            blocks: Default::default(),
            changes: None,
            ready: None,
            _marker: PhantomData,
        }
    }
}

impl<Ie: Idx, Id: Idx, const N: usize, T> TableBuilder<Ie, Id, Option<T>>
where
    Option<T>: FixedSizeEncoding<ByteArray = [u8; N]>,
{
    pub(crate) fn set_some(&mut self, i: Ie, value: T) {
        self.set(i, Some(value))
    }
}

impl<Ie: Idx, Id: Idx, const N: usize, T: FixedSizeEncoding<ByteArray = [u8; N]>>
    TableBuilder<Ie, Id, T>
{
    /// Sets the table value if it is not default.
    /// ATTENTION: For optimization default values are simply ignored by this function, because
    /// right now metadata tables never need to reset non-default values to default. If such need
    /// arises in the future then a new method (e.g. `clear` or `reset`) will need to be introduced
    /// for doing that explicitly.
    pub(crate) fn set(&mut self, i: Ie, value: T) {
        #[cfg(debug_assertions)]
        {
            debug_assert!(
                T::from_bytes(&[0; N]).is_default(),
                "expected all-zeroes to decode to the default value, as per the invariant of FixedSizeEncoding"
            );
        }
        if !value.is_default() {
            assert!(self.ready.is_none(), "a table cell was set too late");
            if let Some(changes) = &mut self.changes {
                let mut block = [0; N];
                value.write_to_bytes(&mut block);
                changes.push((i.index() as u32, block));
                return;
            }
            let block = self.blocks.ensure_contains_elem(i, || [0; N]);
            value.write_to_bytes(block);
            if self.width != N {
                let width = N - trailing_zeros(block);
                self.width = self.width.max(width);
            }
        }
    }

    /// Must be called before any cell is set if [`Self::reuse`] is going to be called.
    pub(super) fn expect_reuse(&mut self) {
        self.changes = Some(Vec::new());
    }

    /// The fast path of [`Self::reuse`]: the bytes of the new table if it has the same layout as
    /// the old one, which is the case if the same cells are set.
    fn patch_old(
        changes: &[(u32, [u8; N])],
        table: u8,
        old: &OldTables<'_>,
    ) -> Option<(Vec<u8>, usize, usize)> {
        let [position, width_and_sparse, len] = old.place(table);
        let (width, sparse) = (width_and_sparse >> 1, width_and_sparse & 1 != 0);
        if width == 0 && changes.is_empty() {
            return Some((Vec::new(), width_and_sparse, len));
        }
        if !old.same_defs || width == 0 || width > 8 {
            return None;
        }
        // See `encode` for the format.
        let index_bytes =
            if sparse { len.div_ceil(SPARSE_BLOCK_LEN) * SPARSE_INDEX_BYTES } else { 0 };
        let index = &old.data[position..][..index_bytes];
        let bitmap_and_base = |block: usize| {
            let entry = &index[block * SPARSE_INDEX_BYTES..][..SPARSE_INDEX_BYTES];
            let bitmap = u64::from_le_bytes(entry[..8].try_into().unwrap());
            (bitmap, u32::from_le_bytes(entry[8..].try_into().unwrap()) as usize)
        };
        let cell_count = if sparse {
            let (bitmap, base) = bitmap_and_base(len.div_ceil(SPARSE_BLOCK_LEN) - 1);
            base + bitmap.count_ones() as usize
        } else {
            len
        };
        let size = index_bytes + cell_count * width;
        // With padding, so that cells can be accessed as a `u64`.
        let mut bytes = Vec::with_capacity(size + 8);
        bytes.extend_from_slice(&old.data[position..][..size]);
        bytes.extend_from_slice(&[0; 8]);

        // Where a cell is, if it is set.
        let find = |bytes: &[u8], i: u32| {
            let i = i as usize;
            if i >= len {
                return None;
            }
            if !sparse {
                let start = i * width;
                return bytes[start..start + width].iter().any(|&b| b != 0).then_some(start);
            }
            let (bitmap, base) = bitmap_and_base(i / SPARSE_BLOCK_LEN);
            let bit = 1u64 << (i % SPARSE_BLOCK_LEN);
            let before = base + (bitmap & (bit - 1)).count_ones() as usize;
            (bitmap & bit != 0).then_some(index_bytes + before * width)
        };
        let mut places = Vec::with_capacity(changes.len());
        for (i, value) in changes {
            if value[width..].iter().any(|&b| b != 0) {
                return None;
            }
            places.push(find(&bytes, *i)?);
        }
        let mut excluded = Vec::new();
        for &i in old.excluded(table) {
            if let Some(start) = find(&bytes, i) {
                changes.binary_search_by_key(&i, |change| change.0).ok()?;
                excluded.push(start);
            }
        }
        // The data that these refer to does not exist any more.
        for start in excluded {
            bytes[start..start + width].fill(0);
        }

        let mask = u64::MAX >> (64 - 8 * width);
        let get = |bytes: &[u8], start: usize| {
            u64::from_le_bytes(bytes[start..start + 8].try_into().unwrap())
        };
        match T::KIND {
            // The definitions have the same numbers.
            CellKind::Byte | CellKind::U64 | CellKind::RawDefId => {}
            CellKind::Position => {
                for start in (index_bytes..size).step_by(width) {
                    let cell = get(&bytes, start);
                    let position = cell & mask;
                    if position != 0 {
                        let new = old.position(position);
                        if new > mask {
                            return None;
                        }
                        let cell = cell & !mask | new;
                        bytes[start..start + 8].copy_from_slice(&cell.to_le_bytes());
                    }
                }
            }
            CellKind::PositionAndLen => {
                // The bytes of the position and of the length alternate.
                const POSITION: u64 = 0x00ff_00ff_00ff_00ff;
                let max = u64::MAX >> (64 - 8 * width.div_ceil(2));
                for start in (index_bytes..size).step_by(width) {
                    let cell = get(&bytes, start);
                    // Empty arrays have no real position.
                    if cell & mask & !POSITION != 0 {
                        let mut position = cell & mask & POSITION;
                        position = (position | position >> 8) & 0x0000_ffff_0000_ffff;
                        position = (position | position >> 16) & 0xffff_ffff;
                        let mut new = old.position(position);
                        if new > max {
                            return None;
                        }
                        new = (new | new << 16) & 0x0000_ffff_0000_ffff;
                        new = (new | new << 8) & POSITION;
                        let cell = cell & !(mask & POSITION) | new;
                        bytes[start..start + 8].copy_from_slice(&cell.to_le_bytes());
                    }
                }
            }
        }
        for ((_, value), start) in changes.iter().zip(places) {
            bytes[start..start + width].copy_from_slice(&value[..width]);
        }
        bytes.truncate(size);
        // The table could be narrower now.
        let mut cells = bytes[index_bytes..].chunks_exact(width);
        cells.any(|cell| cell[width - 1] != 0).then_some((bytes, width_and_sparse, len))
    }

    /// Adds the cells of the previous session that are still valid to those that were set in this
    /// session. The result is the same as if all of them had been set in this session.
    pub(super) fn reuse(&mut self, table: u8, old: &OldTables<'_>) {
        let mut changes = self.changes.take().expect("`expect_reuse` was not called");
        // The last one counts if a cell was set more than once.
        changes.reverse();
        changes.sort_by_key(|change| change.0);
        changes.dedup_by_key(|change| change.0);
        self.ready = Some(
            Self::patch_old(&changes, table, old)
                .unwrap_or_else(|| Self::finish(&Self::merge_old(changes, table, old))),
        );
    }

    /// All cells of the new table that are set, in order.
    fn merge_old(
        mut cells: Vec<(u32, [u8; N])>,
        table: u8,
        old: &OldTables<'_>,
    ) -> Vec<(u32, [u8; N])> {
        let [position, width_and_sparse, len] = old.place(table);
        let width = width_and_sparse >> 1;
        let mut excluded = old.excluded(table).to_vec();
        excluded.sort_unstable();
        let mut excluded = excluded.into_iter().peekable();

        // `RawDefId`, and positions with a length, alternate between the bytes of two numbers.
        let first = |block: &[u8; N]| {
            (0..N / 2).fold(0, |value, i| value | u64::from(block[2 * i]) << (8 * i))
        };
        let set_first = |block: &mut [u8; N], value: u64| {
            for i in 0..N / 2 {
                block[2 * i] = (value >> (8 * i)) as u8;
            }
        };
        let mut load = |i: usize, start: usize| {
            let i = i as u32;
            while excluded.next_if(|&e| e < i).is_some() {}
            if excluded.peek() == Some(&i) {
                return;
            }
            let Some(new) = old.def(i as usize) else { return };
            let mut block = [0; N];
            block[..width].copy_from_slice(&old.data[start..start + width]);
            if block == [0; N] {
                return;
            }
            match T::KIND {
                CellKind::Byte | CellKind::U64 => {}
                CellKind::Position => {
                    let value = u64::from_le_bytes(block[..].try_into().unwrap());
                    block.copy_from_slice(&old.position(value).to_le_bytes());
                }
                // Empty arrays have no real position.
                CellKind::PositionAndLen if (0..N / 2).all(|i| block[2 * i + 1] == 0) => {}
                CellKind::PositionAndLen => {
                    let position = old.position(first(&block));
                    set_first(&mut block, position);
                }
                CellKind::RawDefId => {
                    let krate = (0..N / 2)
                        .fold(0, |value, i| value | u32::from(block[2 * i + 1]) << (8 * i));
                    // The crate number is stored plus one.
                    if krate == LOCAL_CRATE.as_u32() + 1 {
                        let def = old.def(first(&block) as usize);
                        let def = def.expect("a table refers to a definition that is gone");
                        set_first(&mut block, def as u64);
                    }
                }
            }
            cells.push((new as u32, block));
        };
        if width_and_sparse & 1 != 0 {
            // See `encode` for the format.
            let mut start = position + len.div_ceil(SPARSE_BLOCK_LEN) * SPARSE_INDEX_BYTES;
            let index = &old.data[position..start];
            for (block, entry) in index.chunks_exact(SPARSE_INDEX_BYTES).enumerate() {
                let mut bitmap = u64::from_le_bytes(entry[..8].try_into().unwrap());
                while bitmap != 0 {
                    load(block * SPARSE_BLOCK_LEN + bitmap.trailing_zeros() as usize, start);
                    start += width;
                    bitmap &= bitmap - 1;
                }
            }
        } else {
            for i in 0..len {
                load(i, position + i * width);
            }
        }
        // Stable, because it is fast if there are long runs that are sorted already. New cells
        // come first.
        cells.sort_by_key(|cell| cell.0);
        cells.dedup_by_key(|cell| cell.0);
        cells
    }

    /// The same as `encode`, for a table of which only the cells that are set are known.
    fn finish(cells: &[(u32, [u8; N])]) -> (Vec<u8>, usize, usize) {
        let len = cells.last().map_or(0, |cell| cell.0 as usize + 1);
        let mut all = [0; N];
        for (_, block) in cells {
            for i in 0..N {
                all[i] |= block[i];
            }
        }
        let width = N - trailing_zeros(&all);
        let index_bytes = len.div_ceil(SPARSE_BLOCK_LEN) * SPARSE_INDEX_BYTES;
        let sparse = Self::is_sparse(len, width, || cells.len());
        let mut bytes = Vec::new();
        if sparse {
            bytes.reserve_exact(index_bytes + cells.len() * width);
            let mut base = 0u32;
            for block in 0..len.div_ceil(SPARSE_BLOCK_LEN) {
                let mut bitmap = 0u64;
                let mut next = base as usize;
                while let Some((i, _)) = cells.get(next)
                    && *i as usize / SPARSE_BLOCK_LEN == block
                {
                    bitmap |= 1 << (*i as usize % SPARSE_BLOCK_LEN);
                    next += 1;
                }
                bytes.extend_from_slice(&bitmap.to_le_bytes());
                bytes.extend_from_slice(&base.to_le_bytes());
                base = next as u32;
            }
            for (_, block) in cells {
                bytes.extend_from_slice(&block[..width]);
            }
        } else {
            bytes.resize(len * width, 0);
            for (i, block) in cells {
                bytes[*i as usize * width..][..width].copy_from_slice(&block[..width]);
            }
        }
        (bytes, (width << 1) | usize::from(sparse), len)
    }

    fn is_sparse(len: usize, width: usize, non_defaults: impl FnOnce() -> usize) -> bool {
        let index_bytes = len.div_ceil(SPARSE_BLOCK_LEN) * SPARSE_INDEX_BYTES;
        if index_bytes >= len * width {
            return false;
        }
        let non_defaults = non_defaults();
        // Use dense encoding when at least 75% of the entries are non-default.
        // This avoids sparse lookup overhead for tables with few default entries.
        len - non_defaults > len / 4
            && u32::try_from(non_defaults).is_ok()
            && index_bytes + non_defaults * width < len * width
    }

    pub(crate) fn encode(&self, buf: &mut FileEncoder) -> LazyTable<Ie, Id, T> {
        let pos = buf.position();
        if let Some((bytes, width_and_sparse, len)) = &self.ready {
            buf.emit_raw_bytes(bytes);
            return LazyTable::from_position_and_encoded_size(
                NonZero::new(pos).unwrap(),
                *width_and_sparse,
                *len,
            );
        }

        let width = self.width;
        let len = self.blocks.len();
        let sparse = Self::is_sparse(len, width, || {
            self.blocks.iter().filter(|block| **block != [0; N]).count()
        });

        // Sparse tables store one block index per 64 table entries, followed by the
        // non-default values in table order:
        //
        // [ block index 0 ][ block index 1 ] ... [ non-default values, each `width` bytes ]
        //
        // Each block index occupies 12 bytes, with both integers stored little-endian:
        //
        // [ bitmap: u64 (8 bytes) | base: u32 (4 bytes) ]
        //
        // Bitmap bits mark non-default entries, starting with the least significant
        // bit. `base` counts the non-default entries in all preceding blocks, so
        // lookups do not need to scan their bitmaps.
        //
        // The `LazyTable` header combines `width` and `sparse` in one integer:
        //
        // [ width bits ... | sparse ]
        //
        // Shifting `width` left by one bit makes room for the `sparse` flag.
        // The least significant bit is 1 for sparse tables and 0 for dense tables.
        if sparse {
            let mut base = 0u32;
            for chunk in self.blocks.raw.chunks(SPARSE_BLOCK_LEN) {
                let mut bitmap = 0u64;
                for (i, block) in chunk.iter().enumerate() {
                    if *block != [0; N] {
                        bitmap |= 1 << i;
                    }
                }
                buf.write_array(bitmap.to_le_bytes());
                buf.write_array(base.to_le_bytes());
                base += bitmap.count_ones();
            }
        }

        for block in &self.blocks {
            if !sparse || *block != [0; N] {
                buf.write_with(|dest| {
                    *dest = *block;
                    width
                });
            }
        }

        debug_assert!(width <= usize::MAX >> 1);
        LazyTable::from_position_and_encoded_size(
            NonZero::new(pos).unwrap(),
            (width << 1) | usize::from(sparse),
            len,
        )
    }
}

fn trailing_zeros(x: &[u8]) -> usize {
    x.iter().rev().take_while(|b| **b == 0).count()
}

impl<
    Ie: Idx,
    Id: Idx,
    const N: usize,
    T: FixedSizeEncoding<ByteArray = [u8; N]> + ParameterizedOverTcx,
> LazyTable<Ie, Id, T>
where
    for<'tcx> T::Value<'tcx>: FixedSizeEncoding<ByteArray = [u8; N]>,
{
    /// Given the metadata, extract out the value at a particular index (if any).
    pub(super) fn get<'a, 'tcx, M: MetaBlob<'a>>(&self, metadata: M, i: Id) -> T::Value<'tcx> {
        // Access past the end of the table returns a Default
        if i.index() >= self.len {
            return Default::default();
        }

        let width = self.width_and_sparse >> 1;
        let mut position = self.position.get();
        let mut index = i.index();
        let blob = metadata.blob();
        // An unset bitmap bit represents a default value. For a set bit, the
        // index among the packed values is:
        //
        //     base + number of set bits before this bit in the current block
        //
        // Skip all block indices to reach the start of the packed values.
        if self.width_and_sparse & 1 != 0 {
            let block = index / SPARSE_BLOCK_LEN;
            let bit = 1u64 << (index % SPARSE_BLOCK_LEN);
            let start = position + block * SPARSE_INDEX_BYTES;
            let entry = &blob[start..start + SPARSE_INDEX_BYTES];
            let bitmap = u64::from_le_bytes(entry[..8].try_into().unwrap());
            if bitmap & bit == 0 {
                return Default::default();
            }
            let base = u32::from_le_bytes(entry[8..].try_into().unwrap());
            index = base as usize + (bitmap & (bit - 1)).count_ones() as usize;
            position += self.len.div_ceil(SPARSE_BLOCK_LEN) * SPARSE_INDEX_BYTES;
        }
        let start = position + width * index;
        let end = start + width;
        let bytes = &blob[start..end];

        if let Ok(fixed) = bytes.try_into() {
            FixedSizeEncoding::from_bytes(fixed)
        } else {
            let mut fixed = [0u8; N];
            fixed[..width].copy_from_slice(bytes);
            FixedSizeEncoding::from_bytes(&fixed)
        }
    }

    /// Size of the table in entries, including possible gaps.
    pub(super) fn size(&self) -> usize {
        self.len
    }
}
