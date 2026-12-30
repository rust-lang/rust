//! Linked metadata (experiment, `-Zlinked-metadata`).
//!
//! Types, predicates, syntax contexts, expansions, constant allocations, names and spans are
//! stored in tables with a canonical order. Everything else refers to them with 3-byte indices.
//! While encoding, such a reference holds a temporary number and its position is recorded as a
//! relocation. Once everything is encoded, the tables are sorted and the relocations are patched,
//! see `EncodeContext::link`. This way neither the order in which entries are first used nor the
//! position of anything ends up in the references.
//!
//! In incremental sessions, what belongs to one definition is a block (see
//! `EncodeContext::def_blocks`) with its own dep node. Only the blocks of red nodes are encoded.
//! The others are copied from the metadata of the previous session, in runs as long as possible,
//! and their references are translated from the old numbers to the new ones.
//!
//! The tables are updated in the same way: every entry has a reference count, from which the
//! references of the old blocks are subtracted and to which those of the new blocks are added.
//! What is left of the old table are runs of entries between those that were added or removed.
//! What is needed for this in addition to the old metadata is in a second file in the session
//! directory, see `SideFile`.

use std::io::Write;
use std::num::NonZero;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use rustc_data_structures::fingerprint::Fingerprint;
use rustc_data_structures::fx::{FxHashMap, FxIndexMap, FxIndexSet};
use rustc_data_structures::memmap::Mmap;
use rustc_data_structures::stable_hash::{StableHash, StableHasher};
use rustc_hir::def_id::{CrateNum, DefId, DefIndex, DefPathHash, LOCAL_CRATE, LocalDefId};
use rustc_middle::dep_graph::{DepKind, DepNode, Phases};
use rustc_middle::mir::interpret::{self, AllocId};
use rustc_middle::mono::MonoItem;
use rustc_middle::ty::{self, Ty, TyCtxt};
use rustc_serialize::opaque::FileEncoder;
use rustc_serialize::{Encodable, Encoder};
use rustc_span::hygiene::ExpnHash;
use rustc_span::{ByteSymbol, ExpnId, SourceFile, Span, Symbol, SyntaxContext};

use super::LazyArray;
use super::encoder::EncodeContext;

/// The size of a reference to a table entry.
pub(super) const REF_LEN: usize = 3;
/// `owner` (3), `lo` relative to the owner (4), length (3), `SyntaxContext` (3).
const SPAN_LEN: usize = 13;
/// Crate number, index of the source file, `lo` of the owner in the file, index of the owner
/// definition or `NONE` (4 bytes each).
const OWNER_LEN: usize = 20;
/// The owner of dummy spans. They only have a context.
const NO_OWNER: u32 = 0xff_ffff;

// Tables whose entries are encoded data, ordered by a hash of their content.
const TYPES: usize = 0;
const PREDICATES: usize = 1;
const CONTEXTS: usize = 2;
const EXPANSIONS: usize = 3;
const ALLOCS: usize = 4;
/// Exported generic symbols, by the key of the mono item. Nothing refers to them.
const EXPORTS: usize = 5;
const ENTRY_TABLES: usize = 6;
// The other tables.
const SYMBOLS: usize = 6;
const SPANS: usize = 7;
/// Not a table, references to definitions are the number of the definition.
const DEFS: usize = 8;
const TABLES: usize = 9;
/// The tables with reference counts, which is all but `DEFS`.
const COUNTED: usize = 8;

pub(super) const SIDE_FILE_NAME: &str = "metadata.blocks";

pub(super) fn enabled() -> bool {
    rustc_data_structures::incr_experiments::linked_metadata()
}

/// The number of the first entry of a table.
fn first_number(table: usize) -> u32 {
    match table {
        // The root context and the root expansion are 0 and have no entry.
        CONTEXTS | EXPANSIONS => 1,
        // Predefined symbols have fixed numbers.
        SYMBOLS => Symbol::predefined_count(),
        _ => 0,
    }
}

pub(super) fn read_ref(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0])
}

pub(super) fn ref_bytes(index: u32) -> [u8; REF_LEN] {
    let [a, b, c, d] = index.to_le_bytes();
    assert_eq!(d, 0, "too many entries in a metadata table");
    [a, b, c]
}

fn read_u32(data: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes(data[pos..][..4].try_into().unwrap())
}

// ---------------------------------------------------------------------------------------------
// Relocations
// ---------------------------------------------------------------------------------------------

/// A reference in the data, 8 bytes: there are many of them.
#[derive(Copy, Clone)]
struct Reloc {
    pos: u32,
    /// The table in the high byte, the temporary number of the entry (3 bytes, like the
    /// reference itself) in the others.
    table_and_number: u32,
}

impl Reloc {
    #[inline]
    fn new(pos: u32, table: usize, number: u32) -> Reloc {
        debug_assert!(number < 1 << 24 && table < 1 << 8);
        Reloc { pos, table_and_number: (table as u32) << 24 | number }
    }

    #[inline]
    fn table(self) -> usize {
        (self.table_and_number >> 24) as usize
    }

    #[inline]
    fn number(self) -> u32 {
        self.table_and_number & 0xff_ffff
    }
}

const ESCAPE: u16 = u16::MAX;

/// Appends relocations in their compact form: the table in the low 4 bits, above them the
/// distance from the previous relocation. `start` is where the block or entry starts.
fn pack_relocs(out: &mut Vec<u16>, relocs: &[Reloc], start: u32) {
    let mut last = start;
    for reloc in relocs {
        let delta = reloc.pos - last;
        last = reloc.pos;
        if delta < (1 << 12) - 1 {
            out.push((delta as u16) << 4 | reloc.table() as u16);
        } else {
            out.extend([ESCAPE, delta as u16, (delta >> 16) as u16, reloc.table() as u16]);
        }
    }
}

#[inline]
fn for_each_reloc(words: &[u16], mut f: impl FnMut(usize, usize)) {
    let mut pos = 0;
    let mut i = 0;
    while i < words.len() {
        let word = words[i];
        if word != ESCAPE {
            pos += (word >> 4) as usize;
            f(pos, (word & 15) as usize);
            i += 1;
        } else {
            pos += words[i + 1] as usize | (words[i + 2] as usize) << 16;
            f(pos, words[i + 3] as usize);
            i += 4;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Cells of the per-definition tables
// ---------------------------------------------------------------------------------------------

/// What a cell of a `TableBuilder` contains.
#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) enum CellKind {
    Byte,
    U64,
    Position,
    PositionAndLen,
    RawDefId,
}

// ---------------------------------------------------------------------------------------------
// The second file
// ---------------------------------------------------------------------------------------------

/// The data that is needed to reuse parts of the metadata of the previous session. The file
/// starts with the position and length of every section.
struct SideFile(Mmap);

#[derive(Copy, Clone)]
#[repr(usize)]
enum Section {
    /// Hash of the metadata (filled in last), and of the crates it refers to.
    Hashes,
    /// Crate-local `DefPathHash`es by definition number.
    Defs,
    /// The keys of the entries of one table, the table number is added.
    Keys,
    /// For the entries of all `ENTRY_TABLES`: where their relocations start.
    EntryRelocStarts = 2 + ENTRY_TABLES,
    EntryRelocs,
    /// How often each entry of one of the `COUNTED` tables is referenced, the table number is
    /// added.
    Refs,
    /// Where the data, the relocations and the cells of each block start.
    Blocks = 4 + ENTRY_TABLES + COUNTED,
    BlockRelocs,
    BlockCells,
    /// The references of everything that is not in a block, and the cells it wrote.
    RestRefs,
    RestCells,
    /// Position (relative to its block) and length of the list of impls.
    Impls,
    /// Position, width and length of the per-definition tables.
    Tables,
    /// `StableSourceFileId`, hash of the content, number of lines.
    Files,
    /// Where the lines of all files start.
    Lines,
    /// The key of each owner, and how many spans it has.
    Owners,
}
const SECTIONS: usize = Section::Owners as usize + 1;
const BLOCK_LEN: usize = 12;
const FILE_LEN: usize = 36;

impl SideFile {
    fn section(&self, section: Section) -> &[u8] {
        self.raw_section(section as usize)
    }

    fn raw_section(&self, section: usize) -> &[u8] {
        &self.0[self.place(section)]
    }

    fn place(&self, section: usize) -> Range<usize> {
        let at = |i: usize| read_u32(&self.0, i * 4) as usize;
        at(section * 2)..at(section * 2) + at(section * 2 + 1)
    }

    fn key(&self, table: usize, index: usize) -> Fingerprint {
        let keys = self.raw_section(Section::Keys as usize + table);
        Fingerprint::from_le_bytes(keys[index * 16..][..16].try_into().unwrap())
    }

    /// The first entry of a table that does not have a smaller key.
    fn key_position(&self, table: usize, key: Fingerprint) -> usize {
        let len = self.raw_section(Section::Keys as usize + table).len() / 16;
        partition_point(len, |i| self.key(table, i) < key)
    }

    fn find_key(&self, table: usize, key: Fingerprint) -> Option<u32> {
        let len = self.raw_section(Section::Keys as usize + table).len() / 16;
        let index = self.key_position(table, key);
        (index < len && self.key(table, index) == key).then_some(index as u32)
    }

    fn words(&self, section: Section) -> &[u16] {
        // SAFETY: every bit pattern is a valid `u16`.
        let (before, words, _) = unsafe { self.section(section).align_to::<u16>() };
        assert!(before.is_empty());
        words
    }

    fn numbers(&self, section: usize) -> &[u32] {
        // SAFETY: every bit pattern is a valid `u32`.
        let (before, words, _) = unsafe { self.raw_section(section).align_to::<u32>() };
        assert!(before.is_empty());
        words
    }

    fn block_count(&self) -> usize {
        self.section(Section::Blocks).len() / BLOCK_LEN - 1
    }

    /// Several blocks that follow each other.
    fn blocks(&self, range: Range<usize>) -> OldBlocks {
        let records = self.numbers(Section::Blocks as usize);
        let at =
            |i: usize| records[range.start * 3 + i] as usize..records[range.end * 3 + i] as usize;
        OldBlocks { data: at(0), relocs: at(1), cells: at(2) }
    }
}

struct OldBlocks {
    data: Range<usize>,
    relocs: Range<usize>,
    cells: Range<usize>,
}

fn partition_point(len: usize, before: impl Fn(usize) -> bool) -> usize {
    let (mut low, mut high) = (0, len);
    while low < high {
        let mid = (low + high) / 2;
        if before(mid) { low = mid + 1 } else { high = mid }
    }
    low
}

/// The metadata of the previous session.
struct OldFiles {
    data: Mmap,
    tables: LinkTables,
    side: SideFile,
    /// Where the entries of each table start in the numbering of `Section::EntryRelocStarts`.
    entry_base: [usize; ENTRY_TABLES],
}

impl OldFiles {
    /// The relocations of several entries that follow each other.
    fn entry_relocs(&self, table: usize, entries: Range<usize>) -> &[u16] {
        let starts = self.side.numbers(Section::EntryRelocStarts as usize);
        let base = self.entry_base[table];
        let range = starts[base + entries.start] as usize..starts[base + entries.end] as usize;
        &self.side.words(Section::EntryRelocs)[range]
    }

    fn entries_range(&self, table: usize, entries: Range<usize>) -> Range<usize> {
        self.tables.entry_pos(&self.data, table, entries.start as u32)
            ..self.tables.entry_pos(&self.data, table, entries.end as u32)
    }

    /// Calls `f` with the table and the index of everything that an entry refers to.
    fn for_each_entry_ref(&self, table: usize, index: u32, mut f: impl FnMut(usize, u32)) {
        let data = &self.data[self.tables.entry_pos(&self.data, table, index)..];
        let index = index as usize;
        for_each_reloc(self.entry_relocs(table, index..index + 1), |pos, table| {
            if table != DEFS {
                f(table, read_ref(&data[pos..]) - first_number(table));
            }
        });
    }
}

/// What is used of the previous session, and how its numbers translate.
struct Old {
    files: Arc<OldFiles>,
    /// New numbers of the old definitions, `u32::MAX` for those that are gone.
    defs: Vec<u32>,
    same_defs: bool,
    /// The inverse of `defs`, empty if nothing changed.
    old_defs: Vec<u32>,
    /// The blocks that were copied.
    reused: Vec<bool>,
    /// How often the entries are referenced by everything that still exists.
    refs: [Vec<u32>; COUNTED],
    /// Entries for which `refs` was zero at some point.
    zeros: Vec<(u8, u32)>,
    /// Entries that are not used any more, without symbols.
    dead: [Vec<u32>; COUNTED],
    /// Number of spans of each owner.
    owner_refs: Vec<u32>,
    owners: Vec<Option<OwnerPlace>>,
    /// Expansions with positions that can be outdated. They are encoded again if they are used.
    outdated: Vec<bool>,
    files_by_number: Vec<usize>,
    file_changed: Vec<bool>,
}

impl Old {
    fn release(&mut self, table: usize, index: u32) {
        let refs = &mut self.refs[table][index as usize];
        *refs = refs.checked_sub(1).expect("reference count of a metadata entry is wrong");
        if *refs == 0 {
            self.zeros.push((table as u8, index));
        }
    }

    /// The old number of the block of a definition. The list of impls is the last block.
    fn block_of(&self, number: usize, def_count: usize) -> Option<usize> {
        if number == def_count {
            Some(self.defs.len())
        } else if self.same_defs {
            Some(number)
        } else {
            Some(self.old_defs[number] as usize).filter(|&old| old != u32::MAX as usize)
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------------------------

/// What the position of a span is relative to.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
enum Owner {
    Item(LocalDefId),
    /// Index of the file in the `SourceMap`.
    File(usize),
    /// A line in a file of another crate, with the first 8 bytes of the file's stable id: its
    /// position in the metadata of that crate changes when files are added or removed there.
    /// Spans in it are stored as the column, like the query cache does: then they are right when
    /// their stable hash, which has the line and the column, is the same.
    ForeignFile(CrateNum, u64, u32),
    /// A definition of another crate that spans are relative to. It is referred to by its hash,
    /// and where it starts is in the metadata of its crate.
    ForeignItem(DefId),
}

/// The owner, the file and where the owner starts in the file.
type OwnerPlace = (Owner, usize, u32);

/// 16 bytes: there is one for every span.
#[derive(Copy, Clone)]
struct SpanEntry {
    /// Index in `Links::span_owners`, `NONE` for dummy spans.
    owner: u32,
    lo: i32,
    len: u32,
    /// Index in `Links::contexts`, `NONE` for the root.
    ctxt: u32,
}

impl SpanEntry {
    #[inline]
    fn ctxt(&self) -> Option<u32> {
        (self.ctxt != NONE).then_some(self.ctxt)
    }
}

/// Stands for "none" in lists of indices.
const NONE: u32 = u32::MAX;
/// The definition column of an owner row for `Owner::ForeignItem`.
const FOREIGN_ITEM: u32 = u32::MAX - 1;
/// The definition column of an owner row for `Owner::ForeignFile`. The smallest of these markers.
const FOREIGN_FILE: u32 = u32::MAX - 2;

/// The entries of one of the `ENTRY_TABLES` that new data refers to.
#[derive(Default)]
struct NewEntries {
    keys: Vec<Fingerprint>,
    /// Where the entry and its relocations are in `Links::entries`. `None` if the previous
    /// session has the entry.
    places: Vec<Option<(Range<usize>, Range<usize>)>>,
    /// The index of the same entry in the previous session, or `NONE`.
    old: Vec<u32>,
    /// Further entries with the key of an earlier one, and its index. Several `AllocId`s can have
    /// the same content.
    aliases: FxHashMap<u32, u32>,
    by_key: FxHashMap<Fingerprint, u32>,
}

struct NewBlock {
    /// Relative to `Links::base`.
    data: Range<usize>,
    /// Ranges of `Links::relocs` and `Incremental::cells`.
    relocs: Range<usize>,
    cells: Range<usize>,
}

enum Blocks {
    /// Blocks of the previous session that follow each other, and where the first one is,
    /// relative to `Links::base`.
    Old(Range<usize>, usize),
    New(NewBlock),
}

pub(super) struct Links<'tcx> {
    /// Where the part of the file starts that is held in memory.
    base: usize,
    /// References in the data that is encoded at the moment.
    relocs: Vec<Reloc>,

    types: FxIndexSet<Ty<'tcx>>,
    predicates: FxIndexSet<ty::PredicateKind<'tcx>>,
    contexts: FxIndexSet<SyntaxContext>,
    expansions: FxIndexSet<ExpnId>,
    allocs: FxIndexSet<AllocId>,
    /// Without those that the previous session has.
    exports: Vec<(Fingerprint, MonoItem<'tcx>)>,
    /// `Symbol`s and `ByteSymbol`s.
    symbols: FxIndexSet<u32>,
    spans: FxIndexMap<Span, SpanEntry>,
    /// The owners of `spans`, which many spans share.
    span_owners: FxIndexSet<OwnerPlace>,

    /// The entries of the `ENTRY_TABLES`, in the order in which they were encoded.
    entries: FileEncoder,
    entry_relocs: Vec<Reloc>,
    new: [NewEntries; ENTRY_TABLES],
    /// How often the new entries are referenced, in the order of `types`, `spans` and so on.
    /// References to entries that the previous session has are moved to `Old::refs`.
    new_refs: [Vec<u32>; COUNTED],
    /// The number of `relocs` that are included in the reference counts.
    counted: usize,

    /// Number of every source file in the metadata, set once the source map is encoded.
    pub(super) file_order: FxHashMap<usize, u32>,

    /// Only set in incremental sessions.
    incremental: Option<Incremental>,
    old: Option<Old>,
}

struct Incremental {
    /// All definitions by their number in the metadata.
    defs: Vec<LocalDefId>,
    crates: Fingerprint,
    /// One block for each definition, in order. The last one is the list of impls.
    blocks: Vec<Blocks>,
    /// Blocks of the previous session that were not copied yet.
    run: Option<Range<usize>>,
    /// What blocks wrote to the per-definition tables.
    cells: Vec<u32>,
    rest_cells: Vec<u32>,
    in_block: bool,
    impls: (u32, u32),
    tables: Vec<[u32; 4]>,
}

impl<'tcx> Links<'tcx> {
    /// Starts linked mode for `opaque`.
    pub(super) fn new(opaque: &mut FileEncoder) -> Self {
        opaque.hold_in_memory();
        Links {
            base: opaque.position(),
            relocs: Vec::new(),
            types: Default::default(),
            predicates: Default::default(),
            contexts: Default::default(),
            expansions: Default::default(),
            allocs: Default::default(),
            exports: Vec::new(),
            symbols: Default::default(),
            spans: Default::default(),
            span_owners: Default::default(),
            entries: FileEncoder::in_memory(),
            entry_relocs: Vec::new(),
            new: Default::default(),
            new_refs: Default::default(),
            counted: 0,
            file_order: Default::default(),
            incremental: None,
            old: None,
        }
    }

    fn span_owner(&self, span: &SpanEntry) -> Option<OwnerPlace> {
        (span.owner != NONE).then(|| self.span_owners[span.owner as usize])
    }

    /// Takes back a reference that new data has.
    fn release_new(&mut self, table: usize, number: u32, zeros: &mut Vec<(u8, u32)>) {
        if table < ENTRY_TABLES {
            let old = self.new[table].old[number as usize];
            if old != NONE {
                return self.old.as_mut().unwrap().release(table, old);
            }
        }
        let number = self.canonical(table, number);
        let refs = &mut self.new_refs[table][number as usize];
        *refs = refs.checked_sub(1).expect("reference count of a new metadata entry is wrong");
        if *refs == 0 {
            zeros.push((table as u8, number));
        }
    }

    fn canonical(&self, table: usize, number: u32) -> u32 {
        if table == ALLOCS {
            *self.new[table].aliases.get(&number).unwrap_or(&number)
        } else {
            number
        }
    }

    fn count_relocs(&mut self) {
        for table in SYMBOLS..COUNTED {
            let len = if table == SYMBOLS { self.symbols.len() } else { self.spans.len() };
            self.new_refs[table].resize(len, 0);
        }
        for reloc in &self.relocs[self.counted..] {
            if reloc.table() != DEFS {
                self.new_refs[reloc.table()][reloc.number() as usize] += 1;
            }
        }
        self.counted = self.relocs.len();
    }
}

impl<'tcx> EncodeContext<'tcx> {
    fn links(&mut self) -> &mut Links<'tcx> {
        self.links.as_mut().unwrap()
    }

    fn emit_ref(&mut self, table: usize, number: u32) {
        let links = self.links.as_mut().unwrap();
        let pos = (self.opaque.position() - links.base).try_into().unwrap();
        links.relocs.push(Reloc::new(pos, table, number));
        self.opaque.write_array(ref_bytes(number));
    }

    pub(super) fn link_type(&mut self, ty: Ty<'tcx>) {
        let index = self.links().types.insert_full(ty).0;
        self.emit_ref(TYPES, index as u32);
    }

    pub(super) fn link_predicate(&mut self, kind: ty::PredicateKind<'tcx>) {
        let index = self.links().predicates.insert_full(kind).0;
        self.emit_ref(PREDICATES, index as u32);
    }

    pub(super) fn link_context(&mut self, ctxt: SyntaxContext) {
        if ctxt.is_root() {
            self.opaque.write_array(ref_bytes(0));
        } else {
            let index = self.links().contexts.insert_full(ctxt).0;
            self.emit_ref(CONTEXTS, index as u32);
        }
    }

    /// Only for expansions of this crate.
    pub(super) fn link_expansion(&mut self, expn: ExpnId) {
        if expn == ExpnId::root() {
            self.opaque.write_array(ref_bytes(0));
        } else {
            let index = self.links().expansions.insert_full(expn).0;
            self.emit_ref(EXPANSIONS, index as u32);
        }
    }

    pub(super) fn link_alloc(&mut self, alloc: AllocId) {
        let index = self.links().allocs.insert_full(alloc).0;
        self.emit_ref(ALLOCS, index as u32);
    }

    pub(super) fn link_symbol(&mut self, symbol: u32) {
        if Symbol::is_predefined(symbol) {
            self.opaque.write_array(ref_bytes(symbol));
        } else {
            let index = self.links().symbols.insert_full(symbol).0;
            self.emit_ref(SYMBOLS, index as u32);
        }
    }

    pub(super) fn link_def(&mut self, index: DefIndex) {
        self.emit_ref(DEFS, index.as_u32());
    }

    pub(super) fn link_span(&mut self, span: Span) {
        let index = match self.links().spans.get_index_of(&span) {
            Some(index) => index,
            None => {
                let entry = self.span_entry(span);
                self.links().spans.insert_full(span, entry).0
            }
        };
        self.emit_ref(SPANS, index as u32);
    }

    fn span_entry(&mut self, span: Span) -> SpanEntry {
        // The start of the parent is only used for the owner table, which is not cached.
        let span = span.data_untracked();
        // See the comment in `SpanData::encode`.
        let ctxt = if !self.is_proc_macro && !span.ctxt.is_root() {
            self.links().contexts.insert_full(span.ctxt).0 as u32
        } else {
            NONE
        };
        let dummy = SpanEntry { owner: NONE, lo: 0, len: 0, ctxt };
        if span.is_dummy() {
            return dummy;
        }
        self.load_source_file(span.lo);
        let (ref file, file_index) = self.source_file_cache;
        if !file.contains(span.hi) {
            return dummy;
        }
        let len = span.hi.0 - span.lo.0;

        if file.is_imported() && !self.is_proc_macro {
            // Relative to a definition of the other crate, like spans relative to a local one:
            // then a block with this span is still right when the definition moves.
            if let Some(parent) = span.parent
                && parent.as_local().is_none()
                && let (def_id, parent_lo) = parent.foreign()
                && file.contains(parent_lo)
            {
                let lo = span.lo.0.wrapping_sub(parent_lo.0) as i32;
                let place = (Owner::ForeignItem(def_id), file_index, 0);
                let owner = self.links().span_owners.insert_full(place).0 as u32;
                return SpanEntry { owner, lo, len, ctxt };
            }
            let id = u64::from_le_bytes(file.stable_id.to_le_bytes()[..8].try_into().unwrap());
            let cnum = file.cnum;
            let line = file.lookup_line(file.relative_position(span.lo)).unwrap();
            let lo = (span.lo - file.line_bounds(line).start).0 as i32;
            let line = line as u32;
            let owner = Owner::ForeignFile(cnum, id, line);
            let owner = self.links().span_owners.insert_full((owner, file_index, 0)).0 as u32;
            return SpanEntry { owner, lo, len, ctxt };
        }

        let file_start = file.start_pos.0;
        // This has to be the condition under which the stable hash of a span is relative to its
        // parent: then a block with this span stays green if the parent moves.
        let (owner, start) = match span.parent.and_then(|parent| parent.as_local()) {
            Some(parent)
                if let Some(parent_span) = self.tcx.untracked().source_span.get(parent)
                    && let parent_span = parent_span.data_untracked()
                    && file.contains(parent_span.lo) =>
            {
                (Owner::Item(parent), parent_span.lo.0 - file_start)
            }
            _ => (Owner::File(file_index), 0),
        };
        let lo = (span.lo.0 - file_start).wrapping_sub(start) as i32;
        let owner = self.links().span_owners.insert_full((owner, file_index, start)).0 as u32;
        SpanEntry { owner, lo, len, ctxt }
    }

    /// The owner for a line in a file of another crate in an old owner row, if the file still
    /// exists. The line exists if a block with spans in it is green: their stable hash has it.
    fn foreign_file_owner(&self, cnum: u32, lo: u32, hi: u32, line: u32) -> Option<Owner> {
        let cnum = CrateNum::from_u32(cnum);
        let id = lo as u64 | (hi as u64) << 32;
        let cstore = crate::creader::CStore::from_tcx(self.tcx);
        cstore.get_crate_data(cnum).source_file_by_id(id)?;
        Some(Owner::ForeignFile(cnum, id, line))
    }

    /// The owner for a definition of another crate in an old owner row, if it still exists and
    /// spans are still relative to it.
    fn foreign_item_owner(&self, cnum: u32, lo: u32, hi: u32) -> Option<Owner> {
        let tcx = self.tcx;
        let cnum = CrateNum::from_u32(cnum);
        let hash = rustc_hashes::Hash64::new(lo as u64 | (hi as u64) << 32);
        let def_id =
            tcx.def_path_hash_to_def_id(DefPathHash::new(tcx.stable_crate_id(cnum), hash))?;
        let cstore = crate::creader::CStore::from_tcx(tcx);
        cstore.get_crate_data(cnum).foreign_span_parent(tcx, def_id.index)?;
        Some(Owner::ForeignItem(def_id))
    }

    fn require_source_file(&mut self, (owner, index, _): OwnerPlace) {
        if !matches!(owner, Owner::ForeignFile(..) | Owner::ForeignItem(..)) {
            self.required_source_files.as_mut().expect("Already encoded SourceMap!").insert(index);
        }
    }

    // ---- Blocks

    /// Prepares incremental mode. `old` is the metadata of the previous session.
    pub(super) fn init_blocks(&mut self, old: Option<(&Path, &Path)>) {
        let mut phases = Phases::start();
        let tcx = self.tcx;
        let defs: Vec<LocalDefId> = self.local_defs_remapping.iter_sorted_local_ids().collect();
        // Crate numbers are only valid for the same crates. Everything else in blocks refers to
        // other crates by hashes, or, for spans in their files, by line and column like the query
        // cache: then a green block is right when other crates changed.
        let crates: Fingerprint = {
            let crates: Vec<_> =
                tcx.crates(()).iter().map(|&cnum| tcx.stable_crate_id(cnum)).collect();
            fingerprint(tcx, &crates)
        };
        let old = old.and_then(|(data, side)| self.load_old(data, side, crates, &defs));
        if old.is_some() {
            self.tables.expect_reuse();
        }
        self.links().old = old;
        self.links().incremental = Some(Incremental {
            defs,
            crates,
            blocks: Vec::new(),
            run: None,
            cells: Vec::new(),
            rest_cells: Vec::new(),
            in_block: false,
            impls: (0, 0),
            tables: Vec::new(),
        });
        phases.done("load old files");
    }

    fn load_old(
        &mut self,
        data: &Path,
        side: &Path,
        crates: Fingerprint,
        new_defs: &[LocalDefId],
    ) -> Option<Old> {
        // SAFETY: files of finished sessions are not modified.
        let map = |path| unsafe { Mmap::map(std::fs::File::open(path).ok()?).ok() };
        let (data, side) = (map(data)?, SideFile(map(side)?));
        // The first section follows the directory. Files with other sections are not supported.
        if side.0.len() < SECTIONS * 8 || read_u32(&side.0, 0) as usize != SECTIONS * 8 {
            return None;
        }
        let (tables, hash) = LinkTables::open(&data)?;
        let hashes = side.section(Section::Hashes);
        if hashes[..16] != hash[..] || hashes[16..] != crates.to_le_bytes() {
            return None;
        }

        let tcx = self.tcx;
        let definitions = tcx.definitions();
        let old_hashes = side.section(Section::Defs).chunks_exact(8);
        let mut offset = 0i64;
        let hash_of = |def: LocalDefId| definitions.def_path_hash(def).local_hash().as_u64();
        let new_number: std::cell::OnceCell<FxHashMap<u64, u32>> = Default::default();
        let defs: Vec<u32> = old_hashes
            .enumerate()
            .map(|(i, hash)| {
                let hash = u64::from_le_bytes(hash.try_into().unwrap());
                // Most definitions move together with their predecessor.
                let guess = i as i64 + offset;
                if let Some(&def) = new_defs.get(guess as usize)
                    && hash_of(def) == hash
                {
                    return guess as u32;
                }
                let numbers = new_number.get_or_init(|| {
                    new_defs.iter().enumerate().map(|(i, &d)| (hash_of(d), i as u32)).collect()
                });
                match numbers.get(&hash) {
                    Some(&number) => {
                        offset = number as i64 - i as i64;
                        number
                    }
                    None => NONE,
                }
            })
            .collect();
        let same_defs = defs.len() == new_defs.len() && new_number.get().is_none() && offset == 0;
        let mut old_defs = Vec::new();
        if !same_defs {
            old_defs.resize(new_defs.len(), NONE);
            for (old, &new) in defs.iter().enumerate().filter(|&(_, &new)| new != NONE) {
                old_defs[new as usize] = old as u32;
            }
        }

        // Files that don't exist any more are only a problem if something refers to them.
        let source_files = tcx.sess.source_map().files();
        let by_id: FxHashMap<[u8; 16], usize> = source_files
            .iter()
            .enumerate()
            .map(|(i, file)| (file.stable_id.to_le_bytes(), i))
            .collect();
        let records = side.section(Section::Files).chunks_exact(FILE_LEN);
        let files_by_number: Vec<usize> = records
            .clone()
            .map(|file| by_id.get(&file[..16]).copied().unwrap_or(usize::MAX))
            .collect();
        let file_changed = records
            .zip(&files_by_number)
            .map(|(record, &file)| {
                file == usize::MAX || content_hash(&source_files[file]) != record[16..32]
            })
            .collect();

        let counts = tables.counts;
        let mut entry_base = [0; ENTRY_TABLES];
        for table in 1..ENTRY_TABLES {
            entry_base[table] = entry_base[table - 1] + counts[table - 1];
        }
        let refs = std::array::from_fn(|t| side.numbers(Section::Refs as usize + t).to_vec());
        let owner_refs =
            side.numbers(Section::Owners as usize).chunks_exact(5).map(|owner| owner[4]).collect();
        let reused = vec![false; side.block_count()];
        Some(Old {
            files: Arc::new(OldFiles { data, tables, side, entry_base }),
            defs,
            same_defs,
            old_defs,
            reused,
            refs,
            zeros: Vec::new(),
            dead: Default::default(),
            owner_refs,
            owners: Vec::new(),
            outdated: Vec::new(),
            files_by_number,
            file_changed,
        })
    }

    /// Encodes the blocks of all definitions with `f`. A block only depends on the definition
    /// and on queries. All table cells that `f` writes belong to the block.
    pub(super) fn def_blocks(&mut self, f: impl Fn(&mut Self, LocalDefId)) {
        if self.links.as_ref().is_none_or(|links| links.incremental.is_none()) {
            for local_id in self.local_defs_remapping.iter_sorted_local_ids() {
                f(self, local_id);
            }
            return;
        }
        let mut phases = Phases::start();
        let clean = self.clean_blocks();
        phases.done("list changed blocks");
        let tcx = self.tcx;
        let count = self.links().incremental.as_ref().unwrap().defs.len();
        for number in 0..count {
            let links = self.links.as_mut().unwrap();
            let old = links.old.as_ref().and_then(|old| old.block_of(number, count));
            if let Some(clean) = &clean
                && let Some(old) = old
                && clean[old]
            {
                self.copy_block(old);
                continue;
            }
            let def_id = links.incremental.as_ref().unwrap().defs[number];
            let node = DepNode::construct(tcx, DepKind::MetadataDef, &def_id);
            self.block(node, old, |this| f(this, def_id));
        }
        self.flush_run();
        phases.done("encode changed blocks, copy the others");
    }

    /// Encodes the list of impls, which is a single block.
    pub(super) fn impls_block<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> LazyArray<T>,
    ) -> LazyArray<T> {
        if self.links.as_ref().is_none_or(|links| links.incremental.is_none()) {
            return f(self);
        }
        let start = self.opaque.position();
        let links = self.links.as_mut().unwrap();
        let incremental = links.incremental.as_mut().unwrap();
        let count = incremental.defs.len();
        let old = links.old.as_ref().and_then(|old| old.block_of(count, count));
        if let Some(old) = &links.old {
            let impls = old.files.side.numbers(Section::Impls as usize);
            incremental.impls = (impls[0], impls[1]);
        }
        let node = DepNode::construct(self.tcx, DepKind::MetadataImpls, &());
        self.block(node, old, |this| {
            let array = f(this);
            let position = (array.position.get() - start) as u32;
            this.links().incremental.as_mut().unwrap().impls = (position, array.num_elems as u32);
        });
        self.flush_run();
        let (position, len) = self.links().incremental.as_ref().unwrap().impls;
        let position = NonZero::new(start + position as usize).unwrap();
        LazyArray::from_position_and_num_elems(position, len as usize)
    }

    /// Finds the old blocks that are valid because nothing they depend on changed, without
    /// looking at each of their nodes, and makes the metadata depend on them.
    fn clean_blocks(&mut self) -> Option<Vec<bool>> {
        let tcx = self.tcx;
        let old = self.links.as_ref().unwrap().old.as_ref()?;
        let suspects = tcx.dep_graph.suspects_of_kind(DepKind::MetadataDef)?;
        let mut clean: Vec<bool> = old.defs.iter().map(|&number| number != NONE).collect();
        let definitions = tcx.definitions();
        for node in suspects {
            let hash = DefPathHash(node.key_fingerprint.into());
            if let Some(def_id) = definitions.local_def_path_hash_to_def_id(hash) {
                let number = self.local_defs_remapping.map_local_def_id(def_id).index.as_usize();
                if let Some(old) = old.block_of(number, usize::MAX) {
                    clean[old] = false;
                }
            }
        }
        let count = clean.iter().filter(|&&clean| clean).count();
        let node = tcx.metadata_dep_node();
        let mut phases = Phases::start();
        let read = tcx.dep_graph.read_clean_deps_of(&node, DepKind::MetadataDef);
        phases.done("dependency list: take over old ones");
        if read != count {
            // Too many dependencies do no harm.
            if stats_enabled() {
                eprintln!("RMETA-LINK {count} clean blocks, but {read} clean nodes");
            }
            return None;
        }
        Some(clean)
    }

    fn block(&mut self, node: DepNode, old: Option<usize>, f: impl FnOnce(&mut Self)) {
        let tcx = self.tcx;
        if let Some((_, index)) = tcx.dep_graph.try_mark_green(tcx, &node) {
            tcx.dep_graph.read_index(index);
            match old {
                Some(old) => self.copy_block(old),
                // The files can't be used, for example because a dependency changed. The
                // dependencies of the node are still right.
                None => tcx.dep_graph.with_ignore(|| self.new_block(f)),
            }
            return;
        }
        let ((), index) = tcx.dep_graph.with_task(node, tcx, || self.new_block(f), None);
        tcx.dep_graph.read_index(index);
    }

    fn new_block(&mut self, f: impl FnOnce(&mut Self)) {
        self.flush_run();
        let position = self.opaque.position();
        let links = self.links();
        let start = position - links.base;
        let relocs = links.relocs.len();
        let incremental = links.incremental.as_mut().unwrap();
        let cells = incremental.cells.len();
        assert!(!std::mem::replace(&mut incremental.in_block, true));
        f(self);
        let position = self.opaque.position();
        let links = self.links();
        let data = start..position - links.base;
        let relocs = relocs..links.relocs.len();
        let incremental = links.incremental.as_mut().unwrap();
        incremental.in_block = false;
        let cells = cells..incremental.cells.len();
        incremental.blocks.push(Blocks::New(NewBlock { data, relocs, cells }));
    }

    fn copy_block(&mut self, index: usize) {
        let links = self.links.as_mut().unwrap();
        links.old.as_mut().unwrap().reused[index] = true;
        match &mut links.incremental.as_mut().unwrap().run {
            Some(run) if run.end == index => run.end += 1,
            _ => {
                self.flush_run();
                self.links().incremental.as_mut().unwrap().run = Some(index..index + 1);
            }
        }
    }

    #[inline(never)]
    fn flush_run(&mut self) {
        let links = self.links.as_mut().unwrap();
        let incremental = links.incremental.as_mut().unwrap();
        let Some(run) = incremental.run.take() else { return };
        let files = Arc::clone(&links.old.as_ref().unwrap().files);
        incremental.blocks.push(Blocks::Old(run.clone(), self.opaque.position() - links.base));
        self.opaque.emit_raw_bytes(&files.data[files.side.blocks(run).data]);
    }

    pub(super) fn record_cell(&mut self, table: u8, def: u32) {
        if let Some(links) = &mut self.links
            && let Some(incremental) = &mut links.incremental
        {
            let cells = if incremental.in_block {
                &mut incremental.cells
            } else {
                &mut incremental.rest_cells
            };
            cells.push(pack_table_and_index(table as usize, def));
        }
    }

    /// Fills the per-definition tables with the cells of the blocks that were copied.
    pub(super) fn reuse_tables(&mut self) {
        let Some(links) = &self.links else { return };
        let Some(old) = &links.old else { return };
        let mut phases = Phases::start();
        let side = &old.files.side;
        let mut excluded = vec![Vec::new(); 256];
        let mut exclude = |cells: &[u32]| {
            for &cell in cells {
                let (table, def) = unpack_table_and_index(cell);
                excluded[table].push(def);
            }
        };
        let cells = side.numbers(Section::BlockCells as usize);
        for (i, _) in old.reused.iter().enumerate().filter(|&(_, &reused)| !reused) {
            exclude(&cells[side.blocks(i..i + 1).cells]);
        }
        exclude(side.numbers(Section::RestCells as usize));

        let mut moves = Vec::new();
        for blocks in &links.incremental.as_ref().unwrap().blocks {
            if let Blocks::Old(range, start) = blocks {
                moves.push((side.blocks(range.clone()).data, links.base + start));
            }
        }
        moves.sort_unstable_by_key(|(range, _)| range.start);
        let tables = OldTables {
            data: &old.files.data,
            places: side.numbers(Section::Tables as usize),
            excluded,
            defs: &old.defs,
            same_defs: old.same_defs,
            moves,
            last_move: Default::default(),
        };
        self.tables.reuse(&tables);
        phases.done("fill per-definition tables");
    }

    pub(super) fn record_tables(&mut self, tables: &super::LazyTables) {
        if let Some(links) = &mut self.links
            && let Some(incremental) = &mut links.incremental
        {
            incremental.tables = tables.places();
        }
    }

    // ---- Entries

    /// Adds the generic symbols that this crate exports. `keys` is sorted.
    pub(super) fn link_exports(&mut self, keys: &[Fingerprint]) {
        let mut phases = Phases::start();
        let mut missing: FxIndexSet<Fingerprint> = Default::default();
        if let Some(old) = &mut self.links().old {
            let files = Arc::clone(&old.files);
            let old_len = files.tables.counts[EXPORTS];
            let mut i = 0;
            for &key in keys {
                while i < old_len && files.side.key(EXPORTS, i) < key {
                    old.release(EXPORTS, i as u32);
                    i += 1;
                }
                if i < old_len && files.side.key(EXPORTS, i) == key {
                    i += 1;
                } else {
                    missing.insert(key);
                }
            }
            for i in i..old_len {
                old.release(EXPORTS, i as u32);
            }
        } else {
            missing.extend(keys.iter().copied());
        }
        if !missing.is_empty() {
            // The key says everything about the item, so there is no need to depend on the graph.
            let tcx = self.tcx;
            let exports: Vec<_> = tcx.dep_graph.with_ignore(|| {
                let items = &tcx.mono_item_graph(()).items;
                let nodes =
                    items.keys().iter().enumerate().filter(|&(_, key)| missing.contains(key));
                nodes.map(|(node, &key)| (key, items.get(node as u32))).collect()
            });
            assert_eq!(exports.len(), missing.len());
            self.links().exports = exports;
        }
        phases.done("compare exported generics");
    }

    /// Encodes the table entries that were referenced so far and those that they refer to, and
    /// finds out which old entries are still used. After this only names can be added.
    pub(super) fn encode_link_entries(&mut self) {
        fn swap<'tcx>(this: &mut EncodeContext<'tcx>, base: usize) -> usize {
            let links = this.links.as_mut().unwrap();
            std::mem::swap(&mut this.opaque, &mut links.entries);
            std::mem::swap(&mut links.relocs, &mut links.entry_relocs);
            std::mem::replace(&mut links.base, base)
        }
        if self.links.is_none() {
            return;
        }
        let mut phases = Phases::start();
        self.release_old_data();
        phases.done("subtract old references, locate owners");
        let base = swap(self, 0);
        self.encode_new_entries();
        swap(self, base);
        phases.done("encode new entries");
        self.settle_refs();
        phases.done("count new references, drop unused entries");
        self.require_files();
        phases.done("list source files");
    }

    fn encode_new_entries(&mut self) {
        loop {
            let links = self.links.as_mut().unwrap();
            let next = |table: usize| links.new[table].places.len();
            if let Some(&ty) = links.types.get_index(next(TYPES)) {
                self.new_entry(
                    TYPES,
                    |this| fingerprint(this.tcx, &ty),
                    |this| ty.kind().encode(this),
                );
            } else if let Some(&kind) = links.predicates.get_index(next(PREDICATES)) {
                self.new_entry(
                    PREDICATES,
                    |this| fingerprint(this.tcx, &kind),
                    |this| kind.encode(this),
                );
            } else if let Some(&ctxt) = links.contexts.get_index(next(CONTEXTS)) {
                self.new_entry(
                    CONTEXTS,
                    |this| fingerprint(this.tcx, &ctxt),
                    |this| ctxt.key().encode(this),
                );
            } else if let Some(&expn) = links.expansions.get_index(next(EXPANSIONS)) {
                self.new_entry(
                    EXPANSIONS,
                    |_| expn.expn_hash().as_fingerprint(),
                    |this| {
                        expn.expn_hash().encode(this);
                        expn.expn_data().encode(this);
                    },
                );
            } else if let Some(&alloc) = links.allocs.get_index(next(ALLOCS)) {
                self.new_entry(
                    ALLOCS,
                    |this| fingerprint(this.tcx, &alloc),
                    |this| interpret::specialized_encode_alloc_id(this, this.tcx, alloc),
                );
            } else if let Some(&(key, item)) = links.exports.get(next(EXPORTS)) {
                self.new_entry(
                    EXPORTS,
                    |_| key,
                    |this| item.exported_generic_symbol().encode(this),
                );
            } else {
                break;
            }
        }
    }

    fn new_entry(
        &mut self,
        table: usize,
        key: impl FnOnce(&mut Self) -> Fingerprint,
        encode: impl FnOnce(&mut Self),
    ) {
        let key = key(self);
        let links = self.links();
        let old = links.old.as_ref().and_then(|old| old.files.side.find_key(table, key));
        let index = links.new[table].keys.len() as u32;
        links.new[table].keys.push(key);
        links.new[table].old.push(old.unwrap_or(NONE));
        if table == ALLOCS && old.is_none() {
            let first = *links.new[table].by_key.entry(key).or_insert(index);
            if first != index {
                links.new[table].aliases.insert(index, first);
                links.new[table].places.push(None);
                return;
            }
        }
        // The content of an entry is determined by its key, except that expansions contain
        // positions that can move.
        if let Some(index) = old
            && !(table == EXPANSIONS && links.old.as_ref().unwrap().outdated[index as usize])
        {
            links.new[table].places.push(None);
            return;
        }
        let start = self.opaque.position();
        let relocs = self.links().relocs.len();
        encode(self);
        let end = self.opaque.position();
        let links = self.links();
        let place = (start..end, relocs..links.relocs.len());
        links.new[table].places.push(Some(place));
    }

    /// Removes the references of old data that was not reused from the counts, and finds the
    /// positions that changed.
    fn release_old_data(&mut self) {
        let Some(mut old) = self.links().old.take() else { return };
        let files = Arc::clone(&old.files);
        let side = &files.side;
        for i in 0..old.reused.len() {
            if old.reused[i] {
                continue;
            }
            let block = side.blocks(i..i + 1);
            let data = &files.data[block.data];
            for_each_reloc(&side.words(Section::BlockRelocs)[block.relocs], |pos, table| {
                if table != DEFS {
                    old.release(table, read_ref(&data[pos..]) - first_number(table));
                }
            });
        }
        for &reference in side.numbers(Section::RestRefs as usize) {
            let (table, index) = unpack_table_and_index(reference);
            old.release(table, index);
        }

        let keys = side.numbers(Section::Owners as usize);
        // Whether positions relative to the owner, or the owner itself, can have changed.
        let mut owner_moved = vec![false; keys.len() / 5];
        let rows = &files.data[files.tables.owners..];
        for (i, key) in keys.chunks_exact(5).enumerate() {
            let (kind, a, b) = (key[0] & 3, key[1], key[2]);
            let place = match kind {
                0 => {
                    let number = old.defs[a as usize];
                    let place = (number != NONE).then(|| {
                        let def_id =
                            self.links().incremental.as_ref().unwrap().defs[number as usize];
                        let span = self.tcx.untracked().source_span.get(def_id).unwrap();
                        let span = span.data_untracked();
                        self.load_source_file(span.lo);
                        let (ref file, file_index) = self.source_file_cache;
                        (Owner::Item(def_id), file_index, span.lo.0 - file.start_pos.0)
                    });
                    let old_file = read_u32(rows, i * OWNER_LEN + 4) as usize;
                    let old_start = read_u32(rows, i * OWNER_LEN + 8);
                    owner_moved[i] = old.file_changed[old_file]
                        || place.is_none_or(|(_, file, start)| {
                            file != old.files_by_number[old_file] || start != old_start
                        });
                    place
                }
                1 => {
                    owner_moved[i] = old.file_changed[a as usize];
                    let file = old.files_by_number[a as usize];
                    (file != usize::MAX).then_some((Owner::File(file), file, 0))
                }
                2 => {
                    // The file is gone: the spans in it are outdated.
                    let place = self.foreign_file_owner(a, b, key[3], key[0] >> 2);
                    owner_moved[i] = place.is_none();
                    place.map(|owner| (owner, 0, 0))
                }
                _ => {
                    // Gone, or no longer a parent of spans: the spans relative to it are outdated.
                    let place = self.foreign_item_owner(a, b, key[3]);
                    owner_moved[i] = place.is_none();
                    place.map(|owner| (owner, 0, 0))
                }
            };
            old.owners.push(place);
        }

        old.outdated = vec![false; files.tables.counts[EXPANSIONS]];
        if owner_moved.contains(&true) {
            for i in 0..old.outdated.len() {
                files.for_each_entry_ref(EXPANSIONS, i as u32, |table, index| {
                    if table == SPANS {
                        let owner = files.tables.raw_span(&files.data, index).owner;
                        if owner != NO_OWNER && owner_moved[owner as usize] {
                            old.outdated[i] = true;
                        }
                    }
                });
                if old.outdated[i] {
                    let hash = ExpnHash::from_fingerprint(side.key(EXPANSIONS, i));
                    match ExpnId::from_hash(hash) {
                        Some(expn) if old.refs[EXPANSIONS][i] > 0 => {
                            self.links().expansions.insert(expn);
                        }
                        Some(_) => {}
                        None => old.outdated[i] = false,
                    }
                }
            }
        }
        self.links().old = Some(old);
    }

    /// Adds the references of new data to the counts, and drops everything that is not
    /// referenced any more.
    fn settle_refs(&mut self) {
        let links = self.links.as_mut().unwrap();
        if links.incremental.is_none() {
            return;
        }
        for table in 0..ENTRY_TABLES {
            links.new_refs[table] = vec![0; links.new[table].keys.len()];
        }
        links.new_refs[EXPORTS].fill(1);
        links.count_relocs();
        for reloc in &links.entry_relocs {
            if reloc.table() != DEFS {
                links.new_refs[reloc.table()][reloc.number() as usize] += 1;
            }
        }
        for span in links.spans.values() {
            if let Some(ctxt) = span.ctxt() {
                links.new_refs[CONTEXTS][ctxt as usize] += 1;
            }
        }
        for i in 0..links.new_refs[ALLOCS].len() {
            let first = links.canonical(ALLOCS, i as u32) as usize;
            if first != i {
                let refs = std::mem::take(&mut links.new_refs[ALLOCS][i]);
                links.new_refs[ALLOCS][first] += refs;
            }
        }
        let mut zeros = Vec::new();
        for table in 0..COUNTED {
            for i in 0..links.new_refs[table].len() {
                let old_index = if table < ENTRY_TABLES { links.new[table].old[i] } else { NONE };
                if old_index == NONE {
                    if links.new_refs[table][i] == 0 && table != SYMBOLS {
                        zeros.push((table as u8, i as u32));
                    }
                    continue;
                }
                let refs = std::mem::take(&mut links.new_refs[table][i]);
                let old = links.old.as_mut().unwrap();
                old.refs[table][old_index as usize] += refs;
                // The old version of an entry that was encoded again.
                if links.new[table].places[i].is_some() {
                    let files = Arc::clone(&old.files);
                    files.for_each_entry_ref(table, old_index, |table, index| {
                        old.release(table, index)
                    });
                }
            }
        }

        // Where the new versions of old expansions are.
        let replaced: FxHashMap<u32, usize> = {
            let new = &links.new[EXPANSIONS];
            let new = new.old.iter().zip(&new.places).enumerate();
            new.filter(|(_, (old, place))| **old != NONE && place.is_some())
                .map(|(i, (&old, _))| (old, i))
                .collect()
        };
        let mut old_zeros = match &mut links.old {
            Some(old) => {
                let mut zeros = std::mem::take(&mut old.zeros);
                zeros.sort_unstable();
                zeros.dedup();
                zeros.retain(|&(table, i)| old.refs[table as usize][i as usize] == 0);
                zeros
            }
            None => Vec::new(),
        };
        let relocs = std::mem::take(&mut links.entry_relocs);
        loop {
            let mut place = None;
            if let Some((table, i)) = zeros.pop() {
                match table as usize {
                    SYMBOLS => {}
                    SPANS => {
                        if let Some(ctxt) = links.spans[i as usize].ctxt() {
                            links.release_new(CONTEXTS, ctxt, &mut zeros);
                        }
                    }
                    table => place = links.new[table].places[i as usize].clone(),
                }
            } else if let Some((table, i)) = old_zeros.pop() {
                let old = links.old.as_mut().unwrap();
                let files = Arc::clone(&old.files);
                let table = table as usize;
                if table == SYMBOLS {
                    // New data that is encoded later can use it.
                    old.dead[SYMBOLS].push(i);
                    continue;
                }
                old.dead[table].push(i);
                if table == SPANS {
                    let raw = files.tables.raw_span(&files.data, i);
                    if raw.ctxt != 0 {
                        old.release(CONTEXTS, raw.ctxt - first_number(CONTEXTS));
                    }
                    if raw.owner != NO_OWNER {
                        old.owner_refs[raw.owner as usize] -= 1;
                    }
                } else if table == EXPANSIONS
                    && let Some(&new) = replaced.get(&i)
                {
                    place = links.new[table].places[new].clone();
                } else {
                    files.for_each_entry_ref(table, i, |table, index| old.release(table, index));
                }
            } else {
                break;
            }
            if let Some((_, range)) = place {
                for reloc in &relocs[range] {
                    if reloc.table() != DEFS {
                        links.release_new(reloc.table(), reloc.number(), &mut zeros);
                    }
                }
            }
            if let Some(old) = &mut links.old {
                old_zeros.append(&mut old.zeros);
            }
        }
        links.entry_relocs = relocs;
    }

    /// The source map contains the files of all spans that are used.
    fn require_files(&mut self) {
        let links = self.links.as_ref().unwrap();
        let mut places: Vec<OwnerPlace> = Vec::new();
        if let Some(old) = &links.old {
            for (place, &refs) in old.owners.iter().zip(&old.owner_refs) {
                if refs > 0 {
                    places.push(place.expect("a reused span is in something that is gone"));
                }
            }
        }
        let refs = &links.new_refs[SPANS];
        for (i, span) in links.spans.values().enumerate() {
            if links.incremental.is_none() || refs[i] > 0 {
                places.extend(links.span_owner(span));
            }
        }
        for place in places {
            self.require_source_file(place);
        }
    }

    // ---- Linking

    /// Writes the tables, patches all references to them and ends linked mode. Returns the
    /// position of the directory of the tables.
    pub(super) fn link(&mut self) -> Option<NonZero<usize>> {
        let mut links = self.links.take()?;
        let mut phases = Phases::start();
        for (table, len) in [
            (TYPES, links.types.len()),
            (PREDICATES, links.predicates.len()),
            (CONTEXTS, links.contexts.len()),
            (EXPANSIONS, links.expansions.len()),
            (ALLOCS, links.allocs.len()),
        ] {
            assert_eq!(links.new[table].keys.len(), len, "something was encoded too late");
        }
        if links.incremental.is_some() {
            let span_count = links.new_refs[SPANS].len();
            links.count_relocs();
            assert_eq!(span_count, links.spans.len(), "a span was encoded too late");
        } else {
            // Nothing is ever dropped, so the counts do not matter.
            links.new_refs = std::array::from_fn(|table| {
                let len = match table {
                    SYMBOLS => links.symbols.len(),
                    SPANS => links.spans.len(),
                    table => links.new[table].keys.len(),
                };
                vec![1; len]
            });
        }
        let mut old = links.old.take();
        let files = old.as_ref().map(|old| Arc::clone(&old.files));
        let files = files.as_deref();

        // ---- Number the entries.
        let mut merged: Vec<Merged> = Vec::new();
        for table in 0..ENTRY_TABLES {
            let new = &links.new[table];
            let mut events = Vec::new();
            let mut added: Vec<u32> = Vec::new();
            for (i, &old_index) in new.old.iter().enumerate() {
                if new.places[i].is_none() {
                    continue;
                }
                if old_index == NONE {
                    if links.new_refs[table][i] > 0 {
                        added.push(i as u32);
                    }
                } else if old.as_ref().unwrap().refs[table][old_index as usize] > 0 {
                    events.push((old_index, Event::Replace(i as u32)));
                }
            }
            added.sort_unstable_by_key(|&i| new.keys[i as usize]);
            events.extend(added.iter().map(|&i| {
                let key = new.keys[i as usize];
                let position = files.map_or(0, |files| files.side.key_position(table, key));
                (position as u32, Event::Insert(i))
            }));
            if let Some(old) = &old {
                events.extend(old.dead[table].iter().map(|&i| (i, Event::Remove)));
            }
            let old_len = files.map_or(0, |files| files.tables.counts[table]);
            let mut result = merge(table, old_len, new.keys.len(), events);
            for (i, &old_index) in new.old.iter().enumerate() {
                if old_index != NONE {
                    result.new[i] = result.old[old_index as usize];
                }
            }
            // The order does not matter.
            #[allow(rustc::potential_query_instability)]
            for (&i, &first) in &new.aliases {
                result.new[i as usize] = result.new[first as usize];
            }
            merged.push(result);
        }

        let names: Vec<ByteSymbol> = links.symbols.iter().map(|&s| ByteSymbol::new(s)).collect();
        {
            let old_len = files.map_or(0, |files| files.tables.counts[SYMBOLS]);
            let old_name = |i: usize| {
                let files = files.unwrap();
                files.tables.name(&files.data, i as u32 + first_number(SYMBOLS))
            };
            let mut events = Vec::new();
            let mut added = Vec::new();
            let mut same = Vec::new();
            for (i, name) in names.iter().enumerate() {
                let refs = links.new_refs[SYMBOLS][i];
                if refs == 0 {
                    continue;
                }
                let name = name.as_byte_str();
                let position = partition_point(old_len, |i| old_name(i) < name);
                if position < old_len && old_name(position) == name {
                    old.as_mut().unwrap().refs[SYMBOLS][position] += refs;
                    same.push((i, position));
                } else {
                    added.push((position as u32, Event::Insert(i as u32)));
                }
            }
            added.sort_unstable_by_key(|&(_, event)| {
                let Event::Insert(i) = event else { unreachable!() };
                names[i as usize].as_byte_str()
            });
            events.extend(added);
            if let Some(old) = &old {
                let dead = old.dead[SYMBOLS].iter();
                let dead = dead.filter(|&&i| old.refs[SYMBOLS][i as usize] == 0);
                events.extend(dead.map(|&i| (i, Event::Remove)));
            }
            let mut result = merge(SYMBOLS, old_len, names.len(), events);
            for (i, position) in same {
                result.new[i] = result.old[position];
            }
            merged.push(result);
        }
        let mut refs: Vec<Vec<u32>> = (0..=SYMBOLS)
            .map(|table| {
                let old_refs = old.as_ref().map_or(&[][..], |old| &old.refs[table]);
                let mut refs = Vec::with_capacity(merged[table].len);
                for part in &merged[table].parts {
                    match *part {
                        Part::Old(ref range) => refs.extend_from_slice(&old_refs[range.clone()]),
                        Part::New(i) => {
                            let i = i as usize;
                            let old_index =
                                if table < ENTRY_TABLES { links.new[table].old[i] } else { NONE };
                            refs.push(if old_index == NONE {
                                links.new_refs[table][i]
                            } else {
                                old_refs[old_index as usize]
                            });
                        }
                    }
                }
                refs
            })
            .collect();
        phases.done("number entries and names");

        let spans = self.merge_spans(&links, old.as_ref(), &merged[CONTEXTS], &mut refs);
        refs.push(spans.refs.clone());
        merged.push(spans.merged);
        let owners = spans.owners;
        // What only the numbering needed: freed here as the peak memory use of the whole
        // compilation can be in the rest of linking.
        links.spans = Default::default();
        links.span_owners = Default::default();
        links.symbols = Default::default();
        links.types = Default::default();
        links.predicates = Default::default();
        links.contexts = Default::default();
        links.expansions = Default::default();
        links.allocs = Default::default();
        links.new_refs = Default::default();
        phases.done("number spans and owners");

        // ---- Translations from the old and the temporary numbers to the final ones.
        let old_numbers: [&[u32]; TABLES] = std::array::from_fn(|table| match table {
            DEFS => old.as_ref().map_or(&[][..], |old| &old.defs),
            _ => &merged[table].old,
        });
        let moved: [bool; TABLES] = std::array::from_fn(|table| match table {
            DEFS => old.as_ref().is_some_and(|old| !old.same_defs),
            _ => merged[table].moved,
        });
        let any_moved = moved.contains(&true);
        let seen = std::cell::Cell::new(0usize);
        let changed = std::cell::Cell::new(0usize);
        // Patches data that was copied from the previous session.
        let patch_old = |data: &mut [u8], relocs: &[u16]| {
            let (mut count, mut patched) = (0, 0);
            for_each_reloc(relocs, |pos, table| {
                count += 1;
                if moved[table] {
                    let dest = &mut data[pos..][..REF_LEN];
                    let old = read_ref(dest);
                    let new = old_numbers[table][(old - first_number(table)) as usize];
                    if old != new {
                        dest.copy_from_slice(&ref_bytes(new));
                        patched += 1;
                    }
                }
            });
            seen.set(seen.get() + count);
            changed.set(changed.get() + patched);
        };
        let patch_new = |data: &mut [u8], relocs: &[Reloc]| {
            for reloc in relocs {
                if reloc.table() != DEFS {
                    let number = merged[reloc.table()].new[reloc.number() as usize];
                    data[reloc.pos as usize..][..REF_LEN].copy_from_slice(&ref_bytes(number));
                }
            }
        };

        let mut entries = links.entries.take_held();
        // Entries that are not used in the end can refer to others that are not used.
        for (table, new) in links.new.iter().enumerate() {
            for part in &merged[table].parts {
                if let Part::New(i) = *part {
                    let (_, relocs) = new.places[i as usize].clone().unwrap();
                    patch_new(&mut entries, &links.entry_relocs[relocs]);
                }
            }
        }
        if links.incremental.is_none() {
            links.entry_relocs = Vec::new();
        }

        let mut side = links.incremental.is_some().then(|| SideBuilder {
            old: old.as_ref().map(|old| Arc::clone(&old.files)),
            ..Default::default()
        });
        let base = links.base;
        let mut directory_pos = 0;
        let mut relocs = std::mem::take(&mut links.relocs);
        self.opaque.release(|out| {
            patch_new(out, &relocs);
            if side.is_none() {
                relocs = Vec::new();
            }
            phases.done("patch new data");
            if let Some(incremental) = &links.incremental
                && any_moved
            {
                for blocks in &incremental.blocks {
                    if let Blocks::Old(range, start) = blocks {
                        patch_old_blocks(
                            &files.unwrap().side,
                            range.clone(),
                            out,
                            *start,
                            &patch_old,
                        );
                    }
                }
            }
            if stats_enabled() {
                let (seen, changed) = (seen.take(), changed.take());
                eprintln!("RMETA-LINK references in copied blocks: {seen} read, {changed} patched");
            }
            phases.done("patch copied blocks");

            let mut directory: Vec<u64> = Vec::new();
            let start_tables = out.len();
            for table in 0..=SYMBOLS {
                // Tables with entries of different sizes: where each entry starts, then the
                // entries.
                let parts = &merged[table].parts;
                let offsets_pos = out.len();
                let data_pos = offsets_pos + (merged[table].len + 1) * 4;
                out.resize(data_pos, 0);
                let mut next = offsets_pos;
                let mut put_offset = |out: &mut Vec<u8>, offset: usize| {
                    out[next..next + 4].copy_from_slice(&(offset as u32).to_le_bytes());
                    next += 4;
                };
                for part in parts {
                    let offset = out.len() - data_pos;
                    match *part {
                        Part::New(i) if table == SYMBOLS => {
                            put_offset(out, offset);
                            out.extend_from_slice(names[i as usize].as_byte_str());
                        }
                        Part::New(i) => {
                            put_offset(out, offset);
                            let new = &links.new[table];
                            let (range, relocs) = new.places[i as usize].clone().unwrap();
                            let entry_start = range.start as u32;
                            out.extend_from_slice(&entries[range]);
                            if let Some(side) = &mut side {
                                side.keys[table].push(&new.keys[i as usize].to_le_bytes());
                                side.entry_reloc_starts.push(side.entry_relocs.len as u32 / 2);
                                let relocs = &links.entry_relocs[relocs];
                                let mut words = Vec::new();
                                pack_relocs(&mut words, relocs, entry_start);
                                side.entry_relocs.push(bytes_of(&words));
                            }
                        }
                        Part::Old(ref range) => {
                            let files = files.unwrap();
                            let (offsets, _) = files.tables.tables[table];
                            let first = read_u32(&files.data, offsets + range.start * 4) as usize;
                            for i in range.clone() {
                                let old_offset = read_u32(&files.data, offsets + i * 4) as usize;
                                put_offset(out, old_offset - first + offset);
                            }
                            let copied = out.len();
                            let data = files.entries_range(table, range.clone());
                            out.extend_from_slice(&files.data[data]);
                            if table == SYMBOLS {
                                continue;
                            }
                            let side = side.as_mut().unwrap();
                            side.keys[table].push_old(
                                &files.side,
                                Section::Keys as usize + table,
                                range.start * 16..range.end * 16,
                            );
                            let starts = files.side.numbers(Section::EntryRelocStarts as usize);
                            let starts = &starts[files.entry_base[table]..];
                            let first_reloc = starts[range.start];
                            let new_first = side.entry_relocs.len as u32 / 2;
                            side.entry_reloc_starts.extend(
                                starts[range.clone()].iter().map(|s| s - first_reloc + new_first),
                            );
                            let relocs = files.entry_relocs(table, range.clone());
                            let first_byte = first_reloc as usize * 2;
                            side.entry_relocs.push_old(
                                &files.side,
                                Section::EntryRelocs as usize,
                                first_byte..first_byte + relocs.len() * 2,
                            );
                            if any_moved && !relocs.is_empty() {
                                for i in range.clone() {
                                    let old_offset =
                                        read_u32(&files.data, offsets + i * 4) as usize;
                                    let relocs = files.entry_relocs(table, i..i + 1);
                                    patch_old(&mut out[copied + old_offset - first..], relocs);
                                }
                            }
                        }
                    }
                }
                let end = out.len() - data_pos;
                put_offset(out, end);
                directory.extend(
                    [offsets_pos + base, data_pos + base, merged[table].len].map(|v| v as u64),
                );
            }
            if stats_enabled() {
                let (seen, changed) = (seen.take(), changed.take());
                eprintln!(
                    "RMETA-LINK references in copied entries: {seen} read, {changed} patched; \
                     entry tables {} bytes",
                    out.len() - start_tables
                );
            }
            phases.done("write and patch entry tables");

            directory.push((base + out.len()) as u64);
            let put_span = |out: &mut Vec<u8>, &(owner, lo, len, ctxt): &RawSpanKey| {
                out.extend_from_slice(&ref_bytes(owner));
                out.extend_from_slice(&lo.to_le_bytes());
                out.extend_from_slice(&ref_bytes(len));
                out.extend_from_slice(&ref_bytes(ctxt));
            };
            let mut patched = 0usize;
            for part in &merged[SPANS].parts {
                match *part {
                    Part::New(i) => put_span(out, &spans.new[i as usize]),
                    Part::Old(ref range) => {
                        let files = files.unwrap();
                        let start = out.len();
                        let data = &files.data[files.tables.spans..];
                        out.extend_from_slice(&data[range.start * SPAN_LEN..range.end * SPAN_LEN]);
                        if !spans.owners_moved && !moved[CONTEXTS] {
                            continue;
                        }
                        for entry in out[start..].chunks_exact_mut(SPAN_LEN) {
                            let owner = read_ref(entry);
                            let ctxt = read_ref(&entry[10..]);
                            if owner != NO_OWNER {
                                let new = spans.owner_numbers[owner as usize];
                                patched += (new != owner) as usize;
                                entry[..3].copy_from_slice(&ref_bytes(new));
                            }
                            if ctxt != 0 {
                                let new = old_numbers[CONTEXTS][ctxt as usize - 1];
                                patched += (new != ctxt) as usize;
                                entry[10..].copy_from_slice(&ref_bytes(new));
                            }
                        }
                    }
                }
            }
            directory.push((base + out.len()) as u64);
            for owner in &owners {
                for value in owner.row {
                    out.extend_from_slice(&value.to_le_bytes());
                }
            }
            directory.push(merged[SPANS].len as u64);
            directory.push(owners.len() as u64);
            if stats_enabled() {
                let foreign_items = owners.iter().filter(|owner| owner.key.0 == 3).count();
                let foreign_lines = owners.iter().filter(|owner| owner.key.0 & 3 == 2).count();
                eprintln!(
                    "RMETA-LINK spans {}, references in them patched {patched}, owners {} \
                     (definitions of other crates {foreign_items}, lines in files of other crates \
                     {foreign_lines})",
                    merged[SPANS].len,
                    owners.len()
                );
            }

            assert_eq!(directory.len(), LinkTables::DIRECTORY_LEN);
            directory_pos = base + out.len();
            for value in directory {
                out.extend_from_slice(&value.to_le_bytes());
            }
            phases.done("write spans and owners");

            if let Some(side) = &mut side {
                let incremental = links.incremental.as_ref().unwrap();
                side.add_blocks(incremental, &relocs, base, old.as_ref(), &merged);
                relocs = Vec::new();
                side.refs = refs;
                side.owners = owners
                    .iter()
                    .flat_map(|owner| {
                        [owner.key.0, owner.key.1, owner.key.2, owner.key.3, owner.refs]
                    })
                    .collect();
                if rustc_data_structures::incr_experiments::verify() {
                    side.verify(out, base);
                }
            }
            phases.done("build metadata.blocks");
        });
        phases.done("hash and write metadata");

        if let Some(mut side) = side {
            let incremental = links.incremental.unwrap();
            if stats_enabled() {
                let reused =
                    old.as_ref().map_or(0, |old| old.reused.iter().filter(|&&r| r).count());
                let blocks = incremental.defs.len() + 1;
                let runs = incremental.blocks.len();
                eprintln!(
                    "RMETA-LINK blocks {blocks} reused {reused} parts {runs} moved {moved:?}"
                );
            }
            if old.as_ref().is_some_and(|old| old.same_defs) {
                let old = &files.unwrap().side;
                side.defs.push_old(old, Section::Defs as usize, 0..incremental.defs.len() * 8);
            } else {
                let definitions = self.tcx.definitions();
                for &def in &incremental.defs {
                    let hash = definitions.def_path_hash(def).local_hash().as_u64();
                    side.defs.push(&hash.to_le_bytes());
                }
            }
            let source_files = self.tcx.sess.source_map().files();
            // Sorted below.
            #[allow(rustc::potential_query_instability)]
            let mut order: Vec<(u32, usize)> =
                links.file_order.iter().map(|(&file, &number)| (number, file)).collect();
            order.sort_unstable();
            for (_, file) in order {
                let file = &source_files[file];
                let lines = file.lines();
                side.files.extend_from_slice(&file.stable_id.to_le_bytes());
                side.files.extend_from_slice(&content_hash(file));
                side.files.extend_from_slice(&(lines.len() as u32).to_le_bytes());
                side.lines.extend(lines.iter().map(|line| line.0));
            }
            side.crates = incremental.crates.to_le_bytes();
            side.impls = vec![incremental.impls.0, incremental.impls.1];
            side.tables = incremental.tables.into_flattened();
            self.side_file = Some(side);
            phases.done("build metadata.blocks");
        }
        NonZero::new(directory_pos)
    }

    /// Owners are sorted by definition, then files. The spans of an owner are next to each other
    /// and sorted by position.
    fn merge_spans(
        &self,
        links: &Links<'tcx>,
        old: Option<&Old>,
        contexts: &Merged,
        refs: &mut [Vec<u32>],
    ) -> MergedSpans {
        let files = old.map(|old| &*old.files);
        let key_and_row = |(owner, file, start): OwnerPlace| -> (OwnerKey, [u32; 5]) {
            match owner {
                Owner::Item(def_id) => {
                    let index = self.local_defs_remapping.map_local_def_id(def_id).index.as_u32();
                    let row = [LOCAL_CRATE.as_u32(), links.file_order[&file], start, index, 0];
                    ((0, index, 0, 0), row)
                }
                Owner::File(file) => {
                    let file = links.file_order[&file];
                    ((1, file, 0, 0), [LOCAL_CRATE.as_u32(), file, 0, NONE, 0])
                }
                Owner::ForeignFile(cnum, id, line) => {
                    let (lo, hi) = (id as u32, (id >> 32) as u32);
                    // The kinds of keys are the low 2 bits of the first number.
                    let key = (2 | line << 2, cnum.as_u32(), lo, hi);
                    (key, [cnum.as_u32(), lo, hi, FOREIGN_FILE, line])
                }
                Owner::ForeignItem(def_id) => {
                    let hash = self.tcx.def_path_hash(def_id).local_hash().as_u64();
                    let (lo, hi) = (hash as u32, (hash >> 32) as u32);
                    let cnum = def_id.krate.as_u32();
                    ((3, cnum, lo, hi), [cnum, lo, hi, FOREIGN_ITEM, 0])
                }
            }
        };

        let mut owners: Vec<FinalOwner> = Vec::new();
        if let Some(old) = old {
            for (i, (place, &refs)) in old.owners.iter().zip(&old.owner_refs).enumerate() {
                if refs > 0 {
                    let (key, row) = key_and_row(place.unwrap());
                    owners.push(FinalOwner { key, row, refs, old: i as u32 });
                }
            }
        }
        // If definitions changed their order, all spans have to be sorted again.
        let in_order = owners.is_sorted_by_key(|owner| owner.key);
        let mut owner_spans = vec![0u32; links.span_owners.len()];
        for (i, span) in links.spans.values().enumerate() {
            if links.new_refs[SPANS][i] > 0 && span.owner != NONE {
                owner_spans[span.owner as usize] += 1;
            }
        }
        for (&place, &refs) in links.span_owners.iter().zip(&owner_spans) {
            if refs > 0 {
                let (key, row) = key_and_row(place);
                owners.push(FinalOwner { key, row, refs, old: NONE });
            }
        }
        // The old ones are first among the same keys.
        owners.sort_by_key(|owner| owner.key);
        owners.dedup_by(|next, owner| {
            let same = next.key == owner.key;
            if same {
                owner.refs += next.refs;
            }
            same
        });
        let mut owner_numbers = vec![NONE; old.map_or(0, |old| old.owners.len())];
        let mut owners_moved = false;
        for (i, owner) in owners.iter().enumerate().filter(|(_, owner)| owner.old != NONE) {
            owner_numbers[owner.old as usize] = i as u32;
            owners_moved |= owner.old != i as u32;
        }
        // The final number of each of `links.span_owners`.
        let owner_finals: Vec<u32> = links
            .span_owners
            .iter()
            .zip(&owner_spans)
            .map(|(&place, &refs)| {
                if refs == 0 {
                    return NONE;
                }
                let key = key_and_row(place).0;
                owners.binary_search_by_key(&key, |owner| owner.key).unwrap() as u32
            })
            .collect();
        let find_owner =
            |owner: u32| if owner == NONE { NO_OWNER } else { owner_finals[owner as usize] };

        // The spans that have to be put in their place: the new ones, and old ones whose position
        // can be different. Sorted by their final content.
        let mut loose: Vec<(RawSpanKey, bool, u32)> = Vec::new();
        let old_len = files.map_or(0, |files| files.tables.counts[SPANS]);
        let raw = |i: usize| {
            let files = files.unwrap();
            files.tables.raw_span(&files.data, i as u32)
        };
        // The old spans of an owner.
        let spans_of = |owner: u32| {
            let start = partition_point(old_len, |i| raw(i).owner < owner);
            start..partition_point(old_len, |i| raw(i).owner <= owner)
        };
        let old_context = |ctxt: u32| if ctxt == 0 { 0 } else { contexts.old[ctxt as usize - 1] };
        // Whether the spans of an old owner are loose.
        let mut is_loose = vec![!in_order; owner_numbers.len()];
        let mut events: Vec<(u32, Event)> = Vec::new();
        if let Some(old) = old {
            let file_keys = old.files.side.numbers(Section::Owners as usize).chunks_exact(5);
            for (owner, key) in file_keys.enumerate() {
                if key[0] == 1 && old.file_changed[key[1] as usize] {
                    is_loose[owner] = true;
                }
                if !is_loose[owner] || old.owner_refs[owner] == 0 {
                    continue;
                }
                for i in spans_of(owner as u32) {
                    if old.refs[SPANS][i] == 0 {
                        continue;
                    }
                    let span = raw(i);
                    let lo = match old.owners[owner].unwrap() {
                        (Owner::File(file), ..) => {
                            self.translate_position(&old.files, key[1] as usize, file, span.lo)
                        }
                        _ => span.lo,
                    };
                    let key = (owner_numbers[owner], lo as i32, span.len, old_context(span.ctxt));
                    loose.push((key, true, i as u32));
                    events.push((i as u32, Event::Remove));
                }
            }
            events.extend(old.dead[SPANS].iter().map(|&i| (i, Event::Remove)));
        }
        loose.reserve(links.spans.len());
        for (i, span) in links.spans.values().enumerate() {
            if links.new_refs[SPANS][i] > 0 {
                let ctxt = span.ctxt().map_or(0, |ctxt| contexts.new[ctxt as usize]);
                loose.push(((find_owner(span.owner), span.lo, span.len, ctxt), false, i as u32));
            }
        }
        loose.sort_unstable();

        // Find the place of each.
        let mut old_refs = old.map_or(Vec::new(), |old| old.refs[SPANS].clone());
        let mut new: Vec<RawSpanKey> = Vec::new();
        let mut new_refs: Vec<u32> = Vec::new();
        // Each span with its place, 8 bytes: whether it is old in the high bit of the first, its
        // index in the others; whether its place is in `new` in the high bit of the second.
        const HIGH: u32 = 1 << 31;
        let mut places: Vec<(u32, u32)> = Vec::with_capacity(loose.len());
        let mut last_owner = None;
        for group in loose.chunk_by(|a, b| a.0 == b.0) {
            let key = group[0].0;
            let (owner, range) = match &last_owner {
                Some((owner, range)) if *owner == key.0 => (*owner, Range::clone(range)),
                _ => {
                    let old_owner = match owners.get(key.0 as usize) {
                        Some(owner) if owner.old != NONE => Some(owner.old),
                        Some(_) => None,
                        None => Some(NO_OWNER),
                    };
                    let range = match old_owner {
                        _ if old_len == 0 => 0..0,
                        Some(NO_OWNER) => spans_of(NO_OWNER),
                        Some(owner) if !is_loose[owner as usize] => spans_of(owner),
                        _ if !in_order => 0..0,
                        Some(owner) => {
                            let start = spans_of(owner).start;
                            start..start
                        }
                        None => {
                            let next = owners[key.0 as usize..].iter().find(|o| o.old != NONE);
                            let start = spans_of(next.map_or(NO_OWNER, |owner| owner.old)).start;
                            start..start
                        }
                    };
                    (key.0, range)
                }
            };
            last_owner = Some((owner, range.clone()));
            let content = |i: usize| {
                let span = raw(range.start + i);
                (span.lo as i32, span.len, old_context(span.ctxt))
            };
            let wanted = (key.1, key.2, key.3);
            let i = partition_point(range.len(), |i| content(i) < wanted);
            let group_refs: u32 = group
                .iter()
                .map(|&(_, is_old, i)| {
                    if is_old {
                        old.unwrap().refs[SPANS][i as usize]
                    } else {
                        links.new_refs[SPANS][i as usize]
                    }
                })
                .sum();
            let position = range.start + i;
            // An unused span with the same content can be in front of a used one.
            let same = (i..range.len())
                .take_while(|&i| content(i) == wanted)
                .find(|&i| old_refs[range.start + i] > 0);
            let duplicates = if let Some(i) = same {
                old_refs[range.start + i] += group_refs;
                let place = (range.start + i) as u32;
                places
                    .extend(group.iter().map(|&(_, is_old, j)| (j | (is_old as u32) << 31, place)));
                group.len()
            } else {
                events.push((position as u32, Event::Insert(new.len() as u32)));
                let place = new.len() as u32 | HIGH;
                places
                    .extend(group.iter().map(|&(_, is_old, j)| (j | (is_old as u32) << 31, place)));
                new.push(key);
                new_refs.push(group_refs);
                group.len() - 1
            };
            // The same span was counted several times.
            if key.3 != 0 {
                refs[CONTEXTS][key.3 as usize - 1] -= duplicates as u32;
            }
            if key.0 != NO_OWNER {
                owners[key.0 as usize].refs -= duplicates as u32;
            }
        }

        drop(loose);

        let mut merged = merge(SPANS, old_len, new.len(), events);
        let inserted = std::mem::replace(&mut merged.new, vec![NONE; links.spans.len()]);
        for (i, place) in places {
            let (is_old, i) = (i & HIGH != 0, i & !HIGH);
            let number = if place & HIGH != 0 {
                inserted[(place & !HIGH) as usize]
            } else {
                merged.old[place as usize]
            };
            if is_old {
                merged.moved |= number != i;
                merged.old[i as usize] = number;
            } else {
                merged.new[i as usize] = number;
            }
        }
        let mut span_refs = Vec::with_capacity(merged.len);
        for part in &merged.parts {
            match *part {
                Part::Old(ref range) => span_refs.extend_from_slice(&old_refs[range.clone()]),
                Part::New(i) => span_refs.push(new_refs[i as usize]),
            }
        }
        MergedSpans { merged, new, refs: span_refs, owners, owner_numbers, owners_moved }
    }

    /// Spans that are not relative to a definition are hashed by line and column, so the position
    /// in the file can change without making anything red.
    fn translate_position(&self, files: &OldFiles, number: usize, file: usize, pos: u32) -> u32 {
        let records = files.side.section(Section::Files);
        let line_count = |i: usize| read_u32(records, i * FILE_LEN + 32) as usize;
        let first: usize = (0..number).map(line_count).sum();
        let lines = &files.side.section(Section::Lines)[first * 4..][..line_count(number) * 4];
        let line = partition_point(line_count(number), |i| read_u32(lines, i * 4) <= pos) - 1;
        let column = pos - read_u32(lines, line * 4);
        self.tcx.sess.source_map().files()[file].lines()[line].0 + column
    }
}

#[inline(never)]
fn patch_old_blocks(
    side: &SideFile,
    range: Range<usize>,
    out: &mut [u8],
    start: usize,
    patch: &impl Fn(&mut [u8], &[u16]),
) {
    let first = side.blocks(range.start..range.start).data.start;
    let words = side.words(Section::BlockRelocs);
    for i in range {
        let block = side.blocks(i..i + 1);
        patch(&mut out[block.data.start - first + start..], &words[block.relocs]);
    }
}

/// 16 bytes that identify the content of a source file.
fn content_hash(file: &SourceFile) -> [u8; 16] {
    let mut result = [0; 16];
    let hash = file.src_hash.hash_bytes();
    let len = hash.len().min(16);
    result[..len].copy_from_slice(&hash[..len]);
    result
}

fn pack_table_and_index(table: usize, index: u32) -> u32 {
    assert!(index < 1 << 24);
    (table as u32) << 24 | index
}

fn unpack_table_and_index(value: u32) -> (usize, u32) {
    ((value >> 24) as usize, value & 0xff_ffff)
}

fn stats_enabled() -> bool {
    rustc_data_structures::incr_experiments::stats()
}

/// The per-definition tables of the previous session.
pub(super) struct OldTables<'a> {
    pub(super) data: &'a [u8],
    places: &'a [u32],
    /// The definitions whose cells are not reused, for every table.
    excluded: Vec<Vec<u32>>,
    defs: &'a [u32],
    pub(super) same_defs: bool,
    /// What was copied to a new position.
    moves: Vec<(Range<usize>, usize)>,
    last_move: std::cell::Cell<usize>,
}

impl OldTables<'_> {
    /// Position, `width_and_sparse` and length.
    pub(super) fn place(&self, table: u8) -> [usize; 3] {
        let mut places = self.places.chunks_exact(4);
        let place = places.find(|place| place[0] == u32::from(table)).unwrap();
        [place[1], place[2], place[3]].map(|v| v as usize)
    }

    pub(super) fn excluded(&self, table: u8) -> &[u32] {
        &self.excluded[table as usize]
    }

    /// The new number of a definition.
    #[inline]
    pub(super) fn def(&self, old: usize) -> Option<usize> {
        if self.same_defs {
            return Some(old);
        }
        Some(self.defs[old] as usize).filter(|&new| new != NONE as usize)
    }

    /// The new position of data that was copied.
    #[inline]
    pub(super) fn position(&self, old: u64) -> u64 {
        let old = old as usize;
        let (range, new) = &self.moves[self.last_move.get()];
        if range.contains(&old) {
            return (old - range.start + new) as u64;
        }
        let i = self.moves.partition_point(|(range, _)| range.end <= old);
        self.last_move.set(i);
        let (range, new) = &self.moves[i];
        assert!(range.contains(&old), "a table refers to data that is gone");
        (old - range.start + new) as u64
    }
}

type OwnerKey = (u32, u32, u32, u32);
/// Number of the owner, `lo`, length, context.
type RawSpanKey = (u32, i32, u32, u32);

struct FinalOwner {
    key: OwnerKey,
    row: [u32; 5],
    /// Number of spans.
    refs: u32,
    /// Its number in the previous session, or `NONE`.
    old: u32,
}

struct MergedSpans {
    merged: Merged,
    new: Vec<RawSpanKey>,
    refs: Vec<u32>,
    owners: Vec<FinalOwner>,
    owner_numbers: Vec<u32>,
    owners_moved: bool,
}

/// A change of the entries of a table, at a position in the old table.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Event {
    Insert(u32),
    Replace(u32),
    Remove,
}

/// A part of a new table.
enum Part {
    /// Entries of the old table.
    Old(Range<usize>),
    New(u32),
}

/// The final order of a table, and the final numbers of the old and the new entries. Old entries
/// that were removed have the number of their successor.
struct Merged {
    parts: Vec<Part>,
    old: Vec<u32>,
    new: Vec<u32>,
    len: usize,
    /// Whether old entries have other numbers now.
    moved: bool,
}

/// Entries that are inserted at the same position have to be in order.
fn merge(table: usize, old_len: usize, new_len: usize, mut events: Vec<(u32, Event)>) -> Merged {
    events.sort_by_key(|&(position, event)| (position, !matches!(event, Event::Insert(_))));
    let first = first_number(table);
    let mut result = Merged {
        parts: Vec::new(),
        old: Vec::with_capacity(old_len),
        new: vec![NONE; new_len],
        len: 0,
        moved: false,
    };
    let copy = |result: &mut Merged, to: usize| {
        let from = result.old.len();
        if from < to {
            let shift = first + result.len as u32;
            result.old.extend((0..(to - from) as u32).map(|i| i + shift));
            result.moved |= from != result.len;
            result.len += to - from;
            result.parts.push(Part::Old(from..to));
        }
    };
    for (position, event) in events {
        copy(&mut result, position as usize);
        let number = first + result.len as u32;
        if let Event::Insert(i) | Event::Replace(i) = event {
            result.new[i as usize] = number;
            result.parts.push(Part::New(i));
            result.len += 1;
        }
        if let Event::Replace(_) | Event::Remove = event {
            assert_eq!(result.old.len(), position as usize, "an entry is removed twice");
            result.moved |= matches!(event, Event::Replace(_)) && number != position + first;
            result.old.push(number);
        }
    }
    copy(&mut result, old_len);
    result
}

fn fingerprint<'tcx, T: StableHash>(tcx: TyCtxt<'tcx>, value: &T) -> Fingerprint {
    tcx.with_stable_hashing_context(|mut hcx| {
        let mut hasher = StableHasher::new();
        value.stable_hash(&mut hcx, &mut hasher);
        hasher.finish()
    })
}

/// A section that consists of parts of the previous file and of new data. The old parts are only
/// copied when the file is written.
#[derive(Default)]
struct Pieces {
    /// Number of bytes.
    len: usize,
    parts: Vec<Piece>,
}

enum Piece {
    /// A range of the previous file.
    Old(Range<usize>),
    New(Vec<u8>),
}

impl Pieces {
    fn push(&mut self, data: &[u8]) {
        self.len += data.len();
        if let Some(Piece::New(last)) = self.parts.last_mut() {
            last.extend_from_slice(data);
        } else {
            self.parts.push(Piece::New(data.to_vec()));
        }
    }

    /// Adds these bytes of a section of the previous file.
    fn push_old(&mut self, side: &SideFile, section: usize, range: Range<usize>) {
        let place = side.place(section);
        assert!(range.end <= place.len());
        self.len += range.len();
        let range = place.start + range.start..place.start + range.end;
        match self.parts.last_mut() {
            Some(Piece::Old(last)) if last.end == range.start => last.end = range.end,
            _ => self.parts.push(Piece::Old(range)),
        }
    }

    fn slices<'a>(&'a self, old: &'a [u8]) -> impl Iterator<Item = &'a [u8]> {
        self.parts.iter().map(move |part| match part {
            Piece::Old(range) => &old[range.clone()],
            Piece::New(data) => data,
        })
    }

    fn to_words(&self, old: &[u8]) -> Vec<u16> {
        let bytes = self.slices(old).collect::<Vec<_>>().concat();
        bytes.as_chunks::<2>().0.iter().map(|&word| u16::from_le_bytes(word)).collect()
    }
}

#[derive(Default)]
pub(super) struct SideBuilder {
    /// The previous files.
    old: Option<Arc<OldFiles>>,
    /// The bytes of the `Fingerprint`.
    crates: [u8; 16],
    defs: Pieces,
    keys: [Pieces; ENTRY_TABLES],
    entry_reloc_starts: Vec<u32>,
    entry_relocs: Pieces,
    refs: Vec<Vec<u32>>,
    blocks: Vec<u32>,
    block_relocs: Pieces,
    block_cells: Pieces,
    rest_refs: Vec<u32>,
    rest_cells: Vec<u32>,
    impls: Vec<u32>,
    tables: Vec<u32>,
    files: Vec<u8>,
    lines: Vec<u32>,
    owners: Vec<u32>,
}

fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: only used for integers.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

impl SideBuilder {
    #[inline(never)]
    fn add_blocks(
        &mut self,
        incremental: &Incremental,
        relocs: &[Reloc],
        base: usize,
        old: Option<&Old>,
        merged: &[Merged],
    ) {
        self.entry_reloc_starts.push(self.entry_relocs.len as u32 / 2);
        let mut rest_start = 0;
        let add_rest = |this: &mut Self, range: Range<usize>| {
            for reloc in &relocs[range] {
                let table = reloc.table();
                if table != DEFS {
                    let number = merged[table].new[reloc.number() as usize] - first_number(table);
                    this.rest_refs.push(pack_table_and_index(table, number));
                }
            }
        };
        let mut end = None;
        for blocks in &incremental.blocks {
            let (start, len) = match blocks {
                Blocks::New(block) => (block.data.start, block.data.len()),
                Blocks::Old(range, start) => {
                    (*start, old.unwrap().files.side.blocks(range.clone()).data.len())
                }
            };
            assert!(end.is_none_or(|end| end == start), "something is between the blocks");
            end = Some(start + len);
            let starts = [
                (base + start) as u32,
                self.block_relocs.len as u32 / 2,
                self.block_cells.len as u32 / 4,
            ];
            match blocks {
                Blocks::New(block) => {
                    add_rest(self, rest_start..block.relocs.start);
                    rest_start = block.relocs.end;
                    self.blocks.extend(starts);
                    let relocs = &relocs[block.relocs.clone()];
                    let mut words = Vec::new();
                    pack_relocs(&mut words, relocs, block.data.start as u32);
                    self.block_relocs.push(bytes_of(&words));
                    self.block_cells.push(bytes_of(&incremental.cells[block.cells.clone()]));
                }
                Blocks::Old(range, _) => {
                    let old = old.unwrap();
                    let side = &old.files.side;
                    let records = side.numbers(Section::Blocks as usize);
                    let records = &records[range.start * 3..range.end * 3];
                    let shift: [u32; 3] =
                        std::array::from_fn(|i| starts[i].wrapping_sub(records[i]));
                    self.blocks.extend(
                        records
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .flat_map(|r| [0, 1, 2].map(|i| r[i].wrapping_add(shift[i]))),
                    );
                    let old_blocks = side.blocks(range.clone());
                    let (relocs, cells) = (old_blocks.relocs, old_blocks.cells);
                    self.block_relocs.push_old(
                        side,
                        Section::BlockRelocs as usize,
                        relocs.start * 2..relocs.end * 2,
                    );
                    if old.same_defs {
                        self.block_cells.push_old(
                            side,
                            Section::BlockCells as usize,
                            cells.start * 4..cells.end * 4,
                        );
                    } else {
                        let cells = &side.numbers(Section::BlockCells as usize)[cells];
                        let cells = cells.iter().map(|&cell| {
                            let (table, def) = unpack_table_and_index(cell);
                            pack_table_and_index(table, old.defs[def as usize])
                        });
                        self.block_cells.push(bytes_of(&cells.collect::<Vec<u32>>()));
                    }
                }
            }
        }
        add_rest(self, rest_start..relocs.len());
        self.blocks.extend([
            (base + end.unwrap_or(0)) as u32,
            self.block_relocs.len as u32 / 2,
            self.block_cells.len as u32 / 4,
        ]);
        self.rest_cells = incremental.rest_cells.clone();
    }

    /// Compares the reference counts with the references in the data.
    fn verify(&self, out: &[u8], base: usize) {
        let mut data = vec![0; base];
        data.extend_from_slice(out);
        let old = self.old.as_ref().map_or(&[][..], |old| &old.side.0);
        let (block_relocs, entry_relocs) =
            (self.block_relocs.to_words(old), self.entry_relocs.to_words(old));
        let at = |i: usize| {
            let start = data.len() - LinkTables::DIRECTORY_LEN * 8;
            u64::from_le_bytes(data[start + i * 8..][..8].try_into().unwrap()) as usize
        };
        let mut counts: Vec<Vec<u32>> = self.refs.iter().map(|refs| vec![0; refs.len()]).collect();
        counts[EXPORTS].fill(1);
        let mut add = |start: usize, relocs: &[u16]| {
            for_each_reloc(relocs, |pos, table| {
                if table != DEFS {
                    let index = read_ref(&data[start + pos..]) - first_number(table);
                    counts[table][index as usize] += 1;
                }
            })
        };
        for pair in self.blocks.chunks_exact(3).collect::<Vec<_>>().windows(2) {
            add(pair[0][0] as usize, &block_relocs[pair[0][1] as usize..pair[1][1] as usize]);
        }
        let mut entry = 0;
        for table in 0..ENTRY_TABLES {
            let (offsets, start) = (at(table * 3), at(table * 3 + 1));
            for i in 0..at(table * 3 + 2) {
                let relocs = self.entry_reloc_starts[entry] as usize
                    ..self.entry_reloc_starts[entry + 1] as usize;
                add(start + read_u32(&data, offsets + i * 4) as usize, &entry_relocs[relocs]);
                entry += 1;
            }
        }
        for &reference in &self.rest_refs {
            let (table, index) = unpack_table_and_index(reference);
            counts[table][index as usize] += 1;
        }
        let mut owners = vec![0; self.owners.len() / 5];
        for i in 0..at(SPANS * 3 + 2) {
            let span = &data[at(SPANS * 3) + i * SPAN_LEN..];
            let (owner, ctxt) = (read_ref(span), read_ref(&span[10..]));
            if owner != NO_OWNER {
                owners[owner as usize] += 1;
            }
            if ctxt != 0 {
                counts[CONTEXTS][ctxt as usize - 1] += 1;
            }
        }
        for (table, (expected, refs)) in counts.iter().zip(&self.refs).enumerate() {
            for (i, (expected, refs)) in expected.iter().zip(refs).enumerate() {
                assert!(
                    expected == refs && *refs > 0,
                    "table {table} entry {i}: {expected} {refs}"
                );
            }
        }
        assert!(owners.iter().eq(self.owners.iter().skip(4).step_by(5)), "wrong owner counts");
        eprintln!("RMETA-LINK reference counts verified");
    }

    /// Writes the file for metadata with this hash.
    pub(super) fn write(&self, path: &Path, hash: Fingerprint) -> std::io::Result<()> {
        let mut phases = Phases::start();
        let mut hashes = hash.to_le_bytes().to_vec();
        hashes.extend_from_slice(&self.crates);
        let old = self.old.as_ref().map_or(&[][..], |old| &old.side.0);
        let mut sections: Vec<Vec<&[u8]>> = vec![vec![&hashes], self.defs.slices(old).collect()];
        sections.extend(self.keys.iter().map(|keys| keys.slices(old).collect()));
        sections.push(vec![bytes_of(&self.entry_reloc_starts)]);
        sections.push(self.entry_relocs.slices(old).collect());
        sections.extend(self.refs.iter().map(|refs| vec![bytes_of(refs)]));
        sections.extend([
            vec![bytes_of(&self.blocks)],
            self.block_relocs.slices(old).collect(),
            self.block_cells.slices(old).collect(),
            vec![bytes_of(&self.rest_refs)],
            vec![bytes_of(&self.rest_cells)],
            vec![bytes_of(&self.impls)],
            vec![bytes_of(&self.tables)],
            vec![&self.files],
            vec![bytes_of(&self.lines)],
            vec![bytes_of(&self.owners)],
        ]);
        assert_eq!(sections.len(), SECTIONS);
        let mut directory: Vec<u32> = Vec::new();
        let mut position = SECTIONS * 8;
        for section in &sections {
            let len: usize = section.iter().map(|part| part.len()).sum();
            directory.extend([u32::try_from(position).unwrap(), len as u32]);
            position += len.next_multiple_of(4);
        }
        // It can be a hard link to the previous file, which is still mapped.
        if let Err(err) = std::fs::remove_file(path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            return Err(err);
        }
        let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
        file.write_all(bytes_of(&directory))?;
        for (section, len) in sections.iter().zip(directory.iter().skip(1).step_by(2)) {
            for part in section {
                file.write_all(part)?;
            }
            file.write_all(&[0; 3][..(len.next_multiple_of(4) - len) as usize])?;
        }
        file.flush()?;
        phases.done("write metadata.blocks");
        if stats_enabled() {
            eprintln!("RMETA-LINK metadata.blocks {position} bytes");
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------------------------

/// The positions of the tables in a linked metadata file.
#[derive(Copy, Clone)]
pub(super) struct LinkTables {
    /// Where the offsets and the data are, for the `ENTRY_TABLES` and `SYMBOLS`.
    tables: [(usize, usize); ENTRY_TABLES + 1],
    spans: usize,
    owners: usize,
    owner_count: usize,
    /// Number of entries.
    counts: [usize; TABLES - 1],
}

struct RawSpan {
    owner: u32,
    lo: u32,
    len: u32,
    ctxt: u32,
}

pub(super) struct LinkedSpan {
    /// Crate number in the metadata, index of the file, `lo` in the file.
    pub(super) place: Option<(u32, u32, u32)>,
    /// The index of the definition of this crate that the span is relative to.
    pub(super) parent: Option<u32>,
    /// Crate number in the metadata and local hash of the definition of another crate that the
    /// span is relative to, and `lo` relative to its start. `place` is `None` then.
    pub(super) foreign_parent: Option<(u32, u64, u32)>,
    /// Crate number in the metadata and stable id of a file of another crate that the span is
    /// in, the line and the column. `place` is `None` then.
    pub(super) foreign_file: Option<(u32, u64, u32, u32)>,
    pub(super) len: u32,
    pub(super) ctxt: u32,
}

impl LinkTables {
    /// The positions and counts of the tables, then the number of span owners.
    const DIRECTORY_LEN: usize = (TABLES - 1) * 3 + 1;

    /// Reads the directory and the hash of a metadata file. `None` if it is not linked.
    fn open(data: &[u8]) -> Option<(LinkTables, [u8; 16])> {
        if !data.starts_with(super::METADATA_HEADER) {
            return None;
        }
        let hash = data[super::CRATE_HASH_OFFSET..][..16].try_into().unwrap();
        Some((LinkTables::read(data)?, hash))
    }

    /// `data` has to start with the metadata header.
    pub(super) fn read(data: &[u8]) -> Option<LinkTables> {
        let at = |pos: usize| u64::from_le_bytes(data[pos..][..8].try_into().unwrap()) as usize;
        let directory = at(super::LINK_POS_OFFSET);
        if directory == 0 {
            return None;
        }
        let at = |i: usize| at(directory + i * 8);
        Some(LinkTables {
            tables: std::array::from_fn(|table| (at(table * 3), at(table * 3 + 1))),
            spans: at(SPANS * 3),
            owners: at(SPANS * 3 + 1),
            owner_count: at((TABLES - 1) * 3),
            counts: std::array::from_fn(|table| at(table * 3 + 2)),
        })
    }

    fn entry_range(&self, data: &[u8], table: usize, index: u32) -> Range<usize> {
        let (offsets, start) = self.tables[table];
        let offset = |i: usize| start + read_u32(data, offsets + i * 4) as usize;
        offset(index as usize)..offset(index as usize + 1)
    }

    fn entry_pos(&self, data: &[u8], table: usize, index: u32) -> usize {
        let (offsets, start) = self.tables[table];
        start + read_u32(data, offsets + index as usize * 4) as usize
    }

    pub(super) fn type_pos(&self, data: &[u8], number: u32) -> usize {
        self.entry_pos(data, TYPES, number)
    }

    pub(super) fn predicate_pos(&self, data: &[u8], number: u32) -> usize {
        self.entry_pos(data, PREDICATES, number)
    }

    pub(super) fn context_pos(&self, data: &[u8], number: u32) -> usize {
        self.entry_pos(data, CONTEXTS, number - first_number(CONTEXTS))
    }

    /// The position of the `ExpnHash`, which is followed by the `ExpnData`.
    pub(super) fn expansion_pos(&self, data: &[u8], number: u32) -> Option<usize> {
        let index = number.checked_sub(first_number(EXPANSIONS))?;
        ((index as usize) < self.counts[EXPANSIONS])
            .then(|| self.entry_pos(data, EXPANSIONS, index))
    }

    /// The numbers of all expansions.
    pub(super) fn expansions(&self) -> Range<u32> {
        let first = first_number(EXPANSIONS);
        first..first + self.counts[EXPANSIONS] as u32
    }

    pub(super) fn alloc_positions(&self, data: &[u8]) -> Vec<u64> {
        (0..self.counts[ALLOCS] as u32).map(|i| self.entry_pos(data, ALLOCS, i) as u64).collect()
    }

    pub(super) fn export_positions(&self, data: &[u8]) -> impl Iterator<Item = usize> {
        (0..self.counts[EXPORTS] as u32).map(move |i| self.entry_pos(data, EXPORTS, i))
    }

    /// The bytes of a name that is not predefined.
    pub(super) fn name<'a>(&self, data: &'a [u8], symbol: u32) -> &'a [u8] {
        &data[self.entry_range(data, SYMBOLS, symbol - first_number(SYMBOLS))]
    }

    fn raw_span(&self, data: &[u8], index: u32) -> RawSpan {
        let entry = &data[self.spans + index as usize * SPAN_LEN..][..SPAN_LEN];
        RawSpan {
            owner: read_ref(entry),
            lo: read_u32(entry, 3),
            len: read_ref(&entry[7..]),
            ctxt: read_ref(&entry[10..]),
        }
    }

    pub(super) fn span(&self, data: &[u8], number: u32) -> LinkedSpan {
        let span = self.raw_span(data, number);
        let mut parent = None;
        let mut foreign_parent = None;
        let mut foreign_file = None;
        let mut place = None;
        if span.owner != NO_OWNER {
            let owner = self.owners + span.owner as usize * OWNER_LEN;
            let (cnum, file, start) =
                (read_u32(data, owner), read_u32(data, owner + 4), read_u32(data, owner + 8));
            match read_u32(data, owner + 12) {
                FOREIGN_ITEM => {
                    let hash = file as u64 | (start as u64) << 32;
                    foreign_parent = Some((cnum, hash, span.lo));
                }
                FOREIGN_FILE => {
                    let id = file as u64 | (start as u64) << 32;
                    foreign_file = Some((cnum, id, read_u32(data, owner + 16), span.lo));
                }
                def => {
                    parent = Some(def).filter(|&def| def != NONE);
                    place = Some((cnum, file, start.wrapping_add(span.lo)));
                }
            }
        }
        LinkedSpan { place, parent, foreign_parent, foreign_file, len: span.len, ctxt: span.ctxt }
    }

    /// Definition, file and start of every definition that spans are relative to, sorted.
    pub(super) fn span_parent_places(&self, data: &[u8]) -> Vec<(u32, (u32, u32))> {
        // Owners are sorted by their key, which starts with the definitions.
        (0..self.owner_count)
            .map(|i| self.owners + i * OWNER_LEN)
            .map(|row| {
                (read_u32(data, row + 12), (read_u32(data, row + 4), read_u32(data, row + 8)))
            })
            .take_while(|&(def, _)| def < FOREIGN_FILE)
            .collect()
    }
}
