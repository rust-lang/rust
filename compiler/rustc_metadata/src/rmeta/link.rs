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
//! `EncodeContext::block`) with its own dep node. If the node is green, the block is copied from
//! the metadata of the previous session and its references are translated from the old numbers to
//! the new ones. What is needed for this in addition to the old metadata is in a second file in
//! the session directory, see `SideFile`.

use std::num::NonZero;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use rustc_data_structures::fingerprint::Fingerprint;
use rustc_data_structures::fx::{FxHashMap, FxIndexMap, FxIndexSet};
use rustc_data_structures::memmap::Mmap;
use rustc_data_structures::stable_hash::{StableHash, StableHasher};
use rustc_hir::def_id::{CrateNum, DefIndex, LOCAL_CRATE, LocalDefId};
use rustc_middle::dep_graph::{DepKind, DepNode};
use rustc_middle::mir::interpret::{self, AllocId};
use rustc_middle::mono::MonoItem;
use rustc_middle::ty::{self, Ty, TyCtxt};
use rustc_serialize::opaque::FileEncoder;
use rustc_serialize::{Encodable, Encoder};
use rustc_span::hygiene::ExpnHash;
use rustc_span::{ByteSymbol, ExpnId, ExternalSource, Span, Symbol, SyntaxContext};

use super::encoder::EncodeContext;
use super::{RemappedLocalDefId, TableBuilders};

/// The size of a reference to a table entry.
pub(super) const REF_LEN: usize = 3;
/// `owner` (3), `lo` relative to the owner (4), length (3), `SyntaxContext` (3).
const SPAN_LEN: usize = 13;
/// Crate number, index of the source file, `lo` of the owner in the file (4 bytes each).
const OWNER_LEN: usize = 12;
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

#[derive(Copy, Clone)]
struct Reloc {
    pos: u32,
    table: u8,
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
            out.push((delta as u16) << 4 | reloc.table as u16);
        } else {
            out.extend([ESCAPE, delta as u16, (delta >> 16) as u16, reloc.table as u16]);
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

/// A value that was written to a per-definition table.
#[derive(Copy, Clone)]
pub(super) struct Cell {
    pub(super) table: u8,
    /// Number of the definition.
    pub(super) def: u32,
    pub(super) value: CellValue,
}

/// Positions are relative to the start of the block.
#[derive(Copy, Clone)]
pub(super) struct CellValue(pub(super) u32, pub(super) u32);

fn write_leb(out: &mut Vec<u8>, mut value: u32) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn read_leb(data: &mut &[u8]) -> u32 {
    let (mut value, mut shift) = (0, 0);
    loop {
        let byte = data[0];
        *data = &data[1..];
        value |= u32::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            return value;
        }
        shift += 7;
    }
}

fn pack_cell(out: &mut Vec<u8>, cell: Cell, block_def: u32) {
    out.push(cell.table);
    let delta = cell.def.wrapping_sub(block_def) as i32;
    write_leb(out, (delta << 1 ^ delta >> 31) as u32);
    write_leb(out, cell.value.0);
    if !matches!(TableBuilders::cell_kind(cell.table), CellKind::Byte | CellKind::Position) {
        write_leb(out, cell.value.1);
    }
}

fn unpack_cell(data: &mut &[u8], block_def: u32) -> Cell {
    let table = data[0];
    *data = &data[1..];
    let delta = read_leb(data);
    let def = block_def.wrapping_add(delta >> 1 ^ (delta & 1).wrapping_neg());
    let first = read_leb(data);
    let second = match TableBuilders::cell_kind(table) {
        CellKind::Byte | CellKind::Position => 0,
        _ => read_leb(data),
    };
    Cell { table, def, value: CellValue(first, second) }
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
    Blocks,
    BlockRelocs,
    BlockCells,
    /// `StableSourceFileId`, number of lines.
    Files,
    /// Where the lines of all files start.
    Lines,
    Owners,
}
const SECTIONS: usize = Section::Owners as usize + 1;
const BLOCK_LEN: usize = 24;
const FILE_LEN: usize = 20;

impl SideFile {
    fn section(&self, section: Section) -> &[u8] {
        self.raw_section(section as usize)
    }

    fn raw_section(&self, section: usize) -> &[u8] {
        let at = |i: usize| read_u32(&self.0, i * 4) as usize;
        &self.0[at(section * 2)..][..at(section * 2 + 1)]
    }

    fn key(&self, table: usize, index: usize) -> Fingerprint {
        let keys = self.raw_section(Section::Keys as usize + table);
        Fingerprint::from_le_bytes(keys[index * 16..][..16].try_into().unwrap())
    }

    fn find_key(&self, table: usize, key: Fingerprint) -> Option<u32> {
        let len = self.raw_section(Section::Keys as usize + table).len() / 16;
        let index = partition_point(len, |i| self.key(table, i) < key);
        (index < len && self.key(table, index) == key).then_some(index as u32)
    }

    fn words(&self, section: Section, range: Range<usize>) -> &[u16] {
        // SAFETY: every bit pattern is a valid `u16`.
        let (before, words, _) = unsafe { self.section(section).align_to::<u16>() };
        assert!(before.is_empty());
        &words[range]
    }

    fn block_count(&self) -> usize {
        self.section(Section::Blocks).len() / BLOCK_LEN - 1
    }

    fn block(&self, index: usize) -> OldBlock {
        let record = &self.section(Section::Blocks)[index * BLOCK_LEN..][..2 * BLOCK_LEN];
        let at = |i: usize| read_u32(record, i * 4) as usize;
        OldBlock {
            kind: at(0) as u8,
            def: at(1) as u32,
            data: at(2)..at(2) + at(3),
            relocs: at(4)..at(4 + 6),
            cells: at(5)..at(5 + 6),
        }
    }
}

struct OldBlock {
    kind: u8,
    def: u32,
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
    fn entry_relocs(&self, table: usize, index: u32) -> &[u16] {
        let starts = self.side.section(Section::EntryRelocStarts);
        let i = self.entry_base[table] + index as usize;
        let range = read_u32(starts, i * 4) as usize..read_u32(starts, i * 4 + 4) as usize;
        self.side.words(Section::EntryRelocs, range)
    }
}

/// What is used of the previous session, and how its numbers translate.
struct Old {
    files: Arc<OldFiles>,
    /// New numbers of the old definitions.
    defs: Vec<u32>,
    /// Entries of the tables that are used, without `DEFS`.
    used: [Vec<bool>; TABLES - 1],
    /// Used entries of the `ENTRY_TABLES` whose references were not followed yet.
    pending: Vec<(u8, u32)>,
    /// Used spans.
    spans: Vec<(u32, SpanEntry)>,
    owners: FxHashMap<u32, (Owner, usize, u32)>,
    files_by_number: Vec<usize>,
    /// Blocks are usually in the same order, this is the one that is expected next.
    next_block: usize,
    block_map: Option<FxHashMap<(u8, u32), u32>>,
}

impl Old {
    fn use_entry(&mut self, table: usize, index: u32) {
        let used = &mut self.used[table][index as usize];
        if !*used {
            *used = true;
            if table != SYMBOLS {
                self.pending.push((table as u8, index));
            }
        }
    }

    fn find_block(&mut self, kind: u8, def: u32) -> Option<usize> {
        let side = &self.files.side;
        if self.next_block < side.block_count() {
            let block = side.block(self.next_block);
            if block.kind == kind && self.defs[block.def as usize] == def {
                return Some(self.next_block);
            }
        }
        let map = self.block_map.get_or_insert_with(|| {
            (0..side.block_count())
                .map(|i| {
                    let block = side.block(i);
                    ((block.kind, self.defs[block.def as usize]), i as u32)
                })
                .collect()
        });
        map.get(&(kind, def)).map(|&i| i as usize)
    }
}

// ---------------------------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------------------------

/// What the position of a span is relative to.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Owner {
    Item(LocalDefId),
    /// Index of the file in the `SourceMap`.
    File(usize),
    /// A file of another crate, with its index in the metadata of that crate.
    ForeignFile(CrateNum, u32),
}

/// A reference to an entry of a table.
#[derive(Copy, Clone)]
enum Entry {
    Root,
    New(u32),
    Old(u32),
}

#[derive(Copy, Clone)]
struct SpanEntry {
    /// The owner, the file and where the owner starts in the file. `None` for dummy spans.
    owner: Option<(Owner, usize, u32)>,
    lo: i32,
    len: u32,
    ctxt: Entry,
}

/// The entries of one of the `ENTRY_TABLES` that were referenced in this session, without those
/// that are only used by reused data.
#[derive(Default)]
struct NewEntries {
    keys: Vec<Fingerprint>,
    /// Where the entry and its relocations are in `Links::entries`. `None` if the previous
    /// session has the entry.
    places: Vec<Option<(Range<usize>, Range<usize>)>>,
}

struct Block {
    kind: u8,
    def: u32,
    /// Relative to `Links::base`.
    data: Range<usize>,
    content: BlockContent,
}

enum BlockContent {
    /// Index of the block in the previous session.
    Reused(usize),
    /// Ranges of `Links::relocs` and `Links::cells`.
    New(Range<usize>, Range<usize>),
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

    /// The entries of the `ENTRY_TABLES`, in the order in which they were encoded.
    entries: FileEncoder,
    entry_relocs: Vec<Reloc>,
    new: [NewEntries; ENTRY_TABLES],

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
    blocks: Vec<Block>,
    cells: Vec<Cell>,
    /// Start of the current block, if any.
    current: Option<usize>,
    reused: usize,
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
            entries: FileEncoder::in_memory(),
            entry_relocs: Vec::new(),
            new: Default::default(),
            file_order: Default::default(),
            incremental: None,
            old: None,
        }
    }
}

impl<'tcx> EncodeContext<'tcx> {
    fn links(&mut self) -> &mut Links<'tcx> {
        self.links.as_mut().unwrap()
    }

    fn emit_ref(&mut self, table: usize, number: u32) {
        let links = self.links.as_mut().unwrap();
        let pos = (self.opaque.position() - links.base).try_into().unwrap();
        links.relocs.push(Reloc { pos, table: table as u8 });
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
        let ctxt = if self.is_proc_macro || span.ctxt.is_root() {
            Entry::Root
        } else {
            Entry::New(self.links().contexts.insert_full(span.ctxt).0 as u32)
        };
        let dummy = SpanEntry { owner: None, lo: 0, len: 0, ctxt };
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
            let ExternalSource::Foreign { metadata_index, .. } = *file.external_src.read() else {
                panic!("unexpected external source")
            };
            let owner = Owner::ForeignFile(file.cnum, metadata_index);
            let lo = (span.lo.0 - file.start_pos.0) as i32;
            return SpanEntry { owner: Some((owner, file_index, 0)), lo, len, ctxt };
        }

        let file_start = file.start_pos.0;
        // This has to be the condition under which the stable hash of a span is relative to its
        // parent: then a block with this span stays green if the parent moves.
        let (owner, start) = match span.parent {
            Some(parent)
                if let Some(parent_span) = self.tcx.untracked().source_span.get(parent)
                    && let parent_span = parent_span.data_untracked()
                    && file.contains(parent_span.lo) =>
            {
                (Owner::Item(parent), parent_span.lo.0 - file_start)
            }
            _ => (Owner::File(file_index), 0),
        };
        self.require_source_file(file_index);
        let lo = (span.lo.0 - file_start).wrapping_sub(start) as i32;
        SpanEntry { owner: Some((owner, file_index, start)), lo, len, ctxt }
    }

    fn require_source_file(&mut self, index: usize) {
        self.required_source_files.as_mut().expect("Already encoded SourceMap!").insert(index);
    }

    // ---- Blocks

    /// Prepares incremental mode. `old` is the metadata of the previous session.
    pub(super) fn init_blocks(&mut self, old: Option<(&Path, &Path)>) {
        let tcx = self.tcx;
        let defs: Vec<LocalDefId> = self.local_defs_remapping.iter_sorted_local_ids().collect();
        // Crate numbers, and everything that refers to the content of other crates by position,
        // are only valid for the same crates.
        let crates: Fingerprint = {
            let crates: Vec<_> = tcx
                .crates(())
                .iter()
                .map(|&cnum| (tcx.stable_crate_id(cnum), tcx.crate_hash(cnum).as_fingerprint()))
                .collect();
            fingerprint(tcx, &crates)
        };
        let old = old.and_then(|(data, side)| self.load_old(data, side, crates, &defs));
        self.links().old = old;
        self.links().incremental = Some(Incremental {
            defs,
            crates,
            blocks: Vec::new(),
            cells: Vec::new(),
            current: None,
            reused: 0,
        });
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
        let defs = old_hashes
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
                    None => u32::MAX,
                }
            })
            .collect();

        // Files that don't exist any more are only a problem if something refers to them.
        let source_files = tcx.sess.source_map().files();
        let by_id: FxHashMap<[u8; 16], usize> = source_files
            .iter()
            .enumerate()
            .map(|(i, file)| (file.stable_id.to_le_bytes(), i))
            .collect();
        let files_by_number = side
            .section(Section::Files)
            .chunks_exact(FILE_LEN)
            .map(|file| by_id.get(&file[..16]).copied().unwrap_or(usize::MAX))
            .collect();

        let counts = tables.counts;
        let mut entry_base = [0; ENTRY_TABLES];
        for table in 1..ENTRY_TABLES {
            entry_base[table] = entry_base[table - 1] + counts[table - 1];
        }
        Some(Old {
            files: Arc::new(OldFiles { data, tables, side, entry_base }),
            defs,
            used: std::array::from_fn(|table| vec![false; counts[table]]),
            pending: Vec::new(),
            spans: Vec::new(),
            owners: Default::default(),
            files_by_number,
            next_block: 0,
            block_map: None,
        })
    }

    /// Encodes one block: something that only depends on `def_id` and on queries. All table
    /// cells that `f` writes belong to the block.
    pub(super) fn block(&mut self, kind: DepKind, def_id: LocalDefId, f: impl FnOnce(&mut Self)) {
        let tcx = self.tcx;
        if self.links.as_ref().is_none_or(|links| links.incremental.is_none()) {
            return f(self);
        }
        let def = self.local_defs_remapping.map_local_def_id(def_id).index.as_u32();
        let block_kind = match kind {
            DepKind::MetadataDef => 0,
            DepKind::MetadataMirOpt => 1,
            DepKind::MetadataMirConst => 2,
            _ => unreachable!(),
        };

        let node = DepNode::construct(tcx, kind, &def_id);
        if let Some((_, index)) = tcx.dep_graph.try_mark_green(tcx, &node) {
            tcx.dep_graph.read_index(index);
            let old = self.links().old.as_mut().and_then(|old| old.find_block(block_kind, def));
            match old {
                Some(old) => self.reuse_block(old, block_kind, def),
                // The files can't be used, for example because a dependency changed. The
                // dependencies of the node are still right.
                None => tcx.dep_graph.with_ignore(|| self.new_block(block_kind, def, f)),
            }
            return;
        }
        let ((), index) =
            tcx.dep_graph.with_task(node, tcx, || self.new_block(block_kind, def, f), None);
        tcx.dep_graph.read_index(index);
    }

    fn new_block(&mut self, kind: u8, def: u32, f: impl FnOnce(&mut Self)) {
        let position = self.opaque.position();
        let links = self.links();
        let start = position - links.base;
        let relocs = links.relocs.len();
        let incremental = links.incremental.as_mut().unwrap();
        let cells = incremental.cells.len();
        assert!(incremental.current.replace(position).is_none());
        f(self);
        let position = self.opaque.position();
        let links = self.links();
        let data = start..position - links.base;
        let relocs = relocs..links.relocs.len();
        let incremental = links.incremental.as_mut().unwrap();
        incremental.current = None;
        let cells = cells..incremental.cells.len();
        incremental.blocks.push(Block {
            kind,
            def,
            data,
            content: BlockContent::New(relocs, cells),
        });
    }

    /// The start of the current block, if table cells have to be recorded.
    pub(super) fn recording(&self) -> Option<usize> {
        self.links.as_ref()?.incremental.as_ref()?.current
    }

    pub(super) fn record_cell(&mut self, cell: Cell) {
        self.links().incremental.as_mut().unwrap().cells.push(cell);
    }

    fn reuse_block(&mut self, index: usize, kind: u8, def: u32) {
        let position = self.opaque.position();
        let links = self.links.as_mut().unwrap();
        let old = links.old.as_mut().unwrap();
        old.next_block = index + 1;
        let files = Arc::clone(&old.files);
        let block = files.side.block(index);
        let data = &files.data[block.data.clone()];

        for_each_reloc(files.side.words(Section::BlockRelocs, block.relocs), |pos, table| {
            if table != DEFS {
                old.use_entry(table, read_ref(&data[pos..]) - first_number(table));
            }
        });
        let mut cells = &files.side.section(Section::BlockCells)[block.cells];
        while !cells.is_empty() {
            let cell = translate_cell(unpack_cell(&mut cells, block.def), &old.defs);
            let def = RemappedLocalDefId { index: DefIndex::from_u32(cell.def) };
            self.tables.set_cell(cell.table, def, cell.value, position);
        }

        let start = position - links.base;
        let incremental = links.incremental.as_mut().unwrap();
        incremental.reused += 1;
        incremental.blocks.push(Block {
            kind,
            def,
            data: start..start + data.len(),
            content: BlockContent::Reused(index),
        });
        self.opaque.emit_raw_bytes(data);
    }

    // ---- Entries

    /// Adds the generic symbols that this crate exports. `keys` is sorted.
    pub(super) fn link_exports(&mut self, keys: &[Fingerprint]) {
        let mut missing: FxIndexSet<Fingerprint> = Default::default();
        if let Some(old) = &mut self.links().old {
            let files = Arc::clone(&old.files);
            let old_len = files.tables.counts[EXPORTS];
            let mut i = 0;
            for &key in keys {
                while i < old_len && files.side.key(EXPORTS, i) < key {
                    i += 1;
                }
                if i < old_len && files.side.key(EXPORTS, i) == key {
                    old.use_entry(EXPORTS, i as u32);
                } else {
                    missing.insert(key);
                }
            }
        } else {
            missing.extend(keys.iter().copied());
        }
        if missing.is_empty() {
            return;
        }
        // The key says everything about the item, so there is no need to depend on the graph.
        let tcx = self.tcx;
        let exports: Vec<_> = tcx.dep_graph.with_ignore(|| {
            let items = &tcx.mono_item_graph(()).items;
            let nodes = items.keys().iter().enumerate().filter(|&(_, key)| missing.contains(key));
            nodes.map(|(node, &key)| (key, items.get(node as u32))).collect()
        });
        assert_eq!(exports.len(), missing.len());
        self.links().exports = exports;
    }

    /// Encodes the table entries that were referenced so far, and those that they refer to.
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
        let base = swap(self, 0);
        loop {
            let links = self.links.as_mut().unwrap();
            if let Some((table, index)) = links.old.as_mut().and_then(|old| old.pending.pop()) {
                self.follow_old_entry(table as usize, index);
                continue;
            }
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
        swap(self, base);
    }

    fn new_entry(
        &mut self,
        table: usize,
        key: impl FnOnce(&mut Self) -> Fingerprint,
        encode: impl FnOnce(&mut Self),
    ) {
        let key = key(self);
        self.links().new[table].keys.push(key);
        // The content of an entry is determined by its key, except that expansions contain
        // positions that can move.
        if table != EXPANSIONS
            && let Some(old) = &mut self.links().old
            && let Some(index) = old.files.side.find_key(table, key)
        {
            old.use_entry(table, index);
            self.links().new[table].places.push(None);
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

    fn follow_old_entry(&mut self, table: usize, index: u32) {
        let old = self.links().old.as_mut().unwrap();
        let files = Arc::clone(&old.files);
        match table {
            SPANS => {
                let raw = files.tables.raw_span(&files.data, index);
                let ctxt = if raw.ctxt == 0 {
                    Entry::Root
                } else {
                    let ctxt = raw.ctxt - first_number(CONTEXTS);
                    old.use_entry(CONTEXTS, ctxt);
                    Entry::Old(ctxt)
                };
                let mut entry = SpanEntry { owner: None, lo: raw.lo as i32, len: raw.len, ctxt };
                if raw.owner != NO_OWNER {
                    let owner = self.old_owner(&files, raw.owner);
                    if let Owner::File(file) = owner.0 {
                        entry.lo = self.translate_position(&files, raw.owner, file, raw.lo) as i32;
                    }
                    entry.owner = Some(owner);
                }
                self.links().old.as_mut().unwrap().spans.push((index, entry));
            }
            EXPANSIONS
                if let key = files.side.key(table, index as usize)
                    && let Some(expn) = ExpnId::from_hash(ExpnHash::from_fingerprint(key)) =>
            {
                // The positions in the old data can be outdated.
                self.links().expansions.insert(expn);
            }
            _ => {
                let data = &files.data[files.tables.entry_pos(&files.data, table, index)..];
                for_each_reloc(files.entry_relocs(table, index), |pos, table| {
                    if table != DEFS {
                        old.use_entry(table, read_ref(&data[pos..]) - first_number(table));
                    }
                });
            }
        }
    }

    fn old_owner(&mut self, files: &OldFiles, index: u32) -> (Owner, usize, u32) {
        let old = self.links().old.as_ref().unwrap();
        if let Some(&owner) = old.owners.get(&index) {
            return owner;
        }
        let key = &files.side.section(Section::Owners)[index as usize * 12..][..12];
        let (kind, a, b) = (read_u32(key, 0), read_u32(key, 4), read_u32(key, 8));
        let owner = match kind {
            0 => {
                let number = old.defs[a as usize];
                let def_id = self.links().incremental.as_ref().unwrap().defs[number as usize];
                let span = self.tcx.untracked().source_span.get(def_id).unwrap().data_untracked();
                self.load_source_file(span.lo);
                let (ref file, file_index) = self.source_file_cache;
                (Owner::Item(def_id), file_index, span.lo.0 - file.start_pos.0)
            }
            1 => {
                let file = old.files_by_number[a as usize];
                assert_ne!(file, usize::MAX, "a reused span is in a file that is gone");
                (Owner::File(file), file, 0)
            }
            _ => (Owner::ForeignFile(CrateNum::from_u32(a), b), 0, 0),
        };
        if kind != 2 {
            self.require_source_file(owner.1);
        }
        self.links().old.as_mut().unwrap().owners.insert(index, owner);
        owner
    }

    /// Spans that are not relative to a definition are hashed by line and column, so the position
    /// in the file can change without making anything red.
    fn translate_position(&self, files: &OldFiles, owner: u32, file: usize, pos: u32) -> u32 {
        let key = &files.side.section(Section::Owners)[owner as usize * 12..];
        let number = read_u32(key, 4) as usize;
        let records = files.side.section(Section::Files);
        let line_count = |i: usize| read_u32(records, i * FILE_LEN + 16) as usize;
        let first: usize = (0..number).map(line_count).sum();
        let lines = &files.side.section(Section::Lines)[first * 4..][..line_count(number) * 4];
        let line = partition_point(line_count(number), |i| read_u32(lines, i * 4) <= pos) - 1;
        let column = pos - read_u32(lines, line * 4);
        self.tcx.sess.source_map().files()[file].lines()[line].0 + column
    }

    // ---- Linking

    /// Writes the tables, patches all references to them and ends linked mode. Returns the
    /// position of the directory of the tables.
    pub(super) fn link(&mut self) -> Option<NonZero<usize>> {
        self.encode_link_entries();
        let mut links = self.links.take()?;
        let mut old = links.old.take();
        let files = old.as_ref().map(|old| Arc::clone(&old.files));
        let files = files.as_deref();

        // Number the entries. Both lists of candidates are in an order that is already (almost)
        // sorted if little changed.
        let entry_tables: [Numbering; ENTRY_TABLES] = std::array::from_fn(|table| {
            let used = old.as_ref().map_or(&[][..], |old| &old.used[table]);
            let old_keys = used
                .iter()
                .enumerate()
                .filter(|&(_, &used)| used)
                .map(|(i, _)| (files.unwrap().side.key(table, i), Entry::Old(i as u32)));
            let new = &links.new[table];
            let new_keys = new.keys.iter().enumerate().map(|(i, &key)| (key, Entry::New(i as u32)));
            // Entries with a new place are preferred.
            number(
                table,
                used.len(),
                new.keys.len(),
                old_keys.chain(new_keys).collect(),
                |e| matches!(e, Entry::New(i) if new.places[i as usize].is_some()),
            )
        });

        let names: Vec<ByteSymbol> = links.symbols.iter().map(|&s| ByteSymbol::new(s)).collect();
        let used_names = old.as_ref().map_or(&[][..], |old| &old.used[SYMBOLS]);
        let name_keys = used_names
            .iter()
            .enumerate()
            .filter(|&(_, &used)| used)
            .map(|(i, _)| {
                let files = files.unwrap();
                let number = i as u32 + first_number(SYMBOLS);
                (files.tables.name(&files.data, number), Entry::Old(i as u32))
            })
            .chain(names.iter().enumerate().map(|(i, s)| (s.as_byte_str(), Entry::New(i as u32))))
            .collect();
        let name_table = number(SYMBOLS, used_names.len(), names.len(), name_keys, |_| false);

        // Owners are sorted by definition, then files. The spans of an owner are next to each
        // other and sorted by position.
        let mut owners: Vec<(OwnerKey, [u32; 3])> = Vec::new();
        let contexts = &entry_tables[CONTEXTS];
        let mut span_key = |entry: &SpanEntry| -> SpanKey {
            let ctxt = match entry.ctxt {
                Entry::Root => 0,
                Entry::New(i) => contexts.new[i as usize],
                Entry::Old(i) => contexts.old[i as usize],
            };
            let Some((owner, file, start)) = entry.owner else {
                return ((u32::MAX, 0, 0), 0, 0, ctxt);
            };
            let (key, row) = match owner {
                Owner::Item(def_id) => {
                    let index = self.local_defs_remapping.map_local_def_id(def_id).index;
                    let row = [LOCAL_CRATE.as_u32(), links.file_order[&file], start];
                    ((0, index.as_u32(), 0), row)
                }
                Owner::File(file) => {
                    let file = links.file_order[&file];
                    ((1, file, 0), [LOCAL_CRATE.as_u32(), file, 0])
                }
                Owner::ForeignFile(cnum, file) => {
                    ((2, cnum.as_u32(), file), [cnum.as_u32(), file, 0])
                }
            };
            if owners.last().is_none_or(|last| last.0 != key) {
                owners.push((key, row));
            }
            (key, entry.lo, entry.len, ctxt)
        };
        let mut old_spans = old.as_mut().map_or(Vec::new(), |old| std::mem::take(&mut old.spans));
        old_spans.sort_unstable_by_key(|&(index, _)| index);
        let mut span_keys: Vec<(SpanKey, Entry)> =
            old_spans.iter().map(|(i, entry)| (span_key(entry), Entry::Old(*i))).collect();
        span_keys.extend(
            links.spans.values().enumerate().map(|(i, e)| (span_key(e), Entry::New(i as u32))),
        );
        owners.sort_unstable();
        owners.dedup();
        let old_span_count = files.map_or(0, |files| files.tables.counts[SPANS]);
        let span_table = number(SPANS, old_span_count, links.spans.len(), span_keys, |_| false);

        // Translations from the old and the temporary numbers to the final ones.
        let old_numbers = {
            let table = |i: usize| match i {
                SYMBOLS => &name_table.old[..],
                SPANS => &span_table.old,
                DEFS => old.as_ref().map_or(&[][..], |old| &old.defs),
                _ => &entry_tables[i].old,
            };
            std::array::from_fn::<_, TABLES, _>(table)
        };
        let moved: [bool; TABLES] = std::array::from_fn(|i| {
            let first = first_number(i);
            old_numbers[i]
                .iter()
                .enumerate()
                .any(|(old, &new)| new != u32::MAX && new != old as u32 + first)
        });
        let any_moved = moved.contains(&true);
        // Patches data that was copied from the previous session.
        let patch_old = |data: &mut [u8], relocs: &[u16]| {
            if any_moved {
                for_each_reloc(relocs, |pos, table| {
                    if moved[table] {
                        let dest = &mut data[pos..][..REF_LEN];
                        let old = read_ref(dest) - first_number(table);
                        dest.copy_from_slice(&ref_bytes(old_numbers[table][old as usize]));
                    }
                });
            }
        };
        let patch_new = |data: &mut [u8], relocs: &[Reloc]| {
            for reloc in relocs {
                let numbers = match reloc.table as usize {
                    SYMBOLS => &name_table.new,
                    SPANS => &span_table.new,
                    DEFS => continue,
                    table => &entry_tables[table].new,
                };
                let dest = &mut data[reloc.pos as usize..][..REF_LEN];
                let number = numbers[read_ref(dest) as usize];
                dest.copy_from_slice(&ref_bytes(number));
            }
        };

        let mut entries = links.entries.take_held();
        patch_new(&mut entries, &links.entry_relocs);

        let mut side = links.incremental.is_some().then(SideBuilder::default);
        let base = links.base;
        let mut directory_pos = 0;
        self.opaque.release(|out| {
            patch_new(out, &links.relocs);
            if let Some(incremental) = &links.incremental
                && any_moved
            {
                for block in &incremental.blocks {
                    if let BlockContent::Reused(index) = block.content {
                        let side = &files.unwrap().side;
                        let relocs = side.words(Section::BlockRelocs, side.block(index).relocs);
                        patch_old(&mut out[block.data.clone()], relocs);
                    }
                }
            }

            let mut directory: Vec<u64> = Vec::new();
            // Tables with entries of different sizes: where each entry starts, then the entries.
            let mut offsets: Vec<u8> = Vec::new();
            let mut data: Vec<u8> = Vec::new();
            let mut finish = |out: &mut Vec<u8>, offsets: &mut Vec<u8>, data: &mut Vec<u8>| {
                let count = offsets.len() / 4;
                offsets.extend_from_slice(&(data.len() as u32).to_le_bytes());
                directory.push((base + out.len()) as u64);
                out.extend_from_slice(offsets);
                directory.push((base + out.len()) as u64);
                out.extend_from_slice(data);
                directory.push(count as u64);
                offsets.clear();
                data.clear();
            };
            for (table, numbering) in entry_tables.iter().enumerate() {
                for &(key, entry) in &numbering.order {
                    let start = data.len();
                    offsets.extend_from_slice(&(start as u32).to_le_bytes());
                    if let Some(side) = &mut side {
                        side.keys[table].extend_from_slice(&key.to_le_bytes());
                        side.entry_reloc_starts
                            .extend_from_slice(&(side.entry_relocs.len() as u32).to_le_bytes());
                    }
                    match entry {
                        Entry::Root => unreachable!(),
                        Entry::New(i) => {
                            let (range, relocs) =
                                links.new[table].places[i as usize].clone().unwrap();
                            let entry_start = range.start as u32;
                            data.extend_from_slice(&entries[range]);
                            if let Some(side) = &mut side {
                                let relocs = &links.entry_relocs[relocs];
                                pack_relocs(&mut side.entry_relocs, relocs, entry_start);
                            }
                        }
                        Entry::Old(i) => {
                            let files = files.unwrap();
                            let range = files.tables.entry_range(&files.data, table, i);
                            data.extend_from_slice(&files.data[range]);
                            let relocs = files.entry_relocs(table, i);
                            patch_old(&mut data[start..], relocs);
                            side.as_mut().unwrap().entry_relocs.extend_from_slice(relocs);
                        }
                    }
                }
                finish(out, &mut offsets, &mut data);
            }
            for &(name, _) in &name_table.order {
                offsets.extend_from_slice(&(data.len() as u32).to_le_bytes());
                data.extend_from_slice(name);
            }
            finish(out, &mut offsets, &mut data);

            directory.push((base + out.len()) as u64);
            let mut owner = 0;
            for &((key, lo, len, ctxt), _) in &span_table.order {
                let owner = if key.0 == u32::MAX {
                    NO_OWNER
                } else {
                    while owners[owner].0 != key {
                        owner += 1;
                    }
                    owner as u32
                };
                out.extend_from_slice(&ref_bytes(owner));
                out.extend_from_slice(&lo.to_le_bytes());
                out.extend_from_slice(&ref_bytes(len));
                out.extend_from_slice(&ref_bytes(ctxt));
            }
            directory.push((base + out.len()) as u64);
            for (_, row) in &owners {
                for value in row {
                    out.extend_from_slice(&value.to_le_bytes());
                }
            }
            directory.push(span_table.order.len() as u64);

            assert_eq!(directory.len(), LinkTables::DIRECTORY_LEN);
            directory_pos = base + out.len();
            for value in directory {
                out.extend_from_slice(&value.to_le_bytes());
            }
        });

        if let Some(mut side) = side {
            let incremental = links.incremental.unwrap();
            if rustc_data_structures::incr_experiments::stats() {
                let blocks = incremental.blocks.len();
                eprintln!(
                    "RMETA-LINK blocks {blocks} reused {} moved {moved:?}",
                    incremental.reused
                );
            }
            let same_defs = old.as_ref().is_some_and(|_| !moved[DEFS]);
            for block in &incremental.blocks {
                side.push_block(block, base);
                match block.content {
                    BlockContent::New(ref relocs, ref cells) => {
                        let relocs = &links.relocs[relocs.clone()];
                        pack_relocs(&mut side.block_relocs, relocs, block.data.start as u32);
                        for &cell in &incremental.cells[cells.clone()] {
                            pack_cell(&mut side.block_cells, cell, block.def);
                        }
                    }
                    BlockContent::Reused(index) => {
                        let old_side = &files.unwrap().side;
                        let old_block = old_side.block(index);
                        let relocs = old_side.words(Section::BlockRelocs, old_block.relocs);
                        side.block_relocs.extend_from_slice(relocs);
                        let mut cells = &old_side.section(Section::BlockCells)[old_block.cells];
                        if same_defs {
                            side.block_cells.extend_from_slice(cells);
                            continue;
                        }
                        let defs = &old.as_ref().unwrap().defs;
                        while !cells.is_empty() {
                            let cell = translate_cell(unpack_cell(&mut cells, old_block.def), defs);
                            pack_cell(&mut side.block_cells, cell, block.def);
                        }
                    }
                }
            }
            side.push_block(
                &Block { kind: 0, def: 0, data: 0..0, content: BlockContent::Reused(0) },
                0,
            );
            side.entry_reloc_starts
                .extend_from_slice(&(side.entry_relocs.len() as u32).to_le_bytes());
            let definitions = self.tcx.definitions();
            for &def in &incremental.defs {
                let hash = definitions.def_path_hash(def).local_hash().as_u64();
                side.defs.extend_from_slice(&hash.to_le_bytes());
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
                side.files.extend_from_slice(&(lines.len() as u32).to_le_bytes());
                for line in lines {
                    side.lines.extend_from_slice(&line.0.to_le_bytes());
                }
            }
            for ((a, b, c), _) in &owners {
                for value in [a, b, c] {
                    side.owners.extend_from_slice(&value.to_le_bytes());
                }
            }
            self.side_file = Some(side.finish(incremental.crates));
        }
        NonZero::new(directory_pos)
    }
}

fn translate_cell(mut cell: Cell, defs: &[u32]) -> Cell {
    cell.def = defs[cell.def as usize];
    // `RemappedRawDefId` is stored as the index and the crate number plus one.
    if TableBuilders::cell_kind(cell.table) == CellKind::RawDefId
        && cell.value.1 == LOCAL_CRATE.as_u32() + 1
    {
        cell.value.0 = defs[cell.value.0 as usize];
    }
    cell
}

type OwnerKey = (u32, u32, u32);
/// Owner, `lo`, length, context.
type SpanKey = (OwnerKey, i32, u32, u32);

/// The final order of a table, and the final numbers of the old and the new entries.
struct Numbering<K = Fingerprint> {
    order: Vec<(K, Entry)>,
    old: Vec<u32>,
    new: Vec<u32>,
}

fn number<K: Ord + Copy>(
    table: usize,
    old_len: usize,
    new_len: usize,
    mut keys: Vec<(K, Entry)>,
    preferred: impl Fn(Entry) -> bool,
) -> Numbering<K> {
    // This is fast if the input consists of a few sorted parts.
    keys.sort_by(|a, b| a.0.cmp(&b.0));
    let mut old = vec![u32::MAX; old_len];
    let mut new = vec![u32::MAX; new_len];
    let mut order: Vec<(K, Entry)> = Vec::with_capacity(keys.len());
    let first = first_number(table);
    for (key, entry) in keys {
        match order.last_mut() {
            Some(last) if last.0 == key => {
                if preferred(entry) {
                    last.1 = entry;
                }
            }
            _ => order.push((key, entry)),
        }
        let number = first + order.len() as u32 - 1;
        match entry {
            Entry::Old(i) => old[i as usize] = number,
            Entry::New(i) => new[i as usize] = number,
            Entry::Root => unreachable!(),
        }
    }
    Numbering { order, old, new }
}

fn fingerprint<'tcx, T: StableHash>(tcx: TyCtxt<'tcx>, value: &T) -> Fingerprint {
    tcx.with_stable_hashing_context(|mut hcx| {
        let mut hasher = StableHasher::new();
        value.stable_hash(&mut hcx, &mut hasher);
        hasher.finish()
    })
}

#[derive(Default)]
struct SideBuilder {
    defs: Vec<u8>,
    keys: [Vec<u8>; ENTRY_TABLES],
    entry_reloc_starts: Vec<u8>,
    entry_relocs: Vec<u16>,
    blocks: Vec<u8>,
    block_relocs: Vec<u16>,
    block_cells: Vec<u8>,
    files: Vec<u8>,
    lines: Vec<u8>,
    owners: Vec<u8>,
}

impl SideBuilder {
    fn push_block(&mut self, block: &Block, base: usize) {
        let record = [
            block.kind as u32,
            block.def,
            (base + block.data.start) as u32,
            block.data.len() as u32,
            self.block_relocs.len() as u32,
            self.block_cells.len() as u32,
        ];
        for value in record {
            self.blocks.extend_from_slice(&value.to_le_bytes());
        }
    }

    /// The first 16 bytes after the directory are the hash of the metadata, see
    /// `write_side_file`.
    fn finish(self, crates: Fingerprint) -> Vec<u8> {
        let mut hashes = vec![0; 16];
        hashes.extend_from_slice(&crates.to_le_bytes());
        let bytes = |words: Vec<u16>| words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let [types, predicates, contexts, expansions, allocs, exports] = self.keys;
        let sections: [Vec<u8>; SECTIONS] = [
            hashes,
            self.defs,
            types,
            predicates,
            contexts,
            expansions,
            allocs,
            exports,
            self.entry_reloc_starts,
            bytes(self.entry_relocs),
            self.blocks,
            bytes(self.block_relocs),
            self.block_cells,
            self.files,
            self.lines,
            self.owners,
        ];
        let mut out = vec![0; SECTIONS * 8];
        for (i, section) in sections.iter().enumerate() {
            out.resize(out.len().next_multiple_of(4), 0);
            let start = u32::try_from(out.len()).unwrap();
            out[i * 8..][..4].copy_from_slice(&start.to_le_bytes());
            out[i * 8 + 4..][..4].copy_from_slice(&(section.len() as u32).to_le_bytes());
            out.extend_from_slice(section);
        }
        out
    }
}

/// Writes the second file for metadata with this hash.
pub(super) fn write_side_file(
    path: &Path,
    mut data: Vec<u8>,
    hash: Fingerprint,
) -> std::io::Result<()> {
    data[SECTIONS * 8..][..16].copy_from_slice(&hash.to_le_bytes());
    std::fs::write(path, data)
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
    pub(super) len: u32,
    pub(super) ctxt: u32,
}

impl LinkTables {
    const DIRECTORY_LEN: usize = (TABLES - 1) * 3;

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
        let place = (span.owner != NO_OWNER).then(|| {
            let owner = self.owners + span.owner as usize * OWNER_LEN;
            let start = read_u32(data, owner + 8);
            (read_u32(data, owner), read_u32(data, owner + 4), start.wrapping_add(span.lo))
        });
        LinkedSpan { place, len: span.len, ctxt: span.ctxt }
    }
}
