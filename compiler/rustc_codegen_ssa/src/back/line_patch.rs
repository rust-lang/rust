//! `-Zincremental-patch-lines`: reusing the object file of a codegen unit whose code only moved
//! in the source, with patched line numbers.
//!
//! While a codegen unit is compiled, its reads of source positions are not tracked in the
//! dependency graph (see `rustc_middle::dep_graph::deferred_positions`). Instead, the position
//! of each definition whose position was read is saved next to the object file. The next
//! session compares them with the current positions before it tries to mark the codegen unit
//! green: if the definitions only moved by whole lines, the line numbers in the old object file
//! are patched (`object_patch`), otherwise the codegen unit is compiled again.

use std::hash::Hash;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::{fs, io};

use rustc_data_structures::fx::{FxIndexMap, FxIndexSet};
use rustc_data_structures::stable_hash::StableHasher;
use rustc_hashes::Hash64;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{DefPathHash, LocalDefId};
use rustc_macros::{Decodable, Encodable};
use rustc_middle::dep_graph::WorkProduct;
use rustc_middle::ty::TyCtxt;
use rustc_serialize::opaque::{FileEncoder, MemDecoder};
use rustc_serialize::{Decodable, Encodable};
use rustc_session::Session;
use rustc_session::config::{DebugInfoCompression, Lto};
use rustc_span::{
    FileName, RemapPathScopeComponents, SourceFile, SourceFileHash, SourceFileHashAlgorithm,
    StableSourceFileId,
};
use rustc_target::spec::{BinaryFormat, SplitDebuginfo};

use super::object_patch::{self, FileShifts, Shift};

/// The name of the globals of `core::panic::Location` constants, which the patcher looks for.
pub const CALLER_LOCATION: &str = "caller_location";

/// The extension of the saved positions in a work product.
const EXT: &str = "pos";

pub fn enabled(sess: &Session) -> bool {
    sess.opts.incremental.is_some()
        && sess.opts.unstable_opts.incremental_patch_lines
        && sess.target.binary_format == BinaryFormat::Elf
        && sess.target.pointer_width == 64
        && sess.target.endian == rustc_abi::Endian::Little
        && sess.split_debuginfo() == SplitDebuginfo::Off
        && sess.lto() == Lto::No
        && !sess.opts.cg.linker_plugin_lto.enabled()
        && !sess.instrument_coverage()
        && sess.sanitizers().is_empty()
        && sess.opts.unstable_opts.function_sections.unwrap_or(sess.target.function_sections)
        && !sess.opts.unstable_opts.embed_source
        && sess.opts.unstable_opts.debuginfo_compression == DebugInfoCompression::None
}

#[derive(Encodable, Decodable)]
struct Positions {
    /// The local source files that the codegen unit refers to, with their hashes.
    files: Vec<(StableSourceFileId, SourceFileHash)>,
    defs: Vec<DefPosition>,
}

#[derive(Clone, Encodable, Decodable)]
struct DefPosition {
    def: DefPathHash,
    /// Index in `Positions::files`.
    file: u32,
    pos: Pos,
    /// Whether the codegen unit read the position of the definition, so that it must still
    /// exist. Other definitions only give the new lines of the code in them, like the bodies of
    /// local macros.
    read: bool,
}

#[derive(Clone, Copy, PartialEq, Encodable, Decodable)]
struct Pos {
    lo_line: u32,
    hi_line: u32,
    /// The byte and display column of the start.
    lo_col: u32,
    lo_col_display: u32,
    /// Hash of the length, the line starts and the multi-byte characters relative to the start,
    /// which with the start determine the line and column of each position in the definition.
    layout: Hash64,
}

fn def_position(tcx: TyCtxt<'_>, def_id: LocalDefId) -> Option<(Arc<SourceFile>, Pos)> {
    let span = tcx.untracked().source_span.get(def_id)?;
    if span.is_dummy() {
        return None;
    }
    let data = span.data_untracked();
    let file = tcx.sess.source_map().lookup_source_file(data.lo);
    if file.is_imported() || data.hi > file.end_position() {
        return None;
    }
    let (lo_line, _, lo_col_display) = file.lookup_file_pos_with_col_display(data.lo);
    let (lo, hi) = (file.relative_position(data.lo).0, file.relative_position(data.hi).0);
    let lines = file.lines();
    let lo_line_index = lo_line.checked_sub(1)?;
    let hi_line_index = file.lookup_line(file.relative_position(data.hi))?;
    let mut hasher = StableHasher::new();
    (hi - lo).hash(&mut hasher);
    for line_start in &lines[lo_line_index + 1..=hi_line_index] {
        (line_start.0 - lo).hash(&mut hasher);
    }
    for c in file.multibyte_chars.iter().filter(|c| lo <= c.pos.0 && c.pos.0 < hi) {
        (c.pos.0 - lo, c.bytes).hash(&mut hasher);
    }
    let pos = Pos {
        lo_line: lo_line as u32,
        hi_line: hi_line_index as u32 + 1,
        lo_col: lo - lines[lo_line_index].0,
        lo_col_display: lo_col_display as u32,
        layout: hasher.finish(),
    };
    Some((file, pos))
}

/// Local `macro_rules!` definitions, whose bodies can be in the line table of a codegen unit
/// that expands them, cached for the session.
static LOCAL_MACROS: Mutex<Option<(usize, Arc<Vec<LocalDefId>>)>> = Mutex::new(None);

fn local_macros(tcx: TyCtxt<'_>) -> Arc<Vec<LocalDefId>> {
    let key = &*tcx as *const _ as usize;
    let mut cache = LOCAL_MACROS.lock().unwrap();
    if let Some((k, macros)) = &*cache
        && *k == key
    {
        return Arc::clone(macros);
    }
    let macros: Arc<Vec<_>> = Arc::new(
        tcx.hir_crate_items(())
            .free_items()
            .map(|item| item.owner_id.def_id)
            .filter(|&def_id| matches!(tcx.def_kind(def_id), DefKind::Macro(_)))
            .collect(),
    );
    *cache = Some((key, Arc::clone(&macros)));
    macros
}

/// Saves the positions of `defs`, which the codegen unit read, and the hashes of the local
/// source files it refers to (`debuginfo_files`), next to its object file.
pub fn write_positions(
    tcx: TyCtxt<'_>,
    cgu_name: &str,
    defs: &FxIndexSet<LocalDefId>,
    debuginfo_files: &[(StableSourceFileId, SourceFileHash)],
) {
    let sm = tcx.sess.source_map();
    let mut files: FxIndexMap<StableSourceFileId, SourceFileHash> = debuginfo_files
        .iter()
        .copied()
        .filter(|(id, _)| sm.source_file_by_stable_id(*id).is_some_and(|f| !f.is_imported()))
        .collect();
    let mut all: FxIndexMap<LocalDefId, bool> = defs.iter().map(|&def_id| (def_id, true)).collect();
    // The code of a derived impl is at the item it is derived for.
    for &def_id in defs {
        let impl_id = match tcx.def_kind(def_id) {
            DefKind::Impl { .. } => Some(def_id),
            DefKind::AssocFn => tcx.opt_local_parent(def_id),
            _ => None,
        };
        if let Some(impl_id) = impl_id
            && tcx.def_kind(impl_id) == (DefKind::Impl { of_trait: true })
            && tcx.is_automatically_derived(impl_id.to_def_id())
            && let Some(adt) =
                tcx.type_of(impl_id).instantiate_identity().skip_norm_wip().ty_adt_def()
            && let Some(adt) = adt.did().as_local()
        {
            all.entry(adt).or_insert(false);
        }
    }
    let mut out = Vec::with_capacity(all.len());
    let mut push = |def_id: LocalDefId, read: bool, files: &mut FxIndexMap<_, _>| {
        let Some((file, pos)) = def_position(tcx, def_id) else { return };
        let (file, _) = files.insert_full(file.stable_id, file.src_hash);
        let def = tcx.def_path_hash(def_id.to_def_id());
        out.push(DefPosition { def, file: file as u32, pos, read });
    };
    for (&def_id, &read) in &all {
        push(def_id, read, &mut files);
    }
    for &def_id in local_macros(tcx).iter() {
        let Some(span) = tcx.untracked().source_span.get(def_id) else { continue };
        let file = sm.lookup_source_file(span.data_untracked().lo);
        if files.contains_key(&file.stable_id) && !all.contains_key(&def_id) {
            push(def_id, false, &mut files);
        }
    }
    let positions = Positions { files: files.into_iter().collect(), defs: out };
    let path = tcx.output_filenames(()).temp_path_ext_for_cgu(EXT, cgu_name);
    // If this fails, the next session compiles the codegen unit again.
    let _ = save(&path, &positions);
}

fn save(path: &Path, positions: &Positions) -> io::Result<()> {
    let mut encoder = FileEncoder::new(path)?;
    positions.encode(&mut encoder);
    encoder.finish().map(drop).map_err(|(_, e)| e)
}

pub(crate) enum Reuse {
    /// Nothing that the codegen unit refers to moved.
    Unchanged,
    /// Some code moved; the object file in this work product has the new lines.
    Patched(WorkProduct),
    Recompile(String),
}

/// The paths that name `file` in the line table and in `core::panic::Location`s.
fn file_paths(file: &SourceFile) -> Vec<Vec<u8>> {
    let mut paths = Vec::new();
    // As `file_metadata` in `rustc_codegen_llvm`.
    match &file.name {
        FileName::Real(name) => {
            let (working_directory, name) =
                name.embeddable_name(RemapPathScopeComponents::DEBUGINFO);
            match name.strip_prefix(working_directory) {
                Ok(relative) => {
                    let relative = relative.to_string_lossy();
                    paths.push(relative.as_bytes().to_vec());
                    let directory = working_directory.to_string_lossy();
                    paths.push(object_patch::join_path(directory.as_bytes(), relative.as_bytes()));
                }
                Err(_) => paths.push(name.to_string_lossy().as_bytes().to_vec()),
            }
        }
        other => {
            paths.push(other.display(RemapPathScopeComponents::DEBUGINFO).to_string().into_bytes())
        }
    }
    // As `span_as_caller_location`.
    let location =
        file.name.display(RemapPathScopeComponents::MACRO).to_string_lossy().into_owned();
    paths.push(location.into_bytes());
    paths
}

/// Checks whether the codegen unit of `work_product` can be reused with the current positions,
/// and patches its object file if code moved.
pub(crate) fn check(tcx: TyCtxt<'_>, work_product: &WorkProduct) -> Reuse {
    let recompile = |why: &str| Reuse::Recompile(why.to_string());
    let Some(old_dir) = tcx.incr_comp_session.and_then(|s| s.old_session_directory.as_deref())
    else {
        return recompile("no old session directory");
    };
    let Some(pos_file) = work_product.saved_files.get(EXT) else {
        return recompile("no saved positions");
    };
    if work_product.saved_files.items().any(|(ext, _)| ext != "o" && ext != EXT) {
        return recompile("other saved files");
    }
    let Ok(bytes) = fs::read(old_dir.join(pos_file)) else {
        return recompile("cannot read the saved positions");
    };
    let Ok(mut decoder) = MemDecoder::new(&bytes, 0) else {
        return recompile("cannot decode the saved positions");
    };
    let positions = Positions::decode(&mut decoder);

    let sm = tcx.sess.source_map();
    let mut changed = vec![false; positions.files.len()];
    for (i, &(id, hash)) in positions.files.iter().enumerate() {
        match sm.source_file_by_stable_id(id) {
            Some(file) => changed[i] = file.src_hash != hash,
            None => return recompile("a source file is gone"),
        }
    }
    if !changed.contains(&true) {
        return Reuse::Unchanged;
    }

    let mut shifts: FxIndexMap<StableSourceFileId, Vec<Shift>> = Default::default();
    let mut defs = Vec::with_capacity(positions.defs.len());
    for d in &positions.defs {
        if !changed[d.file as usize] {
            defs.push(d.clone());
            continue;
        }
        let def_id = tcx.def_path_hash_to_def_id(d.def).and_then(|d| d.as_local());
        let current = def_id.and_then(|def_id| def_position(tcx, def_id));
        let Some((file, pos)) = current else {
            if d.read {
                return recompile("a definition is gone");
            }
            continue;
        };
        defs.push(DefPosition { def: d.def, file: d.file, pos, read: d.read });
        // A definition that changed gives no new lines; if the codegen unit has lines in it,
        // the patcher fails.
        if file.stable_id != positions.files[d.file as usize].0
            || pos.lo_col != d.pos.lo_col
            || pos.lo_col_display != d.pos.lo_col_display
            || pos.layout != d.pos.layout
            || pos.hi_line - pos.lo_line != d.pos.hi_line - d.pos.lo_line
        {
            continue;
        }
        let delta = i64::from(pos.lo_line) - i64::from(d.pos.lo_line);
        let shift = Shift { lo: d.pos.lo_line, hi: d.pos.hi_line, delta };
        shifts.entry(file.stable_id).or_default().push(shift);
    }

    // Every line in a changed local source file must be in a definition whose new position is
    // known. Local files that the codegen unit did not refer to count as changed.
    let mut file_shifts = Vec::new();
    for file in sm.files().iter() {
        if file.is_imported()
            || positions
                .files
                .iter()
                .any(|&(id, hash)| id == file.stable_id && hash == file.src_hash)
        {
            continue;
        }
        let md5 = match file.src_hash.kind {
            SourceFileHashAlgorithm::Md5 => file.src_hash.hash_bytes().try_into().ok(),
            _ => None,
        };
        file_shifts.push(FileShifts {
            paths: file_paths(file),
            shifts: shifts.swap_remove(&file.stable_id).unwrap_or_default(),
            md5,
        });
    }

    let Some(obj_file) = work_product.saved_files.get("o") else {
        return recompile("no object file");
    };
    let Ok(data) = fs::read(old_dir.join(obj_file)) else {
        return recompile("cannot read the object file");
    };
    let is_location = |name: &str| {
        let name = name.strip_prefix(".data.rel.ro.").or_else(|| name.strip_prefix(".rodata."));
        name.and_then(|n| n.strip_prefix(".L")).is_some_and(|n| n.starts_with(CALLER_LOCATION))
    };
    let (patched, stats) = match object_patch::patch_object(&data, &file_shifts, &is_location) {
        Ok(patched) => patched,
        Err(why) => return Reuse::Recompile(why),
    };
    if tcx.sess.opts.unstable_opts.incremental_info {
        eprintln!("[incremental] patched lines of {}: {stats:?}", work_product.cgu_name);
    }

    let cgu_name = &work_product.cgu_name;
    let mut saved_files = work_product.saved_files.clone();
    let files = positions
        .files
        .iter()
        .map(|&(id, _)| (id, sm.source_file_by_stable_id(id).unwrap().src_hash))
        .collect();
    let pos_name = format!("{cgu_name}.patched.{EXT}");
    if save(&old_dir.join(&pos_name), &Positions { files, defs }).is_err() {
        return recompile("cannot save the positions");
    }
    saved_files.insert(EXT.to_string(), pos_name);
    if patched != data {
        let obj_name = format!("{cgu_name}.patched.o");
        if fs::write(old_dir.join(&obj_name), &patched).is_err() {
            return recompile("cannot save the object file");
        }
        saved_files.insert("o".to_string(), obj_name);
    }
    Reuse::Patched(WorkProduct { cgu_name: cgu_name.clone(), saved_files })
}
