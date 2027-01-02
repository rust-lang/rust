//! Binary-level symbol editing for staticlib post-processing.
//!
//! - **Hide**: sets STV_HIDDEN (ELF) or N_PEXT (Mach-O) on non-exported symbols.
//! - **Rename**: appends a vendor-specific suffix to non-exported symbol names by
//!   rebuilding the string table. On COFF this also rewrites symbol names
//!   referenced by `.drectve` linker directives.

use std::borrow::Cow;
use std::mem;

use object::read::StringTable;
use object::read::coff::{CoffHeader, ImageSymbol as _, SectionTable};
use object::read::elf::{SectionHeader as _, Sym as _};
use object::read::macho::Nlist;
use object::{Endianness, elf, macho, pe};
use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_middle::middle::exported_symbols::SymbolExportKind;

use super::symbol_export::undecorate_coff_symbol;

struct Patch {
    offset: usize,
    value: u8,
}

struct RenameEntry {
    name_field_offset: usize,
    name: String,
}

pub(super) fn apply_edits<'a>(
    data: &'a [u8],
    exported: &FxHashSet<String>,
    hide: bool,
    rename: Option<&(FxHashSet<String>, &str)>,
) -> Cow<'a, [u8]> {
    let result = match object::File::parse(data).ok() {
        Some(object::File::Elf64(_)) => elf_edit_impl::<elf::FileHeader64<Endianness>>(
            data,
            exported,
            hide,
            rename,
            mem::offset_of!(elf::Sym64<Endianness>, st_other),
        ),
        Some(object::File::Elf32(_)) => elf_edit_impl::<elf::FileHeader32<Endianness>>(
            data,
            exported,
            hide,
            rename,
            mem::offset_of!(elf::Sym32<Endianness>, st_other),
        ),
        Some(object::File::MachO64(_)) => macho_edit_impl::<macho::MachHeader64<Endianness>>(
            data,
            exported,
            hide,
            rename,
            mem::offset_of!(macho::Nlist64<Endianness>, n_type),
        ),
        Some(object::File::MachO32(_)) => macho_edit_impl::<macho::MachHeader32<Endianness>>(
            data,
            exported,
            hide,
            rename,
            mem::offset_of!(macho::Nlist32<Endianness>, n_type),
        ),
        Some(object::File::Coff(f)) => {
            coff_edit_impl(data, f.coff_header(), f.coff_section_table(), hide, rename)
        }
        Some(object::File::CoffBig(f)) => {
            coff_edit_impl(data, f.coff_header(), f.coff_section_table(), hide, rename)
        }
        _ => None,
    };
    match result {
        Some(v) => Cow::Owned(v),
        None => Cow::Borrowed(data),
    }
}

pub(super) fn collect_internal_names(
    data: &[u8],
    exported: &FxHashSet<String>,
    out: &mut FxHashSet<String>,
) {
    let Ok(file) = object::File::parse(data) else { return };
    match file {
        object::File::Elf64(_) => {
            elf_collect_impl::<elf::FileHeader64<Endianness>>(data, exported, out)
        }
        object::File::Elf32(_) => {
            elf_collect_impl::<elf::FileHeader32<Endianness>>(data, exported, out)
        }
        object::File::MachO64(_) => {
            macho_collect_impl::<macho::MachHeader64<Endianness>>(data, exported, out)
        }
        object::File::MachO32(_) => {
            macho_collect_impl::<macho::MachHeader32<Endianness>>(data, exported, out)
        }
        object::File::Coff(f) => coff_collect_impl(data, f.coff_header(), exported, out),
        object::File::CoffBig(f) => coff_collect_impl(data, f.coff_header(), exported, out),
        _ => {}
    }
}

/// The `SymbolExportKind` of a COFF symbol, so `#`-prefixed `Arm64EC` text symbols are told
/// apart from data symbols during undecoration.
fn coff_symbol_kind(sym: &impl object::read::coff::ImageSymbol) -> SymbolExportKind {
    if sym.derived_type() == pe::IMAGE_SYM_DTYPE_FUNCTION {
        SymbolExportKind::Text
    } else {
        SymbolExportKind::Data
    }
}

fn elf_collect_impl<Elf: object::read::elf::FileHeader<Endian = Endianness>>(
    data: &[u8],
    exported: &FxHashSet<String>,
    out: &mut FxHashSet<String>,
) where
    u64: From<Elf::Word>,
{
    let Ok(header) = Elf::parse(data) else { return };
    let Ok(endian) = header.endian() else { return };
    let Ok(sections) = header.sections(endian, data) else { return };
    let Ok(symtab) = sections.symbols(endian, data, elf::SHT_SYMTAB) else { return };
    let strings = symtab.strings();

    for sym in symtab.iter() {
        let binding = sym.st_bind();
        if binding != elf::STB_GLOBAL && binding != elf::STB_WEAK {
            continue;
        }
        if sym.is_undefined(endian) {
            continue;
        }
        let Ok(name_bytes) = sym.name(endian, strings) else { continue };
        let Ok(name) = str::from_utf8(name_bytes) else { continue };
        if !exported.contains(name) {
            out.insert(name.to_string());
        }
    }
}

fn macho_collect_impl<Mach: object::read::macho::MachHeader<Endian = Endianness>>(
    data: &[u8],
    exported: &FxHashSet<String>,
    out: &mut FxHashSet<String>,
) {
    let Ok(header) = Mach::parse(data, 0) else { return };
    let Ok(endian) = header.endian() else { return };
    let Ok(mut commands) = header.load_commands(endian, data, 0) else { return };

    let symtab_cmd = loop {
        let Ok(Some(cmd)) = commands.next() else { return };
        if let Ok(Some(st)) = cmd.symtab() {
            break st;
        }
    };
    let Ok(symtab) = symtab_cmd.symbols::<Mach, _>(endian, data) else { return };
    let strings = symtab.strings();

    for nlist in symtab.iter() {
        if nlist.is_stab() {
            continue;
        }
        if nlist.is_undefined() {
            continue;
        }
        if nlist.n_type() & macho::N_EXT == 0 {
            continue;
        }
        let Ok(name_bytes) = nlist.name(endian, strings) else { continue };
        let Ok(name) = str::from_utf8(name_bytes) else { continue };
        let name = name.strip_prefix('_').unwrap_or(name);
        if !exported.contains(name) {
            out.insert(name.to_string());
        }
    }
}

// ---------------------------------------------------------------------------
// ELF: single-pass collection + apply
// ---------------------------------------------------------------------------

fn elf_edit_impl<Elf: object::read::elf::FileHeader<Endian = Endianness>>(
    data: &[u8],
    exported: &FxHashSet<String>,
    hide: bool,
    rename: Option<&(FxHashSet<String>, &str)>,
    st_other_offset: usize,
) -> Option<Vec<u8>>
where
    u64: From<Elf::Word>,
{
    let header = Elf::parse(data).ok()?;
    let endian = header.endian().ok()?;
    let sections = header.sections(endian, data).ok()?;
    let symtab = sections.symbols(endian, data, elf::SHT_SYMTAB).ok()?;
    let data_ptr = data.as_ptr() as usize;
    let strings = symtab.strings();

    let mut patches = Vec::new();
    let mut renames = Vec::new();

    for sym in symtab.iter() {
        let binding = sym.st_bind();
        if binding != elf::STB_GLOBAL && binding != elf::STB_WEAK {
            continue;
        }
        let Ok(name_bytes) = sym.name(endian, strings) else { continue };
        let Ok(name) = str::from_utf8(name_bytes) else { continue };

        let sym_addr = sym as *const Elf::Sym as usize;

        if hide && !sym.is_undefined(endian) && !exported.contains(name) {
            let offset = sym_addr - data_ptr + st_other_offset;
            let new_vis = (sym.st_other() & !0x03) | elf::STV_HIDDEN;
            patches.push(Patch { offset, value: new_vis });
        }
        if let Some((rename_set, _)) = rename {
            if rename_set.contains(name) {
                renames.push(RenameEntry {
                    name_field_offset: sym_addr - data_ptr,
                    name: name.to_string(),
                });
            }
        }
    }

    if patches.is_empty() && renames.is_empty() {
        return None;
    }

    let mut result = data.to_vec();
    for p in &patches {
        result[p.offset] = p.value;
    }

    if !renames.is_empty() {
        let suffix = rename.unwrap().1;
        if let Some(renamed) =
            elf_rebuild_strtab::<Elf>(&result, &renames, suffix, &sections, header, endian)
        {
            result = renamed;
        }
    }

    Some(result)
}

fn elf_rebuild_strtab<Elf: object::read::elf::FileHeader<Endian = Endianness>>(
    data: &[u8],
    renames: &[RenameEntry],
    suffix: &str,
    sections: &object::read::elf::SectionTable<'_, Elf>,
    header: &Elf,
    endian: Endianness,
) -> Option<Vec<u8>>
where
    u64: From<Elf::Word>,
{
    let mut strtab_si: Option<usize> = None;
    for section in sections.iter() {
        if section.sh_type(endian) == elf::SHT_SYMTAB {
            strtab_si = Some(section.sh_link(endian) as usize);
            break;
        }
    }
    let strtab_si = strtab_si?;

    let e_shoff = u64::from(header.e_shoff(endian)) as usize;
    let e_shentsize = mem::size_of::<Elf::SectionHeader>();
    let e_shnum = sections.len();

    let strtab_section = sections.section(object::SectionIndex(strtab_si)).ok()?;
    let old_strtab_offset = u64::from(strtab_section.sh_offset(endian)) as usize;
    let old_strtab_size = u64::from(strtab_section.sh_size(endian)) as usize;
    let old_strtab = data.get(old_strtab_offset..old_strtab_offset + old_strtab_size)?;

    let (new_strtab, rename_map) = build_renamed_strtab(old_strtab, renames, suffix);

    let is_64 = mem::size_of::<Elf::Word>() == 8;
    let new_strtab_file_off = data.len();
    let new_strtab_size = new_strtab.len();
    let new_e_shoff_raw = new_strtab_file_off + new_strtab_size;
    let new_e_shoff = (new_e_shoff_raw + 7) & !7;
    let padding = new_e_shoff - new_e_shoff_raw;
    let section_headers_size = e_shentsize * e_shnum;

    let result_size = new_e_shoff + section_headers_size;
    let mut result = Vec::with_capacity(result_size);
    result.extend_from_slice(data);
    result.extend_from_slice(&new_strtab);
    result.resize(result.len() + padding, 0);
    let sh_data = data.get(e_shoff..e_shoff + section_headers_size)?;
    result.extend_from_slice(sh_data);

    if is_64 {
        write_u64_at(
            &mut result,
            mem::offset_of!(elf::FileHeader64<Endianness>, e_shoff),
            new_e_shoff as u64,
            endian,
        );
    } else {
        write_u32_at(
            &mut result,
            mem::offset_of!(elf::FileHeader32<Endianness>, e_shoff),
            new_e_shoff as u32,
            endian,
        );
    }

    let new_strtab_shdr_offset = new_e_shoff + strtab_si * e_shentsize;

    if is_64 {
        let sh_offset_field = mem::offset_of!(elf::SectionHeader64<Endianness>, sh_offset);
        let sh_size_field = mem::offset_of!(elf::SectionHeader64<Endianness>, sh_size);
        write_u64_at(
            &mut result,
            new_strtab_shdr_offset + sh_offset_field,
            new_strtab_file_off as u64,
            endian,
        );
        write_u64_at(
            &mut result,
            new_strtab_shdr_offset + sh_size_field,
            new_strtab_size as u64,
            endian,
        );
    } else {
        let sh_offset_field = mem::offset_of!(elf::SectionHeader32<Endianness>, sh_offset);
        let sh_size_field = mem::offset_of!(elf::SectionHeader32<Endianness>, sh_size);
        write_u32_at(
            &mut result,
            new_strtab_shdr_offset + sh_offset_field,
            new_strtab_file_off as u32,
            endian,
        );
        write_u32_at(
            &mut result,
            new_strtab_shdr_offset + sh_size_field,
            new_strtab_size as u32,
            endian,
        );
    }

    for entry in renames {
        let new_st_name = rename_map[&entry.name];
        write_u32_at(&mut result, entry.name_field_offset, new_st_name, endian);
    }

    Some(result)
}

// ---------------------------------------------------------------------------
// Mach-O: single-pass collection + apply
// ---------------------------------------------------------------------------

fn macho_edit_impl<Mach: object::read::macho::MachHeader<Endian = Endianness>>(
    data: &[u8],
    exported: &FxHashSet<String>,
    hide: bool,
    rename: Option<&(FxHashSet<String>, &str)>,
    n_type_offset: usize,
) -> Option<Vec<u8>> {
    let header = Mach::parse(data, 0).ok()?;
    let endian = header.endian().ok()?;
    let mut commands = header.load_commands(endian, data, 0).ok()?;

    let (symtab_cmd, symtab_cmd_offset) = loop {
        let cmd = commands.next().ok()??;
        if let Some(st) = cmd.symtab().ok().flatten() {
            break (st, cmd.raw_data().as_ptr() as usize - data.as_ptr() as usize);
        }
    };

    let symtab: object::read::macho::SymbolTable<'_, Mach, &_> =
        symtab_cmd.symbols(endian, data).ok()?;
    let data_ptr = data.as_ptr() as usize;
    let strings = symtab.strings();

    let mut patches = Vec::new();
    let mut renames = Vec::new();

    for nlist in symtab.iter() {
        if nlist.is_stab() {
            continue;
        }
        if nlist.n_type() & macho::N_EXT == 0 {
            continue;
        }
        let Ok(name_bytes) = nlist.name(endian, strings) else { continue };
        let Ok(raw_name) = str::from_utf8(name_bytes) else { continue };
        let name = raw_name.strip_prefix('_').unwrap_or(raw_name);

        let nlist_addr = nlist as *const Mach::Nlist as usize;

        if hide && !nlist.is_undefined() && !exported.contains(name) {
            let offset = nlist_addr - data_ptr + n_type_offset;
            patches.push(Patch { offset, value: nlist.n_type() | macho::N_PEXT });
        }
        if let Some((rename_set, _)) = rename {
            if rename_set.contains(name) {
                renames.push(RenameEntry {
                    name_field_offset: nlist_addr - data_ptr,
                    name: raw_name.to_string(),
                });
            }
        }
    }

    if patches.is_empty() && renames.is_empty() {
        return None;
    }

    let mut result = data.to_vec();
    for p in &patches {
        result[p.offset] = p.value;
    }

    if !renames.is_empty() {
        let suffix = rename.unwrap().1;
        if let Some(renamed) =
            macho_rebuild_strtab(&result, &renames, suffix, &symtab_cmd, symtab_cmd_offset, endian)
        {
            result = renamed;
        }
    }

    Some(result)
}

fn macho_rebuild_strtab(
    data: &[u8],
    renames: &[RenameEntry],
    suffix: &str,
    symtab_cmd: &macho::SymtabCommand<Endianness>,
    symtab_cmd_offset: usize,
    endian: Endianness,
) -> Option<Vec<u8>> {
    let old_stroff = symtab_cmd.stroff.get(endian) as usize;
    let old_strsize = symtab_cmd.strsize.get(endian) as usize;
    let old_strtab = data.get(old_stroff..old_stroff + old_strsize)?;

    let (new_strtab, rename_map) = build_renamed_strtab(old_strtab, renames, suffix);

    let new_strtab_file_off = data.len();
    let new_strtab_size = new_strtab.len();

    let mut result = Vec::with_capacity(data.len() + new_strtab_size);
    result.extend_from_slice(data);
    result.extend_from_slice(&new_strtab);

    let stroff_off = mem::offset_of!(macho::SymtabCommand<Endianness>, stroff);
    let strsize_off = mem::offset_of!(macho::SymtabCommand<Endianness>, strsize);
    write_u32_at(&mut result, symtab_cmd_offset + stroff_off, new_strtab_file_off as u32, endian);
    write_u32_at(&mut result, symtab_cmd_offset + strsize_off, new_strtab_size as u32, endian);

    for entry in renames {
        let new_strx = rename_map[&entry.name];
        write_u32_at(&mut result, entry.name_field_offset, new_strx, endian);
    }

    Some(result)
}

// ---------------------------------------------------------------------------
// COFF: single-pass collection + apply
// ---------------------------------------------------------------------------

fn coff_collect_impl<'data, Coff: CoffHeader>(
    data: &'data [u8],
    header: &'data Coff,
    exported: &FxHashSet<String>,
    out: &mut FxHashSet<String>,
) {
    let Ok(symbols) = header.symbols(data) else { return };
    let strings = symbols.strings();
    let machine = header.machine();

    for (_index, sym) in symbols.iter() {
        let sclass = sym.storage_class();
        if sclass != pe::IMAGE_SYM_CLASS_EXTERNAL && sclass != pe::IMAGE_SYM_CLASS_WEAK_EXTERNAL {
            continue;
        }
        if sym.section_number() <= 0 {
            continue;
        }
        let Ok(name_bytes) = sym.name(strings) else { continue };
        let Ok(name) = str::from_utf8(name_bytes) else { continue };
        let export_name = undecorate_coff_symbol(name, machine, coff_symbol_kind(sym));
        if !exported.contains(export_name) {
            out.insert(name.to_string());
        }
    }
}

fn coff_edit_impl<'data, Coff: CoffHeader>(
    data: &'data [u8],
    header: &'data Coff,
    sections: SectionTable<'data>,
    hide: bool,
    rename: Option<&(FxHashSet<String>, &str)>,
) -> Option<Vec<u8>> {
    // COFF has no visibility concept, so hiding is unsupported; the caller
    // has already warned and does not request it.
    assert!(!hide);
    let Some((rename_set, suffix)) = rename else { return None };

    let pointer_to_symbol_table = header.pointer_to_symbol_table() as usize;
    let number_of_symbols = header.number_of_symbols() as usize;
    // ImageSymbol is 18 bytes; ImageSymbolEx (bigobj) is 20.
    let sym_size = mem::size_of::<Coff::ImageSymbolBytes>();

    let symbol_bytes_offset = pointer_to_symbol_table;
    let strtab_base = pointer_to_symbol_table + number_of_symbols * sym_size;
    if strtab_base > data.len() {
        return None;
    }

    if data.len() < strtab_base + 4 {
        return None;
    }
    let old_len =
        u32::from_le_bytes(data[strtab_base..strtab_base + 4].try_into().unwrap()) as usize;
    if strtab_base + old_len > data.len() {
        return None;
    }

    let Ok(symbols) = header.symbols(data) else { return None };
    let strings = symbols.strings();

    let mut renames = Vec::new();
    for (index, sym) in symbols.iter() {
        let sclass = sym.storage_class();
        if sclass != pe::IMAGE_SYM_CLASS_EXTERNAL && sclass != pe::IMAGE_SYM_CLASS_WEAK_EXTERNAL {
            continue;
        }
        let Ok(name_bytes) = sym.name(strings) else { continue };
        let Ok(name) = str::from_utf8(name_bytes) else { continue };
        if rename_set.contains(name) {
            renames.push(RenameEntry {
                name_field_offset: symbol_bytes_offset + index.0 * sym_size,
                name: name.to_string(),
            });
        }
    }

    let mut new_strtab = Vec::new();
    let mut map: FxHashMap<String, u32> = FxHashMap::default();
    let mut sorted_names: Vec<&str> = renames.iter().map(|r| r.name.as_str()).collect();
    sorted_names.sort();
    sorted_names.dedup();
    for name in &sorted_names {
        let rel_offset = (old_len + new_strtab.len()) as u32;
        new_strtab.extend_from_slice(name.as_bytes());
        new_strtab.extend_from_slice(suffix.as_bytes());
        new_strtab.push(0);
        map.insert(name.to_string(), rel_offset);
    }

    // Rewrite symbol names embedded in `.drectve` directives (issue #167777).
    let drectve_rewrites = coff_rewrite_drectve_sections(
        data,
        &sections,
        strings,
        rename_set,
        suffix,
        header.machine(),
    );
    if renames.is_empty() && drectve_rewrites.is_empty() {
        return None;
    }

    let mut result = data.to_vec();
    let new_len = (old_len + new_strtab.len()) as u32;
    result[strtab_base..strtab_base + 4].copy_from_slice(&new_len.to_le_bytes());
    result.extend_from_slice(&new_strtab);

    // Long names are stored as all-zero name[0..4] plus the string table
    // offset in name[4..8].
    for r in &renames {
        let rel = map[&r.name];
        let field = &mut result[r.name_field_offset..r.name_field_offset + 8];
        field[..4].fill(0);
        field[4..].copy_from_slice(&rel.to_le_bytes());
    }

    for rewrite in drectve_rewrites {
        let new_contents = rewrite.contents;
        let new_offset = result.len() as u32;
        let new_size = new_contents.len() as u32;
        result.extend_from_slice(&new_contents);

        let header_off = rewrite.section_header_offset;
        write_u32_at(
            &mut result,
            header_off + mem::offset_of!(pe::ImageSectionHeader, pointer_to_raw_data),
            new_offset,
            Endianness::Little,
        );
        write_u32_at(
            &mut result,
            header_off + mem::offset_of!(pe::ImageSectionHeader, size_of_raw_data),
            new_size,
            Endianness::Little,
        );

        let checksum = coff_section_checksum(&new_contents);
        let section_number = i32::try_from(rewrite.section_index).unwrap_or(-1);
        for (index, sym) in symbols.iter() {
            if sym.has_aux_section() && sym.section_number() == section_number {
                let aux_offset = pointer_to_symbol_table + (index.0 + 1) * sym_size;
                write_u32_at(
                    &mut result,
                    aux_offset + mem::offset_of!(pe::ImageAuxSymbolSection, length),
                    new_size,
                    Endianness::Little,
                );
                write_u32_at(
                    &mut result,
                    aux_offset + mem::offset_of!(pe::ImageAuxSymbolSection, check_sum),
                    checksum,
                    Endianness::Little,
                );
            }
        }
    }

    Some(result)
}

struct DrectveRewrite {
    section_index: usize,
    section_header_offset: usize,
    contents: Vec<u8>,
}

fn coff_rewrite_drectve_sections<'data>(
    data: &'data [u8],
    sections: &SectionTable<'data>,
    strings: StringTable<'data>,
    rename_set: &FxHashSet<String>,
    suffix: &str,
    machine: u16,
) -> Vec<DrectveRewrite> {
    let mut rewrites = Vec::new();
    let data_ptr = data.as_ptr() as usize;

    for (index, section) in sections.enumerate() {
        if section.name(strings).ok() != Some(b".drectve".as_slice()) {
            continue;
        }

        let section_header_offset = (section as *const pe::ImageSectionHeader as usize) - data_ptr;
        let raw_offset = section.pointer_to_raw_data.get(object::LittleEndian) as usize;
        let raw_size = section.size_of_raw_data.get(object::LittleEndian) as usize;
        let Some(raw_end) = raw_offset.checked_add(raw_size) else { continue };
        let Some(contents) = data.get(raw_offset..raw_end) else { continue };
        let Some(new_contents) = rewrite_drectve_contents(contents, rename_set, suffix, machine)
        else {
            continue;
        };
        rewrites.push(DrectveRewrite {
            section_index: index.0,
            section_header_offset,
            contents: new_contents,
        });
    }

    rewrites
}

fn rewrite_drectve_contents(
    contents: &[u8],
    rename_set: &FxHashSet<String>,
    suffix: &str,
    machine: u16,
) -> Option<Vec<u8>> {
    let mut output = Vec::with_capacity(contents.len());
    let mut scratch = Vec::new();
    let mut cursor = 0;
    let mut changed = false;

    for token in tokenize_drectve(contents) {
        output.extend_from_slice(&contents[cursor..token.start]);
        scratch.clear();
        if rewrite_drectve_option(&mut scratch, &token.decoded, rename_set, suffix, machine) {
            output.extend_from_slice(&scratch);
            changed = true;
        } else {
            output.extend_from_slice(&contents[token.start..token.end]);
        }
        cursor = token.end;
    }
    if !changed {
        return None;
    }
    output.extend_from_slice(&contents[cursor..]);
    Some(output)
}

struct Token<'a> {
    start: usize,
    end: usize,
    decoded: Cow<'a, [u8]>,
}

fn is_whitespace_or_nul(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\r' | b'\n' | 0)
}

// Tokenized with Windows command-line rules.
fn tokenize_drectve(input: &[u8]) -> Vec<Token<'_>> {
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < input.len() {
        while i < input.len() && is_whitespace_or_nul(input[i]) {
            i += 1;
        }
        if i >= input.len() {
            break;
        }
        let start = i;
        let mut decoded: Option<Vec<u8>> = None;
        let mut in_quotes = false;
        while i < input.len() {
            let byte = input[i];
            if !in_quotes && is_whitespace_or_nul(byte) {
                break;
            }
            match byte {
                b'"' => {
                    let buf = decoded.get_or_insert_with(|| input[start..i].to_vec());
                    if in_quotes && i + 1 < input.len() && input[i + 1] == b'"' {
                        buf.push(b'"');
                        i += 2;
                    } else {
                        in_quotes = !in_quotes;
                        i += 1;
                    }
                }
                b'\\' => {
                    let bs_start = i;
                    while i < input.len() && input[i] == b'\\' {
                        i += 1;
                    }
                    let count = i - bs_start;
                    let buf = decoded.get_or_insert_with(|| input[start..i - count].to_vec());
                    if i < input.len() && input[i] == b'"' {
                        buf.resize(buf.len() + count / 2, b'\\');
                        if count % 2 == 1 {
                            buf.push(b'"');
                            i += 1;
                        }
                    } else {
                        buf.resize(buf.len() + count, b'\\');
                    }
                }
                _ => {
                    if let Some(buf) = decoded.as_mut() {
                        buf.push(byte);
                    }
                    i += 1;
                }
            }
        }
        let decoded = decoded.map(Cow::Owned).unwrap_or_else(|| Cow::Borrowed(&input[start..i]));
        tokens.push(Token { start, end: i, decoded });
    }
    tokens
}

enum DrectveOption {
    SingleSymbol,
    Export,
    ExcludeSymbols,
    AlternateName,
    AlignComm,
}

fn parse_drectve_option(token: &[u8]) -> Option<(usize, DrectveOption)> {
    if !matches!(token.first(), Some(b'/' | b'-')) {
        return None;
    }
    let colon = token.iter().position(|&b| b == b':')?;
    let name = &token[1..colon];
    let kind = if name.eq_ignore_ascii_case(b"include")
        || name.eq_ignore_ascii_case(b"includeoptional")
        || name.eq_ignore_ascii_case(b"arm64xsameaddress")
        || name.eq_ignore_ascii_case(b"entry")
    {
        DrectveOption::SingleSymbol
    } else if name.eq_ignore_ascii_case(b"export") {
        DrectveOption::Export
    } else if name.eq_ignore_ascii_case(b"exclude-symbols") {
        DrectveOption::ExcludeSymbols
    } else if name.eq_ignore_ascii_case(b"alternatename") {
        DrectveOption::AlternateName
    } else if name.eq_ignore_ascii_case(b"aligncomm") {
        DrectveOption::AlignComm
    } else {
        return None;
    };
    Some((colon, kind))
}

fn can_be_unquoted_in_directive(name: &[u8]) -> bool {
    !name.is_empty()
        && name.iter().all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'@' | b'#'))
}

fn push_directive_name(out: &mut Vec<u8>, name: &[u8]) {
    if can_be_unquoted_in_directive(name) {
        out.extend_from_slice(name);
    } else {
        out.push(b'"');
        out.extend_from_slice(name);
        out.push(b'"');
    }
}

fn renamed_symbol(
    name: &[u8],
    rename_set: &FxHashSet<String>,
    suffix: &str,
    machine: u16,
    exclude_symbols: bool,
) -> Option<String> {
    let name = str::from_utf8(name).ok()?;
    // On i386, LLVM strips one leading `_` from `-exclude-symbols:` names and
    // lld adds it back before looking up the symbol.
    let found = if exclude_symbols && machine == pe::IMAGE_FILE_MACHINE_I386 {
        rename_set.contains(&format!("_{name}")) || rename_set.contains(name)
    } else {
        rename_set.contains(name)
    };
    found.then(|| format!("{name}{suffix}"))
}

fn rewrite_drectve_option(
    out: &mut Vec<u8>,
    token: &[u8],
    rename_set: &FxHashSet<String>,
    suffix: &str,
    machine: u16,
) -> bool {
    let Some((colon, kind)) = parse_drectve_option(token) else { return false };
    let prefix = &token[..=colon];
    let payload = &token[colon + 1..];
    match kind {
        DrectveOption::SingleSymbol => {
            let Some(name) = renamed_symbol(payload, rename_set, suffix, machine, false) else {
                return false;
            };
            out.extend_from_slice(prefix);
            push_directive_name(out, name.as_bytes());
        }
        DrectveOption::ExcludeSymbols => {
            let mut parts = Vec::new();
            let mut changed = false;
            for (i, part) in payload.split(|&b| b == b',').enumerate() {
                if i > 0 {
                    parts.push(b',');
                }
                match renamed_symbol(part, rename_set, suffix, machine, true) {
                    Some(name) => {
                        push_directive_name(&mut parts, name.as_bytes());
                        changed = true;
                    }
                    None => push_directive_name(&mut parts, part),
                }
            }
            if !changed {
                return false;
            }
            out.extend_from_slice(prefix);
            out.extend_from_slice(&parts);
        }
        DrectveOption::AlternateName => {
            let Some(eq) = payload.iter().position(|&b| b == b'=') else { return false };
            let (left, right) = (&payload[..eq], &payload[eq + 1..]);
            let left_new = renamed_symbol(left, rename_set, suffix, machine, false);
            let right_new = renamed_symbol(right, rename_set, suffix, machine, false);
            if left_new.is_none() && right_new.is_none() {
                return false;
            }
            let left = left_new.as_deref().map(str::as_bytes).unwrap_or(left);
            let right = right_new.as_deref().map(str::as_bytes).unwrap_or(right);
            let mut combined = Vec::with_capacity(left.len() + 1 + right.len());
            combined.extend_from_slice(left);
            combined.push(b'=');
            combined.extend_from_slice(right);
            out.extend_from_slice(prefix);
            push_directive_name(out, &combined);
        }
        DrectveOption::AlignComm => {
            // `/aligncomm:<symbol>,<log2 align>`
            let Some(comma) = payload.iter().position(|&b| b == b',') else { return false };
            let (sym, rest) = (&payload[..comma], &payload[comma..]);
            let Some(name) = renamed_symbol(sym, rename_set, suffix, machine, false) else {
                return false;
            };
            out.extend_from_slice(prefix);
            push_directive_name(out, name.as_bytes());
            out.extend_from_slice(rest);
        }
        DrectveOption::Export => {
            // `/EXPORT:<name>[=<internalname>][,<options>...]`
            let (first, rest) = match payload.iter().position(|&b| b == b',') {
                Some(pos) => (&payload[..pos], &payload[pos..]),
                None => (payload, &[][..]),
            };
            let mut first_new = None;
            if let Some(eq) = first.iter().position(|&b| b == b'=') {
                let (left, right) = (&first[..eq], &first[eq + 1..]);
                // `foo=otherdll.bar` is a forwarder, `exportname=internal` names `internal`.
                if !right.contains(&b'.')
                    && let Some(name) = renamed_symbol(right, rename_set, suffix, machine, false)
                {
                    let mut rebuilt = left.to_vec();
                    rebuilt.push(b'=');
                    rebuilt.extend_from_slice(name.as_bytes());
                    first_new = Some(rebuilt);
                }
            } else if let Some(name) = renamed_symbol(first, rename_set, suffix, machine, false) {
                first_new = Some(name.into_bytes());
            }
            let Some(first) = first_new else { return false };
            out.extend_from_slice(prefix);
            push_directive_name(out, &first);
            out.extend_from_slice(rest);
        }
    }
    true
}

/// Special CRC with initial value 0 and no final XOR,
/// not LLVM's `JamCRC` with initial value `0xffffffff`.
fn coff_section_checksum(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xedb8_8320 } else { crc >> 1 };
        }
    }
    crc
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn build_renamed_strtab(
    old_strtab: &[u8],
    renames: &[RenameEntry],
    suffix: &str,
) -> (Vec<u8>, FxHashMap<String, u32>) {
    let mut new_strtab = old_strtab.to_vec();
    let mut rename_map: FxHashMap<String, u32> = FxHashMap::default();

    let mut sorted_names: Vec<&str> = renames.iter().map(|r| r.name.as_str()).collect();
    sorted_names.sort();
    sorted_names.dedup();

    for name in &sorted_names {
        let new_offset = new_strtab.len() as u32;
        new_strtab.extend_from_slice(name.as_bytes());
        new_strtab.extend_from_slice(suffix.as_bytes());
        new_strtab.push(0);
        rename_map.insert(name.to_string(), new_offset);
    }

    (new_strtab, rename_map)
}

fn write_u32_at(buf: &mut [u8], offset: usize, value: u32, endian: Endianness) {
    let bytes = match endian {
        Endianness::Little => value.to_le_bytes(),
        Endianness::Big => value.to_be_bytes(),
    };
    buf[offset..offset + 4].copy_from_slice(&bytes);
}

fn write_u64_at(buf: &mut [u8], offset: usize, value: u64, endian: Endianness) {
    let bytes = match endian {
        Endianness::Little => value.to_le_bytes(),
        Endianness::Big => value.to_be_bytes(),
    };
    buf[offset..offset + 8].copy_from_slice(&bytes);
}
