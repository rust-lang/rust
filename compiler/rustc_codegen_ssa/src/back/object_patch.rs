#![allow(dead_code, unreachable_pub)]
//! Patches the source line numbers in an ELF relocatable object (x86_64, little endian,
//! 32-bit DWARF 4 or 5), for code that moved in the source without changing.
//!
//! The line program in `.debug_line` is decoded and encoded again the way LLVM's MC layer
//! encodes it, so the result is the same as what LLVM would emit for the new lines. The
//! `DW_AT_decl_line` and `DW_AT_call_line` attributes in `.debug_info` are patched in place.

use std::collections::BTreeMap as HashMap;

/// Lines `lo..=hi` of `file` moved by `delta` lines.
#[derive(Clone, Debug)]
pub struct Shift {
    pub lo: u32,
    pub hi: u32,
    pub delta: i64,
}

/// The shifts of one source file. A line gets the shift of the smallest range that contains it.
#[derive(Clone, Debug, Default)]
pub struct FileShifts {
    /// Paths that name the file in the line table: a file entry matches if its directory and
    /// name joined with `/` is one of them.
    pub paths: Vec<Vec<u8>>,
    pub shifts: Vec<Shift>,
    /// The new MD5 of the file, for DWARF 5 line tables that have one.
    pub md5: Option<[u8; 16]>,
}

#[derive(Debug, Default)]
pub struct Stats {
    pub rows: usize,
    pub rows_moved: usize,
    pub attrs_moved: usize,
    pub locations: usize,
    pub locations_moved: usize,
}

pub type Result<T> = std::result::Result<T, String>;

macro_rules! bail {
    ($($t:tt)*) => { return Err(format!($($t)*)) };
}

// ---------------------------------------------------------------------------------------------
// Little-endian reading

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Reader { data, pos }
    }
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            bail!("unexpected end of data at {}", self.pos);
        }
        let b = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(b)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
    fn uleb(&mut self) -> Result<u64> {
        let mut result = 0u64;
        let mut shift = 0;
        loop {
            let b = self.u8()?;
            if shift < 64 {
                result |= u64::from(b & 0x7f) << shift;
            }
            shift += 7;
            if b & 0x80 == 0 {
                return Ok(result);
            }
        }
    }
    fn sleb(&mut self) -> Result<i64> {
        let mut result = 0i64;
        let mut shift = 0;
        loop {
            let b = self.u8()?;
            if shift < 64 {
                result |= i64::from(b & 0x7f) << shift;
            }
            shift += 7;
            if b & 0x80 == 0 {
                if shift < 64 && b & 0x40 != 0 {
                    result |= -1i64 << shift;
                }
                return Ok(result);
            }
        }
    }
    fn cstr(&mut self) -> Result<&'a [u8]> {
        let rest = &self.data[self.pos..];
        let Some(n) = rest.iter().position(|&b| b == 0) else { bail!("unterminated string") };
        self.pos += n + 1;
        Ok(&rest[..n])
    }
}

fn put_uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn put_sleb(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        let done = (v == 0 && b & 0x40 == 0) || (v == -1 && b & 0x40 != 0);
        if done {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn uleb_len(v: u64) -> usize {
    let mut out = Vec::new();
    put_uleb(&mut out, v);
    out.len()
}

// ---------------------------------------------------------------------------------------------
// ELF

const SHT_RELA: u32 = 4;
const SHF_COMPRESSED: u64 = 0x800;

#[derive(Clone, Debug)]
pub struct Section {
    pub index: usize,
    pub align: usize,
    pub header_offset: usize,
    pub name: String,
    pub kind: u32,
    pub flags: u64,
    pub offset: usize,
    pub size: usize,
    pub info: u32,
}

pub struct Elf<'a> {
    pub data: &'a [u8],
    pub sections: Vec<Section>,
}

impl<'a> Elf<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        if data.len() < 64 || &data[..4] != b"\x7fELF" {
            bail!("not an ELF file");
        }
        if data[4] != 2 || data[5] != 1 {
            bail!("only 64-bit little-endian ELF is supported");
        }
        let mut r = Reader::new(data, 0x28);
        let shoff = r.u64()? as usize;
        r.pos = 0x3a;
        let shentsize = r.u16()? as usize;
        let shnum = r.u16()? as usize;
        let shstrndx = r.u16()? as usize;
        if shentsize != 64 || shnum == 0 {
            bail!("unexpected section header table");
        }
        let mut raw = Vec::with_capacity(shnum);
        for i in 0..shnum {
            let header_offset = shoff + i * 64;
            let mut r = Reader::new(data, header_offset);
            let name = r.u32()?;
            let kind = r.u32()?;
            let flags = r.u64()?;
            let _addr = r.u64()?;
            let offset = r.u64()? as usize;
            let size = r.u64()? as usize;
            let _link = r.u32()?;
            let info = r.u32()?;
            let align = r.u64()? as usize;
            raw.push((header_offset, name, kind, flags, offset, size, info, align));
        }
        let (_, _, _, _, stroff, strsize, _, _) = raw[shstrndx];
        let strtab = &data[stroff..stroff + strsize];
        let sections = raw
            .into_iter()
            .enumerate()
            .map(|(index, (header_offset, name, kind, flags, offset, size, info, align))| {
                let name = Reader::new(strtab, name as usize).cstr().unwrap_or(b"");
                Section {
                    index,
                    align,
                    header_offset,
                    name: String::from_utf8_lossy(name).into_owned(),
                    kind,
                    flags,
                    offset,
                    size,
                    info,
                }
            })
            .collect();
        Ok(Elf { data, sections })
    }

    pub fn index(&self, name: &str) -> Option<usize> {
        self.sections.iter().position(|s| s.name == name)
    }

    pub fn contents(&self, index: usize) -> &'a [u8] {
        let s = &self.sections[index];
        &self.data[s.offset..s.offset + s.size]
    }

    /// The `SHT_RELA` section that applies to section `index`.
    pub fn rela_for(&self, index: usize) -> Option<usize> {
        self.sections.iter().position(|s| s.kind == SHT_RELA && s.info as usize == index)
    }

    /// `(st_shndx, st_value)` of each symbol of `.symtab`.
    pub fn symbols(&self) -> Result<Vec<(u16, u64)>> {
        let Some(symtab) = self.index(".symtab") else { bail!("no .symtab") };
        let data = self.contents(symtab);
        let mut out = Vec::with_capacity(data.len() / 24);
        let mut r = Reader::new(data, 0);
        while r.pos < data.len() {
            r.u32()?;
            r.u8()?;
            r.u8()?;
            let shndx = r.u16()?;
            let value = r.u64()?;
            r.u64()?;
            out.push((shndx, value));
        }
        Ok(out)
    }

    /// `(r_offset, r_info, r_addend)` of a relocation section.
    pub fn relocations(&self, rela: usize) -> Result<Vec<(u64, u64, i64)>> {
        let data = self.contents(rela);
        let mut r = Reader::new(data, 0);
        let mut out = Vec::with_capacity(data.len() / 24);
        while r.pos < data.len() {
            out.push((r.u64()?, r.u64()?, r.u64()? as i64));
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------------
// Line program

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    /// Index of the `DW_LNE_set_address` this row's address is relative to.
    pub base: usize,
    pub offset: u64,
    pub file: u64,
    pub line: i64,
    pub column: u64,
    pub is_stmt: bool,
    pub basic_block: bool,
    pub end_sequence: bool,
    pub prologue_end: bool,
    pub epilogue_begin: bool,
    pub isa: u64,
    pub discriminator: u64,
}

pub struct LineProgram {
    pub version: u16,
    /// Offset of the program (after the header) in the section.
    pub program_start: usize,
    /// End of the unit in the section.
    pub unit_end: usize,
    pub min_inst_length: u8,
    pub default_is_stmt: bool,
    pub line_base: i8,
    pub line_range: u8,
    pub opcode_base: u8,
    /// `(directory, name)` of each file register value.
    pub files: HashMap<u64, (Vec<u8>, Vec<u8>)>,
    /// Section offset of the MD5 of each file register value that has one.
    pub md5s: HashMap<u64, usize>,
    /// Section offset of the operand of each `DW_LNE_set_address`, and the operand.
    pub bases: Vec<(usize, u64)>,
    pub rows: Vec<Row>,
}

const DW_LNS_COPY: u8 = 1;
const DW_LNS_ADVANCE_PC: u8 = 2;
const DW_LNS_ADVANCE_LINE: u8 = 3;
const DW_LNS_SET_FILE: u8 = 4;
const DW_LNS_SET_COLUMN: u8 = 5;
const DW_LNS_NEGATE_STMT: u8 = 6;
const DW_LNS_SET_BASIC_BLOCK: u8 = 7;
const DW_LNS_CONST_ADD_PC: u8 = 8;
const DW_LNS_FIXED_ADVANCE_PC: u8 = 9;
const DW_LNS_SET_PROLOGUE_END: u8 = 10;
const DW_LNS_SET_EPILOGUE_BEGIN: u8 = 11;
const DW_LNS_SET_ISA: u8 = 12;
const DW_LNE_END_SEQUENCE: u8 = 1;
const DW_LNE_SET_ADDRESS: u8 = 2;
const DW_LNE_SET_DISCRIMINATOR: u8 = 4;

/// Reads a string attribute of a line table header; `DW_FORM_line_strp` and `DW_FORM_strp`
/// are resolved through the relocations of `.debug_line`.
fn header_string(
    r: &mut Reader<'_>,
    form: u64,
    relocs: &HashMap<u64, i64>,
    line_str: &[u8],
    str_: &[u8],
) -> Result<Vec<u8>> {
    match form {
        0x08 => Ok(r.cstr()?.to_vec()),
        0x1f | 0x0e => {
            let at = r.pos as u64;
            let raw = r.u32()? as i64;
            let offset = relocs.get(&at).copied().unwrap_or(raw) as usize;
            let table = if form == 0x1f { line_str } else { str_ };
            Ok(Reader::new(table, offset).cstr()?.to_vec())
        }
        _ => bail!("unsupported string form {form:#x} in line table header"),
    }
}

fn skip_form(r: &mut Reader<'_>, form: u64, addr_size: usize) -> Result<()> {
    match form {
        0x01 => drop(r.bytes(addr_size)?),
        0x03 => {
            let n = r.u16()? as usize;
            r.bytes(n)?;
        }
        0x04 => {
            let n = r.u32()? as usize;
            r.bytes(n)?;
        }
        0x05 | 0x12 | 0x26 | 0x2a => drop(r.bytes(2)?),
        0x06 | 0x0e | 0x10 | 0x13 | 0x17 | 0x1c | 0x1d | 0x1f | 0x28 | 0x2c => drop(r.bytes(4)?),
        0x07 | 0x14 | 0x20 | 0x24 => drop(r.bytes(8)?),
        0x08 => drop(r.cstr()?),
        0x09 | 0x18 => {
            let n = r.uleb()? as usize;
            r.bytes(n)?;
        }
        0x0a => {
            let n = r.u8()? as usize;
            r.bytes(n)?;
        }
        0x0b | 0x0c | 0x11 | 0x25 | 0x29 => drop(r.bytes(1)?),
        0x0d => drop(r.sleb()?),
        0x0f | 0x15 | 0x1a | 0x1b | 0x22 | 0x23 => drop(r.uleb()?),
        0x16 => {
            let form = r.uleb()?;
            skip_form(r, form, addr_size)?;
        }
        0x19 | 0x21 => {}
        0x1e => drop(r.bytes(16)?),
        0x27 | 0x2b => drop(r.bytes(3)?),
        _ => bail!("unknown form {form:#x}"),
    }
    Ok(())
}

impl LineProgram {
    pub fn parse(
        section: &[u8],
        relocs: &HashMap<u64, i64>,
        line_str: &[u8],
        str_: &[u8],
    ) -> Result<Self> {
        let mut r = Reader::new(section, 0);
        let unit_length = r.u32()? as usize;
        if unit_length >= 0xffff_fff0 {
            bail!("64-bit DWARF is not supported");
        }
        let unit_end = 4 + unit_length;
        if unit_end != section.len() {
            bail!("expected exactly one line table unit");
        }
        let version = r.u16()?;
        if !(4..=5).contains(&version) {
            bail!("line table version {version} is not supported");
        }
        if version >= 5 {
            let address_size = r.u8()?;
            let _seg = r.u8()?;
            if address_size != 8 {
                bail!("address size {address_size}");
            }
        }
        let header_length = r.u32()? as usize;
        let program_start = r.pos + header_length;
        let min_inst_length = r.u8()?;
        let max_ops = r.u8()?;
        if max_ops != 1 {
            bail!("VLIW line tables are not supported");
        }
        let default_is_stmt = r.u8()? != 0;
        let line_base = r.u8()? as i8;
        let line_range = r.u8()?;
        let opcode_base = r.u8()?;
        let mut std_lengths = vec![0u8; opcode_base as usize];
        for i in 1..opcode_base as usize {
            std_lengths[i] = r.u8()?;
        }
        let mut files = HashMap::new();
        let mut md5s = HashMap::new();
        if version == 4 {
            let mut dirs = vec![Vec::new()];
            loop {
                let d = r.cstr()?;
                if d.is_empty() {
                    break;
                }
                dirs.push(d.to_vec());
            }
            let mut index = 1;
            loop {
                let name = r.cstr()?;
                if name.is_empty() {
                    break;
                }
                let dir = r.uleb()? as usize;
                r.uleb()?;
                r.uleb()?;
                files.insert(index, (dirs.get(dir).cloned().unwrap_or_default(), name.to_vec()));
                index += 1;
            }
        } else {
            let read_formats = |r: &mut Reader<'_>| -> Result<Vec<(u64, u64)>> {
                let n = r.u8()?;
                (0..n).map(|_| Ok((r.uleb()?, r.uleb()?))).collect()
            };
            let dir_formats = read_formats(&mut r)?;
            let ndirs = r.uleb()?;
            let mut dirs = Vec::new();
            for _ in 0..ndirs {
                let mut path = Vec::new();
                for &(kind, form) in &dir_formats {
                    if kind == 1 {
                        path = header_string(&mut r, form, relocs, line_str, str_)?;
                    } else {
                        skip_form(&mut r, form, 8)?;
                    }
                }
                dirs.push(path);
            }
            let file_formats = read_formats(&mut r)?;
            let nfiles = r.uleb()?;
            for index in 0..nfiles {
                let (mut name, mut dir) = (Vec::new(), 0usize);
                for &(kind, form) in &file_formats {
                    match kind {
                        5 if form == 0x1e => {
                            md5s.insert(index, r.pos);
                            r.bytes(16)?;
                        }
                        1 => name = header_string(&mut r, form, relocs, line_str, str_)?,
                        2 => {
                            dir = match form {
                                0x0b => r.u8()? as usize,
                                0x05 => r.u16()? as usize,
                                0x0f => r.uleb()? as usize,
                                _ => bail!("directory index form {form:#x}"),
                            }
                        }
                        _ => skip_form(&mut r, form, 8)?,
                    }
                }
                files.insert(index, (dirs.get(dir).cloned().unwrap_or_default(), name));
            }
        }
        if r.pos != program_start {
            bail!("line table header length mismatch");
        }

        let mut program = LineProgram {
            version,
            program_start,
            unit_end,
            min_inst_length,
            default_is_stmt,
            line_base,
            line_range,
            opcode_base,
            files,
            md5s,
            bases: Vec::new(),
            rows: Vec::new(),
        };
        program.decode(section, &std_lengths)?;
        Ok(program)
    }

    fn initial_row(&self) -> Row {
        Row {
            base: usize::MAX,
            offset: 0,
            file: 1,
            line: 1,
            column: 0,
            is_stmt: self.default_is_stmt,
            basic_block: false,
            end_sequence: false,
            prologue_end: false,
            epilogue_begin: false,
            isa: 0,
            discriminator: 0,
        }
    }

    fn decode(&mut self, section: &[u8], std_lengths: &[u8]) -> Result<()> {
        let mut r = Reader::new(section, self.program_start);
        let mut state = self.initial_row();
        let min = u64::from(self.min_inst_length);
        let special_addr = |op: u8| u64::from((op - self.opcode_base) / self.line_range) * min;
        while r.pos < self.unit_end {
            let op = r.u8()?;
            let mut emit = false;
            if op >= self.opcode_base {
                let adjusted = op - self.opcode_base;
                state.offset += special_addr(op);
                state.line += i64::from(self.line_base) + i64::from(adjusted % self.line_range);
                emit = true;
            } else {
                match op {
                    0 => {
                        let len = r.uleb()? as usize;
                        let start = r.pos;
                        let sub = r.u8()?;
                        match sub {
                            DW_LNE_END_SEQUENCE => {
                                state.end_sequence = true;
                                emit = true;
                            }
                            DW_LNE_SET_ADDRESS => {
                                if len != 9 {
                                    bail!("set_address with length {len}");
                                }
                                let at = r.pos;
                                let value = r.u64()?;
                                self.bases.push((at, value));
                                state.base = self.bases.len() - 1;
                                state.offset = 0;
                            }
                            DW_LNE_SET_DISCRIMINATOR => state.discriminator = r.uleb()?,
                            _ => bail!("unknown extended opcode {sub}"),
                        }
                        if r.pos != start + len {
                            bail!("extended opcode {sub} length mismatch");
                        }
                    }
                    DW_LNS_COPY => emit = true,
                    DW_LNS_ADVANCE_PC => state.offset += r.uleb()? * min,
                    DW_LNS_ADVANCE_LINE => state.line += r.sleb()?,
                    DW_LNS_SET_FILE => state.file = r.uleb()?,
                    DW_LNS_SET_COLUMN => state.column = r.uleb()?,
                    DW_LNS_NEGATE_STMT => state.is_stmt = !state.is_stmt,
                    DW_LNS_SET_BASIC_BLOCK => state.basic_block = true,
                    DW_LNS_CONST_ADD_PC => state.offset += special_addr(255),
                    DW_LNS_FIXED_ADVANCE_PC => bail!("DW_LNS_fixed_advance_pc is not supported"),
                    DW_LNS_SET_PROLOGUE_END => state.prologue_end = true,
                    DW_LNS_SET_EPILOGUE_BEGIN => state.epilogue_begin = true,
                    DW_LNS_SET_ISA => state.isa = r.uleb()?,
                    _ => {
                        for _ in 0..std_lengths[op as usize] {
                            r.uleb()?;
                        }
                    }
                }
            }
            if emit {
                if state.base == usize::MAX {
                    bail!("row before DW_LNE_set_address");
                }
                self.rows.push(state);
                if state.end_sequence {
                    state = self.initial_row();
                } else {
                    state.basic_block = false;
                    state.prologue_end = false;
                    state.epilogue_begin = false;
                    state.discriminator = 0;
                }
            }
        }
        if r.pos != self.unit_end {
            bail!("line program overruns its unit");
        }
        Ok(())
    }

    /// Encodes the rows like `MCDwarfLineTable::emitOne`. Returns the program bytes and the
    /// position of the `DW_LNE_set_address` operand of each base in them.
    pub fn encode(&self) -> Result<(Vec<u8>, Vec<usize>)> {
        let mut out = Vec::new();
        let mut base_pos = vec![usize::MAX; self.bases.len()];
        let initial = self.initial_row();
        let mut last = initial;
        let mut at_start = true;
        for row in &self.rows {
            if row.end_sequence {
                if at_start || row.base != last.base {
                    bail!("empty sequence or address base change at the end of a sequence");
                }
                self.encode_advance(&mut out, i64::MAX, row.offset - last.offset);
                last = initial;
                at_start = true;
                continue;
            }
            if row.file != last.file {
                out.push(DW_LNS_SET_FILE);
                put_uleb(&mut out, row.file);
            }
            if row.column != last.column {
                out.push(DW_LNS_SET_COLUMN);
                put_uleb(&mut out, row.column);
            }
            if row.discriminator != 0 && self.version >= 4 {
                out.push(0);
                put_uleb(&mut out, 1 + uleb_len(row.discriminator) as u64);
                out.push(DW_LNE_SET_DISCRIMINATOR);
                put_uleb(&mut out, row.discriminator);
            }
            if row.isa != last.isa {
                out.push(DW_LNS_SET_ISA);
                put_uleb(&mut out, row.isa);
            }
            if row.is_stmt != last.is_stmt {
                out.push(DW_LNS_NEGATE_STMT);
            }
            if row.basic_block {
                out.push(DW_LNS_SET_BASIC_BLOCK);
            }
            if row.prologue_end {
                out.push(DW_LNS_SET_PROLOGUE_END);
            }
            if row.epilogue_begin {
                out.push(DW_LNS_SET_EPILOGUE_BEGIN);
            }
            let line_delta = row.line - last.line;
            if at_start || row.base != last.base {
                out.extend_from_slice(&[0, 9, DW_LNE_SET_ADDRESS]);
                if base_pos[row.base] != usize::MAX {
                    bail!("address base used by two sequences");
                }
                base_pos[row.base] = out.len();
                out.extend_from_slice(&self.bases[row.base].1.to_le_bytes());
                self.encode_advance(&mut out, line_delta, row.offset);
            } else {
                self.encode_advance(&mut out, line_delta, row.offset - last.offset);
            }
            last = *row;
            at_start = false;
        }
        if !at_start {
            bail!("line program does not end with DW_LNE_end_sequence");
        }
        if base_pos.contains(&usize::MAX) {
            bail!("unused DW_LNE_set_address");
        }
        Ok((out, base_pos))
    }

    /// `MCDwarfLineAddr::Encode`.
    fn encode_advance(&self, out: &mut Vec<u8>, mut line_delta: i64, addr_delta: u64) {
        let min = u64::from(self.min_inst_length);
        let addr_delta = addr_delta / min;
        let line_range = i64::from(self.line_range);
        let opcode_base = i64::from(self.opcode_base);
        let max_special_addr = ((255 - opcode_base) / line_range) as u64;
        if line_delta == i64::MAX {
            if addr_delta == max_special_addr {
                out.push(DW_LNS_CONST_ADD_PC);
            } else if addr_delta != 0 {
                out.push(DW_LNS_ADVANCE_PC);
                put_uleb(out, addr_delta);
            }
            out.extend_from_slice(&[0, 1, DW_LNE_END_SEQUENCE]);
            return;
        }
        let mut temp = line_delta - i64::from(self.line_base);
        let mut need_copy = false;
        if temp < 0 || temp >= line_range || temp + opcode_base > 255 {
            out.push(DW_LNS_ADVANCE_LINE);
            put_sleb(out, line_delta);
            line_delta = 0;
            temp = -i64::from(self.line_base);
            need_copy = true;
        }
        if line_delta == 0 && addr_delta == 0 {
            out.push(DW_LNS_COPY);
            return;
        }
        temp += opcode_base;
        if addr_delta < 256 + max_special_addr {
            let opcode = temp + addr_delta as i64 * line_range;
            if opcode <= 255 {
                out.push(opcode as u8);
                return;
            }
            let opcode = temp + (addr_delta as i64 - max_special_addr as i64) * line_range;
            if opcode <= 255 {
                out.push(DW_LNS_CONST_ADD_PC);
                out.push(opcode as u8);
                return;
            }
        }
        out.push(DW_LNS_ADVANCE_PC);
        put_uleb(out, addr_delta);
        if need_copy {
            out.push(DW_LNS_COPY);
        } else {
            out.push(temp as u8);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Mapping old lines to new lines

struct FileMap<'a> {
    /// Shifts per file register value of the line table.
    by_file: HashMap<u64, &'a [Shift]>,
}

/// The file of `files` that a line table file entry or location file name names.
fn find_file<'a>(files: &'a [FileShifts], path: &[u8]) -> Option<&'a FileShifts> {
    files.iter().find(|f| f.paths.iter().any(|p| p == path))
}

impl<'a> FileMap<'a> {
    fn new(program: &LineProgram, files: &'a [FileShifts]) -> Self {
        let mut by_file = HashMap::new();
        for (&index, (dir, name)) in &program.files {
            if let Some(f) = find_file(files, &join_path(dir, name)) {
                by_file.insert(index, &f.shifts[..]);
            }
        }
        FileMap { by_file }
    }

    /// The new line of `line` in file register value `file`.
    fn map(&self, file: u64, line: i64) -> Result<i64> {
        let Some(shifts) = self.by_file.get(&file) else { return Ok(line) };
        if line <= 0 {
            return Ok(line);
        }
        let line_u = line as u32;
        let mut best: Option<&Shift> = None;
        let mut ambiguous = false;
        for s in shifts.iter() {
            if s.lo <= line_u && line_u <= s.hi {
                match best {
                    None => best = Some(s),
                    Some(b) => {
                        let (bs, ss) = (b.hi - b.lo, s.hi - s.lo);
                        if ss < bs {
                            best = Some(s);
                            ambiguous = false;
                        } else if ss == bs && s.delta != b.delta {
                            ambiguous = true;
                        }
                    }
                }
            }
        }
        // Overlapping ranges of the same size and partially overlapping ranges, which share
        // a line, must agree.
        if let Some(b) = best {
            for s in shifts.iter() {
                if s.lo <= line_u
                    && line_u <= s.hi
                    && s.delta != b.delta
                    && !(b.lo >= s.lo && b.hi <= s.hi)
                {
                    ambiguous = true;
                }
            }
        }
        match best {
            _ if ambiguous => bail!("line {line} of file {file} is in two moved definitions"),
            Some(s) => Ok(line + s.delta),
            None => bail!("line {line} of file {file} is in no known definition"),
        }
    }
}

/// The path of a line table file entry.
pub fn join_path(dir: &[u8], name: &[u8]) -> Vec<u8> {
    if dir.is_empty() || name.starts_with(b"/") {
        return name.to_vec();
    }
    let mut p = dir.to_vec();
    if !p.ends_with(b"/") {
        p.push(b'/');
    }
    p.extend_from_slice(name);
    p
}

// ---------------------------------------------------------------------------------------------
// .debug_info

const DW_AT_DECL_COLUMN: u64 = 0x39;
const DW_AT_DECL_FILE: u64 = 0x3a;
const DW_AT_DECL_LINE: u64 = 0x3b;
const DW_AT_CALL_COLUMN: u64 = 0x57;
const DW_AT_CALL_FILE: u64 = 0x58;
const DW_AT_CALL_LINE: u64 = 0x59;

struct Abbrev {
    has_children: bool,
    attrs: Vec<(u64, u64, i64)>,
}

fn parse_abbrevs(data: &[u8], offset: usize) -> Result<HashMap<u64, Abbrev>> {
    let mut r = Reader::new(data, offset);
    let mut out = HashMap::new();
    loop {
        let code = r.uleb()?;
        if code == 0 {
            return Ok(out);
        }
        let _tag = r.uleb()?;
        let has_children = r.u8()? != 0;
        let mut attrs = Vec::new();
        loop {
            let name = r.uleb()?;
            let form = r.uleb()?;
            if name == 0 && form == 0 {
                break;
            }
            let implicit = if form == 0x21 { r.sleb()? } else { 0 };
            attrs.push((name, form, implicit));
        }
        out.insert(code, Abbrev { has_children, attrs });
    }
}

fn read_const(r: &mut Reader<'_>, form: u64, implicit: i64) -> Result<Option<i64>> {
    Ok(Some(match form {
        0x0b => i64::from(r.u8()?),
        0x05 => i64::from(r.u16()?),
        0x06 => i64::from(r.u32()?),
        0x07 => r.u64()? as i64,
        0x0f => r.uleb()? as i64,
        0x0d => r.sleb()?,
        0x21 => implicit,
        _ => return Ok(None),
    }))
}

/// Writes `value` into an attribute of `form` at `at`, which must keep its size.
fn write_const(out: &mut [u8], at: usize, form: u64, old: i64, value: i64) -> Result<()> {
    let fits = |bits: u32| value >= 0 && (value as u64) < (1u64 << bits);
    match form {
        0x0b if fits(8) => out[at] = value as u8,
        0x05 if fits(16) => out[at..at + 2].copy_from_slice(&(value as u16).to_le_bytes()),
        0x06 if fits(32) => out[at..at + 4].copy_from_slice(&(value as u32).to_le_bytes()),
        0x07 => out[at..at + 8].copy_from_slice(&value.to_le_bytes()),
        0x0f if value >= 0 && uleb_len(value as u64) == uleb_len(old as u64) => {
            let mut v = Vec::new();
            put_uleb(&mut v, value as u64);
            out[at..at + v.len()].copy_from_slice(&v);
        }
        _ => bail!("line {value} does not fit the attribute form {form:#x}"),
    }
    Ok(())
}

/// Patches `DW_AT_decl_line` and `DW_AT_call_line` in `info` (the `.debug_info` contents).
fn patch_info(
    info: &mut [u8],
    abbrev_data: &[u8],
    abbrev_offset: impl Fn(usize) -> usize,
    map: &FileMap<'_>,
    stats: &mut Stats,
) -> Result<()> {
    let data = info.to_vec();
    let mut unit_start = 0;
    while unit_start < data.len() {
        let mut r = Reader::new(&data, unit_start);
        let unit_length = r.u32()? as usize;
        if unit_length >= 0xffff_fff0 {
            bail!("64-bit DWARF is not supported");
        }
        let unit_end = unit_start + 4 + unit_length;
        let version = r.u16()?;
        let (abbrev_at, addr_size);
        match version {
            2..=4 => {
                abbrev_at = r.pos;
                r.u32()?;
                addr_size = r.u8()? as usize;
            }
            5 => {
                let unit_type = r.u8()?;
                addr_size = r.u8()? as usize;
                abbrev_at = r.pos;
                r.u32()?;
                match unit_type {
                    1 | 3 => {}
                    2 | 6 => {
                        r.u64()?;
                        r.u32()?;
                    }
                    4 | 5 => {
                        r.u64()?;
                    }
                    _ => bail!("unknown unit type {unit_type}"),
                }
            }
            _ => bail!("unit version {version}"),
        }
        let abbrevs = parse_abbrevs(abbrev_data, abbrev_offset(abbrev_at))?;
        while r.pos < unit_end {
            let code = r.uleb()?;
            if code == 0 {
                continue;
            }
            let Some(abbrev) = abbrevs.get(&code) else { bail!("unknown abbreviation {code}") };
            let _ = abbrev.has_children;
            let (mut file, mut call_file) = (None, None);
            let mut lines = Vec::new();
            for &(name, form, implicit) in &abbrev.attrs {
                let at = r.pos;
                match name {
                    DW_AT_DECL_FILE | DW_AT_CALL_FILE => {
                        let v = read_const(&mut r, form, implicit)?;
                        if name == DW_AT_DECL_FILE {
                            file = v;
                        } else {
                            call_file = v;
                        }
                        continue;
                    }
                    DW_AT_DECL_LINE | DW_AT_CALL_LINE => {
                        let v = read_const(&mut r, form, implicit)?;
                        let Some(v) = v else { bail!("line attribute form {form:#x}") };
                        lines.push((name == DW_AT_CALL_LINE, at, form, v));
                        continue;
                    }
                    DW_AT_DECL_COLUMN | DW_AT_CALL_COLUMN => {}
                    _ => {}
                }
                skip_form(&mut r, form, addr_size)?;
            }
            for (is_call, at, form, line) in lines {
                let f = if is_call { call_file } else { file };
                let Some(f) = f else { bail!("line attribute without a file attribute") };
                let new = map.map(f as u64, line)?;
                if new != line {
                    if form == 0x21 {
                        bail!("line attribute with DW_FORM_implicit_const");
                    }
                    write_const(info, at, form, line, new)?;
                    stats.attrs_moved += 1;
                }
            }
        }
        unit_start = unit_end;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------

fn reloc_map(elf: &Elf<'_>, index: usize) -> Result<HashMap<u64, i64>> {
    Ok(match elf.rela_for(index) {
        Some(rela) => elf.relocations(rela)?.into_iter().map(|(o, _, a)| (o, a)).collect(),
        None => HashMap::new(),
    })
}

fn section_or_empty<'a>(elf: &Elf<'a>, name: &str) -> &'a [u8] {
    elf.index(name).map(|i| elf.contents(i)).unwrap_or(&[])
}

/// Decodes the line program of an object.
pub fn line_program(data: &[u8]) -> Result<LineProgram> {
    let elf = Elf::parse(data)?;
    let Some(line) = elf.index(".debug_line") else { bail!("no .debug_line") };
    let relocs = reloc_map(&elf, line)?;
    LineProgram::parse(
        elf.contents(line),
        &relocs,
        section_or_empty(&elf, ".debug_line_str"),
        section_or_empty(&elf, ".debug_str"),
    )
}

/// Patches the line of each `core::panic::Location` constant: a 24-byte data section whose name
/// `is_location` accepts, `{ file: &str, line: u32, col: u32 }`.
fn patch_locations(
    elf: &Elf<'_>,
    out: &mut [u8],
    files: &[FileShifts],
    is_location: &dyn Fn(&str) -> bool,
    stats: &mut Stats,
) -> Result<()> {
    let mut symbols = None;
    for (index, section) in elf.sections.iter().enumerate() {
        if section.kind == SHT_RELA || !is_location(&section.name) {
            continue;
        }
        if section.size != 24 {
            bail!("location constant {} has {} bytes", section.name, section.size);
        }
        stats.locations += 1;
        let Some(rela) = elf.rela_for(index) else { bail!("location without relocation") };
        let relocs = elf.relocations(rela)?;
        let [(0, info, addend)] = relocs[..] else { bail!("unexpected location relocations") };
        let symbols = match &symbols {
            Some(s) => s,
            None => symbols.insert(elf.symbols()?),
        };
        let Some(&(shndx, value)) = symbols.get((info >> 32) as usize) else {
            bail!("bad symbol index")
        };
        let data = elf.contents(index);
        let len = u64::from_le_bytes(data[8..16].try_into().unwrap()) as usize;
        let line = u32::from_le_bytes(data[16..20].try_into().unwrap());
        let Some(target) = elf.sections.get(shndx as usize) else { bail!("bad section index") };
        let start = (value as i64 + addend) as usize;
        if start + len > target.size {
            bail!("location file name out of bounds");
        }
        let name = &elf.contents(shndx as usize)[start..start + len];
        let Some(f) = find_file(files, name) else { continue };
        let map = FileMap { by_file: HashMap::from([(0, &f.shifts[..])]) };
        let new = map.map(0, i64::from(line))?;
        if new != i64::from(line) {
            let Ok(new) = u32::try_from(new) else { bail!("line {line} would move to {new}") };
            let at = section.offset + 16;
            out[at..at + 4].copy_from_slice(&new.to_le_bytes());
            stats.locations_moved += 1;
        }
    }
    Ok(())
}

/// Returns a copy of the object with the lines of `files` moved.
pub fn patch_object(
    data: &[u8],
    files: &[FileShifts],
    is_location: &dyn Fn(&str) -> bool,
) -> Result<(Vec<u8>, Stats)> {
    let elf = Elf::parse(data)?;
    let mut stats = Stats::default();
    let mut out = data.to_vec();
    patch_locations(&elf, &mut out, files, is_location, &mut stats)?;
    let (Some(line_index), Some(info_index), Some(abbrev_index)) =
        (elf.index(".debug_line"), elf.index(".debug_info"), elf.index(".debug_abbrev"))
    else {
        if elf.sections.iter().any(|s| s.name.starts_with(".debug_")) {
            bail!("incomplete debug info");
        }
        return Ok((out, stats));
    };
    for &i in &[line_index, info_index, abbrev_index] {
        if elf.sections[i].flags & SHF_COMPRESSED != 0 {
            bail!("compressed debug sections are not supported");
        }
    }
    let line_relocs = reloc_map(&elf, line_index)?;
    let mut program = LineProgram::parse(
        elf.contents(line_index),
        &line_relocs,
        section_or_empty(&elf, ".debug_line_str"),
        section_or_empty(&elf, ".debug_str"),
    )?;
    let map = FileMap::new(&program, files);

    // Check that the encoder reproduces the original, so that rows are not reordered or lost.
    let old_section = elf.contents(line_index);
    let (old_program, old_base_pos) = program.encode()?;
    if old_program[..] != old_section[program.program_start..] {
        bail!("the line program is not encoded the way LLVM encodes it");
    }
    for (i, &(at, _)) in program.bases.iter().enumerate() {
        if at != program.program_start + old_base_pos[i] {
            bail!("DW_LNE_set_address moved in the round trip");
        }
    }

    stats.rows = program.rows.len();
    for row in &mut program.rows {
        if row.end_sequence {
            continue;
        }
        let new = map.map(row.file, row.line)?;
        if new != row.line {
            if new <= 0 {
                bail!("line {} would move to {new}", row.line);
            }
            row.line = new;
            stats.rows_moved += 1;
        }
    }

    // .debug_info
    let info = &elf.sections[info_index];
    let info_relocs = reloc_map(&elf, info_index)?;
    let mut info_bytes = elf.contents(info_index).to_vec();
    patch_info(
        &mut info_bytes,
        elf.contents(abbrev_index),
        |at| {
            info_relocs.get(&(at as u64)).copied().unwrap_or_else(|| {
                i64::from(u32::from_le_bytes(info_bytes_at(data, info.offset + at)))
            }) as usize
        },
        &map,
        &mut stats,
    )?;
    out[info.offset..info.offset + info.size].copy_from_slice(&info_bytes);

    // The header stays, except for the MD5 of changed files.
    let mut new_section = old_section[..program.program_start].to_vec();
    for (&index, (dir, name)) in &program.files {
        let Some(f) = find_file(files, &join_path(dir, name)) else { continue };
        if let Some(&at) = program.md5s.get(&index) {
            let Some(md5) = f.md5 else { bail!("no MD5 for a changed file") };
            new_section[at..at + 16].copy_from_slice(&md5);
        }
    }
    if stats.rows_moved == 0 {
        let line = &elf.sections[line_index];
        out[line.offset..line.offset + program.program_start].copy_from_slice(&new_section);
        return Ok((out, stats));
    }

    // The program is encoded again.
    let (new_program, new_base_pos) = program.encode()?;
    new_section.extend_from_slice(&new_program);
    let unit_length = (new_section.len() - 4) as u32;
    new_section[..4].copy_from_slice(&unit_length.to_le_bytes());

    let mut out = replace_section(&elf, out, line_index, &new_section)?;

    // Move the relocations of the DW_LNE_set_address operands.
    let moved: HashMap<u64, u64> = program
        .bases
        .iter()
        .enumerate()
        .map(|(i, &(at, _))| (at as u64, (program.program_start + new_base_pos[i]) as u64))
        .collect();
    if let Some(rela) = elf.rela_for(line_index) {
        let s = &elf.sections[rela];
        let base = section_offset(&out, s.header_offset_in(&out))?;
        for i in 0..s.size / 24 {
            let at = base + i * 24;
            let offset = u64::from_le_bytes(out[at..at + 8].try_into().unwrap());
            if offset >= program.program_start as u64 {
                let Some(&new) = moved.get(&offset) else {
                    bail!("relocation at {offset:#x} in the line program is not an address")
                };
                out[at..at + 8].copy_from_slice(&new.to_le_bytes());
            }
        }
    }
    Ok((out, stats))
}

const SHT_NOBITS: u32 = 8;

impl Section {
    /// The offset of this section's header in `out`, a copy of the object that
    /// `replace_section` may have moved the section header table in.
    fn header_offset_in(&self, out: &[u8]) -> (usize, usize) {
        (u64::from_le_bytes(out[0x28..0x30].try_into().unwrap()) as usize, self.index)
    }
}

fn section_offset(out: &[u8], (shoff, index): (usize, usize)) -> Result<usize> {
    let h = shoff + index * 64;
    Ok(u64::from_le_bytes(out[h + 0x18..h + 0x20].try_into().unwrap()) as usize)
}

/// Replaces the contents of section `index` and moves everything after it in the file, keeping
/// the alignment of each section and of the section header table, the way LLVM lays out an
/// object. The result is the same file that LLVM would write with the new contents.
fn replace_section(elf: &Elf<'_>, data: Vec<u8>, index: usize, contents: &[u8]) -> Result<Vec<u8>> {
    let shoff = u64::from_le_bytes(data[0x28..0x30].try_into().unwrap()) as usize;
    // (offset, size, alignment, section index or `None` for the section header table)
    let mut items: Vec<(usize, usize, usize, Option<usize>)> = elf
        .sections
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, s)| s.kind != SHT_NOBITS)
        .map(|(i, s)| (s.offset, s.size, s.align.max(1), Some(i)))
        .collect();
    items.push((shoff, elf.sections.len() * 64, 8, None));
    items.sort_by_key(|&(offset, size, _, i)| (offset, size, i));
    let first = items.iter().position(|&(_, _, _, i)| i == Some(index)).unwrap();
    let target = elf.sections[index].offset;
    let mut out = data[..target].to_vec();
    let mut new_offsets = Vec::new();
    let mut old_end = target;
    for &(offset, size, align, i) in &items[first..] {
        if i != Some(index) && offset != old_end.next_multiple_of(align) {
            bail!("unexpected object layout");
        }
        old_end = offset + size;
        out.resize(out.len().next_multiple_of(align), 0);
        new_offsets.push((i, out.len()));
        let bytes = if i == Some(index) { contents } else { &data[offset..offset + size] };
        out.extend_from_slice(bytes);
    }
    if old_end != data.len() {
        bail!("unexpected data at the end of the object");
    }
    let new_shoff = new_offsets.iter().find(|(i, _)| i.is_none()).map_or(shoff, |&(_, o)| o);
    out[0x28..0x30].copy_from_slice(&(new_shoff as u64).to_le_bytes());
    for (i, offset) in new_offsets {
        let Some(i) = i else { continue };
        let h = new_shoff + i * 64;
        out[h + 0x18..h + 0x20].copy_from_slice(&(offset as u64).to_le_bytes());
        if i == index {
            out[h + 0x20..h + 0x28].copy_from_slice(&(contents.len() as u64).to_le_bytes());
        }
    }
    Ok(out)
}

fn info_bytes_at(data: &[u8], at: usize) -> [u8; 4] {
    data[at..at + 4].try_into().unwrap()
}
