use std::fmt;

use run_make_support::object::read::archive::ArchiveFile;
use run_make_support::object::{
    File, Object as _, ObjectSection as _, ObjectSymbol as _, RelocationTarget, SymbolKind,
    SymbolScope,
};
use run_make_support::regex::Regex;
use run_make_support::rustc_hash::FxHashMap;
use run_make_support::similar::TextDiff;
use run_make_support::{llvm_dis, rfs, tempfile};

use crate::model::{FxIndexMap, FxIndexSet};

pub(crate) struct Difference {
    aspects: FxIndexSet<Aspect>,
    pub(crate) details: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Aspect {
    Metadata,
    SetOfObjects,
    Code,
    Data,
    DebugInfo,
    Bitcode,
    SourceChecksums,
    ModuleHashes,
    Unwinding,
    OtherSections,
    SetOfFunctions,
    SetOfData,
    SetOfOtherSymbols,
    SymbolVisibility,
    Layout,
}

impl Difference {
    pub(crate) fn between(left: &[u8], right: &[u8]) -> Option<Difference> {
        if left == right {
            return None;
        }
        let mut difference = Difference { aspects: FxIndexSet::default(), details: String::new() };
        match (ArchiveFile::parse(left), ArchiveFile::parse(right)) {
            (Ok(left_archive), Ok(right_archive)) => {
                let left = members(&left_archive, left);
                let right = members(&right_archive, right);
                let [headers, other_headers] = [&left, &right].map(|members| {
                    members.values().map(|member| &member.header).collect::<Vec<_>>()
                });
                if headers != other_headers {
                    difference.note(
                        Aspect::Layout,
                        &format!("archive headers:\n{headers:#?}\nversus\n{other_headers:#?}"),
                    );
                }
                difference.compare_sets(&left, &right, |_| Aspect::SetOfObjects);
                for (name, left) in &left {
                    match right.get(name) {
                        Some(right) if left.data != right.data => {
                            difference.compare_member(name, left.data, right.data)
                        }
                        Some(_) | None => {}
                    }
                }
            }
            (Ok(_), Err(_)) | (Err(_), Ok(_)) | (Err(_), Err(_)) => {
                difference.compare_member("the file", left, right);
            }
        }
        if difference.aspects.is_empty() {
            difference.aspects.insert(Aspect::Layout);
        }
        difference.aspects.sort_unstable();
        Some(difference)
    }

    fn note(&mut self, aspect: Aspect, details: &str) {
        self.aspects.insert(aspect);
        self.details.push_str(details);
        self.details.push('\n');
    }

    fn compare_sets<T>(
        &mut self,
        left: &FxIndexMap<String, T>,
        right: &FxIndexMap<String, T>,
        aspect: impl Fn(&T) -> Aspect,
    ) {
        for (present, absent, side) in [(left, right, "left"), (right, left, "right")] {
            let mut only: Vec<(&String, &T)> =
                present.iter().filter(|(name, _)| !absent.contains_key(*name)).collect();
            only.sort_by_key(|(name, _)| *name);
            for (name, value) in only {
                self.note(aspect(value), &format!("only on the {side}: {name}"));
            }
        }
    }

    fn compare_member(&mut self, name: &str, left: &[u8], right: &[u8]) {
        const METADATA_HEADER: &[u8] = b"rust";
        if name == "lib.rmeta" || left.starts_with(METADATA_HEADER) {
            return self.note(Aspect::Metadata, &format!("metadata of {name}"));
        }
        let (Ok(left_file), Ok(right_file)) = (File::parse(left), File::parse(right)) else {
            return self.note(Aspect::Layout, &format!("bytes of {name}"));
        };
        let (left_sections, right_sections) = (sections(&left_file), sections(&right_file));
        let mut names: Vec<&String> = left_sections.keys().chain(right_sections.keys()).collect();
        names.sort_unstable();
        names.dedup();
        let empty = Section::default();
        let mut different = FxIndexSet::default();
        for section in names {
            let [ours, theirs] = [&left_sections, &right_sections]
                .map(|sections| sections.get(section).unwrap_or(&empty));
            if ours == theirs {
                continue;
            }
            different.insert(section.as_str());
            let mut details = format!("section {section} of {name}");
            let aspect = match section {
                section if section.contains("debug") => Aspect::DebugInfo,
                section if section.contains("bitcode") || section.contains("llvmbc") => {
                    let (aspect, diff) = compare_ir(&ours.contents, &theirs.contents);
                    details = format!("{details}\n{diff}");
                    aspect
                }
                section if section.contains("text") => Aspect::Code,
                section if section.contains("unwind") => Aspect::Unwinding,
                section if section.contains("eh_frame") => Aspect::Unwinding,
                section if section.contains("gcc_except") => Aspect::Unwinding,
                section if section.contains("data") => Aspect::Data,
                section if section.contains("const") => Aspect::Data,
                _ => Aspect::OtherSections,
            };
            for (index, (ours, theirs)) in
                ours.relocations.iter().zip(&theirs.relocations).enumerate()
            {
                if ours != theirs {
                    details = format!("{details}\nrelocation {index}: {ours} versus {theirs}");
                }
            }
            self.note(aspect, &details);
        }
        let [ours, theirs] = [&left_file, &right_file].map(|file| {
            let names = file.symbols().map(|symbol| symbol.name().unwrap().to_owned());
            names.filter(|name| without_module_hash(name) != name).collect::<FxIndexSet<String>>()
        });
        let renamed = ours != theirs;
        let resized = different.iter().any(|section| {
            let [ours, theirs] = [&left_sections, &right_sections]
                .map(|sections| sections.get(*section).map(|section| section.contents.len()));
            ours != theirs
        });
        if resized || renamed {
            let [ours, theirs] = [&left_file, &right_file].map(layout);
            if ours != theirs {
                let diff = TextDiff::from_lines(&ours, &theirs).unified_diff().to_string();
                self.note(Aspect::Layout, &format!("layout of {name}:\n{diff}"));
            } else if renamed {
                self.note(Aspect::ModuleHashes, &format!("module hashes in symbols of {name}"));
            }
        } else if remainder(left, &left_file, &different)
            != remainder(right, &right_file, &different)
        {
            self.note(Aspect::Layout, &format!("bytes of {name} outside of {different:?}"));
        }
        let (left, right) = (symbols(&left_file), symbols(&right_file));
        self.compare_sets(&left, &right, |(kind, _)| match kind {
            SymbolKind::Text => Aspect::SetOfFunctions,
            SymbolKind::Data | SymbolKind::Tls => Aspect::SetOfData,
            _ => Aspect::SetOfOtherSymbols,
        });
        for (symbol, left) in &left {
            match right.get(symbol) {
                Some(right) if left != right => self.note(
                    Aspect::SymbolVisibility,
                    &format!("symbol {symbol} of {name}: {left:?} versus {right:?}"),
                ),
                Some(_) | None => {}
            }
        }
    }
}

impl fmt::Display for Difference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, aspect) in self.aspects.iter().enumerate() {
            let separator = match index {
                0 => "",
                _ => ", ",
            };
            write!(f, "{separator}{aspect:?}")?;
        }
        Ok(())
    }
}

struct Member<'data> {
    header: String,
    data: &'data [u8],
}

fn members<'data>(
    archive: &ArchiveFile<'data>,
    data: &'data [u8],
) -> FxIndexMap<String, Member<'data>> {
    let mut members = FxIndexMap::default();
    for member in archive.members() {
        let member = member.unwrap();
        let name = String::from_utf8_lossy(member.name()).into_owned();
        let (date, mode) = (member.date(), member.mode());
        let header = format!("{name} {date:?} {:?} {:?} {mode:?}", member.uid(), member.gid());
        let member = Member { header, data: member.data(data).unwrap() };
        if let Some(_) = members.insert(name, member) {
            panic!("two members have the same name");
        }
    }
    members
}

#[derive(Default, PartialEq, Eq)]
struct Section {
    contents: Vec<u8>,
    relocations: Vec<String>,
}

fn sections(file: &File<'_>) -> FxHashMap<String, Section> {
    let mut sections = FxHashMap::<String, Section>::default();
    for section in file.sections() {
        let joined = sections.entry(section.name().unwrap().to_owned()).or_default();
        joined.contents.extend(section.data().unwrap());
        for (offset, relocation) in section.relocations() {
            let target = match relocation.target() {
                RelocationTarget::Symbol(index) => {
                    let symbol = file.symbol_by_index(index).unwrap();
                    let name = without_module_hash(symbol.name().unwrap());
                    let section = symbol.section_index();
                    let section =
                        section.map(|index| file.section_by_index(index).unwrap().name().unwrap());
                    format!("{name} in {section:?}")
                }
                RelocationTarget::Section(index) => {
                    format!("section {}", file.section_by_index(index).unwrap().name().unwrap())
                }
                target => format!("{target:?}"),
            };
            joined.relocations.push(format!(
                "{offset:#x} {:?} {target} + {}",
                relocation.flags(),
                relocation.addend()
            ));
        }
    }
    sections
}

fn layout(file: &File<'_>) -> String {
    let mut layout = format!("{:?} {:?}\n", file.kind(), file.flags());
    for section in file.sections() {
        let name = section.name().unwrap();
        let (kind, align) = (section.kind(), section.align());
        layout.push_str(&format!("section {name} {kind:?} {align} {:?}\n", section.flags()));
    }
    for symbol in file.symbols() {
        let section = symbol.section_index().map(|index| file.section_by_index(index).unwrap());
        let start = section.as_ref().map_or(0, |section| section.address());
        layout.push_str(&format!(
            "symbol {} {:?} {:?} {:?} {:#x} {:?}\n",
            without_module_hash(symbol.name().unwrap()),
            symbol.kind(),
            symbol.scope(),
            section.map(|section| section.name().unwrap().to_owned()),
            symbol.address().wrapping_sub(start),
            symbol.flags(),
        ));
    }
    layout
}

fn remainder(bytes: &[u8], file: &File<'_>, sections: &FxIndexSet<&str>) -> Vec<u8> {
    let mut ranges: Vec<(usize, usize)> = file
        .sections()
        .filter(|section| sections.contains(section.name().unwrap()))
        .filter_map(|section| section.file_range())
        .map(|(start, size)| (start as usize, (start + size) as usize))
        .collect();
    ranges.sort_unstable();
    let mut remainder = Vec::new();
    let mut position = 0;
    for (start, end) in ranges {
        remainder.extend(&bytes[position..start]);
        position = end;
    }
    remainder.extend(&bytes[position..]);
    remainder
}

fn compare_ir(left: &[u8], right: &[u8]) -> (Aspect, String) {
    let (left, right) = match (disassemble(left), disassemble(right)) {
        (Ok(left), Ok(right)) => (left, right),
        (Err(error), _) | (_, Err(error)) => return (Aspect::Bitcode, error),
    };
    if left == right {
        return (Aspect::Layout, String::from("the text of the IR is the same"));
    }
    let checksum = Regex::new(
        r#"(?m)^(![0-9]+ = (?:distinct )?!DIFile\(.*checksumkind: CSK_\w+, checksum: ")[0-9a-f]+"#,
    )
    .unwrap();
    let hash = Regex::new(r"(?m)^(\^[0-9]+ = module: \(path: .*, hash: \()[0-9, ]+").unwrap();
    let [left_text, right_text] =
        [&left, &right].map(|text| hash.replace_all(text, "${1}HASH").into_owned());
    let masked = |text: &str| checksum.replace_all(text, "${1}CHECKSUM").into_owned();
    let aspect = if left_text != right_text && masked(&left_text) == masked(&right_text) {
        Aspect::SourceChecksums
    } else {
        Aspect::Bitcode
    };
    let diff = TextDiff::from_lines(&left, &right).unified_diff().context_radius(0).to_string();
    (aspect, diff)
}

fn disassemble(bitcode: &[u8]) -> Result<String, String> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("module.bc");
    rfs::write(&path, bitcode);
    let output =
        llvm_dis().current_dir(dir.path()).input("module.bc").arg("-o").arg("-").run_unchecked();
    if output.status().success() {
        Ok(output.invalid_stdout_utf8())
    } else {
        Err(format!("llvm-dis failed:\n{}", output.invalid_stderr_utf8()))
    }
}

fn without_module_hash(symbol: &str) -> &str {
    symbol.split_once(".llvm.").map_or(symbol, |(name, _)| name)
}

fn symbols(file: &File<'_>) -> FxIndexMap<String, (SymbolKind, SymbolScope)> {
    file.symbols()
        .filter_map(|symbol| match symbol.name() {
            Ok(name) if name.starts_with('l') || name.is_empty() => None,
            Ok(name) => {
                Some((without_module_hash(name).to_owned(), (symbol.kind(), symbol.scope())))
            }
            Err(_) => None,
        })
        .collect()
}
