use std::sync::LazyLock;

use crate::model::Nesting;

pub(crate) static FEATURES: LazyLock<Vec<Feature>> = LazyLock::new(|| {
    let text = include_str!("features.txt");
    let text = text.strip_prefix("== ").expect("the file starts with a feature");
    text.split("\n== ").map(Feature::parse).collect()
});

pub(crate) struct Feature {
    pub(crate) name: &'static str,
    p: Vec<&'static str>,
    files: Vec<(&'static str, Vec<SourceFile>)>,
    a: Vec<&'static str>,
    b: Vec<&'static str>,
    pub(crate) expected: Vec<Expected>,
}

enum SourceFile {
    Absent,
    Present(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Expected {
    Prints(&'static str),
    ProviderRejected,
    ConsumerRejected,
    ConsumerRejectedInCodegen,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Needs {
    A,
    AnyLibrary,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct FeatureId(usize);

impl std::fmt::Debug for FeatureId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.feature().name)
    }
}

impl FeatureId {
    pub(crate) fn all() -> impl Iterator<Item = FeatureId> {
        (0..FEATURES.len()).map(FeatureId)
    }

    pub(crate) fn named(name: &str) -> Option<FeatureId> {
        FeatureId::all().find(|id| id.feature().name == name)
    }

    pub(crate) fn feature(self) -> &'static Feature {
        &FEATURES[self.0]
    }
}

impl Feature {
    fn parse(text: &'static str) -> Feature {
        let (name, sections) = text.split_once("\n-- ").expect("a feature has sections");
        let mut feature = Feature {
            name,
            p: Vec::new(),
            files: Vec::new(),
            a: Vec::new(),
            b: Vec::new(),
            expected: Vec::new(),
        };
        for section in sections.split("\n-- ") {
            let (kind, text) = section.split_once('\n').expect("a section has text");
            match kind {
                "p" => feature.p.push(text),
                "a" => feature.a.push(text),
                "b" => feature.b.push(text),
                "print" => feature.expected.push(match text.trim_end() {
                    "!a" => Expected::ProviderRejected,
                    "!b" => Expected::ConsumerRejected,
                    "!b in codegen" => Expected::ConsumerRejectedInCodegen,
                    printed => Expected::Prints(printed),
                }),
                other if let Some(file) = other.strip_prefix("file ") => {
                    let text = match text.trim_end() {
                        "(absent)" => SourceFile::Absent,
                        _ => SourceFile::Present(text),
                    };
                    match feature.files.iter_mut().find(|(name, _)| *name == file) {
                        Some((_, versions)) => versions.push(text),
                        None => feature.files.push((file, vec![text])),
                    }
                }
                other => panic!("unknown section `{other}` in `{name}`"),
            }
        }
        feature
    }

    pub(crate) fn files(&self, version: usize) -> impl Iterator<Item = (String, &'static str)> {
        self.files.iter().filter_map(move |(file, versions)| match at_version(versions, version) {
            Some(SourceFile::Present(text)) => Some((format!("{}/{file}", self.name), *text)),
            Some(SourceFile::Absent) | None => None,
        })
    }

    pub(crate) fn needs(&self) -> Needs {
        match (
            &self.p[..],
            &self.files[..],
            self.b.iter().find(|text| text.contains("a::") || text.contains("extern crate a ")),
        ) {
            ([], [], None) => Needs::AnyLibrary,
            (_, _, _) => Needs::A,
        }
    }

    pub(crate) fn render_macros(&self, version: usize) -> String {
        match at_version(&self.p, version) {
            Some(text) => format!("{text}\n\n"),
            None => String::new(),
        }
    }

    pub(crate) fn render_provider(&self, version: usize) -> String {
        let text = at_version(&self.a, version).expect("every feature has code");
        format!("pub mod {} {{\n{text}\n}}\n\n", self.name)
    }

    pub(crate) fn render_consumer(
        &self,
        version: usize,
        provider: &str,
        nesting: Nesting,
    ) -> String {
        let name = self.name;
        let text = at_version(&self.b, version).expect("every feature has code");
        let text = format!("#[allow(unused_imports)] use {provider}::{name} as m;\n{text}");
        match nesting {
            Nesting::Flat => format!("pub mod {name} {{\n{text}\n}}\n\n"),
            Nesting::Nested => format!(
                "pub mod {name} {{\npub mod nested {{\n{text}\n}}\npub use nested::probe;\n}}\n\n"
            ),
        }
    }
}

fn at_version<T>(versions: &[T], version: usize) -> Option<&T> {
    versions.get(version).or(versions.last())
}
