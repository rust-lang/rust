use std::sync::Arc;

use run_make_support::camino::Utf8Path;
use run_make_support::regex::{Captures, Regex};
use run_make_support::rustc_hash::FxHashMap;
use run_make_support::similar::TextDiff;
use run_make_support::{CompletedProcess, serde_json};

use crate::difference::Difference;
use crate::ledger::{Witness, without_numbers};
use crate::model::{Crate, FxIndexMap, FxIndexSet};

pub(crate) const ASSERTION_ATTRIBUTE: &str = "rustc_expected_metadata_state";
pub(crate) const ASSERTION_FAILURES: [&str; 5] = [
    "there is no previous session to compare with",
    "attribute requires `-C incremental` to be checked",
    "expected the previous session to be loaded, but it was discarded",
    "expected the previous session to be discarded, but it was loaded",
    "this session did not encode metadata",
];
pub(crate) const CORRUPT_CACHE: &str = "corrupt incremental compilation artifact";

#[derive(Debug)]
pub(crate) enum Build {
    Built { diagnostics: Diagnostics, units: Vec<Unit> },
    Rejected { diagnostics: Diagnostics },
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Unit {
    pub(crate) name: String,
    pub(crate) items: Vec<String>,
    pub(crate) reuse: UnitReuse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnitReuse {
    Reused,
    Generated,
}

fn units(stdout: &str) -> Vec<Unit> {
    let mut items = FxHashMap::<&str, Vec<String>>::default();
    let mut units = Vec::new();
    for line in stdout.lines() {
        if let Some(item) = line.strip_prefix("MONO_ITEM ") {
            let (item, places) = item.rsplit_once(" @@").expect("the units follow the item");
            for place in places.split_whitespace() {
                let (unit, _) = place.split_once('[').expect("a unit is followed by a linkage");
                items.entry(unit).or_default().push(item.to_owned());
            }
        } else if let Some(unit) = line.strip_prefix("CGU_REUSE ") {
            let (name, reuse) = unit.split_once(' ').expect("a unit is followed by its reuse");
            units.push(Unit {
                name: name.to_owned(),
                items: items.remove(name).unwrap_or_default(),
                reuse: match reuse {
                    "No" => UnitReuse::Generated,
                    "PreLto" | "PostLto" => UnitReuse::Reused,
                    _ => panic!("unknown reuse in `{line}`"),
                },
            });
        }
    }
    units
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Diagnostics(Vec<Message>);

#[derive(Clone, Debug)]
struct Message {
    text: String,
    lint_default: Option<LintDefault>,
    raw: String,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct LintDefault {
    lint: String,
    note: String,
}

pub(crate) enum CorruptionWarning {
    Present,
    Missing,
}

impl std::fmt::Display for Diagnostics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for message in &self.0 {
            f.write_str(&message.raw)?;
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(crate) enum BuildFailure {
    Crashed { summary: String, stderr: String },
    UnexpectedIncrementalState { diagnostics: Diagnostics },
}

impl Build {
    pub(crate) fn take_corruption_warning(&mut self) -> CorruptionWarning {
        let (Build::Built { diagnostics, units: _ } | Build::Rejected { diagnostics }) = self;
        let count = diagnostics.0.len();
        diagnostics.0.retain(|message| !message.text.contains(CORRUPT_CACHE));
        if diagnostics.0.len() < count {
            CorruptionWarning::Present
        } else {
            CorruptionWarning::Missing
        }
    }

    pub(crate) fn from_output(
        output: &CompletedProcess,
        out_dir: &Utf8Path,
    ) -> Result<Self, BuildFailure> {
        let stderr = output.invalid_stderr_utf8();
        let summary = match (crash_summary(&stderr), output.status().code()) {
            (Some(summary), _) => Some(summary),
            (None, Some(0 | 1)) => None,
            (None, Some(_) | None) => Some(output.status().to_string()),
        };
        if let Some(summary) = summary {
            return Err(BuildFailure::Crashed { summary, stderr });
        }
        // rustc adds this note to the first warning of each lint, and with several threads any of
        // them can be the first.
        let lint_default = Regex::new(r"(?m)^ *= note: (`#\[.*\]`.* on by default)\n").unwrap();
        let empty_margin = Regex::new(r"(?m)^ *\|\n").unwrap();
        let mut rendered = Vec::new();
        let mut assertion_failed = false;
        for line in stderr.lines() {
            let Ok(diagnostic) = serde_json::from_str::<serde_json::Value>(line) else {
                let raw = format!("{}\n", line.replace(out_dir.as_str(), "$OUT_DIR"));
                rendered.push(Message { text: raw.clone(), lint_default: None, raw });
                continue;
            };
            if diagnostic["$message_type"] != "diagnostic" {
                continue;
            }
            let message = diagnostic["message"].as_str().unwrap_or_default();
            if message.ends_with("warning emitted") || message.ends_with("warnings emitted") {
                continue;
            }
            if let Some(text) = diagnostic["rendered"].as_str() {
                let raw = text.replace(out_dir.as_str(), "$OUT_DIR");
                let (text, lint_default) = match lint_default.captures(&raw) {
                    Some(note) => {
                        let lint = diagnostic["code"]["code"].as_str().unwrap_or_default();
                        let default =
                            LintDefault { lint: lint.to_owned(), note: note[1].to_owned() };
                        (raw.replacen(&note[0], "", 1), Some(default))
                    }
                    None => (raw.clone(), None),
                };
                let text = empty_margin.replace_all(&text, "").into_owned();
                rendered.push(Message { text, lint_default, raw });
            }
            let on_assertion = diagnostic["spans"]
                .as_array()
                .into_iter()
                .flatten()
                .flat_map(|span| span["text"].as_array().into_iter().flatten())
                .any(|line| {
                    line["text"].as_str().is_some_and(|text| text.contains(ASSERTION_ATTRIBUTE))
                });
            if diagnostic["level"] == "error"
                && (on_assertion || ASSERTION_FAILURES.iter().any(|end| message.ends_with(end)))
            {
                assertion_failed = true;
            }
        }
        let diagnostics = Diagnostics(rendered);
        if output.status().success() {
            let units = units(&output.invalid_stdout_utf8());
            return Ok(Self::Built { diagnostics, units });
        }
        if assertion_failed {
            return Err(BuildFailure::UnexpectedIncrementalState { diagnostics });
        }
        Ok(Self::Rejected { diagnostics })
    }
}

pub(crate) fn crash_summary(stderr: &str) -> Option<String> {
    let mut lines = stderr.lines();
    while let Some(line) = lines.next() {
        if let Some((_, place)) = line.split_once("panicked at ") {
            let message = lines.next().unwrap_or_default();
            return Some(without_numbers(&format!("panicked at {place} {message}")));
        }
        let marker = ["internal compiler error", "Found unstable fingerprints"]
            .into_iter()
            .find(|marker| line.contains(marker));
        if let Some(marker) = marker {
            let message = match serde_json::from_str::<serde_json::Value>(line) {
                Ok(diagnostic) => diagnostic["message"].as_str().unwrap_or_default().to_owned(),
                Err(_) => line.to_owned(),
            };
            let headline = message.lines().next().unwrap_or_default();
            return Some(without_numbers(&format!("{marker}: {headline}")));
        }
    }
    None
}

#[derive(PartialEq, Eq)]
pub(crate) struct BuildOutputs {
    pub(crate) artifacts: FxIndexMap<String, Vec<u8>>,
    pub(crate) mir: Option<MirDump>,
    pub(crate) dep_info: DepInfo,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DepInfo {
    pub(crate) files: FxIndexSet<String>,
    pub(crate) environment: Option<Option<String>>,
}

pub(crate) struct CrateBuild {
    pub(crate) krate: Crate,
    pub(crate) diagnostics: Diagnostics,
    pub(crate) outputs: BuildOutputs,
}

#[derive(Clone)]
pub(crate) struct Graph {
    pub(crate) built: Vec<Arc<CrateBuild>>,
    pub(crate) end: End,
}

#[derive(Clone)]
pub(crate) enum End {
    Ran(Probe),
    Checked,
    Rejected { krate: Crate, diagnostics: Diagnostics },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Probe {
    Printed(String),
    Failed { stderr: String },
}

pub(crate) struct Mismatch {
    pub(crate) witness: Witness,
    pub(crate) place: String,
    pub(crate) kind: String,
    pub(crate) details: String,
}

impl Graph {
    pub(crate) fn mismatches(&self, other: &Graph, [left, right]: [&str; 2]) -> Vec<Mismatch> {
        let mut mismatches = Vec::new();
        let outcome = match (&self.end, &other.end) {
            (End::Checked, End::Checked) => None,
            (End::Checked, End::Ran(_)) | (End::Ran(_), End::Checked) => {
                panic!("the {left} and the {right} graph have different models")
            }
            (End::Ran(ours), End::Ran(theirs)) => {
                match (ours, theirs) {
                    (Probe::Printed(ours), Probe::Printed(theirs)) if ours == theirs => {}
                    (Probe::Failed { stderr: _ }, Probe::Failed { stderr: _ }) => {}
                    (ours, theirs) => mismatches.push(Mismatch {
                        witness: Witness::CleanIncrementalProbeEquivalence,
                        place: String::from("the binary"),
                        kind: match (ours, theirs) {
                            (Probe::Printed(ours), Probe::Printed(theirs)) => {
                                changed_lines(ours, theirs)
                            }
                            (Probe::Failed { stderr: _ }, _) => {
                                format!("only the {left} one fails")
                            }
                            (_, Probe::Failed { stderr: _ }) => {
                                format!("only the {right} one fails")
                            }
                        },
                        details: format!("{left}: {ours:#?}\n{right}: {theirs:#?}"),
                    }),
                }
                None
            }
            (
                End::Rejected { krate: ours, diagnostics },
                End::Rejected { krate: theirs, diagnostics: other_diagnostics },
            ) => {
                if ours == theirs {
                    mismatches.extend(diagnostics.mismatch(
                        other_diagnostics,
                        *ours,
                        [left, right],
                    ));
                    None
                } else {
                    Some((
                        format!(
                            "the {left} graph rejected `{}` and the {right} graph `{}`: {}",
                            ours.name(),
                            theirs.name(),
                            diagnostics.errors()
                        ),
                        format!("{diagnostics}\n{other_diagnostics}"),
                    ))
                }
            }
            (End::Rejected { krate, diagnostics }, End::Ran(_) | End::Checked) => Some((
                format!(
                    "only the {left} graph rejected `{}`: {}",
                    krate.name(),
                    diagnostics.errors()
                ),
                diagnostics.to_string(),
            )),
            (End::Ran(_) | End::Checked, End::Rejected { krate, diagnostics }) => Some((
                format!(
                    "only the {right} graph rejected `{}`: {}",
                    krate.name(),
                    diagnostics.errors()
                ),
                diagnostics.to_string(),
            )),
        };
        mismatches.extend(outcome.map(|(kind, details)| Mismatch {
            witness: Witness::CleanIncrementalAcceptanceEquivalence,
            place: String::from("the outcome"),
            kind,
            details,
        }));
        for (ours, theirs) in self.built.iter().zip(&other.built) {
            let krate = ours.krate;
            mismatches.extend(ours.diagnostics.mismatch(&theirs.diagnostics, krate, [left, right]));
            if let (Some(our_mir), Some(their_mir)) = (&ours.outputs.mir, &theirs.outputs.mir) {
                mismatches.extend(our_mir.mismatch(their_mir, krate, [left, right]));
            }
            let [our_inputs, their_inputs] = [ours, theirs].map(|build| &build.outputs.dep_info);
            if our_inputs != their_inputs {
                let [only_ours, only_theirs] =
                    [(our_inputs, their_inputs), (their_inputs, our_inputs)].map(|(one, other)| {
                        let only = one.files.difference(&other.files);
                        let names = only.map(|path| Utf8Path::new(path).file_name());
                        let mut names: Vec<&str> = names.flatten().collect();
                        names.sort_unstable();
                        names.join(", ")
                    });
                mismatches.push(Mismatch {
                    witness: Witness::ObservationRecorded,
                    place: format!("the dependency information of `{}`", krate.name()),
                    kind: if our_inputs.files == their_inputs.files {
                        String::from("the environment differs")
                    } else {
                        format!("only {left}: [{only_ours}], only {right}: [{only_theirs}]")
                    },
                    details: format!("{left}: {our_inputs:#?}\n{right}: {their_inputs:#?}"),
                });
            }
            for (name, bytes) in &ours.outputs.artifacts {
                let Some(difference) = Difference::between(bytes, &theirs.outputs.artifacts[name])
                else {
                    continue;
                };
                let witness = match Utf8Path::new(name).extension() {
                    Some("rmeta") => Witness::CleanIncrementalMetadataEquality,
                    Some(_) | None => Witness::CleanIncrementalCodegenEquality,
                };
                mismatches.push(Mismatch {
                    witness,
                    place: name.clone(),
                    kind: difference.to_string(),
                    details: format!("left is {left}, right is {right}\n{}", difference.details),
                });
            }
        }
        mismatches
    }
}

impl Diagnostics {
    pub(crate) fn errors(&self) -> String {
        let texts = self.0.iter().map(|message| &message.text);
        let errors = texts.filter(|text| text.starts_with("error"));
        summary(errors.filter(|text| !text.starts_with("error: aborting due to")))
    }

    pub(crate) fn mismatch(
        &self,
        other: &Self,
        krate: Crate,
        [left, right]: [&str; 2],
    ) -> Option<Mismatch> {
        // With several threads, rustc emits the same diagnostics in another order each time.
        let [our_defaults, their_defaults] = [self, other].map(|side| {
            let mut defaults: Vec<&LintDefault> =
                side.0.iter().filter_map(|message| message.lint_default.as_ref()).collect();
            defaults.sort_unstable();
            defaults
        });
        let [our_texts, their_texts] = [self, other].map(|side| {
            let mut texts: Vec<&String> = side.0.iter().map(|message| &message.text).collect();
            texts.sort_unstable();
            texts
        });
        if our_texts == their_texts && our_defaults == their_defaults {
            return None;
        }
        let long_type = Regex::new(r"long-type-\d+").unwrap();
        let [our_unnamed, their_unnamed] = [&our_texts, &their_texts].map(|texts| {
            let mut texts: Vec<String> = texts
                .iter()
                .map(|text| long_type.replace_all(text, "long-type-N").into_owned())
                .collect();
            texts.sort_unstable();
            texts
        });
        let [ours, theirs] = [(&our_unnamed, &their_unnamed), (&their_unnamed, &our_unnamed)]
            .map(|(one, other)| summary(one.iter().filter(|text| !other.contains(text))));
        let kind = if our_unnamed == their_unnamed && our_defaults != their_defaults {
            String::from("the notes about lints that are on by default differ")
        } else if our_unnamed == their_unnamed {
            String::from("a file that rustc wrote has another name")
        } else if ours == theirs {
            format!("the text or the number of [{ours}] differs")
        } else {
            format!("only {left}: [{ours}], only {right}: [{theirs}]")
        };
        Some(Mismatch {
            witness: Witness::CleanIncrementalDiagnosticsEquality,
            place: format!("the diagnostics of `{}`", krate.name()),
            kind,
            details: format!("--- {left}\n{self}\n--- {right}\n{other}"),
        })
    }
}

pub(crate) fn summary<'a>(rendered: impl Iterator<Item = &'a String>) -> String {
    let headlines = rendered.map(|text| without_numbers(text.lines().next().unwrap_or_default()));
    let mut headlines: FxIndexSet<String> = headlines.collect();
    headlines.sort_unstable();
    headlines.into_iter().collect::<Vec<String>>().join("; ")
}

pub(crate) fn changed_lines(left: &str, right: &str) -> String {
    let [left, right] = [left, right].map(|text| text.lines().collect::<FxIndexSet<&str>>());
    let names =
        left.symmetric_difference(&right).map(|line| line.split(' ').next().unwrap_or(line));
    let mut names: FxIndexSet<String> = names.map(without_numbers).collect();
    names.sort_unstable();
    format!("the lines {names:?} differ")
}

#[derive(PartialEq, Eq)]
pub(crate) struct MirDump {
    text: String,
    sorted: String,
}

impl MirDump {
    pub(crate) fn new(mir: &str) -> Self {
        let mir = mir.trim_end();
        let number = Regex::new(r"a(lloc)?[0-9]+").unwrap();
        let mut paragraphs: Vec<&str> = mir.split("\n\n").collect();
        let text = renumbered(&paragraphs);
        for allocations in paragraphs.chunk_by_mut(|left, right| {
            [left, right].iter().all(|paragraph| paragraph.starts_with("alloc"))
        }) {
            allocations.sort_by_cached_key(|allocation| {
                number.replace_all(allocation, "ALLOC").into_owned()
            });
        }
        MirDump { text, sorted: renumbered(&paragraphs) }
    }

    pub(crate) fn mismatch(
        &self,
        other: &Self,
        krate: Crate,
        [left, right]: [&str; 2],
    ) -> Option<Mismatch> {
        if self == other {
            return None;
        }
        let (witness, kind, ours, theirs) = if self.sorted == other.sorted {
            let kind = "lists its allocations in another order";
            (Witness::CleanIncrementalMirOrder, kind, &self.text, &other.text)
        } else {
            let kind = "differs";
            (Witness::CleanIncrementalMirEquivalence, kind, &self.sorted, &other.sorted)
        };
        Some(Mismatch {
            witness,
            place: format!("the MIR of `{}`", krate.name()),
            kind: String::from(kind),
            details: TextDiff::from_lines(ours, theirs)
                .unified_diff()
                .header(left, right)
                .to_string(),
        })
    }
}

fn renumbered(paragraphs: &[&str]) -> String {
    let pointer =
        Regex::new(r"╾─*a(lloc)?([0-9]+)(\+0x[0-9a-f]+)?(<imm>)?( \([0-9]+ ptr bytes\))?─*╼")
            .unwrap();
    let name = Regex::new(r"\balloc([0-9]+)\b").unwrap();
    let items = paragraphs
        .chunk_by(|left, right| !left.starts_with("alloc") || right.starts_with("alloc"))
        .map(|item| {
            let mut seen = FxIndexSet::<String>::default();
            let item = item.join("\n\n");
            let item = pointer.replace_all(&item, |caps: &Captures<'_>| {
                let (index, _) = seen.insert_full(caps[2].to_owned());
                let offset = caps.get(3).map_or("", |offset| offset.as_str());
                let imm = caps.get(4).map_or("", |imm| imm.as_str());
                format!("╾ALLOC{index}{offset}{imm}╼")
            });
            let item = name.replace_all(&item, |caps: &Captures<'_>| {
                let (index, _) = seen.insert_full(caps[1].to_owned());
                format!("ALLOC{index}")
            });
            item.into_owned()
        });
    items.collect::<Vec<String>>().join("\n\n")
}
