use std::collections::VecDeque;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use run_make_support::regex::Regex;
use run_make_support::rustc_hash::FxHashSet;

use crate::case::Case;
use crate::edits::EditKind;
use crate::ledger::{Failure, Witness};
use crate::model::{
    CacheFile, CodegenFlag, Crate, Damage, Edit, Inapplicable, IslandTarget, KillPoint, Lto,
};
use crate::run::{Hit, Kill, LoggedFailure, Phase, RunLog, Until, run_case};
use crate::self_test::Fault;
use crate::{in_parallel, workers};

pub(crate) struct Known {
    signatures: &'static str,
    pub(crate) triggers: &'static [Trigger],
    pub(crate) case: &'static str,
    reason: &'static str,
}

#[derive(Debug)]
pub(crate) enum Trigger {
    Kind(EditKind),
    Exactly(Edit),
}

impl Trigger {
    fn find<'a>(&self, case: &'a Case) -> Option<&'a Edit> {
        case.all_edits().flat_map(Edit::parts).find(|edit| match self {
            Trigger::Kind(kind) => EditKind::of(edit) == *kind,
            Trigger::Exactly(trigger) => *edit == trigger,
        })
    }
}

pub(crate) const KNOWN: &[Known] = &[
    Known {
        signatures: concat!(
            r"^CleanIncrementalAcceptanceEquivalence: the outcome: (only the incremental graph ",
            r"rejected `a-old`|the incremental graph rejected `a-old` and the clean graph `[bcd]`)",
            r": error: cached cgu HASH should have an object file, but doesn't$",
        ),
        triggers: &[Trigger::Kind(EditKind::SetOptLevel), Trigger::Kind(EditKind::SetCodegenUnits)],
        case: "Omitted Bare [] [SetOptLevel(Two), SetCodegenUnits(One)]",
        reason: "the cache of a build with more codegen units lacks a needed object file",
    },
    Known {
        signatures: concat!(
            r"^CleanIncrementalAcceptanceEquivalence: the outcome: (only the incremental graph ",
            r"rejected `a-old`|the incremental graph rejected `a-old` and the clean graph `[bcd]`)",
            r": error: unable to copy \S+\.pre-lto\.bc to \S+\.pre-lto\.bc: .+ \(os error N\)$",
        ),
        triggers: &[Trigger::Kind(EditKind::SetOptLevel), Trigger::Kind(EditKind::SetCodegenUnits)],
        case: "Omitted Bare [SetCodegenUnits(One)] [SetOptLevel(Two), SetCodegenUnits(Four)]",
        reason: "When `Lto::No` is set, rustc skips generating a `.pre-lto.bc` file. However, \
                 the number of codegen units (via the `-Ccodegen-units`) is untracked, so a \
                 change to the number doesn't invalidate the build cache. Therefore, rustc will \
                 then try to read `.pre-lto.bc`, which isn't present. davidbarsky has only \
                 reproduced this going from 1 codegen unit to 4, but I believe this bug will \
                 hold going from 1 to 2 as well",
    },
    Known {
        signatures: concat!(
            r"^CleanIncrementalCodegenEquality: lib\w+\.rlib: SourceChecksums(, ModuleHashes)? ",
            r"\(opt-level \w+, debuginfo (LineTables|Limited|Full)\)$",
        ),
        triggers: &[Trigger::Kind(EditKind::SetDebugInfo)],
        case: "Omitted Bare [] [SetOptLevel(Two), SetDebugInfo(Full), SetValue(8)]",
        reason: "a reused codegen unit keeps the old checksum of a source file in its debuginfo",
    },
    Known {
        signatures: concat!(
            r"^(CleanIncrementalMetadataEquality: lib[\w-]+\.rmeta: Metadata",
            r"|CleanIncrementalCodegenEquality: lib[\w-]+\.rlib: Metadata(, SourceChecksums)? ",
            r"\(opt-level \w+, debuginfo \w+\))$",
        ),
        triggers: &[
            Trigger::Exactly(Edit::SetCodegenFlag(CodegenFlag::MoreMirOptimizations)),
            Trigger::Kind(EditKind::SetFeature),
        ],
        case: "Omitted Bare [SetCodegenFlag(MoreMirOptimizations)] \
               [SetFeature(derived_order, Version(1))]",
        reason: "The metadata encoder for `AllocId` deduplicates by Id. In a fresh compilation, \
                 `allocate_bytes_dedup` is get-or-insert by *content*. However, \
                 `reserve_and_set_memory_alloc` is a plain insertion that *doesn't* dedupe. The \
                 same bytes will have two different Ids, which causes the `.rmeta` files to \
                 differ between incremental and non-incremental compilations. This only occurs \
                 when rustc decodes a constant from the incremental compilation cache.",
    },
    Known {
        signatures: concat!(
            r"^(PlainBuildAgreement: the diagnostics of `p`: only incremental: ",
            r"\[(error: aborting due to N previous error)?\], only plain",
            r"|CleanIncrementalDiagnosticsEquality: the diagnostics of `p`: only incremental): ",
            r"\[warning: feature `proc_macro_tracked_env` is declared but not used\]",
            r"(, only clean: \[(error: aborting due to N previous error)?\])?$",
        ),
        triggers: &[Trigger::Exactly(Edit::BreakBackend(Crate::P))],
        case: "Omitted Bare [] [BreakBackend(P)]",
        reason: "rustc looks for unused features after code generation has started, so the warning \
                 is lost if an error there comes first",
    },
    Known {
        signatures: concat!(
            r"^CleanIncrementalMirOrder: the MIR of `\w+`: ",
            r"lists its allocations in another order$",
        ),
        triggers: &[Trigger::Kind(EditKind::SetFeature)],
        case: "Emitted Bare [] [SetFeature(proc_macro_attribute, Version(0)), SetStamp(1)]",
        reason: "allocations that are decoded from the cache get their numbers in another order, \
                 and the dump is sorted by number",
    },
    Known {
        signatures: concat!(
            r"^(CleanBuildAgreement|PlainBuildAgreement): the diagnostics of `\w+`: ",
            r"a file that rustc wrote has another name$",
        ),
        triggers: &[Trigger::Kind(EditKind::SetFeature)],
        case: "Omitted Bare [] [SetFeature(infinite_instantiation, Version(1))]",
        reason: "rustc names the file for a long type after a hash of the type's address, so any \
                 two builds differ",
    },
    Known {
        signatures: r"^CleanBuildAgreement: libisland\.rlib: DebugInfo$",
        triggers: &[
            Trigger::Exactly(Edit::SetIslandTarget(IslandTarget::X86Windows)),
            Trigger::Kind(EditKind::SetDebugInfo),
        ],
        case: "Omitted Bare [SetIslandTarget(X86Windows)] [SetDebugInfo(Limited)]",
        reason: "debuginfo for Windows targets records the object file path, so builds \
                 in separate directories differ because the fuzzer does not hide the \
                 path with `--remap-path-prefix`",
    },
    Known {
        signatures: "^CodegenUnitReuse: `p` generates units because the output directory changed$",
        triggers: &[Trigger::Kind(EditKind::SetFlow)],
        case: "Omitted Bare [] [SetFlow(CheckSharing)]",
        reason: "the code of each codegen unit depends on the path of its object file, so another \
                 `--out-dir` leads to the same code being generated again",
    },
    Known {
        signatures: "^CodegenUnitReuse: `b` generates the unit that no edit changes$",
        triggers: &[Trigger::Kind(EditKind::SetPreamble)],
        case: "Omitted Bare [] [SetPreamble(2)]",
        reason: "the features that a crate enables are hashed together with the position of each \
                 attribute, so moving these attributes runs the queries of every function again",
    },
    Known {
        signatures: concat!(
            "^CodegenUnitReuse: `[abd]` generates the unit that no edit changes ",
            "because another unit was or is the first$",
        ),
        triggers: &[],
        case: "Omitted Bare [] [SetFeature(prelude_shadowing, Version(0))]",
        reason: "rustc marks the first codegen unit by name as the primary one, and the mark is \
                 part of the unit's hash, so an added or removed unit can make it generate an \
                 unrelated unit again",
    },
    Known {
        signatures: "^CodegenUnitReuse: `c` generates units although nothing changed$",
        triggers: &[Trigger::Exactly(Edit::SetLto(Lto::Fat))],
        case: "Omitted Bare [] [SetLto(Fat), SetThreads(Two)]",
        reason: "rustc never saves the bitcode that goes into fat LTO, so it generates every unit \
                 again",
    },
    Known {
        signatures: concat!(
            r"^ExpectedIncrementalState: `[\w-]+`: error: ",
            r"expected the previous session to be discarded, but it was loaded$",
        ),
        triggers: &[Trigger::Kind(EditKind::DamageCache)],
        case: "Omitted Bare [] [DamageCache(A, Deleted(WorkProducts))]",
        reason: "`load_work_product_index` opens an index without error handling. If the file is \
                 missing, we get an empty dep map instead. rustc has no mechanism to \
                 determine a missing index from an empty index.",
    },
    Known {
        signatures: "^DamageReported: `c` doesn't warn about its corrupt cache$",
        triggers: &[Trigger::Exactly(Edit::DamageCache(
            Crate::C,
            Damage::Truncated(CacheFile::WorkProducts),
        ))],
        case: "Omitted Bare [SetFlow(CheckSharing)] [DamageCache(C, Truncated(WorkProducts))]",
        reason: "when a header in `work-products.bin` is cut short, `open_incremental_file` \
                 returns an error, but its caller, `load_work_product_index`, ignores it. rustc \
                 treats this as 'there are no saved files'.",
    },
    Known {
        signatures: concat!(
            r"^IncrementalCompilation: `[\w-]+` crashed: ",
            r"panicked at compiler/rustc_middle/src/dep_graph/graph\.rs:N:N: ",
            r"called `Option::unwrap\(\)` on a `None` value$",
        ),
        triggers: &[Trigger::Kind(EditKind::DamageCache)],
        case: "Omitted Bare [SetFeature(macro_generates_macro, Version(0)), \
               SetOverflowChecks(Disabled), SetFeature(macro_generates_macro, Absent)] \
               [DamageCache(B, Deleted(QueryCache))]",
        reason: "`load_query_result_cache` treats a missing file as an empty cache. However, a dep \
                 graph is still loaded by rustc. Side effects, like warnings in dependent code, \
                 is considered 'present' by rustc, but when rustc tries to load the warning, it \
                 unwraps an empty value and ICEs instead.",
    },
];

#[derive(Clone, Copy)]
pub(crate) enum Explanation {
    Known(&'static Known),
    OtherCause(&'static Known),
    None,
}

impl Explanation {
    pub(crate) fn of(signature: &str, case: &Case) -> Explanation {
        let matching =
            KNOWN.iter().find(|known| Regex::new(known.signatures).unwrap().is_match(signature));
        let Some(known) = matching else { return Explanation::None };
        let found: Option<Vec<&Edit>> =
            known.triggers.iter().map(|trigger| trigger.find(case)).collect();
        match found {
            Some(_) => Explanation::Known(known),
            None => Explanation::OtherCause(known),
        }
    }
}

static FINDINGS: Mutex<Vec<Finding>> = Mutex::new(Vec::new());
static KILLS: Mutex<Vec<(KillPoint, Kill)>> = Mutex::new(Vec::new());
static DAMAGES: Mutex<Vec<(Damage, Hit)>> = Mutex::new(Vec::new());

#[derive(Clone)]
pub(crate) struct Finding {
    pub(crate) failure: Failure,
    pub(crate) case: Case,
    pub(crate) occurrences: usize,
    pub(crate) reproduction: Reproduction,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reproduction {
    NotTried,
    Reproduced,
    NotReproduced,
}

pub(crate) fn collect(log: RunLog) {
    KILLS.lock().unwrap().extend(log.kills);
    DAMAGES.lock().unwrap().extend(log.damages);
    for LoggedFailure { failure, case, phase: _ } in log.failures {
        let edits = case.edits.len();
        let reproduction = Reproduction::NotTried;
        let finding = Finding { failure, case, occurrences: 1, reproduction };
        match merge(&mut FINDINGS.lock().unwrap(), finding) {
            Merged::New(signature) => eprintln!("finding after {edits} edits: {signature}"),
            Merged::Duplicate => {}
        }
    }
}

pub(crate) enum Merged {
    New(String),
    Duplicate,
}

pub(crate) fn merge(findings: &mut Vec<Finding>, finding: Finding) -> Merged {
    let key = |finding: &Finding| {
        let signature = finding.failure.signature();
        let explanation = std::mem::discriminant(&Explanation::of(&signature, &finding.case));
        (finding.failure.fingerprint(), explanation)
    };
    let new = key(&finding);
    match findings.iter_mut().find(|other| key(other) == new) {
        Some(other) => {
            let occurrences = other.occurrences + finding.occurrences;
            if finding.case.all_edits().count() < other.case.all_edits().count() {
                *other = finding;
            }
            other.occurrences = occurrences;
            Merged::Duplicate
        }
        None => {
            let signature = finding.failure.signature();
            findings.push(finding);
            Merged::New(signature)
        }
    }
}

fn reproduce(
    fault: Option<Fault>,
    case: &Case,
    wanted: &Failure,
    phase: Phase,
) -> Option<LoggedFailure> {
    let case: Case = case.to_string().parse().expect("the text of a case can be read back");
    let fingerprint = wanted.fingerprint();
    let is_wanted = |failure: &Failure| failure.fingerprint() == fingerprint;
    let log = run_case(fault, &case, Until::Failed(&is_wanted, phase));
    log.failures.into_iter().find(|logged| is_wanted(&logged.failure))
}

impl Finding {
    pub(crate) fn minimize(&mut self, fault: Option<Fault>, width: impl Fn() -> usize) {
        let mut reproduced = match reproduce(fault, &self.case, &self.failure, Phase::Undoing) {
            Some(reproduced) => reproduced,
            None => {
                self.reproduction = Reproduction::NotReproduced;
                return;
            }
        };
        let suggested = match Explanation::of(&self.failure.signature(), &reproduced.case) {
            Explanation::Known(known) | Explanation::OtherCause(known) => {
                let example: Case = known.case.parse().expect("the case of a known fault is valid");
                let kinds: Vec<EditKind> =
                    example.all_edits().flat_map(Edit::parts).map(EditKind::of).collect();
                reproduced.case.only(&kinds)
            }
            Explanation::None => Err(Inapplicable),
        };
        let mut untried = VecDeque::from_iter(suggested.ok());
        let mut tried = FxHashSet::default();
        loop {
            untried.extend(reproduced.case.smaller());
            untried.retain(|case| !tried.contains(&case.to_string()));
            let smaller = loop {
                let next: Vec<Case> = untried.drain(..width().max(1).min(untried.len())).collect();
                if next.is_empty() {
                    break None;
                }
                let (failure, phase) = (&self.failure, reproduced.phase);
                let results: Vec<Option<LoggedFailure>> = thread::scope(|scope| {
                    let reproduce =
                        |case| scope.spawn(move || reproduce(fault, case, failure, phase));
                    let threads: Vec<_> = next.iter().map(reproduce).collect();
                    threads.into_iter().map(|thread| thread.join().unwrap()).collect()
                });
                tried.extend(next.iter().map(Case::to_string));
                if let Some(smaller) = results.into_iter().flatten().next() {
                    break Some(smaller);
                }
            };
            untried.clear();
            match smaller {
                Some(smaller) => reproduced = smaller,
                None => break,
            }
        }
        (self.failure, self.case) = (reproduced.failure, reproduced.case);
        self.reproduction = Reproduction::Reproduced;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scope {
    Everything,
    Interrupted,
    Replay,
}

pub(crate) fn report(scope: Scope) {
    let findings = std::mem::take(&mut *FINDINGS.lock().unwrap());
    let findings: Vec<Mutex<Finding>> = findings.into_iter().map(Mutex::new).collect();
    match scope {
        Scope::Everything | Scope::Interrupted => {
            eprintln!("minimizing {} distinct findings", findings.len());
            let minimized = panic::catch_unwind(AssertUnwindSafe(|| {
                let unfinished = AtomicUsize::new(findings.len());
                let width = || workers() / unfinished.load(Ordering::Relaxed).max(1);
                in_parallel("minimizing", &findings, |finding| {
                    finding.lock().unwrap().minimize(None, width);
                    unfinished.fetch_sub(1, Ordering::Relaxed);
                });
            }));
            if let Err(_) = minimized {
                eprintln!("some findings could not be minimized");
            }
        }
        Scope::Replay => {}
    }
    let mut distinct = Vec::new();
    for finding in findings {
        let finding = finding.into_inner().unwrap_or_else(|poisoned| poisoned.into_inner());
        merge(&mut distinct, finding);
    }
    let (kills, damages) = (KILLS.lock().unwrap(), DAMAGES.lock().unwrap());
    let Verdict { problems, summary, details } = Verdict::of(scope, distinct, &kills, &damages);
    let problems = problems.join("\n");
    // compiletest only shows the first lines of a long output, so the details come last.
    eprintln!("{problems}\n{summary}{details}");
    assert!(problems.is_empty(), "the test failed:\n{problems}");
}

pub(crate) struct Verdict {
    pub(crate) problems: Vec<String>,
    pub(crate) summary: String,
    pub(crate) details: String,
}

impl Verdict {
    pub(crate) fn of(
        scope: Scope,
        mut findings: Vec<Finding>,
        kills: &[(KillPoint, Kill)],
        damages: &[(Damage, Hit)],
    ) -> Verdict {
        findings.sort_by_key(|finding| (finding.failure.signature(), finding.case.to_string()));
        let mut verdict =
            Verdict { problems: Vec::new(), summary: String::new(), details: String::new() };
        let mut shown = Vec::new();
        let (mut new, mut known_ones) = (Vec::new(), Vec::new());
        for Finding { failure, case, occurrences, reproduction } in &findings {
            let signature = failure.signature();
            let (list, kind, reason) = match (Explanation::of(&signature, case), reproduction) {
                (Explanation::Known(known), Reproduction::Reproduced | Reproduction::NotTried) => {
                    shown.push(known.signatures);
                    (&mut known_ones, "KNOWN FINDING", known.reason.to_owned())
                }
                (explanation, _) => {
                    let kind = match failure.witness {
                        Witness::CleanBuildAgreement => "NEW NONDETERMINISTIC FINDING",
                        Witness::HarnessIntegrity => "PANIC OF THE TEST",
                        _ => "NEW FINDING",
                    };
                    let reason = match explanation {
                        Explanation::Known(known) => format!(
                            "it looks like a known fault, but it did not show up again: {}",
                            known.reason
                        ),
                        Explanation::OtherCause(known) => format!(
                            "it looks like a known fault, but not all of {:?} are needed: {}",
                            known.triggers, known.reason
                        ),
                        Explanation::None => String::from("nobody has looked at it"),
                    };
                    (&mut new, kind, reason)
                }
            };
            let times = match occurrences {
                1 => String::from("once"),
                _ => format!("{occurrences} times"),
            };
            let heading = format!(
                "=== {kind} {signature}\n--- {reason}\n--- seen {times}, {reproduction:?} \
                 FUZZ_REPLAY='{case}'\n"
            );
            let details = format!(
                "=== details of {signature}\n--- FUZZ_REPLAY='{case}'\n{}\n{}\n",
                failure.details, failure.context
            );
            list.push((heading, details));
        }
        for (heading, details) in new.iter().chain(&known_ones) {
            verdict.summary.push_str(heading);
            verdict.details.push_str(details);
        }
        if !new.is_empty() {
            verdict.problems.push(format!("there are {} new findings", new.len()));
        }
        match scope {
            Scope::Everything => {}
            Scope::Replay if findings.is_empty() => {
                verdict.problems.push(String::from("the replayed case has no finding"));
                return verdict;
            }
            Scope::Interrupted | Scope::Replay => return verdict,
        }
        for Known { signatures, triggers: _, case, reason } in KNOWN {
            if !shown.contains(signatures) {
                verdict.problems.push(format!(
                    "a known finding did not occur, remove it if it is fixed: {signatures}\n\
                     --- {reason}\n--- FUZZ_REPLAY='{case}'"
                ));
            }
        }
        for point in KillPoint::ALL {
            let [landed, strayed, missed] = [Kill::Landed, Kill::Strayed, Kill::Missed]
                .map(|kill| kills.iter().filter(|other| **other == (point, kill)).count());
            verdict.summary.push_str(&format!(
                "kills at {point:?}: {landed} landed, {strayed} left another state, \
                 {missed} came too late\n"
            ));
            if landed == 0 {
                verdict.problems.push(format!("no build was killed at {point:?}"));
            }
        }
        for damage in Damage::all() {
            let [hit, nothing] = [Hit::Damaged, Hit::NothingToDamage]
                .map(|hit| damages.iter().filter(|other| **other == (damage, hit)).count());
            verdict.summary.push_str(&format!(
                "damage {damage:?}: {hit} hit, {nothing} found nothing to damage\n"
            ));
            if hit == 0 {
                verdict.problems.push(format!("{damage:?} never damaged anything"));
            }
        }
        verdict
    }
}
