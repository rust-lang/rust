use run_make_support::camino::Utf8Path;
use run_make_support::{cwd, rfs, rustc, serde_json, tempfile};

use crate::case::Case;
use crate::difference::Difference;
use crate::findings::{self, Explanation, Finding, KNOWN, Reproduction, Verdict, merge};
use crate::graph::{ASSERTION_FAILURES, Build, BuildFailure, MirDump, Unit, UnitReuse};
use crate::history::{RankChange, rank_change};
use crate::ledger::{Failure, Witness};
use crate::model::{Crate, Damage, Edit, KillPoint};
use crate::run::{Hit, Kill, LoggedFailure, Until, run_case};
use crate::session::point_of;
use crate::{Scope, in_parallel};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fault {
    RebuildEverything,
    SkipCrate(Crate),
    CompileTwice(Crate),
    BlindToArtifacts,
    BlindToDeletedFiles,
    BlindToFlags,
    ForgetFlags,
    BlindToEnvironment,
    UnrecordedArtifacts,
    Rewrite { from: &'static str, to: &'static str },
    ForgetLastInverse,
    LoseMetadata(Crate),
    UnstableCleanBuilds,
    UnstableRestoredBuild,
    DivergentPlainBuilds,
    LoseCache(Crate),
    PhantomInput,
    UnrecordedSource(&'static str),
    SilentCorruption,
}

pub(crate) fn witness_self_test() {
    crash_self_test();
    mir_self_test();
    diagnostics_self_test();
    kill_self_test();
    rank_self_test();
    difference_self_test();
    verdict_self_test();

    let mutations = [
        (
            Fault::SkipCrate(Crate::A),
            "Emitted Bare [] [SetPrivateMarker(A, 3)]",
            "CleanIncrementalMirEquivalence: ",
        ),
        (
            Fault::SkipCrate(Crate::A),
            "Omitted Bare [] [SetPrivateMarker(A, 3)]",
            "CleanIncrementalCodegenEquality: ",
        ),
        (
            Fault::SkipCrate(Crate::C),
            "Emitted Bare [] [SetHeader(C, 3)]",
            "CleanIncrementalDiagnosticsEquality: ",
        ),
        (
            Fault::RebuildEverything,
            "Emitted Bare [] [SetPrivateMarker(C, 3)]",
            "EdgeLocalScheduling: ",
        ),
        (
            Fault::SkipCrate(Crate::C),
            "Emitted Bare [] [SetValue(3)]",
            "CleanIncrementalProbeEquivalence: ",
        ),
        (
            Fault::SkipCrate(Crate::C),
            "Emitted Bare [] [SetPrivateMarker(A, 3)]",
            "EdgeLocalScheduling: ",
        ),
        (
            Fault::SkipCrate(Crate::B),
            "Emitted Bare [] [SetValue(3)]",
            "CleanIncrementalAcceptanceEquivalence: ",
        ),
        (
            Fault::CompileTwice(Crate::A),
            "Emitted Bare [] [SetPrivateMarker(A, 3)]",
            "ExpectedIncrementalState: ",
        ),
        (
            Fault::BlindToArtifacts,
            "Emitted Bare [] [SetPrivateMarker(A, 3)]",
            "CleanIncrementalMetadataEquality: ",
        ),
        (
            Fault::SkipCrate(Crate::A),
            "Emitted Bare [] [BreakBackend(C), SetPrivateMarker(A, 3)]",
            "CleanIncrementalMirEquivalence: ",
        ),
        (
            Fault::BlindToDeletedFiles,
            "Emitted Bare [SetFeature(missing_module_file, Version(0))] \
             [SetFeature(missing_module_file, Version(1))]",
            "EdgeLocalScheduling: ",
        ),
        (Fault::BlindToFlags, "Emitted Bare [] [SetThreads(Two)]", "EdgeLocalScheduling: "),
        (Fault::ForgetFlags, "Emitted Bare [] [SetThreads(Two)]", "EdgeLocalScheduling: "),
        (
            Fault::BlindToEnvironment,
            "Emitted Bare [] [SetEnvironment(7)]",
            "CleanIncrementalProbeEquivalence: ",
        ),
        (Fault::UnrecordedArtifacts, "Emitted Bare [] []", "ObservationRecorded: "),
        (
            Fault::Rewrite { from: "a::value()", to: "a::missing()" },
            "Emitted Bare [] [SetValue(2)]",
            "ModelOutcomeAgreement: ",
        ),
        (
            Fault::Rewrite { from: "a::value() + 1", to: "a::value() + 2" },
            "Emitted Bare [] [SetValue(2)]",
            "ModelProbeAgreement: ",
        ),
        (Fault::ForgetLastInverse, "Emitted Bare [] [SetValue(2)]", "ArtifactRestoration: "),
        (Fault::ForgetLastInverse, "Emitted Bare [] [SetValue(2)]", "MutationInversePairing: "),
        (Fault::LoseMetadata(Crate::B), "Emitted Bare [] []", "OutputsWritten: "),
        (Fault::UnstableCleanBuilds, "Emitted Bare [] []", "two clean builds of the same sources"),
        (
            Fault::UnstableRestoredBuild,
            "Emitted Bare [] []",
            "the first clean build against one after undoing every edit",
        ),
        (Fault::DivergentPlainBuilds, "Emitted Bare [] []", "PlainBuildAgreement: "),
        (
            Fault::LoseCache(Crate::B),
            "Omitted Bare [] [SetPrivateMarker(B, 1)]",
            "CodegenUnitReuse: `b` generates the unit that no edit changes",
        ),
        (
            Fault::LoseCache(Crate::D),
            "Omitted Bare [] [SetCodegenUnits(Four), SetSaveTemps(Kept)]",
            "CodegenUnitReuse: `d` generates units although nothing changed",
        ),
        (
            Fault::LoseCache(Crate::A),
            "Omitted Bare [] [SetPrivateMarker(A, 1)]",
            "ExpectedIncrementalState: `a`: ",
        ),
        (
            Fault::LoseCache(Crate::P),
            "Omitted Bare [] [SetCodegenUnits(Four), SetSaveTemps(Kept)]",
            "CodegenUnitReuse: `p` generates units although nothing changed",
        ),
        (
            Fault::LoseCache(Crate::C),
            "Omitted Bare [] [SetCodegenUnits(Four), SetSaveTemps(Kept)]",
            "CodegenUnitReuse: `c` generates units although nothing changed",
        ),
        (
            Fault::PhantomInput,
            "Omitted Bare [] []",
            "ObservationRecorded: `a` records a file that doesn't exist",
        ),
        (
            Fault::UnrecordedSource("split.rs"),
            "Omitted Bare [] [SetPlacement(OwnFile)]",
            "ObservationRecorded: `a` doesn't record split.rs",
        ),
        (
            Fault::UnrecordedSource("split.rs"),
            "Omitted Bare [] [SetPlacement(OwnFile)]",
            "ObservationRecorded: the dependency information of `a`: ",
        ),
        (
            Fault::SilentCorruption,
            "Omitted Bare [] [DamageCache(D, Truncated(WorkProducts))]",
            "DamageReported: `d` ",
        ),
        (
            Fault::SilentCorruption,
            "Omitted Bare [] [DamageCache(D, Truncated(DepGraph))]",
            "DamageReported: `d` ",
        ),
        (
            Fault::Rewrite { from: "polled() + old()", to: "polled() + old() + 1" },
            "Omitted Bare [] [SetDOutput(LibraryAndDylib)]",
            "ModelProbeAgreement: the lines {\"exported\"} differ",
        ),
        (
            Fault::SkipCrate(Crate::Island),
            "Omitted Bare [] [SetIslandValue(5)]",
            "CleanIncrementalCodegenEquality: libisland.rlib: ",
        ),
        (
            Fault::SkipCrate(Crate::C),
            "Omitted Bare [SetFlow(CheckApart)] [SetHeader(C, 3)]",
            "CleanIncrementalDiagnosticsEquality: the diagnostics of `c`: ",
        ),
        (
            Fault::LoseCache(Crate::A),
            "Omitted Bare [SetFlow(CheckApart)] [SetPrivateMarker(A, 1)]",
            "ExpectedIncrementalState: `a`: error: there is no previous session",
        ),
        (
            Fault::RebuildEverything,
            "Omitted Bare [SetFlow(CheckSharing)] [SetPrivateMarker(C, 3)]",
            "EdgeLocalScheduling: `a` was built although no input changed",
        ),
        (
            Fault::BlindToFlags,
            "Omitted Bare [] [SetExtraCfg(Present)]",
            "CleanIncrementalProbeEquivalence: the binary: the lines {\"extra\"} differ",
        ),
        (
            Fault::BlindToFlags,
            "Omitted Bare [] [SetLto(Fat)]",
            "CleanIncrementalCodegenEquality: c: ",
        ),
    ];
    in_parallel("the injected faults", &mutations, |(fault, case, expected)| {
        let log = run_case(Some(*fault), &case.parse().unwrap(), Until::Undone);
        let failures: Vec<String> = log
            .failures
            .iter()
            .map(|LoggedFailure { failure, .. }| {
                format!("{}\n{}", failure.signature(), failure.context)
            })
            .collect();
        assert!(
            failures.iter().any(|failure| failure.contains(expected)),
            "{fault:?} in `{case}` must cause {expected:?}, but the failures were {failures:#?}"
        );
    });

    minimization_self_test();
    known_self_test();
}

fn minimization_self_test() {
    let fault = Some(Fault::SkipCrate(Crate::A));
    let case: Case = "Omitted Bare [] [SetPrivateMarker(C, 1), Batch([SetPrivateMarker(B, 2), \
                      SetPrivateMarker(A, 3)]), SetPrivateMarker(D, 4)]"
        .parse()
        .unwrap();
    let log = run_case(fault, &case, Until::Undone);
    let Some(LoggedFailure { failure, .. }) = log.failures.into_iter().find(|logged| {
        logged.failure.signature().starts_with("CleanIncrementalCodegenEquality: liba.rlib: ")
    }) else {
        panic!("skipping `a` must leave an outdated library");
    };
    let finding = Finding { failure, case, occurrences: 1, reproduction: Reproduction::NotTried };

    let mut reproducible = finding.clone();
    reproducible.minimize(fault, || 2);
    assert_eq!(reproducible.reproduction, Reproduction::Reproduced);
    assert_eq!(reproducible.case.to_string(), "Omitted Bare [] [SetPrivateMarker(A, 3)]");

    let mut other_details = finding.clone();
    other_details.failure.details.push_str("\nsomething else");
    other_details.minimize(fault, || 1);
    assert_eq!(other_details.reproduction, Reproduction::NotReproduced);
    assert_eq!(other_details.case, finding.case);

    let [one, other] = [
        ("s-hphr4r3ruc-0jts7ra-final", "   0: execute\n             at job.rs:1:2\n"),
        ("s-hphr59vn1m-1lafjvg-working", "   0: wait_until\n"),
    ]
    .map(|(name, frames)| {
        let text = format!(
            "corrupt file at `cache-d/{name}/dep-graph.bin`\nstack backtrace:\n{frames}\nerror: ICE"
        );
        let failure = Failure { details: text, ..finding.failure.clone() };
        failure.fingerprint()
    });
    assert_eq!(one, other);
}

fn known_self_test() {
    in_parallel("the known findings", KNOWN, |known| {
        let case: Case = known.case.parse().unwrap();
        assert_eq!(case.to_string(), known.case);
        let log = run_case(None, &case, Until::Undone);
        let signature =
            log.failures.iter().map(|logged| logged.failure.signature()).find(|signature| {
                matches!(Explanation::of(signature, &case), Explanation::Known(found)
                    if found.case == known.case)
            });
        findings::collect(log);
        let Some(signature) = signature else { return };
        let harmless = Case { edits: vec![Edit::SetHeader(Crate::C, 1)], ..case.clone() };
        match (known.triggers, Explanation::of(&signature, &harmless)) {
            ([], Explanation::Known(_)) | ([_, ..], Explanation::OtherCause(_)) => {}
            (triggers, _) => panic!("`{signature}` must depend on {triggers:?}"),
        }
        let worse = format!("{signature} and more");
        assert!(matches!(Explanation::of(&worse, &case), Explanation::None));
    });
}

fn rank_self_test() {
    let units = |names: &[&str]| -> Vec<Unit> {
        let unit = |name: &&str| Unit {
            name: String::from(*name),
            items: Vec::new(),
            reuse: UnitReuse::Generated,
        };
        names.iter().map(unit).collect()
    };
    for (previous_first, now, expected) in [
        (Some("m"), &["a", "m"][..], RankChange::NoLongerFirst),
        (Some("a"), &["z", "m"], RankChange::BecameFirst),
        (Some("m"), &["z", "m"], RankChange::None),
        (Some("a"), &["b", "m"], RankChange::None),
        (None, &["z", "m"], RankChange::None),
    ] {
        let now = units(now);
        let unit = now.iter().find(|unit| unit.name == "m").unwrap();
        assert_eq!(rank_change(unit, previous_first, &now), expected, "{previous_first:?} {now:?}");
    }
    let signature = "CodegenUnitReuse: `a` generates the unit that no edit changes";
    let case: Case = "Omitted Bare [] [SetFeature(prelude_shadowing, Version(0))]".parse().unwrap();
    assert!(matches!(Explanation::of(signature, &case), Explanation::None));
}

fn verdict_self_test() {
    let finding = |witness, subject: &str, case: &str, reproduction| Finding {
        failure: Failure {
            witness,
            subject: subject.to_owned(),
            details: String::from("the details"),
            context: String::from("the context"),
        },
        case: case.parse().unwrap(),
        occurrences: 3,
        reproduction,
    };
    let generated = "`c` generates units although nothing changed";
    let explained = "Omitted Bare [] [SetLto(Fat), SetThreads(Two)]";
    let unexplained = "Omitted Bare [] [SetLto(Thin), SetThreads(Two)]";
    let reuse = Witness::CodegenUnitReuse;
    let replay = |findings| Verdict::of(Scope::Replay, findings, &[], &[]);

    let known = replay(vec![finding(reuse, generated, explained, Reproduction::Reproduced)]);
    assert_eq!(known.problems, [""; 0]);
    for part in ["=== KNOWN FINDING", "seen 3 times", explained] {
        assert!(known.summary.contains(part), "{part:?} is missing in {}", known.summary);
    }
    for part in ["the details", "the context", explained] {
        assert!(known.details.contains(part), "{part:?} is missing in {}", known.details);
    }
    let both = replay(vec![
        finding(reuse, generated, explained, Reproduction::Reproduced),
        finding(reuse, "`d` is new", explained, Reproduction::Reproduced),
    ]);
    for text in [&both.summary, &both.details] {
        let (Some(new), Some(known)) = (text.find("`d` is new"), text.find(generated)) else {
            panic!("a finding is missing in {text}");
        };
        assert!(new < known, "{text}");
    }
    for (case, reproduction, reason) in [
        (unexplained, Reproduction::Reproduced, "are needed"),
        (explained, Reproduction::NotReproduced, "did not show up again"),
    ] {
        let new = replay(vec![finding(reuse, generated, case, reproduction)]);
        assert_eq!(new.problems, ["there are 1 new findings"]);
        assert!(new.summary.contains("=== NEW FINDING"), "{}", new.summary);
        assert!(new.summary.contains(reason), "{}", new.summary);
    }
    let lost = |warning: &str, case: &str| {
        let subject =
            format!("the diagnostics of `p`: only incremental: [], only plain: [{warning}]");
        let plain = Witness::PlainBuildAgreement;
        replay(vec![finding(plain, &subject, case, Reproduction::Reproduced)]).problems.len()
    };
    let unused = "warning: feature `proc_macro_tracked_env` is declared but not used";
    assert_eq!(lost(unused, "Omitted Bare [] [BreakBackend(P)]"), 0);
    assert_eq!(lost(unused, "Omitted Bare [] [BreakBackend(D)]"), 1);
    let dead = "warning: function `private_marker` is never used";
    assert_eq!(lost(dead, "Omitted Bare [] [BreakBackend(P)]"), 1);
    assert_eq!(lost(&format!("{unused}; {dead}"), "Omitted Bare [] [BreakBackend(P)]"), 1);
    let unstable =
        finding(Witness::CleanBuildAgreement, "x", explained, Reproduction::NotReproduced);
    let unstable = replay(vec![unstable]);
    let summary = unstable.summary;
    assert!(summary.contains("=== NEW NONDETERMINISTIC FINDING"), "{summary}");
    assert!(summary.contains("NotReproduced FUZZ_REPLAY="), "{summary}");
    assert_eq!(replay(Vec::new()).problems, ["the replayed case has no finding"]);

    let landed = KillPoint::ALL.map(|point| (point, Kill::Landed));
    let hit: Vec<(Damage, Hit)> = Damage::all().map(|damage| (damage, Hit::Damaged)).collect();
    let everything = |kills: &[_], damages: &[_]| {
        Verdict::of(Scope::Everything, Vec::new(), kills, damages).problems
    };
    let missing = everything(&landed, &hit);
    assert_eq!(missing.len(), KNOWN.len());
    assert!(missing.iter().all(|problem| problem.starts_with("a known finding did not occur")));
    let strayed = KillPoint::ALL.map(|point| (point, Kill::Strayed));
    assert_eq!(everything(&strayed, &hit).len(), KNOWN.len() + strayed.len());
    let nothing: Vec<(Damage, Hit)> =
        hit.iter().map(|(damage, _)| (*damage, Hit::NothingToDamage)).collect();
    assert_eq!(everything(&landed, &nothing).len(), KNOWN.len() + nothing.len());

    let mut findings = Vec::new();
    let mut other = finding(reuse, generated, explained, Reproduction::NotTried);
    other.failure.details = String::from("other details");
    for finding in [
        finding(reuse, generated, explained, Reproduction::NotTried),
        finding(reuse, generated, explained, Reproduction::NotTried),
        finding(reuse, generated, unexplained, Reproduction::NotTried),
        other,
    ] {
        merge(&mut findings, finding);
    }
    assert_eq!(findings.iter().map(|finding| finding.occurrences).collect::<Vec<_>>(), [6, 3, 3]);
}

fn kill_self_test() {
    let sessions: [(&[(&str, &str)], KillPoint); 7] = [
        (&[], KillPoint::SessionCreated),
        (&[("dep-graph.part.bin", "x")], KillPoint::SessionCreated),
        (
            &[("dep-graph.part.bin", "x"), ("dep-graph.bin", "x"), ("query-cache.bin", "x")],
            KillPoint::SessionCreated,
        ),
        (&[("dep-graph.bin", "x")], KillPoint::GraphSaved),
        (&[("dep-graph.bin", "x"), ("query-cache.bin", "")], KillPoint::GraphSaved),
        (&[("dep-graph.bin", "x"), ("query-cache.bin", "x")], KillPoint::QueryCacheSaved),
        (
            &[("dep-graph.bin", "x"), ("query-cache.bin", "x"), ("unit.o", "x")],
            KillPoint::ObjectSaved,
        ),
    ];
    for (files, expected) in sessions {
        let directory = tempfile::tempdir().unwrap();
        for (name, contents) in files {
            rfs::write(directory.path().join(name), contents);
        }
        let path = Utf8Path::from_path(directory.path()).unwrap();
        assert_eq!(point_of(path), Some(expected), "{files:?}");
        assert_eq!(point_of(&path.join("missing")), None);
    }
}

fn difference_self_test() {
    let compile = |source: &str, flags: &[&str]| {
        let directory = tempfile::tempdir_in(cwd()).unwrap();
        rfs::write(directory.path().join("unit.rs"), source);
        rustc()
            .current_dir(directory.path())
            .input("unit.rs")
            .crate_type("rlib")
            .arg(format!("--remap-path-prefix={}=/unit", directory.path().display()))
            .arg("-Ccodegen-units=1")
            .args(flags)
            .output("libunit.rlib")
            .run();
        rfs::read(directory.path().join("libunit.rlib"))
    };
    let kinds = |left: &[u8], right: &[u8]| {
        Difference::between(left, right).map(|difference| difference.to_string())
    };
    let calls = |first: &str, second: &str| {
        let source = format!(
            "#![crate_type = \"rlib\"]\nunsafe extern \"C\" {{\n    fn one();\n    fn two();\n}}\n\
             pub fn first() {{\n    unsafe {{ {first}() }}\n}}\n\
             pub fn second() {{\n    unsafe {{ {second}() }}\n}}\n"
        );
        compile(&source, &["-Cembed-bitcode=no"])
    };
    let original = calls("one", "two");
    assert_eq!(kinds(&original, &calls("one", "two")), None);
    let redirected = Difference::between(&original, &calls("two", "one")).unwrap();
    assert!(redirected.to_string().contains("Code"), "{redirected}");
    assert!(redirected.details.contains(" versus "), "{}", redirected.details);

    let exported = |hash: u32| {
        let source =
            format!("#[unsafe(export_name = \"number.llvm.{hash}\")]\npub fn number() {{}}\n");
        compile(&source, &["-Cembed-bitcode=no"])
    };
    assert_eq!(kinds(&exported(1), &exported(2)).as_deref(), Some("Metadata, ModuleHashes"));

    let text = |number: u32, comment: &str| {
        let source = format!("pub fn number() -> u32 {{\n    {number}\n}}\n// {comment}\n");
        compile(&source, &["-Cdebuginfo=2"])
    };
    let original = text(1, "one");
    assert_eq!(kinds(&original, &text(1, "two")).as_deref(), Some("Metadata, SourceChecksums"));
    let worse = kinds(&original, &text(2, "two")).unwrap();
    assert!(worse.contains("Bitcode") && !worse.contains("SourceChecksums"), "{worse}");
}

fn mir_self_test() {
    let dump = |[(first, first_text), (second, second_text)]: [(u32, &str); 2]| {
        MirDump::new(&format!(
            "fn f() {{\n}}\n\nalloc{first} (size: 1) {{\n    {first_text}\n}}\n\n\
             alloc{second} (size: 1) {{\n    {second_text}\n}}\n\nfn g() {{\n}}\n"
        ))
    };
    let witness = |other: MirDump| {
        dump([(11, "before"), (10, "after")])
            .mismatch(&other, Crate::A, ["left", "right"])
            .map(|mismatch| mismatch.witness)
    };
    assert_eq!(witness(dump([(21, "before"), (20, "after")])), None);
    assert_eq!(
        witness(dump([(21, "after"), (20, "before")])),
        Some(Witness::CleanIncrementalMirOrder)
    );
    assert_eq!(
        witness(dump([(11, "before"), (10, "later")])),
        Some(Witness::CleanIncrementalMirEquivalence)
    );

    let functions = |[f, g, other]: [u32; 3]| {
        MirDump::new(&format!(
            "fn f() {{\n    alloc{f}\n}}\n\nalloc{f} (size: 1) {{\n    text\n}}\n\n\
             fn g() {{\n    alloc{g} alloc{other}\n}}\n\nalloc{g} (size: 1) {{\n    text\n}}\n"
        ))
    };
    let witness = |other: MirDump| {
        functions([1, 1, 2])
            .mismatch(&other, Crate::A, ["left", "right"])
            .map(|mismatch| mismatch.witness)
    };
    assert_eq!(witness(functions([3, 4, 5])), None);
    assert_eq!(witness(functions([3, 4, 4])), Some(Witness::CleanIncrementalMirEquivalence));
}

fn diagnostics_self_test() {
    let build = |lines: &[&str]| {
        let warning = |line: &str| {
            let note = "  |\n  = note: `#[warn(z)]` (part of `#[warn(unused)]`) on by default\n";
            let (text, lint, note) = match line.split_once(" by default") {
                Some((text, "")) => (text, "z", note),
                Some((text, lint)) => (text, lint, note),
                None => (line, "z", ""),
            };
            serde_json::json!({
                "$message_type": "diagnostic",
                "message": text,
                "level": "warning",
                "spans": [],
                "code": { "code": lint },
                "rendered": format!("warning: {text}\n{note}"),
            })
            .to_string()
        };
        let lines = lines.iter().map(|line| match line.strip_prefix("raw ") {
            Some(raw) => raw.to_owned(),
            None => warning(line),
        });
        let output = std::process::Output {
            status: std::process::ExitStatus::default(),
            stdout: Vec::new(),
            stderr: lines.collect::<Vec<String>>().join("\n").into_bytes(),
        };
        match Build::from_output(&output.into(), Utf8Path::new("/out")) {
            Ok(Build::Built { diagnostics, units: _ }) => diagnostics,
            other => panic!("the build succeeded but was read as {other:?}"),
        }
    };
    let kind = |other: &[&str]| {
        let original = build(&["x by default", "y long-type-1"]);
        let mismatch = original.mismatch(&build(other), Crate::A, ["left", "right"]);
        mismatch.map(|mismatch| mismatch.kind)
    };
    assert_eq!(kind(&["x by default", "y long-type-1"]), None);
    assert_eq!(kind(&["y long-type-1 by default", "x"]), None);
    for (other, expected) in [
        (&["x", "y long-type-1"][..], "the notes about lints that are on by default differ"),
        (&["x", "y long-type-2"], "the notes about lints that are on by default differ"),
        (
            &["x by default of another lint", "y long-type-1"],
            "the notes about lints that are on by default differ",
        ),
        (&["x by default"], "only left: [warning: y long-type-N], only right: []"),
        (&["x by default", "y long-type-1", "raw oops"], "only left: [], only right: [oops]"),
        (&["x by default", "y long-type-1", "x"], "the text or the number of [] differs"),
        (&["y long-type-2", "x by default"], "a file that rustc wrote has another name"),
    ] {
        assert_eq!(kind(other).as_deref(), Some(expected), "{other:?}");
    }
}

pub(crate) fn crash_self_test() {
    #[cfg(unix)]
    use std::os::unix::process::ExitStatusExt;
    #[cfg(windows)]
    use std::os::windows::process::ExitStatusExt;
    use std::process::{ExitStatus, Output};

    #[cfg(unix)]
    let statuses = [0, 1 << 8, 2 << 8, 101 << 8, 9].map(ExitStatus::from_raw);
    #[cfg(windows)]
    let statuses = [0, 1, 2, 101, 0xc0000005].map(ExitStatus::from_raw);
    let [success, rejected, unexpected, panicked, terminated] = statuses;
    let error = |message: &str, spans: serde_json::Value| {
        serde_json::json!({
            "$message_type": "diagnostic",
            "message": message,
            "level": "error",
            "spans": spans,
            "rendered": format!("error: {message}\n"),
        })
        .to_string()
    };
    let rejection = error("x", serde_json::json!([]));
    let assertion = error(
        "reworded",
        serde_json::json!([{
            "is_primary": true,
            "text": [{ "text": "#![rustc_expected_metadata_state(cfg = \"expect_reused\")]" }],
        }]),
    );
    let failures =
        ASSERTION_FAILURES.map(|end| error(&format!("`f` {end}"), serde_json::json!([])));
    enum Kind {
        Built,
        Rejected,
        UnexpectedState,
        Crashed,
    }
    let outputs = [
        (success, "", Kind::Built),
        (rejected, "", Kind::Rejected),
        (rejected, rejection.as_str(), Kind::Rejected),
        (unexpected, "", Kind::Crashed),
        (panicked, "", Kind::Crashed),
        (terminated, "", Kind::Crashed),
        (rejected, "error: internal compiler error: x", Kind::Crashed),
        (rejected, "thread 'rustc' panicked at x.rs:1:1:\nx", Kind::Crashed),
        (rejected, "Found unstable fingerprints", Kind::Crashed),
        (success, "error: internal compiler error: x", Kind::Crashed),
        (success, "thread 'rustc' panicked at x.rs:1:1:\nx", Kind::Crashed),
        (rejected, assertion.as_str(), Kind::UnexpectedState),
    ];
    let failures =
        failures.iter().map(|failure| (rejected, failure.as_str(), Kind::UnexpectedState));
    for (status, stderr, expected) in outputs.into_iter().chain(failures) {
        let output = Output { status, stdout: Vec::new(), stderr: stderr.as_bytes().to_vec() };
        let build = Build::from_output(&output.into(), Utf8Path::new("/out"));
        match (expected, build) {
            (Kind::Built, Ok(Build::Built { diagnostics: _, units: _ }))
            | (Kind::Rejected, Ok(Build::Rejected { diagnostics: _ }))
            | (
                Kind::UnexpectedState,
                Err(BuildFailure::UnexpectedIncrementalState { diagnostics: _ }),
            )
            | (Kind::Crashed, Err(BuildFailure::Crashed { summary: _, stderr: _ })) => {}
            (_, build) => panic!("{status} with {stderr:?} was read as {build:?}"),
        }
    }
}
