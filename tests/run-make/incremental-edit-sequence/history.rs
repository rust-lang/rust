use std::cell::RefCell;
use std::ffi::OsString;
use std::hash::Hash;
use std::sync::Arc;

use run_make_support::camino::{Utf8Path, Utf8PathBuf};
use run_make_support::dep_info::MakeDepInfo;
use run_make_support::rustc_hash::{FxHashMap, FxHashSet};
use run_make_support::{bin_name, cmd, cwd, dynamic_lib_name, rfs, rust_lib_name, tempfile};

use crate::CALL_EXPORTED;
use crate::case::{MirEmission, Start};
use crate::graph::{
    Build, BuildFailure, BuildOutputs, CorruptionWarning, CrateBuild, DepInfo, Diagnostics, End,
    Graph, MirDump, Mismatch, Probe, Unit, UnitReuse, changed_lines,
};
use crate::invocation::{CleanPoint, ReferenceKind, Site};
use crate::ledger::{Failure, Witness};
use crate::model::{
    CodegenUnits, Crate, CrateFlags, CrateKind, Damage, Edit, Edition, Emission, EnvironmentUse,
    ExtraCfg, FIXED_FN, Flow, FxIndexMap, KillPoint, Lto, MetadataState, Model, OldIdentity,
    OptLevel, Outcome, Output, TrackedFlags, Transition,
};
use crate::run::{Ended, Hit, LoggedFailure, Phase, RunLog};
use crate::self_test::Fault;

pub(crate) struct Symptom {
    pub(crate) witness: Witness,
    pub(crate) subject: String,
    pub(crate) details: String,
    pub(crate) context: Option<String>,
}

pub(crate) struct History<'a> {
    pub(crate) root: tempfile::TempDir,
    pub(crate) src: Utf8PathBuf,
    pub(crate) lanes: FxHashMap<Flow, Lane>,
    pub(crate) fault: Option<Fault>,
    pub(crate) start: &'a Start,
    pub(crate) log: &'a RefCell<RunLog>,
    pub(crate) model: Model,
    pub(crate) inverses: Vec<Edit>,
    pub(crate) last: Option<Transition>,
    pub(crate) sources: FxIndexMap<Utf8PathBuf, Source>,
    pub(crate) caches: FxHashMap<CacheKey, Cache>,
    pub(crate) references: Vec<(Model, Arc<Graph>)>,
    pub(crate) incremental_graph: Arc<Graph>,
    pub(crate) mismatched: Vec<String>,
}

pub(crate) struct Lane {
    pub(crate) dir: Utf8PathBuf,
    pub(crate) sources: FxIndexMap<Utf8PathBuf, Source>,
    pub(crate) published: FxHashMap<Crate, Published>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct CacheKey {
    dir: Utf8PathBuf,
    identity: Option<OldIdentity>,
}

pub(crate) struct Cache {
    pub(crate) dir: Utf8PathBuf,
    pub(crate) flags: Vec<OsString>,
    pub(crate) first_unit: Option<String>,
    pub(crate) contents: Contents,
}

pub(crate) enum Contents {
    Intact(CrateInputs),
    Damaged,
    Corrupt,
    Unclear,
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct Source {
    pub(crate) krate: Crate,
    pub(crate) bytes: Vec<u8>,
}

pub(crate) struct Baseline {
    pub(crate) incremental: Arc<Graph>,
    pub(crate) clean: Arc<Graph>,
}

pub(crate) struct CrateInputs {
    pub(crate) flags: CrateFlags,
    pub(crate) out_dir: Utf8PathBuf,
    pub(crate) environment: u32,
    pub(crate) own: Contribution,
    pub(crate) upstream: Vec<Contribution>,
}

#[derive(PartialEq, Eq)]
pub(crate) struct Contribution {
    files: Vec<(String, String)>,
    extra_cfg: ExtraCfg,
    edition: Edition,
    output: Output,
    identity: Option<OldIdentity>,
}

impl Contribution {
    fn of(model: &Model, krate: Crate) -> Self {
        let CrateFlags { extra_cfg, edition, output, .. } = model.session.crate_flags(krate);
        let (files, identity) = (model.files(krate), model.identity(krate));
        Contribution { files, extra_cfg, edition, output, identity }
    }
}

impl CrateInputs {
    pub(crate) fn of(model: &Model, krate: Crate, out_dir: &Utf8Path) -> Self {
        let upstream = model.upstream(krate).into_iter();
        CrateInputs {
            flags: model.session.crate_flags(krate),
            out_dir: out_dir.to_owned(),
            environment: model.environment,
            own: Contribution::of(model, krate),
            upstream: upstream.map(|krate| Contribution::of(model, krate)).collect(),
        }
    }
}

enum PreviousSession<'a> {
    Absent,
    Discarded,
    Loaded { delta: InputDelta, finalized: &'a CrateInputs, first_unit: Option<&'a str> },
}

enum InputDelta {
    OwnSource,
    Surroundings,
    Directory,
    Unchanged,
}

#[derive(Debug, PartialEq, Eq)]
enum Change {
    Owed,
    Path(Utf8PathBuf),
    Environment,
    Flags,
}

struct Step {
    krate: Crate,
    required: Vec<Change>,
    observed: Vec<Change>,
    decision: Decision,
}

#[derive(Clone, Copy)]
enum Decision {
    Run,
    Skip,
}

pub(crate) struct Published {
    pub(crate) build: Arc<CrateBuild>,
    pub(crate) flags: Vec<OsString>,
    pub(crate) settings: Settings,
    pub(crate) environment: u32,
    pub(crate) standing: Standing,
}

#[derive(PartialEq, Eq)]
pub(crate) struct Settings {
    flags: CrateFlags,
    identity: Option<OldIdentity>,
    providers: &'static [Crate],
}

impl Settings {
    fn of(model: &Model, krate: Crate) -> Self {
        Settings {
            flags: model.session.crate_flags(krate),
            identity: model.identity(krate),
            providers: model.direct_providers(krate),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Standing {
    Current,
    Owed,
}

impl<'a> History<'a> {
    pub(crate) fn start(
        fault: Option<Fault>,
        start: &'a Start,
        log: &'a RefCell<RunLog>,
    ) -> Result<(History<'a>, Baseline), Ended> {
        let root = tempfile::tempdir_in(std::fs::canonicalize(cwd()).unwrap()).unwrap();
        let root_path = Utf8Path::from_path(root.path()).unwrap();
        let src = root_path.join("src");
        rfs::create_dir_all(&src);
        let lanes = [
            (Flow::Build, "incremental"),
            (Flow::CheckSharing, "checked"),
            (Flow::CheckApart, "checked-apart"),
        ];
        let lanes = lanes.map(|(flow, name)| {
            let dir = root_path.join(name);
            rfs::create_dir_all(&dir);
            let (sources, published) = (FxIndexMap::default(), FxHashMap::default());
            (flow, Lane { dir, sources, published })
        });
        let Ok(model) = start.model() else { panic!("{start:?} can't be built") };
        let mut history = History {
            root,
            src,
            lanes: lanes.into_iter().collect(),
            fault,
            start,
            log,
            model,
            inverses: Vec::new(),
            last: None,
            sources: FxIndexMap::default(),
            caches: FxHashMap::default(),
            references: Vec::new(),
            incremental_graph: Arc::new(Graph { built: Vec::new(), end: End::Checked }),
            mismatched: Vec::new(),
        };
        history.build_all(&[], 0)?;
        let clean = history.reference(CleanPoint::At(None))?;
        let incremental = Arc::clone(&history.incremental_graph);
        Ok((history, Baseline { incremental, clean }))
    }

    fn publish(
        &mut self,
        krate: Crate,
        site: Site,
        diagnostics: Diagnostics,
        units: &[Unit],
    ) -> Result<(Arc<CrateBuild>, Option<Published>), Ended> {
        let outputs = self.outputs(krate, site)?;
        let build = Arc::new(CrateBuild { krate, diagnostics, outputs });
        for symptom in self.check_observations(&build) {
            self.record(symptom);
        }
        let session = self.finished_session(krate).expect("the build made a session");
        self.save_cache(krate, &session, first_unit(units));
        let published = Published {
            build: Arc::clone(&build),
            flags: self.flags(krate),
            settings: Settings::of(&self.model, krate),
            environment: self.model.environment,
            standing: Standing::Current,
        };
        let previous = self.lane_mut().published.insert(krate, published);
        Ok((build, previous))
    }

    fn save_cache(&mut self, krate: Crate, session: &Utf8Path, first_unit: Option<&str>) {
        let inputs = CrateInputs::of(&self.model, krate, &self.lane().dir);
        let cache = Cache {
            dir: session.parent().unwrap().to_owned(),
            flags: self.flags(krate),
            first_unit: first_unit.map(str::to_owned),
            contents: Contents::Intact(inputs),
        };
        self.caches.insert(self.cache_key(krate), cache);
    }

    pub(crate) fn root(&self) -> &Utf8Path {
        Utf8Path::from_path(self.root.path()).unwrap()
    }

    pub(crate) fn lane(&self) -> &Lane {
        &self.lanes[&self.model.session.flow]
    }

    fn lane_mut(&mut self) -> &mut Lane {
        self.lanes.get_mut(&self.model.session.flow).unwrap()
    }

    fn owe(&mut self, krate: Crate) {
        if let Some(published) = self.lane_mut().published.get_mut(&krate) {
            published.standing = Standing::Owed;
        }
    }

    pub(crate) fn cache_key(&self, krate: Crate) -> CacheKey {
        CacheKey { dir: self.cache_dir(krate), identity: self.model.identity(krate) }
    }

    pub(crate) fn record(&self, symptom: Symptom) {
        let Symptom { witness, subject, details, context } = symptom;
        let transitions = self.last.map_or(String::from("0"), |last| last.to_string());
        let history = format!("after {transitions} transitions");
        let context = match context {
            Some(context) => format!("{context}\n{history}"),
            None => history,
        };
        let root = self.root();
        let [subject, details] = [subject, details].map(|text| {
            text.replace(root.as_str(), "$ROOT").replace(root.file_name().unwrap(), "$ROOT_NAME")
        });
        self.log.borrow_mut().push(Failure { witness, subject, details, context });
    }

    pub(crate) fn stop(&self, symptom: Symptom) -> Ended {
        self.record(symptom);
        Ended
    }

    fn continue_after(&self, first: usize) -> Result<(), Ended> {
        for LoggedFailure { failure, .. } in &self.log.borrow().failures[first..] {
            match failure.witness {
                Witness::EdgeLocalScheduling
                | Witness::ObservationRecorded
                | Witness::ArtifactRestoration
                | Witness::CleanBuildAgreement
                | Witness::CleanIncrementalCodegenEquality
                | Witness::CleanIncrementalDiagnosticsEquality
                | Witness::CleanIncrementalMirOrder
                | Witness::PlainBuildAgreement
                | Witness::CodegenUnitReuse
                | Witness::DamageReported
                | Witness::ExpectedIncrementalState => {}
                Witness::MutationInversePairing
                | Witness::IncrementalCompilation
                | Witness::OutputsWritten
                | Witness::ModelProbeAgreement
                | Witness::ModelOutcomeAgreement
                | Witness::CleanIncrementalProbeEquivalence
                | Witness::CleanIncrementalMirEquivalence
                | Witness::CleanIncrementalAcceptanceEquivalence
                | Witness::CleanIncrementalMetadataEquality
                | Witness::HarnessIntegrity => return Err(Ended),
            }
        }
        Ok(())
    }

    pub(crate) fn apply(&mut self, edit: Edit) -> Result<(), Ended> {
        self.log.borrow_mut().case.edits.push(edit.clone());
        let Ok(inverse) = self.model.apply(&edit) else {
            panic!("{edit:?} does not apply");
        };
        self.inverses.push(inverse);
        self.transition(edit)
    }

    pub(crate) fn restore(mut self, baseline: Baseline) -> Result<(), Ended> {
        self.log.borrow_mut().phase = Phase::Undoing;
        match self.fault {
            Some(Fault::ForgetLastInverse) => {
                self.inverses.remove(0);
            }
            Some(_) | None => {}
        }
        while let Some(inverse) = self.inverses.pop() {
            let Ok(_) = self.model.apply(&inverse) else {
                panic!("{inverse:?} does not apply");
            };
            self.transition(inverse)?;
        }
        if self.start.model().ok().as_ref() != Some(&self.model) {
            self.record(Symptom {
                witness: Witness::MutationInversePairing,
                subject: String::from("undoing every edit did not restore the model"),
                details: format!("{:#?}", self.model),
                context: None,
            });
        }
        let restored =
            self.incremental_graph.mismatches(&baseline.incremental, ["restored", "first"]);
        for mismatch in restored {
            if !self.mismatched.contains(&mismatch.place) {
                self.record(Symptom {
                    witness: Witness::ArtifactRestoration,
                    ..Symptom::from(mismatch)
                });
            }
        }
        let restored = self.build_reference(ReferenceKind::Clean, CleanPoint::Restored)?;
        for mismatch in restored.mismatches(&baseline.clean, ["restored", "first"]) {
            self.record(Symptom {
                witness: Witness::CleanBuildAgreement,
                context: Some(String::from(
                    "the first clean build against one after undoing every edit",
                )),
                ..Symptom::from(mismatch)
            });
        }
        Ok(())
    }

    fn transition(&mut self, edit: Edit) -> Result<(), Ended> {
        let failures = self.log.borrow().failures.len();
        self.last = Some(self.last.map_or(Transition::FIRST, Transition::next));
        let mut interruptions = Vec::new();
        for part in edit.parts() {
            match part {
                Edit::DamageCache(krate, damage) => {
                    let (krate, damage) = (*krate, *damage);
                    let hit = self.damage(krate, damage);
                    self.log.borrow_mut().damages.push((damage, hit));
                    match hit {
                        Hit::Damaged => {}
                        Hit::NothingToDamage => continue,
                    }
                    self.owe(krate);
                    let key = self.cache_key(krate);
                    let cache = self.caches.get_mut(&key).expect("a build made the session");
                    cache.contents = match (&cache.contents, damage) {
                        (Contents::Intact(_), Damage::Truncated(_)) => Contents::Corrupt,
                        (Contents::Corrupt | Contents::Unclear, _) | (_, Damage::Truncated(_)) => {
                            Contents::Unclear
                        }
                        (Contents::Intact(_) | Contents::Damaged, _) => Contents::Damaged,
                    };
                }
                Edit::InterruptBuild(krate, point) => {
                    self.owe(*krate);
                    interruptions.push((*krate, *point));
                }
                _ => {}
            }
        }
        self.build_all(&interruptions, failures)
    }

    fn build_all(
        &mut self,
        interruptions: &[(Crate, KillPoint)],
        first_failure: usize,
    ) -> Result<(), Ended> {
        self.sources = self.write_sources();
        let sources = self.sources.clone();
        let previous_sources = std::mem::replace(&mut self.lane_mut().sources, sources);
        let changed_sources: Vec<(Crate, Utf8PathBuf)> = changes(&previous_sources, &self.sources)
            .map(|(path, source)| (source.krate, path.clone()))
            .collect();
        let mut changed: FxHashSet<Utf8PathBuf> =
            changed_sources.iter().map(|(_, path)| path.clone()).collect();

        let mut steps = Vec::new();
        let mut built = Vec::new();
        let mut rejected = None;
        let mut crates = Crate::BUILD_ORDER.into_iter();
        for krate in crates.by_ref() {
            let required = self.required_changes(krate, &changed_sources, &changed);
            let cache = self.caches.get(&self.cache_key(krate));
            let previous = self.previous_session(krate, cache);
            let expected = self.expected_metadata(krate, &previous);
            let site = Site::Incremental { expected };
            for (_, point) in interruptions.iter().filter(|(killed, _)| *killed == krate) {
                self.interrupt(krate, site, *point)?;
            }
            let (observed, decision) = self.schedule(krate, &changed);
            steps.push(Step { krate, required, observed, decision });
            match decision {
                Decision::Skip => {
                    built.push(Arc::clone(&self.lane().published[&krate].build));
                    continue;
                }
                Decision::Run => {}
            }

            let session_before = self.finished_session(krate);
            let mut build = self.compile_incremental(krate, expected)?;
            match cache.map(|cache| (&cache.contents, &cache.flags)) {
                Some((Contents::Corrupt, flags)) => {
                    let warning = match (self.fault, build.take_corruption_warning()) {
                        (Some(Fault::SilentCorruption), _) => CorruptionWarning::Missing,
                        (_, warning) => warning,
                    };
                    match warning {
                        CorruptionWarning::Present => {}
                        CorruptionWarning::Missing
                            if interruptions.iter().any(|(killed, _)| *killed == krate)
                                || *flags != self.flags(krate) => {}
                        CorruptionWarning::Missing => self.record(Symptom {
                            witness: Witness::DamageReported,
                            subject: format!(
                                "`{}` doesn't warn about its corrupt cache",
                                krate.name()
                            ),
                            details: format!("{build:#?}"),
                            context: None,
                        }),
                    }
                }
                Some((Contents::Unclear, _)) => {
                    build.take_corruption_warning();
                }
                Some((Contents::Intact(_) | Contents::Damaged, _)) | None => {}
            }
            if self.fault == Some(Fault::CompileTwice(krate)) {
                build = self.compile_incremental(krate, expected)?;
            }

            match build {
                Build::Built { diagnostics, units } => {
                    let codegen_units = self.model.session.untracked.codegen_units;
                    for symptom in check_units(krate, &previous, codegen_units, &units) {
                        self.record(symptom);
                    }
                    let (build, previous) = self.publish(krate, site, diagnostics, &units)?;
                    let nothing = FxIndexMap::default();
                    let previous = previous
                        .as_ref()
                        .map_or(&nothing, |published| &published.build.outputs.artifacts);
                    let artifacts = changes(previous, &build.outputs.artifacts);
                    changed.extend(artifacts.map(|(name, _)| self.lane().dir.join(name)));
                    built.push(build);
                }
                Build::Rejected { diagnostics } => {
                    self.owe(krate);
                    let CrateFlags { tracked, untracked, lto, emission, .. } =
                        self.model.session.crate_flags(krate);
                    let modes = (lto, tracked.opt_level, untracked.codegen_units, emission);
                    match (self.finished_session(krate), modes) {
                        (session, _) if session == session_before => {}
                        // rustc finishes the session before LTO, and optimized builds use thin LTO
                        // between the codegen units of a crate that has several.
                        (Some(session), (Lto::Thin | Lto::Fat, _, _, Emission::Code))
                        | (
                            Some(session),
                            (
                                _,
                                OptLevel::One
                                | OptLevel::Two
                                | OptLevel::Three
                                | OptLevel::Size
                                | OptLevel::MinSize,
                                CodegenUnits::Default | CodegenUnits::Four,
                                Emission::Code,
                            ),
                        ) => self.save_cache(krate, &session, None),
                        (session, _) => self.record(Symptom {
                            witness: Witness::OutputsWritten,
                            subject: format!("`{}` failed but finished its session", krate.name()),
                            details: format!("{session:?}"),
                            context: None,
                        }),
                    }
                    rejected = Some(End::Rejected { krate, diagnostics });
                    break;
                }
            }
        }
        for krate in crates {
            self.owe(krate);
        }
        for symptom in check_scheduling(&steps) {
            self.record(symptom);
        }

        let end = rejected.unwrap_or_else(|| self.finish(&self.lane().dir));
        let graph = Graph { built, end };
        let clean = self.reference(CleanPoint::At(self.last))?;
        self.mismatched = self.compare_with_clean(&graph, &clean)?;
        self.check_model(&clean)?;
        self.incremental_graph = Arc::new(graph);
        self.continue_after(first_failure)
    }

    fn previous_session<'c>(&self, krate: Crate, cache: Option<&'c Cache>) -> PreviousSession<'c> {
        let Some(Cache { contents, first_unit, .. }) = cache else {
            return PreviousSession::Absent;
        };
        let finalized = match contents {
            Contents::Intact(finalized) => finalized,
            Contents::Damaged | Contents::Corrupt | Contents::Unclear => {
                return PreviousSession::Discarded;
            }
        };
        let current = CrateInputs::of(&self.model, krate, &self.lane().dir);
        let tracked = |inputs: &CrateInputs| {
            let CrateFlags {
                tracked,
                untracked: _,
                edition,
                output,
                emission,
                lto,
                extra_cfg: _,
                cfg_names: _,
                target,
            } = inputs.flags;
            (tracked, edition, output, emission, lto, target)
        };
        if tracked(finalized) != tracked(&current) {
            return PreviousSession::Discarded;
        }
        let surroundings = |inputs: &CrateInputs| (inputs.environment, inputs.flags.cfg_names);
        let delta = if finalized.own != current.own {
            InputDelta::OwnSource
        } else if finalized.upstream != current.upstream
            || surroundings(finalized) != surroundings(&current)
        {
            InputDelta::Surroundings
        } else if finalized.out_dir != current.out_dir {
            InputDelta::Directory
        } else {
            InputDelta::Unchanged
        };
        PreviousSession::Loaded { delta, finalized, first_unit: first_unit.as_deref() }
    }

    fn expected_metadata(
        &self,
        krate: Crate,
        previous: &PreviousSession<'_>,
    ) -> Option<MetadataState> {
        match self.model.outcome(self.start.mir) {
            Outcome::Rejected { krate: rejected } if krate >= rejected => {
                return None;
            }
            Outcome::Rejected { krate: _ } | Outcome::Runs { probe: _ } | Outcome::Checks => {}
        }
        match krate.kind() {
            CrateKind::Library => {}
            CrateKind::ProcMacro | CrateKind::Binary => return None,
        }
        match previous {
            PreviousSession::Absent => None,
            PreviousSession::Discarded => Some(MetadataState::Discarded),
            PreviousSession::Loaded { delta, .. } => match delta {
                InputDelta::OwnSource => Some(MetadataState::Changed),
                InputDelta::Surroundings | InputDelta::Directory => None,
                InputDelta::Unchanged => Some(MetadataState::Reused),
            },
        }
    }

    fn compile(&self, krate: Crate, site: Site) -> Result<Build, BuildFailure> {
        let output = self.command(krate, site).run_unchecked();
        Build::from_output(&output, &self.out_dir(site))
    }

    fn compile_incremental(
        &self,
        krate: Crate,
        expected: Option<MetadataState>,
    ) -> Result<Build, Ended> {
        let lose_cache = || {
            let cache = self.cache_dir(krate);
            if self.fault == Some(Fault::LoseCache(krate)) && cache.exists() {
                rfs::remove_dir_all(cache);
            }
        };
        let site = Site::Incremental { expected };
        lose_cache();
        let failure = match self.compile(krate, site) {
            Ok(build) => return Ok(build),
            Err(failure) => failure,
        };
        match (&failure, expected) {
            (BuildFailure::UnexpectedIncrementalState { diagnostics: _ }, Some(_)) => {
                self.record(failure.symptom(krate, site));
            }
            (_, _) => return Err(self.stop(failure.symptom(krate, site))),
        }
        let site = Site::Incremental { expected: None };
        lose_cache();
        self.compile(krate, site).map_err(|failure| self.stop(failure.symptom(krate, site)))
    }

    fn check_observations(&self, build: &CrateBuild) -> Vec<Symptom> {
        let CrateBuild { krate, diagnostics: _, outputs } = build;
        let krate = *krate;
        let observed = &outputs.dep_info;
        let artifacts = self
            .model
            .upstream(krate)
            .into_iter()
            .flat_map(|provider| self.consumed_artifacts(krate, provider));
        let files = self.model.files(krate);
        let used = files.iter().map(|(name, _)| Utf8Path::new(name)).filter(|path| {
            let module = match (path.file_stem(), path.parent().and_then(Utf8Path::file_name)) {
                (Some("mod"), Some(directory)) => directory,
                (stem, _) => stem.unwrap(),
            };
            let uses = [format!("mod {module};"), format!("{}\"", path.file_name().unwrap())];
            module == krate.name()
                || files.iter().any(|(_, text)| uses.iter().any(|item| text.contains(item)))
        });
        let mut symptoms = Vec::new();
        for path in artifacts.chain(used.map(|name| self.src.join(name))) {
            if !observed.files.contains(&in_out_dir(&path, &self.lane().dir)) {
                symptoms.push(Symptom {
                    witness: Witness::ObservationRecorded,
                    subject: format!(
                        "`{}` doesn't record {}",
                        krate.name(),
                        path.file_name().unwrap()
                    ),
                    details: format!("{:#?}", observed.files),
                    context: None,
                });
            }
        }
        match (self.model.environment_use(krate), &observed.environment) {
            (EnvironmentUse::Read, Some(_)) | (EnvironmentUse::Unread, None) => {}
            (expected, recorded) => symptoms.push(Symptom {
                witness: Witness::ObservationRecorded,
                subject: format!("`{}` records its use of the environment wrongly", krate.name()),
                details: format!("expected {expected:?} but the record is {recorded:?}"),
                context: None,
            }),
        }
        symptoms
    }

    fn compare_with_clean(&self, incremental: &Graph, clean: &Graph) -> Result<Vec<String>, Ended> {
        let mut mismatches = incremental.mismatches(clean, ["incremental", "clean"]);
        let places = mismatches.iter().map(|mismatch| mismatch.place.clone()).collect();
        if mismatches.is_empty() {
            return Ok(places);
        }
        let again = self.build_reference(ReferenceKind::Clean, CleanPoint::Again(self.last))?;
        let unstable = clean.mismatches(&again, ["first clean", "second clean"]);
        mismatches.retain(|mismatch| {
            !unstable
                .iter()
                .any(|other| (&other.place, &other.kind) == (&mismatch.place, &mismatch.kind))
        });
        for mismatch in unstable {
            self.record(Symptom {
                witness: Witness::CleanBuildAgreement,
                context: Some(String::from("two clean builds of the same sources")),
                ..Symptom::from(mismatch)
            });
        }
        let TrackedFlags { opt_level, debug_info, .. } = self.model.session.tracked;
        for mismatch in mismatches {
            let mut symptom = Symptom::from(mismatch);
            if symptom.witness == Witness::CleanIncrementalCodegenEquality {
                symptom
                    .subject
                    .push_str(&format!(" (opt-level {opt_level:?}, debuginfo {debug_info:?})"));
            }
            self.record(symptom);
        }
        Ok(places)
    }

    fn required_changes(
        &self,
        krate: Crate,
        changed_sources: &[(Crate, Utf8PathBuf)],
        changed: &FxHashSet<Utf8PathBuf>,
    ) -> Vec<Change> {
        let Some(published) = self.lane().published.get(&krate) else {
            return vec![Change::Owed];
        };
        let mut required = Vec::new();
        match published.standing {
            Standing::Owed => required.push(Change::Owed),
            Standing::Current => {}
        }
        let sources = changed_sources.iter().filter(|(owner, _)| *owner == krate);
        required.extend(sources.map(|(_, path)| Change::Path(path.clone())));
        for provider in self.model.upstream(krate) {
            let artifacts = self.consumed_artifacts(krate, provider).into_iter();
            required.extend(artifacts.filter(|path| changed.contains(path)).map(Change::Path));
        }
        match self.model.environment_use(krate) {
            EnvironmentUse::Read if published.environment != self.model.environment => {
                required.push(Change::Environment);
            }
            EnvironmentUse::Read | EnvironmentUse::Unread => {}
        }
        if published.settings != Settings::of(&self.model, krate) {
            required.push(Change::Flags);
        }
        required
    }

    fn write_sources(&self) -> FxIndexMap<Utf8PathBuf, Source> {
        let mut sources = FxIndexMap::default();
        for krate in Crate::BUILD_ORDER {
            for (name, text) in self.model.files(krate) {
                let text = match (self.fault, self.last) {
                    (Some(Fault::Rewrite { from, to }), Some(_)) => text.replace(from, to),
                    (_, _) => text,
                };
                let path = self.src.join(name);
                rfs::create_dir_all(path.parent().unwrap());
                rfs::write(&path, &text);
                sources.insert(path, Source { krate, bytes: text.into_bytes() });
            }
        }
        for path in self.sources.keys().filter(|path| !sources.contains_key(*path)) {
            rfs::remove_file(path);
        }
        sources
    }

    fn consumed_artifacts(&self, consumer: Crate, provider: Crate) -> Vec<Utf8PathBuf> {
        let dir = &self.lane().dir;
        let rmeta = dir.join(provider.metadata_file());
        let rlib = dir.join(rust_lib_name(provider.name()));
        let CrateFlags { emission, output, .. } = self.model.session.crate_flags(consumer);
        match (provider.kind(), consumer.kind()) {
            (CrateKind::ProcMacro, _) => vec![dir.join(dynamic_lib_name(provider.name()))],
            (_, CrateKind::ProcMacro) => vec![rmeta],
            _ if emission == Emission::Metadata => vec![rmeta],
            (_, CrateKind::Library) => match output {
                Output::Library => vec![rmeta],
                Output::LibraryAndDylib | Output::LibraryAndRustDylib => vec![rmeta, rlib],
            },
            (_, CrateKind::Binary) => vec![rmeta, rlib],
        }
    }

    fn dep_info(&self, krate: Crate, site: Site, text: &str) -> DepInfo {
        let parse = |text: &str| match text.parse::<MakeDepInfo>() {
            Ok(MakeDepInfo(files)) => files,
            Err(err) => {
                panic!("malformed dependency information of `{}` in {site:?}: {err}", krate.name())
            }
        };
        let mut files = parse(text);
        let rules = text.lines().filter(|line| !line.ends_with(':'));
        let prerequisites = parse(&rules.collect::<Vec<&str>>().join("\n"));
        if files != prerequisites {
            self.record(Symptom {
                witness: Witness::ObservationRecorded,
                subject: format!("`{}` has two different lists of files", krate.name()),
                details: format!("prerequisites: {prerequisites:#?}\nrules for files: {files:#?}"),
                context: Some(format!("in {site:?}")),
            });
        }
        if self.fault == Some(Fault::PhantomInput) {
            files.insert(self.src.join("phantom.rs"));
        }
        for file in files.iter().filter(|file| !file.exists()) {
            self.record(Symptom {
                witness: Witness::ObservationRecorded,
                subject: format!("`{}` records a file that doesn't exist", krate.name()),
                details: file.to_string(),
                context: Some(format!("in {site:?}")),
            });
        }
        let recorded = files.iter().filter(|path| match (self.fault, site) {
            (Some(Fault::UnrecordedArtifacts), Site::Incremental { expected: _ }) => {
                !path.starts_with(&self.lane().dir)
            }
            (Some(Fault::UnrecordedSource(name)), Site::Incremental { expected: _ }) => {
                path.file_name() != Some(name)
            }
            (_, _) => true,
        });
        let environment = text.lines().find_map(|line| {
            let variable = line.strip_prefix("# env-dep:FUZZ_ENV")?;
            Some(variable.strip_prefix('=').map(str::to_owned))
        });
        let out_dir = self.out_dir(site);
        let files = recorded.map(|path| in_out_dir(path, &out_dir)).collect();
        DepInfo { files, environment }
    }

    fn schedule(&self, krate: Crate, changed: &FxHashSet<Utf8PathBuf>) -> (Vec<Change>, Decision) {
        let published = self.lane().published.get(&krate);
        let mut observed = Vec::new();
        match published {
            None | Some(Published { standing: Standing::Owed, .. }) => {
                observed.push(Change::Owed);
            }
            Some(published) => {
                let recorded = &published.build.outputs.dep_info;
                let paths = changed
                    .iter()
                    .filter(|path| recorded.files.contains(&in_out_dir(path, &self.lane().dir)));
                observed.extend(paths.cloned().map(Change::Path));
                match &recorded.environment {
                    Some(Some(value)) if *value == self.model.environment.to_string() => {}
                    Some(_) => observed.push(Change::Environment),
                    None => {}
                }
                if published.flags != self.flags(krate) {
                    observed.push(Change::Flags);
                }
            }
        }
        observed.retain(|change| match (self.fault, change) {
            (Some(Fault::BlindToArtifacts), Change::Path(path)) => path.starts_with(&self.src),
            (Some(Fault::BlindToDeletedFiles), Change::Path(path)) => path.exists(),
            (Some(Fault::BlindToFlags), Change::Flags) => false,
            (Some(Fault::BlindToEnvironment), Change::Environment) => false,
            (_, _) => true,
        });
        let decision = match (self.fault, published, &observed[..]) {
            (Some(Fault::RebuildEverything), _, _) => Decision::Run,
            (Some(Fault::SkipCrate(skipped)), Some(_), _) if skipped == krate => Decision::Skip,
            (_, _, []) => Decision::Skip,
            (_, _, [_, ..]) => Decision::Run,
        };
        (observed, decision)
    }

    fn check_model(&self, clean: &Graph) -> Result<(), Ended> {
        let (subject, details) = match (self.model.outcome(self.start.mir), &clean.end) {
            (Outcome::Checks, End::Checked) => return Ok(()),
            (Outcome::Checks, End::Ran(_)) | (Outcome::Runs { probe: _ }, End::Checked) => {
                panic!("the graph ends in another way than its flow does")
            }
            (Outcome::Runs { probe: expected }, End::Ran(Probe::Printed(printed))) => {
                if *printed != expected {
                    return Err(self.stop(Symptom {
                        witness: Witness::ModelProbeAgreement,
                        subject: changed_lines(printed, &expected),
                        details: format!(
                            "the binary printed:\n{printed}\nthe model expects:\n{expected}"
                        ),
                        context: None,
                    }));
                }
                return Ok(());
            }
            (Outcome::Runs { probe: _ }, End::Ran(Probe::Failed { stderr })) => {
                return Err(self.stop(Symptom {
                    witness: Witness::ModelProbeAgreement,
                    subject: String::from("the binary failed"),
                    details: stderr.clone(),
                    context: None,
                }));
            }
            (Outcome::Rejected { krate: expected }, End::Rejected { krate, diagnostics }) => {
                if expected == *krate {
                    return Ok(());
                }
                let (expected, krate) = (expected.name(), krate.name());
                (
                    format!(
                        "`{krate}` was rejected instead of `{expected}`: {}",
                        diagnostics.errors()
                    ),
                    diagnostics.to_string(),
                )
            }
            (
                Outcome::Runs { probe: _ } | Outcome::Checks,
                End::Rejected { krate, diagnostics },
            ) => (
                format!("`{}` was rejected: {}", krate.name(), diagnostics.errors()),
                diagnostics.to_string(),
            ),
            (Outcome::Rejected { krate }, End::Ran(_) | End::Checked) => {
                (format!("`{}` was not rejected", krate.name()), String::new())
            }
        };
        Err(self.stop(Symptom {
            witness: Witness::ModelOutcomeAgreement,
            subject,
            details,
            context: None,
        }))
    }

    fn reference(&mut self, point: CleanPoint) -> Result<Arc<Graph>, Ended> {
        if let Some((_, graph)) = self.references.iter().find(|(model, _)| *model == self.model) {
            return Ok(Arc::clone(graph));
        }
        let clean = Arc::new(self.build_reference(ReferenceKind::Clean, point)?);
        let plain = self.build_reference(ReferenceKind::Plain, point)?;
        for mismatch in clean.mismatches(&plain, ["incremental", "plain"]) {
            match mismatch.witness {
                Witness::CleanIncrementalCodegenEquality
                | Witness::CleanIncrementalMetadataEquality => {}
                _ => self.record(Symptom {
                    witness: Witness::PlainBuildAgreement,
                    ..Symptom::from(mismatch)
                }),
            }
        }
        self.references.push((self.model.clone(), Arc::clone(&clean)));
        Ok(clean)
    }

    fn build_reference(&self, kind: ReferenceKind, point: CleanPoint) -> Result<Graph, Ended> {
        let site = Site::Reference { kind, point };
        let mut built = Vec::new();
        for krate in Crate::BUILD_ORDER {
            let build = self.compile(krate, site);
            match build.map_err(|failure| self.stop(failure.symptom(krate, site)))? {
                Build::Built { diagnostics, units: _ } => {
                    let outputs = self.outputs(krate, site)?;
                    built.push(Arc::new(CrateBuild { krate, diagnostics, outputs }));
                }
                Build::Rejected { diagnostics } => {
                    return Ok(Graph { built, end: End::Rejected { krate, diagnostics } });
                }
            }
        }
        Ok(Graph { built, end: self.finish(&self.out_dir(site)) })
    }

    fn finish(&self, out_dir: &Utf8Path) -> End {
        match self.model.session.flow {
            Flow::Build => End::Ran(self.probe(out_dir)),
            Flow::CheckSharing | Flow::CheckApart => End::Checked,
        }
    }

    fn probe(&self, out_dir: &Utf8Path) -> Probe {
        let binary = cmd(out_dir.join(bin_name("c"))).run_unchecked();
        if !binary.status().success() {
            return Probe::Failed { stderr: binary.invalid_stderr_utf8() };
        }
        let mut printed = binary.invalid_stdout_utf8();
        match self.model.session.d_output {
            Output::Library => {}
            Output::LibraryAndDylib | Output::LibraryAndRustDylib => {
                let call = cmd(std::env::current_exe().unwrap())
                    .arg(CALL_EXPORTED)
                    .arg(out_dir.join(dynamic_lib_name("d")))
                    .run_unchecked();
                if !call.status().success() {
                    return Probe::Failed { stderr: call.invalid_stderr_utf8() };
                }
                printed.push_str(&format!("exported {}", call.invalid_stdout_utf8()));
            }
        }
        Probe::Printed(printed)
    }

    fn outputs(&self, krate: Crate, site: Site) -> Result<BuildOutputs, Ended> {
        let out_dir = self.out_dir(site);
        let name = krate.name();
        if self.fault == Some(Fault::LoseMetadata(krate)) {
            rfs::remove_file(out_dir.join(krate.metadata_file()));
        }
        let read = |file: String| match std::fs::read(out_dir.join(&file)) {
            Ok(bytes) => Ok((file, bytes)),
            Err(error) => Err(self.stop(Symptom {
                witness: Witness::OutputsWritten,
                subject: format!("`{name}` compiled without writing {file}"),
                details: error.to_string(),
                context: Some(format!("in {site:?}")),
            })),
        };
        let CrateFlags { emission, output, .. } = self.model.session.crate_flags(krate);
        let names = match krate.kind() {
            CrateKind::Library | CrateKind::Binary if emission == Emission::Metadata => {
                vec![krate.metadata_file()]
            }
            CrateKind::Library => {
                let mut names = vec![krate.metadata_file(), rust_lib_name(name)];
                match output {
                    Output::Library => {}
                    Output::LibraryAndDylib | Output::LibraryAndRustDylib => {
                        names.push(dynamic_lib_name(name));
                    }
                }
                names
            }
            CrateKind::ProcMacro => vec![dynamic_lib_name(name)],
            CrateKind::Binary => vec![bin_name(name)],
        };
        let artifacts = names.into_iter().map(read).collect::<Result<FxIndexMap<_, _>, Ended>>()?;
        let mir = match self.start.mir {
            MirEmission::Emitted => {
                let (_, mir) = read(format!("{name}.mir"))?;
                Some(MirDump::new(&String::from_utf8(mir).unwrap()))
            }
            MirEmission::Omitted => None,
        };
        let (_, dep_info) = read(format!("{name}.d"))?;
        let dep_info = self.dep_info(krate, site, &String::from_utf8(dep_info).unwrap());
        Ok(BuildOutputs { artifacts, mir, dep_info })
    }
}

impl From<Mismatch> for Symptom {
    fn from(mismatch: Mismatch) -> Symptom {
        let Mismatch { witness, place, kind, details } = mismatch;
        Symptom { witness, subject: format!("{place}: {kind}"), details, context: None }
    }
}

impl BuildFailure {
    pub(crate) fn symptom(self, krate: Crate, site: Site) -> Symptom {
        let name = krate.name();
        let (witness, subject, details) = match self {
            BuildFailure::Crashed { summary, stderr } => {
                (Witness::IncrementalCompilation, format!("`{name}` crashed: {summary}"), stderr)
            }
            BuildFailure::UnexpectedIncrementalState { diagnostics } => (
                Witness::ExpectedIncrementalState,
                format!("`{name}`: {}", diagnostics.errors()),
                diagnostics.to_string(),
            ),
        };
        Symptom { witness, subject, details, context: Some(format!("in {site:?}")) }
    }
}

fn check_units(
    krate: Crate,
    previous: &PreviousSession<'_>,
    codegen_units: CodegenUnits,
    units: &[Unit],
) -> Vec<Symptom> {
    let PreviousSession::Loaded { delta, finalized, first_unit } = previous else {
        return Vec::new();
    };
    if finalized.flags.untracked.codegen_units != codegen_units {
        return Vec::new();
    }
    let mut generated = FxIndexMap::<&str, Vec<&Unit>>::default();
    for unit in units {
        match unit.reuse {
            UnitReuse::Reused => continue,
            UnitReuse::Generated => {}
        }
        let subject = match (delta, &unit.items[..]) {
            (InputDelta::Directory, _) => "units because the output directory changed",
            (_, [item]) if item == FIXED_FN => match rank_change(unit, *first_unit, units) {
                RankChange::BecameFirst | RankChange::NoLongerFirst => {
                    "the unit that no edit changes because another unit was or is the first"
                }
                RankChange::None => "the unit that no edit changes",
            },
            (InputDelta::Unchanged, _) => "units although nothing changed",
            (InputDelta::OwnSource | InputDelta::Surroundings, _) => continue,
        };
        generated.entry(subject).or_default().push(unit);
    }
    let symptoms = generated.into_iter().map(|(subject, generated)| Symptom {
        witness: Witness::CodegenUnitReuse,
        subject: format!("`{}` generates {subject}", krate.name()),
        details: match generated.len() {
            len if len == units.len() => String::from("no unit was reused"),
            _ => format!("{generated:#?}"),
        },
        context: None,
    });
    symptoms.collect()
}

fn check_scheduling(steps: &[Step]) -> Vec<Symptom> {
    let mut symptoms = Vec::new();
    for Step { krate, required, observed, decision } in steps {
        let name = krate.name();
        let subject = match (decision, &required[..]) {
            (Decision::Skip, []) | (Decision::Run, [_, ..]) => continue,
            (Decision::Skip, [_, ..]) => format!("`{name}` was skipped although an input changed"),
            (Decision::Run, []) => format!("`{name}` was built although no input changed"),
        };
        symptoms.push(Symptom {
            witness: Witness::EdgeLocalScheduling,
            subject,
            details: format!("observed {observed:?} but required {required:?}"),
            context: None,
        });
    }
    symptoms
}

fn in_out_dir(path: &Utf8Path, out_dir: &Utf8Path) -> String {
    match path.strip_prefix(out_dir) {
        Ok(rest) => format!("$OUT_DIR/{rest}"),
        Err(_) => path.to_string(),
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RankChange {
    BecameFirst,
    NoLongerFirst,
    None,
}

pub(crate) fn rank_change(unit: &Unit, previous_first: Option<&str>, units: &[Unit]) -> RankChange {
    let Some(previous_first) = previous_first else { return RankChange::None };
    match (previous_first == unit.name, first_unit(units) == Some(&unit.name)) {
        (false, true) => RankChange::BecameFirst,
        (true, false) => RankChange::NoLongerFirst,
        (true, true) | (false, false) => RankChange::None,
    }
}

fn first_unit(units: &[Unit]) -> Option<&str> {
    units.iter().map(|unit| unit.name.as_str()).min()
}

fn changes<'a, K: Hash + Eq, V: PartialEq>(
    previous: &'a FxIndexMap<K, V>,
    current: &'a FxIndexMap<K, V>,
) -> impl Iterator<Item = (&'a K, &'a V)> {
    let written = current.iter().filter(|(key, value)| previous.get(*key) != Some(value));
    let removed = previous.iter().filter(|(key, _)| !current.contains_key(*key));
    written.chain(removed)
}
