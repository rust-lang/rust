use std::ffi::{OsStr, OsString};

use run_make_support::camino::{Utf8Path, Utf8PathBuf};
use run_make_support::{Rustc, dynamic_lib_name, rfs, rust_lib_name, rustc};

use crate::case::MirEmission;
use crate::history::History;
use crate::model::{
    CfgNames, CodegenFlag, CodegenUnits, Crate, CrateFlags, CrateKind, DeadCodeLint, DebugInfo,
    Edition, Emission, ExtraCfg, Flow, Lto, MetadataState, OldIdentity, OptLevel, Output,
    OverflowChecks, PanicStrategy, SplitDebugInfo, TempFiles, Threads, TrackedFlags, Transition,
    UnstableOptions, UntrackedFlags,
};
use crate::self_test::Fault;

impl History<'_> {
    pub(crate) fn out_dir(&self, site: Site) -> Utf8PathBuf {
        match site {
            Site::Incremental { expected: _ } => self.lane().dir.clone(),
            Site::Reference { kind, point } => {
                let kind = match kind {
                    ReferenceKind::Clean => "clean",
                    ReferenceKind::Plain => "plain",
                };
                let build = |last: Option<Transition>| {
                    last.map_or(String::from("baseline"), |last| last.to_string())
                };
                self.root().join(match point {
                    CleanPoint::At(last) => format!("{kind}-{}", build(last)),
                    CleanPoint::Again(last) => format!("{kind}-{}-again", build(last)),
                    CleanPoint::Restored => format!("{kind}-restored"),
                })
            }
        }
    }

    pub(crate) fn cache_dir(&self, krate: Crate) -> Utf8PathBuf {
        let flow = match self.model.session.flow {
            Flow::Build | Flow::CheckSharing => Flow::Build,
            Flow::CheckApart => Flow::CheckApart,
        };
        self.lanes[&flow].dir.join(format!("cache-{}", krate.name()))
    }

    pub(crate) fn flags(&self, krate: Crate) -> Vec<OsString> {
        if self.fault == Some(Fault::ForgetFlags) {
            return Vec::new();
        }
        let command = self.command(krate, Site::Incremental { expected: None }).into_raw_command();
        let target = self.model.session.crate_flags(krate).target.triple();
        command.get_args().map(OsStr::to_owned).chain(target.map(OsString::from)).collect()
    }

    pub(crate) fn command(&self, krate: Crate, site: Site) -> Rustc {
        let flags = self.model.session.crate_flags(krate);
        let name = krate.name();
        let out_dir = self.out_dir(site);
        let environment = match (self.fault, site) {
            (
                Some(Fault::UnstableCleanBuilds),
                Site::Reference { kind: ReferenceKind::Clean, point: _ },
            )
            | (
                Some(Fault::UnstableRestoredBuild),
                Site::Reference { kind: ReferenceKind::Clean, point: CleanPoint::Restored },
            )
            | (
                Some(Fault::DivergentPlainBuilds),
                Site::Reference { kind: ReferenceKind::Plain, point: _ },
            ) => out_dir.to_string(),
            (_, _) => self.model.environment.to_string(),
        };
        let mut rustc = rustc();
        rustc
            .input(self.src.join(format!("{name}.rs")))
            .crate_name(match krate {
                Crate::Old => "a",
                Crate::Island | Crate::P | Crate::A | Crate::B | Crate::D | Crate::C => name,
            })
            .edition(match flags.edition {
                Edition::E2021 => "2021",
                Edition::E2024 => "2024",
            })
            .env("FUZZ_ENV", environment)
            .out_dir(&out_dir)
            .library_search_path(&out_dir)
            .arg("-Zbinary-dep-depinfo")
            .arg("-Zquery-dep-graph")
            .arg("--error-format=json")
            .args(flags.arguments());
        if let Some(identity) = self.model.identity(krate) {
            rustc.extra_filename("-old").metadata(match identity {
                OldIdentity::Old => "old",
                OldIdentity::Older => "older",
            });
        }
        if let Some(triple) = flags.target.triple() {
            rustc.target(triple);
        }

        let install_name = format!("-Clink-arg=-Wl,-install_name,{name}");
        let oso_prefix = format!("-Clink-arg=-Wl,-oso_prefix,{out_dir}/");
        let (crate_types, emit, macos_link_args): (&[&str], _, _) =
            match (krate.kind(), flags.output) {
                (CrateKind::Library, Output::Library) => (&["rlib"], "link,metadata", vec![]),
                (CrateKind::Library, Output::LibraryAndDylib) => {
                    (&["rlib", "cdylib"], "link,metadata", vec![install_name, oso_prefix])
                }
                (CrateKind::Library, Output::LibraryAndRustDylib) => {
                    (&["rlib", "dylib"], "link,metadata", vec![install_name, oso_prefix])
                }
                (CrateKind::ProcMacro, _) => (&["proc-macro"], "link", vec![install_name]),
                (CrateKind::Binary, _) => (&["bin"], "link", vec![oso_prefix]),
            };
        for crate_type in crate_types {
            rustc.crate_type(crate_type);
        }
        if cfg!(target_os = "macos") {
            rustc.args(macos_link_args);
        }
        let emit = match flags.emission {
            Emission::Metadata => "metadata",
            Emission::Code => emit,
        };
        let mir = match self.start.mir {
            MirEmission::Emitted => ",mir",
            MirEmission::Omitted => "",
        };
        rustc.arg(format!("--emit={emit}{mir},dep-info"));
        for (name, path) in self.externs(krate, &out_dir) {
            rustc.extern_(name, path);
        }

        match site {
            Site::Incremental { expected } => {
                let cache = self.cache_dir(krate);
                rfs::create_dir_all(&cache);
                rustc
                    .incremental(cache)
                    .arg("-Zincremental-verify-ich")
                    .arg("-Zprint-mono-items=yes");
                match flags.untracked.threads {
                    Threads::Default => {}
                    Threads::Two => {
                        rustc.arg("-Zthreads=2");
                    }
                }
                if let Some(state) = expected {
                    rustc.cfg(&state.cfg_name());
                }
            }
            Site::Reference { kind: ReferenceKind::Clean, point: _ } => {
                let cache = out_dir.join(format!("cache-{name}"));
                rfs::create_dir_all(&cache);
                rustc.incremental(cache).arg("-Zincremental-verify-ich");
            }
            Site::Reference { kind: ReferenceKind::Plain, point: _ } => {
                rfs::create_dir_all(&out_dir);
                let TrackedFlags { codegen_flag, opt_level, .. } = flags.tracked;
                match (codegen_flag, opt_level) {
                    (CodegenFlag::MoreMirOptimizations, _) => {
                        rustc.arg("-Zcross-crate-inline-threshold=never");
                    }
                    (_, OptLevel::Two | OptLevel::Three) => {
                        rustc.arg("-Zinline-mir=no");
                    }
                    (_, _) => {}
                }
            }
        }
        rustc
    }

    fn externs(&self, krate: Crate, out_dir: &Utf8Path) -> Vec<(&'static str, Utf8PathBuf)> {
        let mut externs = Vec::new();
        let emission = self.model.session.crate_flags(krate).emission;
        for provider in self.model.direct_providers(krate) {
            let (name, alias) = (provider.name(), provider.extern_name());
            match provider.kind() {
                CrateKind::ProcMacro => {
                    externs.push((alias, out_dir.join(dynamic_lib_name(name))));
                }
                CrateKind::Library => {
                    externs.push((alias, out_dir.join(provider.metadata_file())));
                    match emission {
                        Emission::Metadata => {}
                        Emission::Code => externs.push((alias, out_dir.join(rust_lib_name(name)))),
                    }
                }
                CrateKind::Binary => panic!("nothing depends on a binary"),
            }
        }
        externs
    }
}

impl CrateFlags {
    fn arguments(&self) -> Vec<&'static str> {
        let CrateFlags {
            tracked:
                TrackedFlags {
                    overflow_checks,
                    dead_code,
                    unstable_options,
                    opt_level,
                    debug_info,
                    split_debug_info,
                    codegen_flag,
                    panic,
                },
            untracked: UntrackedFlags { save_temps, codegen_units, threads: _ },
            edition: _,
            output: _,
            emission: _,
            lto,
            extra_cfg,
            cfg_names,
            target: _,
        } = *self;
        let flags: [&[&str]; 13] = [
            match debug_info {
                DebugInfo::None => &[],
                DebugInfo::LineTables => &["-Cdebuginfo=line-tables-only"],
                DebugInfo::Limited => &["-Cdebuginfo=1"],
                DebugInfo::Full => &["-Cdebuginfo=2"],
            },
            match save_temps {
                TempFiles::Deleted => &[],
                TempFiles::Kept => &["-Csave-temps"],
            },
            match unstable_options {
                UnstableOptions::Disabled => &[],
                UnstableOptions::Enabled => &["-Zunstable-options"],
            },
            match codegen_units {
                CodegenUnits::Default => &[],
                CodegenUnits::One => &["-Ccodegen-units=1"],
                CodegenUnits::Four => &["-Ccodegen-units=4"],
            },
            match overflow_checks {
                OverflowChecks::Enabled => &[],
                OverflowChecks::Disabled => &["-Coverflow-checks=no"],
            },
            match opt_level {
                OptLevel::None => &[],
                OptLevel::One => &["-Copt-level=1"],
                OptLevel::Two => &["-Copt-level=2"],
                OptLevel::Three => &["-Copt-level=3"],
                OptLevel::Size => &["-Copt-level=s"],
                OptLevel::MinSize => &["-Copt-level=z"],
            },
            match split_debug_info {
                SplitDebugInfo::Default => &[],
                SplitDebugInfo::Off => &["-Csplit-debuginfo=off"],
                SplitDebugInfo::Unpacked => &["-Csplit-debuginfo=unpacked"],
            },
            match codegen_flag {
                CodegenFlag::Default => &[],
                CodegenFlag::NoDebugAssertions => &["-Cdebug-assertions=no"],
                CodegenFlag::LegacyMangling => &["-Csymbol-mangling-version=legacy"],
                CodegenFlag::MoreMirOptimizations => &["-Zmir-opt-level=3"],
                CodegenFlag::FramePointers => &["-Cforce-frame-pointers=yes"],
                CodegenFlag::NativeCpu => &["-Ctarget-cpu=native"],
            },
            match lto {
                Lto::Default => &[],
                Lto::Thin => &["-Clto=thin"],
                Lto::Fat => &["-Clto=fat"],
            },
            match extra_cfg {
                ExtraCfg::Absent => &[],
                ExtraCfg::Present => &["--cfg", "extra"],
            },
            match cfg_names {
                CfgNames::Undeclared => &[],
                CfgNames::Declared => &["--check-cfg=cfg(extra)"],
            },
            match panic {
                PanicStrategy::Unwind => &[],
                PanicStrategy::Abort => &["-Cpanic=abort"],
            },
            match dead_code {
                DeadCodeLint::Warn => &[],
                DeadCodeLint::Allow => &["-Adead_code"],
            },
        ];
        flags.concat()
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Site {
    Incremental { expected: Option<MetadataState> },
    Reference { kind: ReferenceKind, point: CleanPoint },
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ReferenceKind {
    Clean,
    Plain,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum CleanPoint {
    At(Option<Transition>),
    Again(Option<Transition>),
    Restored,
}
