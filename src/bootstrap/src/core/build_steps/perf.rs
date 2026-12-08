use std::env::consts::EXE_EXTENSION;
use std::fmt::{Display, Formatter};
use std::path::PathBuf;

use crate::core::build_steps::compile::Sysroot;
use crate::core::build_steps::tool::{RustcPerf, Rustdoc};
use crate::core::builder::Builder;
use crate::core::config::DebuginfoLevel;
use crate::utils::exec::{BootstrapCommand, command};

#[derive(Debug, Clone, clap::Parser)]
pub struct PerfArgs {
    #[clap(subcommand)]
    cmd: PerfCommand,
}

#[derive(Debug, Clone, clap::Parser)]
enum PerfCommand {
    /// Run `profile_local eprintln`.
    /// This executes the compiler on the given benchmarks and stores its stderr output.
    Eprintln {
        #[clap(flatten)]
        opts: SharedOpts,
    },
    /// Run `profile_local samply`
    /// This executes the compiler on the given benchmarks and profiles it with `samply`.
    /// You need to install `samply`, e.g. using `cargo install --locked samply`.
    Samply {
        #[clap(flatten)]
        opts: SharedOpts,
    },
    /// Run `profile_local cachegrind`.
    /// This executes the compiler on the given benchmarks under `Cachegrind`.
    Cachegrind {
        #[clap(flatten)]
        opts: SharedOpts,
    },
    /// Run compile benchmarks with a locally built compiler.
    Benchmark {
        /// Identifier to associate benchmark results with
        #[clap(name = "benchmark-id")]
        id: String,

        #[clap(flatten)]
        opts: SharedOpts,
    },
    /// Compare the results of two previously executed benchmark runs.
    Compare {
        /// The name of the base artifact to be compared.
        base: String,

        /// The name of the modified artifact to be compared.
        modified: String,

        #[clap(long, global = true)]
        database_path: Option<String>,
    },
}

impl PerfCommand {
    fn shared_opts(&self) -> Option<&SharedOpts> {
        match self {
            PerfCommand::Eprintln { opts, .. }
            | PerfCommand::Samply { opts, .. }
            | PerfCommand::Cachegrind { opts, .. }
            | PerfCommand::Benchmark { opts, .. } => Some(opts),
            PerfCommand::Compare { .. } => None,
        }
    }
}

#[derive(Debug, Clone, clap::Parser)]
struct SharedOpts {
    /// Only benchmarks that exactly match the given name(s) will be executed.
    /// You can pass multiple names separated by commas.
    #[clap(long, global = true, value_delimiter = ',')]
    exact_match: Vec<String>,

    /// Only benchmarks starting with the given prefix(es) will be executed.
    /// You can pass multiple prefixes separated by commas.
    /// If unspecified, all benchmarks will be executed.
    #[clap(long, global = true, value_delimiter = ',')]
    include: Vec<String>,

    /// Benchmarks starting with the given prefix(es) will NOT be executed.
    /// You can pass multiple prefixes separated by commas.
    #[clap(long, global = true, value_delimiter = ',')]
    exclude: Vec<String>,

    /// Select the scenarios that should be benchmarked.
    #[clap(
        long,
        global = true,
        value_delimiter = ',',
        default_value = "Full,IncrFull,IncrUnchanged,IncrPatched"
    )]
    scenarios: Vec<Scenario>,

    /// Select the profiles that should be benchmarked.
    #[clap(long, global = true, value_delimiter = ',', default_value = "Check,Debug,Opt")]
    profiles: Vec<Profile>,

    /// Purge previously computed benchmark results matching the given parameters.
    #[clap(long, global = true)]
    purge: bool,

    #[clap(long, global = true)]
    database_path: Option<String>,

    /// Comma-separated list of thread counts for the parallel frontend. Maps directly to the
    /// `-Zthreads` rustc option. If unspecified, `rustc-perf` uses only 1.
    #[clap(long, global = true, value_delimiter = ',')]
    frontend_threads: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum)]
#[value(rename_all = "PascalCase")]
pub enum Profile {
    Check,
    Debug,
    Doc,
    DocJson,
    Opt,
    Clippy,
}

impl Display for Profile {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            Profile::Check => "Check",
            Profile::Debug => "Debug",
            Profile::Doc => "Doc",
            Profile::DocJson => "DocJson",
            Profile::Opt => "Opt",
            Profile::Clippy => "Clippy",
        };
        f.write_str(name)
    }
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
#[value(rename_all = "PascalCase")]
pub enum Scenario {
    Full,
    IncrFull,
    IncrUnchanged,
    IncrPatched,
}

impl Display for Scenario {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            Scenario::Full => "Full",
            Scenario::IncrFull => "IncrFull",
            Scenario::IncrUnchanged => "IncrUnchanged",
            Scenario::IncrPatched => "IncrPatched",
        };
        f.write_str(name)
    }
}

/// Performs profiling using `rustc-perf` on a built version of the compiler.
pub fn perf(builder: &Builder<'_>, args: &PerfArgs, trailing_args: &[String]) {
    let mut cmd = if let Some(ref custom_rustc_perf_path) = builder.rustc_perf_path {
        builder.info(&format!("using custom rustc_perf at `{}`", custom_rustc_perf_path.display()));
        let mut cmd = command("cargo");
        cmd.arg("run");
        cmd.arg("--release");
        cmd.args(["--bin", "collector"]);
        cmd.arg("--");
        cmd.current_dir(custom_rustc_perf_path);
        cmd
    } else {
        let collector = builder.ensure(RustcPerf {
            compiler: builder.compiler(0, builder.config.host_target),
            target: builder.config.host_target,
        });

        let mut cmd = command(collector.tool_path);

        // We need to set the working directory to `src/tools/rustc-perf`, so that it can find the directory
        // with compile-time benchmarks.
        cmd.current_dir(builder.src.join("src/tools/rustc-perf"));

        cmd
    };

    let rustc_perf_dir = builder.sess.tempdir().join("rustc-perf");
    let results_dir = rustc_perf_dir.join("results");
    builder.create_dir(&results_dir);

    let db_path = args
        .cmd
        .shared_opts()
        .and_then(|i| i.database_path.as_ref())
        .or(if let PerfCommand::Compare { database_path: Some(path), .. } = &args.cmd {
            Some(path)
        } else {
            None
        })
        .map(|i| PathBuf::from(i.as_str()))
        .unwrap_or_else(|| results_dir.join("results.db"));

    let is_profiling = match &args.cmd {
        PerfCommand::Eprintln { .. }
        | PerfCommand::Samply { .. }
        | PerfCommand::Cachegrind { .. } => true,
        PerfCommand::Benchmark { .. } | PerfCommand::Compare { .. } => false,
    };
    if is_profiling && builder.sess.config.rust_debuginfo_level_rustc == DebuginfoLevel::None {
        builder.info(r#"WARNING: You are compiling rustc without debuginfo, this will make profiling less useful.
Consider setting `rust.debuginfo-level = 1` in `bootstrap.toml`."#);
    }

    let prepare_rustc = || {
        let compiler = builder.compiler(builder.top_stage, builder.config.host_target);
        builder.std(compiler, builder.config.host_target);

        if let Some(opts) = args.cmd.shared_opts()
            && opts.profiles.contains(&Profile::Doc)
        {
            builder.ensure(Rustdoc { target_compiler: compiler });
        }

        let sysroot = builder.ensure(Sysroot::new(compiler));
        let mut rustc = sysroot.clone();
        rustc.push("bin");
        rustc.push("rustc");
        rustc.set_extension(EXE_EXTENSION);
        rustc
    };

    match &args.cmd {
        PerfCommand::Eprintln { opts }
        | PerfCommand::Samply { opts }
        | PerfCommand::Cachegrind { opts } => {
            cmd.arg("profile_local");
            cmd.arg(match &args.cmd {
                PerfCommand::Eprintln { .. } => "eprintln",
                PerfCommand::Samply { .. } => "samply",
                PerfCommand::Cachegrind { .. } => "cachegrind",
                _ => unreachable!(),
            });

            cmd.arg("--out-dir").arg(&results_dir);
            cmd.arg(prepare_rustc());

            apply_shared_opts(&mut cmd, opts);
            apply_config_opts(&mut cmd, builder);
            cmd.args(trailing_args);
            cmd.run(builder);

            println!("You can find the results at `{}`", results_dir.display());
        }
        PerfCommand::Benchmark { id, opts } => {
            cmd.arg("bench_local");
            cmd.arg("--db").arg(&db_path);
            cmd.arg("--id").arg(id);
            cmd.arg(prepare_rustc());

            if opts.purge {
                cmd.arg("--purge");
            }

            apply_shared_opts(&mut cmd, opts);
            apply_config_opts(&mut cmd, builder);
            cmd.args(trailing_args);
            cmd.run(builder);
        }
        PerfCommand::Compare { base, modified, database_path: _ } => {
            cmd.arg("bench_cmp");
            cmd.arg("--db").arg(&db_path);
            cmd.arg(base).arg(modified);

            cmd.args(trailing_args);
            cmd.run(builder);
        }
    }
}

fn apply_shared_opts(cmd: &mut BootstrapCommand, opts: &SharedOpts) {
    if !opts.exact_match.is_empty() {
        cmd.arg("--exact-match").arg(opts.exact_match.join(","));
    }
    if !opts.include.is_empty() {
        cmd.arg("--include").arg(opts.include.join(","));
    }
    if !opts.exclude.is_empty() {
        cmd.arg("--exclude").arg(opts.exclude.join(","));
    }
    if !opts.profiles.is_empty() {
        cmd.arg("--profiles")
            .arg(opts.profiles.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(","));
    }
    if !opts.scenarios.is_empty() {
        cmd.arg("--scenarios")
            .arg(opts.scenarios.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(","));
    }
    if !opts.frontend_threads.is_empty() {
        cmd.arg("--frontend-threads")
            .arg(opts.frontend_threads.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(","));
    }
}

fn apply_config_opts(cmd: &mut BootstrapCommand, builder: &Builder<'_>) {
    if let Some(prepare_jobs) = builder.rustc_perf_prepare_jobs {
        cmd.arg("--prepare-jobs").arg(prepare_jobs.to_string());
    }
    if let Some(benchmark_jobs) = builder.rustc_perf_benchmark_jobs {
        cmd.arg("--benchmark-jobs").arg(benchmark_jobs.to_string());
    }
}
