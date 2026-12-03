//! Compares unwinding with the LLVM backend on generated programs.
//!
//! cg_gcc lowers Rust's landing pads to GCC's structured EH, and a mistake there is a silent
//! miscompilation: a skipped or reordered destructor, or a panic that escapes `catch_unwind`. It
//! only shows for some shapes of code, at some optimization levels, and only when a panic happens
//! at the right place, which the regular test suites rarely do. This tester panics at every step
//! of many random programs and compares everything they observe with LLVM.
//!
//! Each program is built with LLVM at -Copt-level=0 as the reference and with cg_gcc at
//! -Copt-level=0 and 3, with and without MIR inlining, then run once per step with a panic at that
//! step. Every variant must print the same log and exit the same way.

use std::collections::HashMap;
use std::io::Read;
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

mod generator;

use generator::Generator;

use crate::cli::{ArgsHandler, CliParsing};
use crate::rust_tools::RustcTools;
use crate::test::TESTS_FAILED_ERROR;

const REFERENCE: &str = "llvm-O0";
const RUN_TIMEOUT: Duration = Duration::from_secs(20);

enum Backend {
    Llvm,
    Gcc,
}

struct Variant {
    name: &'static str,
    backend: Backend,
    flags: &'static [&'static str],
}

const VARIANTS: &[Variant] = &[
    Variant { name: REFERENCE, backend: Backend::Llvm, flags: &["-Copt-level=0"] },
    Variant { name: "gcc-O0", backend: Backend::Gcc, flags: &["-Copt-level=0"] },
    Variant { name: "gcc-O3", backend: Backend::Gcc, flags: &["-Copt-level=3"] },
    // Without MIR inlining, GCC inlines the small helpers itself.
    Variant {
        name: "gcc-O3-no-mir-inlining",
        backend: Backend::Gcc,
        flags: &["-Copt-level=3", "-Zinline-mir=no"],
    },
];

struct DifftestArguments {
    start: u64,
    count: u64,
    jobs: usize,
    output: PathBuf,
    print_program: Option<u64>,
}

impl Default for DifftestArguments {
    fn default() -> Self {
        Self {
            start: 1,
            count: 20,
            jobs: thread::available_parallelism().map(|jobs| jobs.get()).unwrap_or(1),
            output: PathBuf::from("build/unwinding_difftest"),
            print_program: None,
        }
    }
}

fn parse_number<T: std::str::FromStr>(option: &str, value: &str) -> Result<T, String>
where
    T::Err: std::fmt::Debug,
{
    value.parse().map_err(|error| format!("`{option}` value `{value}` is not a number: {error:?}"))
}

pub fn run<I: Iterator<Item = String>>(arguments: I) -> Result<(), String> {
    let CliParsing::Parsed(arguments) = ArgsHandler::<DifftestArguments>::new("unwinding-difftest")
        .with_arg_res("--start", "The first seed to test (default: 1)", |options, value| {
            options.start = parse_number("--start", &value)?;
            Ok(())
        })
        .with_arg_res("--count", "The number of seeds to test (default: 20)", |options, value| {
            options.count = parse_number("--count", &value)?;
            Ok(())
        })
        .with_arg_res("-j", "The number of seeds tested in parallel", |options, value| {
            options.jobs = parse_number("-j", &value)?;
            Ok(())
        })
        .with_arg_res("--jobs", "The number of seeds tested in parallel", |options, value| {
            options.jobs = parse_number("--jobs", &value)?;
            Ok(())
        })
        .with_arg(
            "--output",
            "The directory where mismatching programs are kept (default: build/unwinding_difftest)",
            |options, value| options.output = value.into(),
        )
        .with_arg_res(
            "--print-program",
            "Print the program of a seed instead of testing",
            |options, value| {
                options.print_program = Some(parse_number("--print-program", &value)?);
                Ok(())
            },
        )
        .parse_args(arguments)?
    else {
        return Ok(());
    };
    if let Some(seed) = arguments.print_program {
        println!("{}", Generator::new(seed).program());
        return Ok(());
    }
    let DifftestArguments { start, count, jobs, output, .. } = arguments;

    let output = std::path::absolute(&output)
        .map_err(|error| format!("Failed to get the path of `{}`: {error:?}", output.display()))?;
    let compilers = Compilers::new()?;
    let next_seed = AtomicU64::new(start);
    let end = start + count;
    let agreeing_seeds = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..jobs.max(1) {
            scope.spawn(|| {
                loop {
                    let seed = next_seed.fetch_add(1, Ordering::Relaxed);
                    if seed >= end {
                        break;
                    }
                    match check_seed(&compilers, &output, seed) {
                        Ok(None) => {
                            agreeing_seeds.fetch_add(1, Ordering::Relaxed);
                        }
                        Ok(Some(failure)) => println!("seed {seed}: {failure}"),
                        Err(error) => println!("seed {seed}: ERROR {error}"),
                    }
                }
            });
        }
    });

    let agreeing_seeds = agreeing_seeds.into_inner();
    println!("{agreeing_seeds}/{count} seeds agree with {REFERENCE}");
    if agreeing_seeds as u64 == count { Ok(()) } else { Err(TESTS_FAILED_ERROR.to_string()) }
}

/// The `rustc` commands of both backends, with the environment they run in.
struct Compilers {
    llvm: Vec<String>,
    gcc: Vec<String>,
    environment: HashMap<String, String>,
}

impl Compilers {
    fn new() -> Result<Self, String> {
        let tools = RustcTools::setup(Vec::new())?;
        let mut environment = tools.env;
        let toolchain = tools.toolchain.trim_start_matches('+').to_string();
        // `y.sh` can run outside of the repository, where `rust-toolchain.toml` is unseen.
        environment.insert("RUSTUP_TOOLCHAIN".to_string(), toolchain);
        Ok(Self { llvm: vec!["rustc".to_string()], gcc: tools.config.rustc_command, environment })
    }

    /// Build `source` into `binary`, returning the compiler output when it fails.
    fn compile(
        &self,
        variant: &Variant,
        source: &Path,
        binary: &Path,
    ) -> Result<Option<String>, String> {
        let command = match variant.backend {
            Backend::Llvm => &self.llvm,
            Backend::Gcc => &self.gcc,
        };
        let output = Command::new(&command[0])
            .args(&command[1..])
            .args(["--edition", "2021"])
            .args(variant.flags)
            .arg(source)
            .arg("-o")
            .arg(binary)
            .env_clear()
            .envs(&self.environment)
            .output()
            .map_err(|error| format!("Failed to run `{}`: {error:?}", command[0]))?;
        if output.status.success() && binary.exists() {
            return Ok(None);
        }
        Ok(Some(format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )))
    }
}

#[derive(PartialEq, Eq)]
struct RunResult {
    stdout: String,
    status: String,
}

fn describe_status(status: ExitStatus) -> String {
    #[cfg(unix)]
    if let Some(signal) = status.signal() {
        return format!("signal {signal}");
    }
    match status.code() {
        Some(code) => format!("exit {code}"),
        None => "unknown exit".to_string(),
    }
}

fn run_binary(binary: &Path, panic_at: i64) -> Result<RunResult, String> {
    let mut child = Command::new(binary)
        .arg(panic_at.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| format!("Failed to run `{}`: {error:?}", binary.display()))?;
    let mut stdout = child.stdout.take().expect("stdout is piped");
    let (sender, receiver) = mpsc::channel();
    // Reading until the end of the output is how a run is waited for, with a timeout.
    thread::spawn(move || {
        let mut output = Vec::new();
        let _ = stdout.read_to_end(&mut output);
        let _ = sender.send(output);
    });
    let Ok(stdout) = receiver.recv_timeout(RUN_TIMEOUT) else {
        let _ = child.kill();
        let _ = child.wait();
        return Ok(RunResult { stdout: String::new(), status: "timeout".to_string() });
    };
    let status = child
        .wait()
        .map_err(|error| format!("Failed to wait for `{}`: {error:?}", binary.display()))?;
    Ok(RunResult {
        stdout: String::from_utf8_lossy(&stdout).into_owned(),
        status: describe_status(status),
    })
}

/// Move a seed's directory from `work` to the output directory, so that it can be inspected.
fn keep(directory: &Path, output: &Path, seed: u64) -> Result<PathBuf, String> {
    let kept = output.join(format!("seed{seed}"));
    if kept.exists() {
        std::fs::remove_dir_all(&kept)
            .map_err(|error| format!("Failed to remove `{}`: {error:?}", kept.display()))?;
    }
    std::fs::rename(directory, &kept)
        .map_err(|error| format!("Failed to move `{}`: {error:?}", directory.display()))?;
    Ok(kept)
}

/// Test `seed`, returning a description of the failure if the variants disagree.
fn check_seed(compilers: &Compilers, output: &Path, seed: u64) -> Result<Option<String>, String> {
    let directory = output.join("work").join(format!("seed{seed}"));
    std::fs::create_dir_all(&directory)
        .map_err(|error| format!("Failed to create `{}`: {error:?}", directory.display()))?;
    let source = directory.join("program.rs");
    std::fs::write(&source, Generator::new(seed).program())
        .map_err(|error| format!("Failed to write `{}`: {error:?}", source.display()))?;

    let mut binaries = Vec::new();
    for variant in VARIANTS {
        let binary = directory.join(variant.name);
        if let Some(error) = compilers.compile(variant, &source, &binary)? {
            let report = directory.join(format!("{}.compile-error.txt", variant.name));
            std::fs::write(&report, error)
                .map_err(|error| format!("Failed to write `{}`: {error:?}", report.display()))?;
            let kept = keep(&directory, output, seed)?;
            return Ok(Some(format!("COMPILE ERROR {}, see {}", variant.name, kept.display())));
        }
        binaries.push((variant.name, binary));
    }

    let reference_binary = &binaries[0].1;
    let reference = run_binary(reference_binary, -1)?;
    let steps: i64 = reference
        .stdout
        .lines()
        .last()
        .and_then(|line| line.strip_prefix("steps:"))
        .and_then(|steps| steps.parse().ok())
        .ok_or_else(|| format!("`{}` printed no step count", reference_binary.display()))?;

    let mut reports = Vec::new();
    let mut mismatching_variants = Vec::new();
    for panic_at in 1..=steps + 1 {
        let reference = run_binary(reference_binary, panic_at)?;
        for (name, binary) in &binaries[1..] {
            let result = run_binary(binary, panic_at)?;
            if result != reference {
                reports.push(format!(
                    "== panic at {panic_at}: {name} differs from {REFERENCE}\n\
                     -- {REFERENCE} ({}):\n{}\n-- {name} ({}):\n{}\n",
                    reference.status, reference.stdout, result.status, result.stdout
                ));
                if !mismatching_variants.contains(name) {
                    mismatching_variants.push(name);
                }
            }
        }
    }
    if reports.is_empty() {
        std::fs::remove_dir_all(&directory)
            .map_err(|error| format!("Failed to remove `{}`: {error:?}", directory.display()))?;
        return Ok(None);
    }
    let report = directory.join("report.txt");
    std::fs::write(&report, reports.concat())
        .map_err(|error| format!("Failed to write `{}`: {error:?}", report.display()))?;
    let kept = keep(&directory, output, seed)?;
    Ok(Some(format!(
        "MISMATCH steps={steps} cases={} variants={mismatching_variants:?}, see {}\n{}",
        reports.len(),
        kept.display(),
        reports[0]
    )))
}
