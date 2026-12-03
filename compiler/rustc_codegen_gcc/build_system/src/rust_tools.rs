use std::collections::HashMap;
use std::ffi::OsStr;
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::PathBuf;

use crate::cli::{ArgsHandler, CliParsing};
use crate::config::ConfigInfo;
use crate::utils::{get_toolchain, rustc_toolchain_version_info, rustc_version_info};

fn handle_args<I: Iterator<Item = String>>(
    command: &'static str,
    args: I,
) -> Result<CliParsing<Vec<String>>, String> {
    ArgsHandler::<Vec<String>>::new(command)
        .with_remaining_args("Arguments passed to the subcommand", |o, arg, args| {
            o.push(arg.into());
            o.extend(args);
        })
        .parse_args(args)
}

pub struct RustcTools {
    pub env: HashMap<String, String>,
    pub args: Vec<String>,
    pub toolchain: String,
    pub config: ConfigInfo,
}

impl RustcTools {
    fn new<I: Iterator<Item = String>>(
        command: &'static str,
        args: I,
    ) -> Result<CliParsing<Self>, String> {
        match handle_args(command, args)? {
            CliParsing::Parsed(args) => Self::setup(args).map(CliParsing::Parsed),
            CliParsing::HelpDisplayed => Ok(CliParsing::HelpDisplayed),
        }
    }

    /// Set up the `rustc` command of `y.sh rustc` and its environment, for `args`.
    pub fn setup(args: Vec<String>) -> Result<Self, String> {
        // We first need to go to the original location to ensure that the config setup will go as
        // expected.
        let current_dir = std::env::current_dir()
            .and_then(|path| path.canonicalize())
            .map_err(|error| format!("Failed to get current directory path: {error:?}"))?;
        let current_exe = std::env::current_exe()
            .and_then(|path| path.canonicalize())
            .map_err(|error| format!("Failed to get current exe path: {error:?}"))?;
        let mut parent_dir =
            current_exe.components().map(|comp| comp.as_os_str()).collect::<Vec<_>>();
        // We run this script from "build_system/target/release/y", so we need to remove these elements.
        for to_remove in &["y", "release", "target", "build_system"] {
            if parent_dir.last().map(|part| part == to_remove).unwrap_or(false) {
                parent_dir.pop();
            } else {
                return Err(format!(
                    "Build script not executed from `build_system/target/release/y` (in path {})",
                    current_exe.display(),
                ));
            }
        }
        let parent_dir = PathBuf::from(parent_dir.join(OsStr::new("/")));
        std::env::set_current_dir(&parent_dir).map_err(|error| {
            format!("Failed to go to `{}` folder: {:?}", parent_dir.display(), error)
        })?;

        let mut env: HashMap<String, String> = std::env::vars().collect();
        let mut config = ConfigInfo::default();
        config.setup(&mut env, false, false)?;
        let toolchain = get_toolchain()?;

        let toolchain_version = rustc_toolchain_version_info(&toolchain)?;
        let default_version = rustc_version_info(None)?;
        if toolchain_version != default_version {
            println!(
                "rustc_codegen_gcc is built for {} but the default rustc version is {}.",
                toolchain_version.short, default_version.short,
            );
            println!("Using {}.", toolchain_version.short);
        }

        // We go back to the original folder since we now have set up everything we needed.
        std::env::set_current_dir(&current_dir).map_err(|error| {
            format!("Failed to go back to `{}` folder: {:?}", current_dir.display(), error)
        })?;
        let toolchain = format!("+{toolchain}");
        Ok(Self { toolchain, args, env, config })
    }
}

fn exec(input: &[&dyn AsRef<OsStr>], env: &HashMap<String, String>) -> Result<(), String> {
    #[cfg(unix)]
    {
        // We use `exec` to call the `execvp` syscall instead of creating a new process where the
        // command will be executed because very few signals can actually kill a current process,
        // so if segmentation fault (SIGSEGV signal) happens and we raise to the current process,
        // it will simply do nothing and we won't have the nice error message for the shell.
        let error = crate::utils::get_command_inner(input, None, Some(env)).exec();
        eprintln!("execvp syscall failed: {error:?}");
        std::process::exit(1);
    }
    #[cfg(not(unix))]
    {
        if crate::utils::run_command_with_output_and_env_no_err(input, None, Some(env)).is_err() {
            std::process::exit(1);
        }
        Ok(())
    }
}

pub fn run_cargo<I: Iterator<Item = String>>(args: I) -> Result<(), String> {
    if let CliParsing::Parsed(mut tools) = RustcTools::new("cargo", args)? {
        let rustflags = tools.env.get("RUSTFLAGS").cloned().unwrap_or_default();
        tools.env.insert("RUSTDOCFLAGS".to_string(), rustflags);
        let mut command: Vec<&dyn AsRef<OsStr>> = vec![&"cargo", &tools.toolchain];
        for arg in &tools.args {
            command.push(arg);
        }
        exec(&command, &tools.env)?;
    }
    Ok(())
}

pub fn run_rustc<I: Iterator<Item = String>>(args: I) -> Result<(), String> {
    if let CliParsing::Parsed(tools) = RustcTools::new("rustc", args)? {
        let mut command = tools.config.rustc_command_vec();
        for arg in &tools.args {
            command.push(arg);
        }
        exec(&command, &tools.env)?;
    }
    Ok(())
}
