use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use rustc_interface::Config;
use rustc_session::config::{DaemonOption, Input, OutFileName};
use rustc_session::{EarlyDiagCtxt, config, getopts};
use serde::{Deserialize, Serialize};

/// A subset of the fields from `Config` that are easily serializable.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct DaemonJob {
    // We send the arguments as a string rather than serializing the `Options`,
    // as making `Options` serializable is not easily doable.
    args: Vec<String>,

    // We need to send these paths over, rather than including them in `args`,
    // as the paths may be relative and the CWD of the daemon may be different.
    input: PathBuf,
    output_dir: Option<PathBuf>,
    output_file: Option<OutFileName>,
    ice_file: Option<PathBuf>,
}

impl DaemonJob {
    pub(crate) fn new(config: &Config, args: &[String], dcx: &mut EarlyDiagCtxt) -> Self {
        if let Config {
            input: Input::File(input),
            output_dir,
            output_file,
            ice_file,

            // part of `args`
            opts: _,
            crate_cfg: _,
            crate_check_cfg: _,

            // not allowed, these are never provided by rustc and only for drivers
            lint_caps,
            extra_symbols,
            file_loader: None,
            psess_created: None,
            track_state: None,
            register_lints: None,
            override_queries: None,
            make_codegen_backend: None,
            using_internal_features: _,
        } = config
            && lint_caps.is_empty()
            && extra_symbols.is_empty()
        {
            DaemonJob {
                args: args.to_vec(),
                input: input.clone(),
                output_dir: output_dir.clone(),
                output_file: output_file.clone(),
                ice_file: ice_file.clone(),
            }
        } else {
            dcx.early_fatal("cannot use `-Z daemon` with this rustc driver")
        }
    }

    pub(crate) fn into_config(
        self,
        using_internal_features: &'static AtomicBool,
        dcx: &mut EarlyDiagCtxt,
    ) -> Config {
        let DaemonJob { args, input, output_dir, output_file, ice_file } = self;
        let mut options = getopts::Options::new();
        let optgroups = config::rustc_optgroups();
        for option in &optgroups {
            option.apply(&mut options);
        }
        let matches = match options.parse(args) {
            Ok(matches) => matches,
            Err(err) => dcx.early_fatal(format!("failed to re-parse rustc options: {err}")),
        };
        let sopts = config::build_session_options(dcx, &matches, false);
        Config {
            opts: sopts,
            crate_cfg: matches.opt_strs("cfg"),
            crate_check_cfg: matches.opt_strs("check-cfg"),
            input: Input::File(input),
            output_dir,
            output_file,
            ice_file,
            file_loader: None,
            lint_caps: Default::default(),
            psess_created: None,
            track_state: None,
            register_lints: None,
            override_queries: None,
            extra_symbols: vec![],
            make_codegen_backend: None,
            using_internal_features,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum DaemonCommand {
    Job(DaemonJob),
    Kill,
}

impl DaemonCommand {
    pub(crate) fn new(
        option: DaemonOption,
        config: &Config,
        args: &[String],
        dcx: &mut EarlyDiagCtxt,
    ) -> Self {
        match option {
            DaemonOption::HostOrConnect => DaemonCommand::Job(DaemonJob::new(config, args, dcx)),
            DaemonOption::Kill => DaemonCommand::Kill,
        }
    }
}
