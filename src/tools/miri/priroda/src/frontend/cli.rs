use std::io::{self, Write};
use std::num::NonZeroU64;
use std::path::PathBuf;

use miri::{InterpResult, interp_ok};
use rustc_middle::mir::interpret::AllocId;

use crate::debugger::{
    BreakpointSetResult, CommandResult, DebuggerCommand, ExecutionResult, FrameDesc, LocalDesc,
    PrirodaContext, StepResult,
};

pub(crate) struct Cli;

impl Cli {
    pub(crate) fn run_cli_loop<'tcx>(
        &self,
        session: &mut PrirodaContext<'tcx>,
    ) -> InterpResult<'tcx> {
        loop {
            print!("(priroda) ");
            io::stdout().flush().unwrap();

            let mut input = String::new();
            let bytes_read = io::stdin().read_line(&mut input).unwrap();

            if bytes_read == 0 {
                println!("stdin closed, stopping");
                return interp_ok(());
            }

            if let Some(command) = self.parse_command(&input) {
                let command_res = session.run_command(command)?;
                if !Self::print_command_result(command_res, session) {
                    return interp_ok(());
                }
            } else {
                println!("no command");
            }

            io::stdout().flush().unwrap();
        }
    }

    fn print_command_result<'tcx>(
        command_res: CommandResult,
        session: &PrirodaContext<'tcx>,
    ) -> bool {
        match command_res {
            CommandResult::Execution(result) => Self::print_execution_result(result, session),
            CommandResult::BreakpointResult(res) => Self::print_breakpoint_result(res),
            CommandResult::Frames { frames, total } => Self::print_frames(&frames, total, session),
            CommandResult::Locals(locals_desc) => Self::print_locals(&locals_desc),
            CommandResult::SingleLocal(local_desc) => Self::print_single_local(local_desc),
            CommandResult::Memory(memory) => println!("{memory}"),
            CommandResult::TerminateSession => {
                println!("quitting");
                return false;
            }
        }
        true
    }

    fn print_execution_result<'tcx>(result: ExecutionResult, session: &PrirodaContext<'tcx>) {
        match result {
            ExecutionResult::Stopped(step) =>
                match step {
                    StepResult::Step => Self::print_location(session),
                    StepResult::Breakpoint => {
                        println!("Hit breakpoint");
                        Self::print_location(session);
                    }
                    StepResult::Exception { ref message } =>
                        Self::print_exception_stop(message, session),
                },
            ExecutionResult::ProgramExited { code } => {
                println!("program finished with exit code {code}");
            }
            ExecutionResult::Rejected { message } => println!("{message}"),
        }
    }

    fn print_breakpoint_result(res: BreakpointSetResult) {
        match res {
            BreakpointSetResult::Added(path, line) => {
                println!("breakpoint added: {}:{}", path.display(), line)
            }
            BreakpointSetResult::Duplicate => println!("Duplicate breakpoint"),
        }
    }

    fn print_frames<'tcx>(frames: &[FrameDesc], total: usize, session: &PrirodaContext<'tcx>) {
        if frames.is_empty() {
            println!("no stack");
            return;
        }
        println!("user-relevant frames, innermost first:");
        for (ordinal, frame) in frames.iter().enumerate() {
            // Keep each frame on one line (unlike `print_location`, which falls back to a snippet).
            let location = frame.source.as_ref().and_then(|source| {
                session.local_path(source).map(|path| format!("{}:{}", path.display(), source.line))
            });
            println!(
                "#{ordinal} {} at {}{}",
                frame.name,
                location.unwrap_or_else(|| "<unknown location>".to_string()),
                if frame.fallback { " (runtime fallback)" } else { "" }
            );
        }
        if let Some(hidden) = total.checked_sub(frames.len()).filter(|n| *n > 0) {
            println!("... {hidden} more frame{}", if hidden == 1 { "" } else { "s" });
        }
    }

    fn print_locals(locals_desc: &[LocalDesc]) {
        if locals_desc.is_empty() {
            println!("no locals");
            return;
        }
        for local_desc in locals_desc {
            let source_projection = local_desc.source_projection_str();
            let name = local_desc
                .source_name
                .map_or_else(|| "<none>".to_string(), |name| name.to_string());
            let display_name = format!("{name}{source_projection}");

            let local_id = local_desc.local.map_or_else(
                || "<none>".to_string(),
                |local_idx| format!("_{}", local_idx.index()),
            );
            let display_local_id = format!("{}{}", local_id, local_desc.storage_projection_str());
            println!(
                "Name: {}, Id: {}, Ty: {}, Value: {}",
                display_name, display_local_id, local_desc.ty, local_desc.value
            );
        }
    }

    fn print_single_local(local_desc: Option<LocalDesc>) {
        match local_desc {
            Some(local_desc) => {
                println!(
                    "Id: _{}, Ty: {}, Value: {}",
                    local_desc.local.unwrap().index(),
                    local_desc.ty,
                    local_desc.value
                );
            }
            None => println!("no local for this id"),
        }
    }

    fn print_exception_stop<'tcx>(message: &str, session: &PrirodaContext<'tcx>) {
        println!("program stopped with error: {message}");
        Self::print_location(session);
    }

    fn parse_command(&self, input: &str) -> Option<DebuggerCommand> {
        // TODO: look at the Spanned crate for how to easily produce errors in
        // rustc's style while manually parsing text input.
        // FIXME: we need to distinguish malformed input from the unknown commands by returning useful
        // command error that describes if it malformed or non exist command
        let input = input.trim();
        let mut parts = input.splitn(2, char::is_whitespace);
        let command = parts.next().unwrap_or("");
        let args = parts.next().unwrap_or("").trim();

        match command {
            // FIXME: empty line should repats last command user typed not exeute specific command.
            "" | "si" | "stepi" => Some(DebuggerCommand::StepI),
            "s" | "step" => Some(DebuggerCommand::Step),
            "n" | "next" => Some(DebuggerCommand::Next),
            "out" | "stepout" => Some(DebuggerCommand::StepOut),
            "q" | "quit" => Some(DebuggerCommand::TerminateSession),
            "c" | "continue" => Some(DebuggerCommand::Continue),
            "b" | "break" => self.parse_breakpoint(args),
            "l" | "locals" => Some(DebuggerCommand::ListLocals),
            "p" | "print" => self.parse_print_local(args),
            "bt" | "backtrace" => self.parse_backtrace(args),
            "f" | "follow" => self.parse_follow(args),
            _ => None,
        }
    }

    fn print_location<'tcx>(session: &PrirodaContext<'tcx>) {
        match &session.current_location {
            Some(location) =>
                if let Some(path) = session.local_path(location) {
                    println!("{}:{}", path.display(), location.line);
                } else {
                    let source_map = session.ecx.tcx.sess.source_map();
                    println!("{}", source_map.span_to_diagnostic_string(location.span));
                },
            None => println!("no-location"),
        }
        io::stdout().flush().unwrap();
    }

    fn parse_breakpoint(&self, input: &str) -> Option<DebuggerCommand> {
        // FIXME: return a typed CommandError so malformed breakpoint input is
        // distinguishable from an unknown command. Semantic validation belongs
        // in PrirodaContext::set_breakpoint so non-CLI frontends cannot bypass it.
        let (path, line) = input.rsplit_once(':')?;
        let line = line.parse().ok()?;

        Some(DebuggerCommand::Breakpoint(PathBuf::from(path), line))
    }

    fn parse_print_local(&self, input: &str) -> Option<DebuggerCommand> {
        let local = input.parse().ok()?;
        Some(DebuggerCommand::Print(local))
    }

    fn parse_backtrace(&self, input: &str) -> Option<DebuggerCommand> {
        if input.is_empty() {
            return Some(DebuggerCommand::Backtrace(None));
        }
        let count = input.parse::<usize>().ok()?;
        (count > 0).then_some(DebuggerCommand::Backtrace(Some(count)))
    }

    fn parse_follow(&self, input: &str) -> Option<DebuggerCommand> {
        let mut parts = input.split_whitespace();
        let alloc_id = parts.next()?;
        let offset = parts.next()?;
        if parts.next().is_some() {
            return None;
        }

        let alloc_id = alloc_id.strip_prefix("alloc").unwrap_or(alloc_id).parse().ok()?;
        let alloc_id = AllocId(NonZeroU64::new(alloc_id)?);
        let offset = offset.parse().ok()?;
        Some(DebuggerCommand::Follow(alloc_id, offset))
    }
}
