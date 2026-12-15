use std::io::{self, BufReader, BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream};

use emmy_dap_types::errors::ServerError;
use emmy_dap_types::prelude::events::{ExitedEventBody, StoppedEventBody};
use emmy_dap_types::prelude::requests::{InitializeArguments, SetBreakpointsArguments};
use emmy_dap_types::prelude::responses::{
    ContinueResponse, Response, ScopesResponse, SetBreakpointsResponse, StackTraceResponse,
    ThreadsResponse, VariablesResponse,
};
use emmy_dap_types::prelude::types::{
    Breakpoint as DapBreakpoint, Capabilities, Scope, ScopePresentationhint, Source, StackFrame,
    StackFramePresentationhint, StoppedEventReason, Thread, Variable,
};
use emmy_dap_types::prelude::{Command, Event, Request, ResponseBody, Server};
use miri::{InterpErrorInfo, InterpErrorKind, InterpResult, TerminationInfo};
use rustc_span::bug;

use crate::debugger::{ExecutionResult, LocalDesc, PrirodaContext, SourceLocation, StepResult};

// Priroda exposes one interpreted thread. Frame ids are depths within that
// thread; exposing multiple threads will require a session-wide id allocator.
const THREAD_ID: i64 = 1;
const LOCALS_VARIABLES_REFERENCE: i64 = 1;

struct FrameSource {
    source: Source,
    line: i64,
    // Computing the UTF-16 column needs the source text.
    column: Option<i64>,
}

enum HandlerResponse {
    Success(ResponseBody),
    Error(String),
}

struct HandlerSuccess {
    response: HandlerResponse,
    state: Option<DapState>,
    events: Vec<Event>,
    outcome: HandlerOutcome,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HandlerOutcome {
    Continue,
    Exit,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DapState {
    Fresh,
    Initialized,
    Launched,
    Stopped,
    Terminated,
}

enum ExecutionOutcome {
    Stopped(StepResult),
    Terminated { code: i32 },
    Rejected(String),
    Failed(String),
}

#[derive(Clone, Copy)]
enum StepKind {
    In,
    Over,
    Out,
}

/// Debug Adapter Protocol frontend.
pub(crate) struct Dap {
    pub(crate) port: Option<u16>,
}

impl Dap {
    /// Serve DAP requests on stdin/stdout, or on a TCP socket if `port` is set.
    pub(crate) fn run_dap_loop<'tcx>(
        &self,
        session: &mut PrirodaContext<'tcx>,
    ) -> InterpResult<'tcx> {
        let result = if let Some(port) = self.port {
            DapSession::tcp(port).run_requests(session)
        } else {
            DapSession::stdio().run_requests(session)
        };

        if let Err(err) = result {
            eprintln!("priroda dap error: {err:?}");
        }

        session.finish_session()
    }
}

/// Coordinate base the client asked for during `initialize`.
#[derive(Clone, Copy)]
struct Coordinates {
    lines_start_at_1: bool,
    columns_start_at_1: bool,
}

impl Default for Coordinates {
    fn default() -> Self {
        Self { lines_start_at_1: true, columns_start_at_1: true }
    }
}

impl Coordinates {
    fn from_initialize(args: &InitializeArguments) -> Self {
        Self {
            lines_start_at_1: args.lines_start_at1.unwrap_or(true),
            columns_start_at_1: args.columns_start_at1.unwrap_or(true),
        }
    }

    /// Convert a 1-based position to the client's base.
    fn to_client(value: usize, start_at_1: bool) -> i64 {
        if value == 0 {
            return 0;
        }
        let value = i64::try_from(value).unwrap_or_else(|_| bug!("position exceeds i64"));
        if start_at_1 { value } else { value - 1 }
    }

    fn line_to_client(self, line: usize) -> i64 {
        Self::to_client(line, self.lines_start_at_1)
    }

    fn column_to_client(self, column: usize) -> i64 {
        Self::to_client(column, self.columns_start_at_1)
    }

    /// Convert a client column to 1-based, or `None` if out of range.
    fn column_from_client(self, column: i64) -> Option<usize> {
        let column = if self.columns_start_at_1 { column } else { column.checked_add(1)? };
        if column < 1 {
            return None;
        }
        usize::try_from(column).ok()
    }

    /// Convert a client line to 1-based, or `None` if out of range.
    fn line_from_client(self, line: i64) -> Option<usize> {
        let line = if self.lines_start_at_1 { line } else { line.checked_add(1)? };
        if line < 1 {
            return None;
        }
        usize::try_from(line).ok()
    }
}

/// Owns a DAP transport and dispatches requests into Priroda handlers.
struct DapSession<R: Read, W: Write> {
    server: Server<R, W>,
    state: DapState,
    coordinates: Coordinates,
}

impl DapSession<io::StdinLock<'static>, io::StdoutLock<'static>> {
    fn stdio() -> Self {
        Self {
            server: Server::new(
                BufReader::new(io::stdin().lock()),
                BufWriter::new(io::stdout().lock()),
            ),
            state: DapState::Fresh,
            coordinates: Coordinates::default(),
        }
    }
}

impl DapSession<TcpStream, TcpStream> {
    fn tcp(port: u16) -> Self {
        let listener = match TcpListener::bind(("127.0.0.1", port)) {
            Ok(listener) => listener,
            Err(err) => fatal(&format!("failed to listen on DAP TCP socket: {err}")),
        };
        eprintln!("priroda dap listening on 127.0.0.1:{port}");
        let (stream, _) = match listener.accept() {
            Ok(conn) => conn,
            Err(err) => fatal(&format!("failed to accept DAP TCP connection: {err}")),
        };
        let reader = match stream.try_clone() {
            Ok(clone) => clone,
            Err(err) => fatal(&format!("failed to clone DAP TCP stream: {err}")),
        };

        Self {
            server: Server::new(BufReader::new(reader), BufWriter::new(stream)),
            state: DapState::Fresh,
            coordinates: Coordinates::default(),
        }
    }
}

fn fatal(message: &str) -> ! {
    eprintln!("priroda dap: {message}");
    std::process::exit(1);
}

impl<R: Read, W: Write> DapSession<R, W> {
    fn run_requests<'tcx>(
        &mut self,
        session: &mut PrirodaContext<'tcx>,
    ) -> Result<(), ServerError> {
        loop {
            let request = match self.server.poll_request() {
                Ok(Some(request)) => request,
                Ok(None) => return Ok(()),
                // The message body has already been consumed. js-debug can send
                // commands like `enableNetworking`, which `emmy_dap_types` reports
                // as parse errors because it has no unknown-command variant.
                // FIXME: send a DAP error response once unknown commands are
                // representable.
                Err(ServerError::ParseError(_)) => {
                    eprintln!("priroda dap: skipping request that could not be deserialized");
                    continue;
                }
                Err(err) => return Err(err),
            };

            match self.dispatch_request(&request, session) {
                Ok(s) => {
                    let response = match s.response {
                        HandlerResponse::Success(body) => request.success(body),
                        HandlerResponse::Error(message) => Self::error_response(request, &message),
                    };
                    self.server.respond(response)?;
                    if let Some(st) = s.state {
                        self.state = st;
                    }
                    for ev in s.events {
                        self.server.send_event(ev)?;
                    }
                    if s.outcome == HandlerOutcome::Exit {
                        return Ok(());
                    }
                }
                Err(msg) => {
                    self.server.respond(Self::error_response(request, msg))?;
                }
            }
        }
    }

    fn dispatch_request<'tcx>(
        &mut self,
        request: &Request,
        session: &mut PrirodaContext<'tcx>,
    ) -> Result<HandlerSuccess, &'static str> {
        if self.state == DapState::Fresh && !matches!(&request.command, Command::Initialize(_)) {
            return Err("initialize must be sent first");
        }

        match &request.command {
            Command::Initialize(args) => self.handle_initialize(args),
            Command::Launch(_) => self.handle_launch(),
            Command::Attach(_) => self.handle_attach(),
            Command::ConfigurationDone => self.handle_configuration_done(session),
            Command::Threads => self.handle_threads(),
            Command::StackTrace(args) => self.handle_stack_trace(args.thread_id, session),
            Command::Scopes(args) => self.handle_scopes(args.frame_id, session),
            Command::Variables(args) => self.handle_variables(args.variables_reference, session),
            Command::Continue(args) => self.handle_continue(args.thread_id, session),
            Command::SetBreakpoints(args) => self.handle_set_breakpoints(args, session),
            Command::Next(args) =>
                self.handle_step(ResponseBody::Next, args.thread_id, session, StepKind::Over),
            Command::StepIn(args) =>
                self.handle_step(ResponseBody::StepIn, args.thread_id, session, StepKind::In),
            Command::StepOut(args) =>
                self.handle_step(ResponseBody::StepOut, args.thread_id, session, StepKind::Out),
            Command::Disconnect(_) => self.handle_disconnect(),
            Command::BreakpointLocations(_)
            | Command::Cancel(_)
            | Command::Completions(_)
            | Command::DataBreakpointInfo(_)
            | Command::Disassemble(_)
            | Command::Evaluate(_)
            | Command::ExceptionInfo(_)
            | Command::Goto(_)
            | Command::GotoTargets(_)
            | Command::LoadedSources
            | Command::Modules(_)
            | Command::Pause(_)
            | Command::ReadMemory(_)
            | Command::Restart(_)
            | Command::RestartFrame(_)
            | Command::ReverseContinue(_)
            | Command::SetDataBreakpoints(_)
            | Command::SetExceptionBreakpoints(_)
            | Command::SetExpression(_)
            | Command::SetFunctionBreakpoints(_)
            | Command::SetInstructionBreakpoints(_)
            | Command::SetVariable(_)
            | Command::Source(_)
            | Command::StepBack(_)
            | Command::StepInTargets(_)
            | Command::Terminate(_)
            | Command::TerminateThreads(_)
            | Command::WriteMemory(_) => self.handle_unsupported_request(&request.command),
        }
    }

    /// FIXME: connect launch arguments to Priroda's session model.
    fn handle_launch(&self) -> Result<HandlerSuccess, &'static str> {
        self.require_state(DapState::Initialized)?;

        Ok(HandlerSuccess {
            response: HandlerResponse::Success(ResponseBody::Launch),
            state: Some(DapState::Launched),
            events: Vec::new(),
            outcome: HandlerOutcome::Continue,
        })
    }

    fn handle_attach(&self) -> Result<HandlerSuccess, &'static str> {
        self.require_state(DapState::Initialized)?;

        // VS Code's extension-free `debugServer` template uses `attach`.
        // Priroda still starts the same single interpreted session as `launch`.
        Ok(HandlerSuccess {
            response: HandlerResponse::Success(ResponseBody::Attach),
            state: Some(DapState::Launched),
            events: Vec::new(),
            outcome: HandlerOutcome::Continue,
        })
    }

    fn handle_scopes<'tcx>(
        &self,
        frame_id: i64,
        session: &PrirodaContext<'tcx>,
    ) -> Result<HandlerSuccess, &'static str> {
        self.require_stopped()?;

        let frames = session.frames();
        let Some(selected) =
            frames.iter().position(|frame| Self::frame_id(frame.depth) == frame_id)
        else {
            return Err("unknown frameId");
        };

        // FIXME: `list_locals` only reads the innermost raw frame (`depth == 0`), so caller
        // frames and filtered-top stops cannot expose locals yet (`ghost_local_in_frame_to_op`
        // on `ecx` can read caller frames, but the renderer is not wired to it).
        let has_locals = selected == 0 && frames[0].depth == 0;
        let frame_source =
            if has_locals { self.frame_source(session, frames[0].source.as_ref()) } else { None };
        let (source, line, column) = match frame_source {
            Some(FrameSource { source, line, column }) => (Some(source), Some(line), column),
            None => (None, None, None),
        };
        let scope = Scope {
            name: if has_locals {
                "Locals".to_string()
            } else {
                "Locals (not available for this frame)".to_string()
            },
            presentation_hint: has_locals.then_some(ScopePresentationhint::Locals),
            variables_reference: if has_locals { LOCALS_VARIABLES_REFERENCE } else { 0 },
            named_variables: None,
            indexed_variables: has_locals.then_some(0),
            expensive: false,
            source,
            line,
            column,
            end_line: None,
            end_column: None,
        };
        Ok(HandlerSuccess {
            response: HandlerResponse::Success(ResponseBody::Scopes(ScopesResponse {
                scopes: vec![scope],
            })),
            state: None,
            events: Vec::new(),
            outcome: HandlerOutcome::Continue,
        })
    }

    fn handle_variables<'tcx>(
        &self,
        variables_reference: i64,
        session: &PrirodaContext<'tcx>,
    ) -> Result<HandlerSuccess, &'static str> {
        self.require_stopped()?;
        Self::require_variables_reference(variables_reference)?;
        // Re-check that the raw top frame is displayed (matching `handle_scopes`), since
        // `list_locals` reads the innermost raw frame and `LOCALS_VARIABLES_REFERENCE` has no stop identity.
        if session.frames().first().is_none_or(|frame| frame.depth != 0) {
            return Err("unknown variablesReference");
        }

        let variables = if variables_reference == LOCALS_VARIABLES_REFERENCE {
            session.list_locals().into_iter().map(Self::local_to_variable).collect()
        } else {
            Vec::new()
        };

        Ok(HandlerSuccess {
            response: HandlerResponse::Success(ResponseBody::Variables(VariablesResponse {
                variables,
            })),
            state: None,
            events: Vec::new(),
            outcome: HandlerOutcome::Continue,
        })
    }

    fn handle_configuration_done<'tcx>(
        &self,
        session: &mut PrirodaContext<'tcx>,
    ) -> Result<HandlerSuccess, &'static str> {
        self.require_state(DapState::Launched)?;

        match Self::execution_outcome(session.stop_at_first_user_location()) {
            ExecutionOutcome::Stopped(result) => {
                // A normal startup stop is an entry event, but an interpreter
                // error before the first user location is an exception stop.
                let stopped = match result {
                    StepResult::Step => Self::stopped_event_body(StoppedEventReason::Entry),
                    result => Self::stopped_event_for(result),
                };
                Ok(HandlerSuccess {
                    response: HandlerResponse::Success(ResponseBody::ConfigurationDone),
                    state: Some(DapState::Stopped),
                    events: vec![Event::Stopped(stopped)],
                    outcome: HandlerOutcome::Continue,
                })
            }
            ExecutionOutcome::Terminated { code } =>
                Ok(HandlerSuccess {
                    response: HandlerResponse::Success(ResponseBody::ConfigurationDone),
                    state: Some(DapState::Terminated),
                    events: vec![
                        Event::Exited(ExitedEventBody { exit_code: code.into() }),
                        Event::Terminated(None),
                    ],
                    outcome: HandlerOutcome::Exit,
                }),
            ExecutionOutcome::Rejected(message) =>
                Ok(HandlerSuccess {
                    response: HandlerResponse::Error(message),
                    state: None,
                    events: Vec::new(),
                    outcome: HandlerOutcome::Continue,
                }),
            ExecutionOutcome::Failed(message) =>
                Ok(HandlerSuccess {
                    response: HandlerResponse::Error(message),
                    state: Some(DapState::Terminated),
                    events: vec![Event::Terminated(None)],
                    outcome: HandlerOutcome::Exit,
                }),
        }
    }

    /// FIXME: replace this with Miri thread state once Priroda exposes a
    /// frontend-facing thread model.
    fn handle_threads(&self) -> Result<HandlerSuccess, &'static str> {
        self.reject_after_termination()?;

        Ok(HandlerSuccess {
            response: HandlerResponse::Success(ResponseBody::Threads(ThreadsResponse {
                threads: vec![Thread { id: THREAD_ID, name: "main".to_string() }],
            })),
            state: None,
            events: Vec::new(),
            outcome: HandlerOutcome::Continue,
        })
    }

    /// Return the whole displayed stack. `startFrame` and `levels` are ignored
    /// because delayed stack-trace loading is not advertised.
    fn handle_stack_trace<'tcx>(
        &self,
        thread_id: i64,
        session: &PrirodaContext<'tcx>,
    ) -> Result<HandlerSuccess, &'static str> {
        self.require_stopped()?;
        Self::require_thread_id(thread_id)?;

        let stack_frames: Vec<StackFrame> = session
            .frames()
            .into_iter()
            .map(|frame| {
                let frame_source = self.frame_source(session, frame.source.as_ref());
                let (source, line, column) = match frame_source {
                    Some(FrameSource { source, line, column }) =>
                        (Some(source), line, column.unwrap_or(0)),
                    None => (None, 0, 0),
                };
                StackFrame {
                    id: Self::frame_id(frame.depth),
                    name: frame.name,
                    source,
                    line,
                    column,
                    end_line: None,
                    end_column: None,
                    can_restart: None,
                    instruction_pointer_reference: None,
                    module_id: None,
                    presentation_hint: frame.fallback.then_some(StackFramePresentationhint::Subtle),
                }
            })
            .collect();
        let total_frames: i64 =
            stack_frames.len().try_into().unwrap_or_else(|_| bug!("frame count exceeds i64"));
        Ok(HandlerSuccess {
            response: HandlerResponse::Success(ResponseBody::StackTrace(StackTraceResponse {
                stack_frames,
                total_frames: Some(total_frames),
            })),
            state: None,
            events: Vec::new(),
            outcome: HandlerOutcome::Continue,
        })
    }

    /// FIXME: grow capabilities as Priroda adds DAP features.
    fn handle_initialize(
        &mut self,
        args: &InitializeArguments,
    ) -> Result<HandlerSuccess, &'static str> {
        if self.state != DapState::Fresh {
            return Err("initialize may only be sent once");
        }
        self.coordinates = Coordinates::from_initialize(args);

        Ok(HandlerSuccess {
            response: HandlerResponse::Success(ResponseBody::Initialize(Capabilities {
                supports_configuration_done_request: Some(true),
                supports_single_thread_execution_requests: Some(true),
                ..Capabilities::default()
            })),
            state: Some(DapState::Initialized),
            events: vec![Event::Initialized],
            outcome: HandlerOutcome::Continue,
        })
    }

    fn handle_step<'tcx>(
        &self,
        body: ResponseBody,
        thread_id: i64,
        session: &mut PrirodaContext<'tcx>,
        step: StepKind,
    ) -> Result<HandlerSuccess, &'static str> {
        self.require_stopped()?;
        Self::require_thread_id(thread_id)?;

        let result = match step {
            StepKind::In => session.step_in_source(),
            StepKind::Over => session.step_over_source(),
            StepKind::Out => session.step_out_source(),
        };

        match Self::execution_outcome(result) {
            ExecutionOutcome::Stopped(result) =>
                Ok(HandlerSuccess {
                    response: HandlerResponse::Success(body),
                    state: Some(DapState::Stopped),
                    events: vec![Event::Stopped(Self::stopped_event_for(result))],
                    outcome: HandlerOutcome::Continue,
                }),
            ExecutionOutcome::Terminated { code } =>
                Ok(HandlerSuccess {
                    response: HandlerResponse::Success(body),
                    state: Some(DapState::Terminated),
                    events: vec![
                        Event::Exited(ExitedEventBody { exit_code: code.into() }),
                        Event::Terminated(None),
                    ],
                    outcome: HandlerOutcome::Exit,
                }),
            ExecutionOutcome::Rejected(message) =>
                Ok(HandlerSuccess {
                    response: HandlerResponse::Error(message),
                    state: None,
                    events: Vec::new(),
                    outcome: HandlerOutcome::Continue,
                }),
            ExecutionOutcome::Failed(message) =>
                Ok(HandlerSuccess {
                    response: HandlerResponse::Error(message),
                    state: Some(DapState::Terminated),
                    events: vec![Event::Terminated(None)],
                    outcome: HandlerOutcome::Exit,
                }),
        }
    }

    fn handle_continue<'tcx>(
        &self,
        thread_id: i64,
        session: &mut PrirodaContext<'tcx>,
    ) -> Result<HandlerSuccess, &'static str> {
        self.require_stopped()?;
        Self::require_thread_id(thread_id)?;

        let body = ResponseBody::Continue(ContinueResponse { all_threads_continued: Some(true) });

        match Self::execution_outcome(session.continue_execution()) {
            ExecutionOutcome::Stopped(result) =>
                Ok(HandlerSuccess {
                    response: HandlerResponse::Success(body),
                    state: Some(DapState::Stopped),
                    events: vec![Event::Stopped(Self::stopped_event_for(result))],
                    outcome: HandlerOutcome::Continue,
                }),
            ExecutionOutcome::Terminated { code } =>
                Ok(HandlerSuccess {
                    response: HandlerResponse::Success(body),
                    state: Some(DapState::Terminated),
                    events: vec![
                        Event::Exited(ExitedEventBody { exit_code: code.into() }),
                        Event::Terminated(None),
                    ],
                    outcome: HandlerOutcome::Exit,
                }),
            ExecutionOutcome::Rejected(message) =>
                Ok(HandlerSuccess {
                    response: HandlerResponse::Error(message),
                    state: None,
                    events: Vec::new(),
                    outcome: HandlerOutcome::Continue,
                }),
            ExecutionOutcome::Failed(message) =>
                Ok(HandlerSuccess {
                    response: HandlerResponse::Error(message),
                    state: Some(DapState::Terminated),
                    events: vec![Event::Terminated(None)],
                    outcome: HandlerOutcome::Exit,
                }),
        }
    }

    fn handle_set_breakpoints<'tcx>(
        &self,
        args: &SetBreakpointsArguments,
        session: &mut PrirodaContext<'tcx>,
    ) -> Result<HandlerSuccess, &'static str> {
        self.reject_after_termination()?;

        let Some(ref path_str) = args.source.path else {
            return Err(
                "setBreakpoints requires a source.path; sourceReference loads are not supported",
            );
        };

        let path = std::path::PathBuf::from(path_str);
        // Reject the deprecated `lines`-only form; if `breakpoints` is present (including
        // `[]` to clear), ignore any deprecated `lines` mirror beside it.
        #[allow(deprecated)]
        let deprecated_lines_only = args.breakpoints.is_none() && args.lines.is_some();
        if deprecated_lines_only {
            return Err("the deprecated lines[] form is not supported");
        }
        let mut breakpoints = Vec::new();
        // Validate all entries before mutating state so a rejected request preserves existing breakpoints.
        let mut lines = Vec::new();
        if let Some(ref req_bps) = args.breakpoints {
            for req_bp in req_bps {
                let line = self
                    .coordinates
                    .line_from_client(req_bp.line)
                    .ok_or("invalid breakpoint line")?;
                if let Some(column) = req_bp.column {
                    self.coordinates
                        .column_from_client(column)
                        .ok_or("invalid breakpoint column")?;
                }
                lines.push(line);
            }
        }
        // Empty or omitted `breakpoints` clears the source's breakpoints (omitted is an adapter choice).
        session.replace_breakpoints(path, lines.iter().copied());
        for line in &lines {
            breakpoints.push(DapBreakpoint {
                verified: true,
                message: None,
                source: Some(args.source.clone()),
                line: Some(self.coordinates.line_to_client(*line)),
                // Breakpoints are line-only; don't echo an unresolved column.
                column: None,
                end_line: None,
                end_column: None,
                id: None,
                instruction_reference: None,
                offset: None,
            });
        }

        Ok(HandlerSuccess {
            response: HandlerResponse::Success(ResponseBody::SetBreakpoints(
                SetBreakpointsResponse { breakpoints },
            )),
            state: None,
            events: Vec::new(),
            outcome: HandlerOutcome::Continue,
        })
    }

    fn handle_disconnect(&self) -> Result<HandlerSuccess, &'static str> {
        Ok(HandlerSuccess {
            response: HandlerResponse::Success(ResponseBody::Disconnect),
            state: Some(DapState::Terminated),
            events: vec![Event::Terminated(None)],
            outcome: HandlerOutcome::Exit,
        })
    }

    fn handle_unsupported_request(
        &self,
        command: &Command,
    ) -> Result<HandlerSuccess, &'static str> {
        Ok(HandlerSuccess {
            response: HandlerResponse::Error(format!(
                "unsupported request in Priroda DAP demo mode: {}",
                Self::display_command(command)
            )),
            state: None,
            events: Vec::new(),
            outcome: HandlerOutcome::Continue,
        })
    }

    fn reject_after_termination(&self) -> Result<(), &'static str> {
        if self.state == DapState::Terminated {
            return Err("request received after termination");
        }
        Ok(())
    }

    fn require_state(&self, expected: DapState) -> Result<(), &'static str> {
        if self.state != expected {
            return Err(match expected {
                DapState::Initialized => "launch or attach requires initialize",
                DapState::Launched => "configurationDone requires launch or attach",
                _ => "invalid session state for request",
            });
        }
        Ok(())
    }

    fn error_response(request: Request, message: &str) -> Response {
        match Self::error_body(&request.command) {
            Some(body) => request.error_with_body(message, body),
            None => request.error(message),
        }
    }

    /// Return an empty typed body so `emmy_dap_types` populates `command` on error
    /// responses. `emmy_dap_types` derives `command` from the response body (leaving
    /// body-bearing requests unnamed and mapping `restart` to `next`) and cannot
    /// represent `ErrorResponse.body.error`; `success` remains `false`.
    fn error_body(command: &Command) -> Option<ResponseBody> {
        match command {
            Command::Initialize(_) => Some(ResponseBody::Initialize(Capabilities::default())),
            Command::Threads =>
                Some(ResponseBody::Threads(ThreadsResponse { threads: Vec::new() })),
            Command::StackTrace(_) =>
                Some(ResponseBody::StackTrace(StackTraceResponse {
                    stack_frames: Vec::new(),
                    total_frames: None,
                })),
            Command::Scopes(_) => Some(ResponseBody::Scopes(ScopesResponse { scopes: Vec::new() })),
            Command::Variables(_) =>
                Some(ResponseBody::Variables(VariablesResponse { variables: Vec::new() })),
            Command::SetBreakpoints(_) =>
                Some(ResponseBody::SetBreakpoints(SetBreakpointsResponse {
                    breakpoints: Vec::new(),
                })),
            Command::Continue(_) =>
                Some(ResponseBody::Continue(ContinueResponse { all_threads_continued: None })),
            // `emmy_dap_types` maps `restart` errors to `command: "next"`.
            Command::Restart(_) => Some(ResponseBody::Restart),
            Command::Launch(_)
            | Command::Attach(_)
            | Command::ConfigurationDone
            | Command::Next(_)
            | Command::StepIn(_)
            | Command::StepOut(_)
            | Command::Disconnect(_)
            | Command::BreakpointLocations(_)
            | Command::Cancel(_)
            | Command::Completions(_)
            | Command::DataBreakpointInfo(_)
            | Command::Disassemble(_)
            | Command::Evaluate(_)
            | Command::ExceptionInfo(_)
            | Command::Goto(_)
            | Command::GotoTargets(_)
            | Command::LoadedSources
            | Command::Modules(_)
            | Command::Pause(_)
            | Command::ReadMemory(_)
            | Command::RestartFrame(_)
            | Command::ReverseContinue(_)
            | Command::SetDataBreakpoints(_)
            | Command::SetExceptionBreakpoints(_)
            | Command::SetExpression(_)
            | Command::SetFunctionBreakpoints(_)
            | Command::SetInstructionBreakpoints(_)
            | Command::SetVariable(_)
            | Command::Source(_)
            | Command::StepBack(_)
            | Command::StepInTargets(_)
            | Command::Terminate(_)
            | Command::TerminateThreads(_)
            | Command::WriteMemory(_) => None,
        }
    }

    fn require_stopped(&self) -> Result<(), &'static str> {
        if self.state != DapState::Stopped {
            return Err("request requires a stopped frame");
        }
        Ok(())
    }

    fn require_thread_id(thread_id: i64) -> Result<(), &'static str> {
        if thread_id != THREAD_ID {
            return Err("unknown threadId");
        }
        Ok(())
    }

    /// 1-based DAP frame ID derived from raw stack `depth` (valid for the current stop only).
    fn frame_id(depth: usize) -> i64 {
        let id = depth.checked_add(1).and_then(|id| i32::try_from(id).ok());
        i64::from(id.unwrap_or_else(|| bug!("frame depth exceeds the frame id bound")))
    }

    /// 1-based UTF-16 column of `location.span.lo()` (DAP counts UTF-16 code units),
    /// or `None` if source text is unavailable.
    fn utf16_column<'tcx>(
        session: &PrirodaContext<'tcx>,
        location: &SourceLocation,
    ) -> Option<usize> {
        let source_map = session.ecx.tcx.sess.source_map();
        let loc = source_map.lookup_char_pos(location.span.lo());
        // Imported source text may need loading before its exact column is known.
        source_map.ensure_source_file_source_present(&loc.file);
        loc.line
            .checked_sub(1)
            .and_then(|line| loc.file.get_line(line))
            .map(|text| text.chars().take(loc.col.0).map(char::len_utf16).sum::<usize>() + 1)
    }

    /// Source and position of one frame in the client's coordinate base.
    fn frame_source<'tcx>(
        &self,
        session: &PrirodaContext<'tcx>,
        location: Option<&SourceLocation>,
    ) -> Option<FrameSource> {
        let location = location?;
        let path = session.local_path(location)?;
        let source = Source {
            name: path.file_name().map(|name| name.to_string_lossy().into_owned()),
            path: Some(path.display().to_string()),
            source_reference: Some(0),
            presentation_hint: None,
            origin: None,
            sources: None,
            checksums: None,
        };
        let line = self.coordinates.line_to_client(location.line);
        let column =
            Self::utf16_column(session, location).map(|col| self.coordinates.column_to_client(col));
        Some(FrameSource { source, line, column })
    }

    fn require_variables_reference(variables_reference: i64) -> Result<(), &'static str> {
        if variables_reference != LOCALS_VARIABLES_REFERENCE {
            return Err("unknown variablesReference");
        }
        Ok(())
    }

    fn execution_outcome<'tcx>(result: InterpResult<'tcx, ExecutionResult>) -> ExecutionOutcome {
        match result.report_err() {
            Ok(ExecutionResult::Stopped(step)) => ExecutionOutcome::Stopped(step),
            Ok(ExecutionResult::ProgramExited { code }) => ExecutionOutcome::Terminated { code },
            Ok(ExecutionResult::Rejected { message }) =>
                ExecutionOutcome::Rejected(message.to_string()),
            Err(err) => Self::interp_error_outcome(err),
        }
    }

    fn interp_error_outcome<'tcx>(err: InterpErrorInfo<'tcx>) -> ExecutionOutcome {
        let kind = err.into_kind();
        if let InterpErrorKind::MachineStop(info) = &kind
            && let Some(TerminationInfo::Exit { exit_code, .. }) =
                info.downcast_ref::<TerminationInfo>()
        {
            return ExecutionOutcome::Terminated { code: *exit_code };
        }

        ExecutionOutcome::Failed(kind.to_string())
    }

    fn stopped_event_for(result: StepResult) -> StoppedEventBody {
        let (reason, text) = match result {
            StepResult::Step => (StoppedEventReason::Step, None),
            StepResult::Breakpoint => (StoppedEventReason::Breakpoint, None),
            StepResult::Exception { message } => (StoppedEventReason::Exception, Some(message)),
        };
        StoppedEventBody {
            reason,
            description: None,
            thread_id: Some(THREAD_ID),
            preserve_focus_hint: None,
            text,
            all_threads_stopped: Some(true),
            hit_breakpoint_ids: None,
        }
    }

    fn stopped_event_body(reason: StoppedEventReason) -> StoppedEventBody {
        StoppedEventBody {
            reason,
            description: None,
            thread_id: Some(THREAD_ID),
            preserve_focus_hint: None,
            text: None,
            all_threads_stopped: Some(true),
            hit_breakpoint_ids: None,
        }
    }

    fn display_command(command: &Command) -> &'static str {
        match command {
            Command::Initialize(_) => "initialize",
            Command::Launch(_) => "launch",
            Command::ConfigurationDone => "configurationDone",
            Command::Threads => "threads",
            Command::StackTrace(_) => "stackTrace",
            Command::Scopes(_) => "scopes",
            Command::Variables(_) => "variables",
            Command::Next(_) => "next",
            Command::StepIn(_) => "stepIn",
            Command::Disconnect(_) => "disconnect",
            Command::Attach(_) => "attach",
            Command::BreakpointLocations(_) => "breakpointLocations",
            Command::Cancel(_) => "cancel",
            Command::Completions(_) => "completions",
            Command::Continue(_) => "continue",
            Command::DataBreakpointInfo(_) => "dataBreakpointInfo",
            Command::Disassemble(_) => "disassemble",
            Command::Evaluate(_) => "evaluate",
            Command::ExceptionInfo(_) => "exceptionInfo",
            Command::Goto(_) => "goto",
            Command::GotoTargets(_) => "gotoTargets",
            Command::LoadedSources => "loadedSources",
            Command::Modules(_) => "modules",
            Command::Pause(_) => "pause",
            Command::ReadMemory(_) => "readMemory",
            Command::Restart(_) => "restart",
            Command::RestartFrame(_) => "restartFrame",
            Command::ReverseContinue(_) => "reverseContinue",
            Command::SetBreakpoints(_) => "setBreakpoints",
            Command::SetDataBreakpoints(_) => "setDataBreakpoints",
            Command::SetExceptionBreakpoints(_) => "setExceptionBreakpoints",
            Command::SetExpression(_) => "setExpression",
            Command::SetFunctionBreakpoints(_) => "setFunctionBreakpoints",
            Command::SetInstructionBreakpoints(_) => "setInstructionBreakpoints",
            Command::SetVariable(_) => "setVariable",
            Command::Source(_) => "source",
            Command::StepBack(_) => "stepBack",
            Command::StepInTargets(_) => "stepInTargets",
            Command::StepOut(_) => "stepOut",
            Command::Terminate(_) => "terminate",
            Command::TerminateThreads(_) => "terminateThreads",
            Command::WriteMemory(_) => "writeMemory",
        }
    }

    fn local_to_variable(local: LocalDesc) -> Variable {
        Variable {
            name: Self::local_name(&local),
            value: local.value,
            type_field: Some(local.ty),
            presentation_hint: None,
            evaluate_name: None,
            // FIXME: add child handles once Priroda can identify places across requests.
            variables_reference: 0,
            named_variables: None,
            indexed_variables: None,
            memory_reference: None,
        }
    }

    fn local_name(local: &LocalDesc) -> String {
        let source_projection = local.source_projection_str();

        // Prefer source names when debug info gives us one. If a local only has
        // MIR storage identity, keep that visible so the DAP Variables view
        // still has a stable row for every backing local.
        if let Some(source_name) = local.source_name {
            return format!("{source_name}{source_projection}");
        }

        let local_id = local
            .local
            .map_or_else(|| "<none>".to_string(), |local_idx| format!("_{}", local_idx.index()));
        format!("{local_id}{}", local.storage_projection_str())
    }
}
