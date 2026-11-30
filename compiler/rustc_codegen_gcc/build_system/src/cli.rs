use std::collections::BTreeMap;

/// Enum returned when parsing CLI arguments.
pub enum CliParsing<O> {
    /// Everything went well, contains the type containing the parsed information.
    Parsed(O),
    /// The help was displayed so the parsing was stopped.
    HelpDisplayed,
}

impl<O> CliParsing<O> {
    pub fn help_displayed(&self) -> bool {
        matches!(self, Self::HelpDisplayed)
    }
}

type FlagFn<O> = Box<dyn Fn(&mut O) -> Result<(), String>>;
type ArgFn<O> = Box<dyn Fn(&mut O, String) -> Result<(), String>>;
type MultiArgFnRes<O> = Box<dyn Fn(&mut O, &mut dyn Iterator<Item = String>) -> Result<(), String>>;
type MultiArgFn<O> = Box<dyn Fn(&mut O, &str, &mut dyn Iterator<Item = String>)>;

/// This struct is used to declare and parse CLI arguments.
pub struct ArgsHandler<O> {
    handlers: BTreeMap<&'static str, ArgHandler<O>>,
    command_name: &'static str,
    fallback: Option<Fallback<O>>,
}

struct Fallback<O> {
    handler: MultiArgFn<O>,
    help: &'static str,
}

struct ArgHandler<O> {
    handler: ArgKind<O>,
    help: &'static str,
}

enum ArgKind<O> {
    /// No argument.
    Flag(FlagFn<O>),
    /// One argument.
    Arg(ArgFn<O>),
    /// Undefined number of arguments.
    Multi(MultiArgFnRes<O>),
}

impl<O: 'static> ArgKind<O> {
    /// Wraps the callback so it runs on a `Parent` and writes to the field `get_field` returns.
    fn convert_to_parent<Parent: 'static>(
        self,
        get_field: fn(&mut Parent) -> &mut O,
    ) -> ArgKind<Parent> {
        match self {
            ArgKind::Flag(callback) => {
                ArgKind::Flag(Box::new(move |parent: &mut Parent| callback(get_field(parent))))
            }
            ArgKind::Arg(callback) => ArgKind::Arg(Box::new(move |parent: &mut Parent, arg| {
                callback(get_field(parent), arg)
            })),
            ArgKind::Multi(callback) => {
                ArgKind::Multi(Box::new(move |parent: &mut Parent, args| {
                    callback(get_field(parent), args)
                }))
            }
        }
    }

    fn extra_help_word(&self) -> Option<&'static str> {
        match self {
            ArgKind::Flag(_) => None,
            ArgKind::Arg(_) => Some("[arg]"),
            ArgKind::Multi(_) => Some("[args...]"),
        }
    }
}

impl<O: Default + 'static> ArgsHandler<O> {
    pub fn new(command_name: &'static str) -> Self {
        Self { handlers: BTreeMap::new(), command_name, fallback: None }
    }

    /// Used to handle a flag (ie an argument without an associated value). `callback` is called
    /// when processed so you can run an associated action for this flag (like setting a type's
    /// field).
    pub fn with_flag<F: Fn(&mut O) + 'static>(
        mut self,
        name: &'static str,
        help: &'static str,
        callback: F,
    ) -> Self {
        self.insert_handler(
            name,
            help,
            ArgKind::Flag(Box::new(move |o| {
                callback(o);
                Ok(())
            })),
        );
        self
    }

    /// Used to handle an argument (ie an CLI arg with an associated value like `--value something`).
    /// `callback` is called when processed so you can run an associated action for this argument
    /// (like setting a type's field). It checks that the associated value is not empty.
    /// If empty, `callback` will not be called and it will emit an error.
    pub fn with_arg<F: Fn(&mut O, String) + 'static>(
        mut self,
        name: &'static str,
        help: &'static str,
        callback: F,
    ) -> Self {
        self.insert_handler(
            name,
            help,
            ArgKind::Arg(Box::new(move |o, s| {
                callback(o, s);
                Ok(())
            })),
        );
        self
    }

    /// Equivalent of [`Self::with_arg`] but the callback returns a `Result` this time.
    pub fn with_arg_res<F: Fn(&mut O, String) -> Result<(), String> + 'static>(
        mut self,
        name: &'static str,
        help: &'static str,
        callback: F,
    ) -> Self {
        self.insert_handler(name, help, ArgKind::Arg(Box::new(callback)));
        self
    }

    pub fn with_multi<F: Fn(&mut O, &mut dyn Iterator<Item = String>) + 'static>(
        mut self,
        name: &'static str,
        help: &'static str,
        callback: F,
    ) -> Self {
        self.insert_handler(
            name,
            help,
            ArgKind::Multi(Box::new(move |o, s| {
                callback(o, s);
                Ok(())
            })),
        );
        self
    }

    fn insert_handler(&mut self, name: &'static str, help: &'static str, handler: ArgKind<O>) {
        let handler = ArgHandler { handler, help };
        if self.handlers.insert(name, handler).is_some() {
            panic!("`{name}` is already defined in `{}`", self.command_name);
        }
    }

    /// If no argument matched, the callback provided to this method is called with the argument
    /// which failed and the iterator. An example of usage of this is in case you have no specific
    /// CLI argument but still want to use this type's help message builder.
    ///
    /// The main difference with [`Self::with_multi`] is that `with_multi` expects an argument first
    /// (for example `--`) whereas `with_fallback` doesn't expect one. It's generally used when
    /// you want to store all CLI arguments to forward them to a subcommand as is.
    pub fn with_fallback<F: Fn(&mut O, &str, &mut dyn Iterator<Item = String>) + 'static>(
        mut self,
        help: &'static str,
        callback: F,
    ) -> Self {
        if self.fallback.is_some() {
            panic!("`with_fallback` was called more than once on command `{}`", self.command_name);
        }
        self.fallback = Some(Fallback { handler: Box::new(callback), help });
        self
    }

    /// Adds `sub`'s options as if they were declared here; their values go to the field
    /// `get_field` returns.
    pub fn with_sub_handler<S: Default + 'static>(
        mut self,
        sub: ArgsHandler<S>,
        get_field: fn(&mut O) -> &mut S,
    ) -> Self {
        for (name, ArgHandler { handler, help }) in sub.handlers {
            if self.handlers.contains_key(name) {
                panic!(
                    "`{name}` is defined both in `{}` and `{}`",
                    self.command_name, sub.command_name,
                );
            }
            self.insert_handler(name, help, handler.convert_to_parent(get_field));
        }
        self
    }

    pub fn parse_args<I: Iterator<Item = String>>(
        &self,
        mut args: I,
    ) -> Result<CliParsing<O>, String> {
        let mut parsed = O::default();
        while let Some(arg) = args.next() {
            if arg == "--help" {
                self.show_usage();
                return Ok(CliParsing::HelpDisplayed);
            } else if !self.parse_arg(&arg, &mut args, &mut parsed)? {
                return Err(format!(
                    "Unknown argument `{arg}`. Use `--help` to see the list of available options."
                ));
            }
        }
        Ok(CliParsing::Parsed(parsed))
    }

    /// Returns `Ok(false)` if the argument doesn't exist, `Ok(true)` if it exists and was parsed.
    pub fn parse_arg<I: Iterator<Item = String>>(
        &self,
        arg: &str,
        args: &mut I,
        parsed: &mut O,
    ) -> Result<bool, String> {
        if let Some(arg_handler) = self.handlers.get(arg) {
            match arg_handler.handler {
                ArgKind::Flag(ref callback) => callback(parsed)?,
                ArgKind::Arg(ref callback) => match args.next() {
                    Some(next_arg) if !next_arg.is_empty() => callback(parsed, next_arg)?,
                    _ => return Err(format!("Expected a value after `{arg}`, found nothing")),
                },
                ArgKind::Multi(ref callback) => callback(parsed, args)?,
            }
            Ok(true)
        } else if let Some(ref fallback) = self.fallback {
            (fallback.handler)(parsed, arg, args);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn show_usage(&self) {
        println!(
            "rustc_codegen_gcc build system

Usage: build_system{}{}

Options:",
            if self.command_name.is_empty() { "" } else { " " },
            self.command_name,
        );

        // `+ 1` because we add the `--help` in `show_help_with_indent`.
        let mut commands = Vec::with_capacity(self.handlers.len() + 1);
        for (arg_name, handler) in &self.handlers {
            let name = if let Some(extra) = handler.handler.extra_help_word() {
                format!("{arg_name} {extra}")
            } else {
                arg_name.to_string()
            };
            commands.push((name, handler.help));
        }
        if let Some(ref fallback) = self.fallback {
            commands.push(("[args]".into(), fallback.help));
        }
        crate::utils::show_help_with_indent(commands, true);
    }
}

/// This struct is used to declare and parse one CLI command.
pub struct CommandsHandler<O> {
    handlers: BTreeMap<&'static str, CommandHandler<O>>,
    command_name: &'static str,
}

struct CommandHandler<O> {
    handler: O,
    help: &'static str,
}

impl<O: 'static> CommandsHandler<O> {
    pub fn new(command_name: &'static str) -> Self {
        Self { handlers: BTreeMap::new(), command_name }
    }

    pub fn with_command(mut self, name: &'static str, help: &'static str, handler: O) -> Self {
        if self.handlers.insert(name, CommandHandler { handler, help }).is_some() {
            panic!("`{name}` is already defined in `{}`", self.command_name);
        }
        self
    }

    pub fn parse_args<I: Iterator<Item = String>>(
        mut self,
        mut args: I,
    ) -> Result<CliParsing<O>, String> {
        if let Some(arg) = args.next() {
            if arg == "--help" {
                self.show_usage();
                Ok(CliParsing::HelpDisplayed)
            } else if let Some(arg_handler) = self.handlers.remove(arg.as_str()) {
                Ok(CliParsing::Parsed(arg_handler.handler))
            } else {
                Err(format!(
                    "Unknown command `{arg}`. Use `--help` to see the list of available commands",
                ))
            }
        } else {
            self.show_usage();
            Ok(CliParsing::HelpDisplayed)
        }
    }

    fn show_usage(&self) {
        println!(
            "rustc_codegen_gcc build system

Usage: build_system {}

Options:
    --help     : Displays this help message.

Commands:",
            self.command_name,
        );
        // `+ 1` because we add the `--help` in `show_help_with_indent`.
        let mut commands = Vec::with_capacity(self.handlers.len() + 1);
        for (arg_name, handler) in &self.handlers {
            commands.push((arg_name.to_string(), handler.help));
        }
        crate::utils::show_help_with_indent(commands, false);
    }
}
