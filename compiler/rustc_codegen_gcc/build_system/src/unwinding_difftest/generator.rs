//! Generates random programs that record every step and destructor call, and panic at the step
//! given as their first argument (none: never panic).

/// The items every program uses: the log, `step` and the types with destructors.
const PRELUDE: &str = include_str!("program/prelude.rs");

/// The program's `main`, which runs the generated `body` in `catch_unwind` and prints the log.
const MAIN: &str = include_str!("program/main.rs");

/// A pseudo-random number generator, implemented by hand so that a seed gives the same program on
/// every machine and with every version of the build system's dependencies.
///
/// The algorithm is SplitMix64 (Steele, Lea and Flood, "Fast splittable pseudorandom number
/// generators", 2014): the state advances by a fixed odd constant, and each output is the state
/// put through a few xor-shift and multiply rounds that spread every bit over the whole word. It
/// is fast and statistically good enough for generating test programs, not for cryptography.
struct Random(u64);

impl Random {
    /// The next pseudo-random 64-bit number.
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    /// A number in `low..=high`, both included.
    fn range(&mut self, low: u32, high: u32) -> u32 {
        low + (self.next() % u64::from(high - low + 1)) as u32
    }

    /// An index into a collection of `length` items, so in `0..length`.
    fn index(&mut self, length: usize) -> usize {
        (self.next() % length as u64) as usize
    }

    /// `true` with a probability of `percent` percent, `false` otherwise.
    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }

    /// One of `items`, each with the same probability.
    fn choose<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.index(items.len())]
    }

    /// `"true"` or `"false"` with the same probability, as Rust source for a generated condition.
    fn boolean(&mut self) -> &'static str {
        if self.chance(50) { "true" } else { "false" }
    }
}

#[derive(Clone, Copy)]
enum Statement {
    Let,
    Step,
    LetOption,
    LetVec,
    LetBox,
    LetTuple,
    LetEnum,
    LetPanicking,
    Array,
    Fields,
    PartialMove,
    Dyn,
    Iterate,
    LabeledBreak,
    EarlyReturn,
    Scope,
    If,
    Loop,
    Match,
    Call,
    Result,
    Closure,
    Catch,
    MaybeMove,
}

/// The statements chosen at any depth; a repeated one is chosen more often.
const FLAT_STATEMENTS: &[Statement] = &[
    Statement::Let,
    Statement::Let,
    Statement::Step,
    Statement::Step,
    Statement::Step,
    Statement::Step,
    Statement::LetOption,
    Statement::LetVec,
    Statement::LetBox,
    Statement::LetTuple,
    Statement::LetEnum,
];

/// The statements that are only chosen below `MAXIMUM_NESTING_DEPTH`.
const NESTING_STATEMENTS: &[Statement] = &[
    Statement::Scope,
    Statement::If,
    Statement::Loop,
    Statement::Match,
    Statement::Call,
    Statement::Result,
    Statement::Closure,
    Statement::Catch,
    Statement::MaybeMove,
    Statement::LetPanicking,
    Statement::Array,
    Statement::Fields,
    Statement::PartialMove,
    Statement::Dyn,
    Statement::Iterate,
    Statement::LabeledBreak,
    Statement::EarlyReturn,
];

const MAXIMUM_NESTING_DEPTH: u32 = 4;

pub struct Generator {
    random: Random,
    next_id: u32,
    helpers: Vec<Vec<String>>,
    helper_count: u32,
}

impl Generator {
    pub fn new(seed: u64) -> Self {
        Self { random: Random(seed), next_id: 1, helpers: Vec::new(), helper_count: 0 }
    }

    /// The whole program: the prelude, the helper functions, `body` and `main`.
    pub fn program(mut self) -> String {
        let body = self.block(0, &mut Vec::new(), 16);
        let mut parts = vec![PRELUDE.to_string()];
        for helper in &self.helpers {
            parts.push(helper.join("\n") + "\n");
        }
        parts.push(format!("fn body() {{\n{}\n}}\n", indent(body, 1).join("\n")));
        parts.push(MAIN.to_string());
        parts.join("\n")
    }

    /// A new id, unique in the program, for a step, a value with a destructor or a name.
    fn fresh(&mut self) -> u32 {
        let value = self.next_id;
        self.next_id += 1;
        value
    }

    /// The inlining attribute of a helper function: always, never, or left to the compiler.
    fn inline_attribute(&mut self) -> &'static str {
        self.random.choose(&["#[inline(never)]", "#[inline(always)]", ""])
    }

    /// An expression building one of the variants of `E`, with zero, one or two destructors.
    fn enum_value(&mut self) -> String {
        match self.random.index(3) {
            0 => format!("E::A(D({}))", self.fresh()),
            1 => format!("E::B(D({}), D({}))", self.fresh(), self.fresh()),
            _ => "E::C".to_string(),
        }
    }

    /// A comma-separated list of `low..=high` values of the type `name` (`D` or `P`), each with
    /// its own id.
    fn droppers(&mut self, name: &str, low: u32, high: u32) -> String {
        let count = self.random.range(low, high);
        (0..count).map(|_| format!("{name}({})", self.fresh())).collect::<Vec<_>>().join(", ")
    }

    /// The lines of a block of `1..=budget` statements, each maybe followed by a step. `scope` holds
    /// the variables a statement can move out conditionally.
    fn block(&mut self, depth: u32, scope: &mut Vec<String>, budget: u32) -> Vec<String> {
        let mut lines = Vec::new();
        for _ in 0..self.random.range(1, budget.max(1)) {
            lines.extend(self.statement(depth, scope));
            if self.random.chance(50) {
                lines.push(format!("step({});", self.fresh()));
            }
        }
        lines
    }

    /// The lines of one random statement at nesting depth `depth`.
    fn statement(&mut self, depth: u32, scope: &mut Vec<String>) -> Vec<String> {
        let mut choices = FLAT_STATEMENTS.to_vec();
        if depth < MAXIMUM_NESTING_DEPTH {
            choices.extend_from_slice(NESTING_STATEMENTS);
        }
        match self.random.choose(&choices) {
            Statement::Let => {
                let name = format!("v{}", self.fresh());
                scope.push(name.clone());
                vec![format!("let {name} = D({});", self.fresh())]
            }
            Statement::Step => vec![format!("step({});", self.fresh())],
            Statement::LetOption => {
                let name = format!("v{}", self.fresh());
                scope.push(name.clone());
                let condition = self.random.boolean();
                vec![format!(
                    "let {name} = if cond({condition}) {{ Some(D({})) }} else {{ None }};",
                    self.fresh()
                )]
            }
            Statement::LetVec => {
                let name = format!("v{}", self.fresh());
                vec![format!("let {name} = vec![{}];", self.droppers("D", 1, 3))]
            }
            Statement::LetBox => {
                vec![format!("let v{} = Box::new(D({}));", self.fresh(), self.fresh())]
            }
            Statement::LetTuple => {
                vec![format!("let v{} = (D({}), D({}));", self.fresh(), self.fresh(), self.fresh())]
            }
            Statement::LetEnum => {
                let name = format!("v{}", self.fresh());
                vec![format!("let {name} = {};", self.enum_value())]
            }
            Statement::LetPanicking => {
                vec![format!("let v{} = P({});", self.fresh(), self.fresh())]
            }
            Statement::Array => {
                let name = format!("v{}", self.fresh());
                let items = if self.random.chance(30) {
                    self.droppers("P", 2, 3)
                } else {
                    self.droppers("D", 2, 4)
                };
                vec![format!("let {name} = [{items}];")]
            }
            Statement::Fields => vec![format!(
                "let v{} = Fields {{ first: D({}), middle: P({}), last: D({}) }};",
                self.fresh(),
                self.fresh(),
                self.fresh(),
                self.fresh()
            )],
            Statement::PartialMove => {
                let name = format!("t{}", self.fresh());
                let tuple = format!(
                    "let {name} = (D({}), D({}), D({}));",
                    self.fresh(),
                    self.fresh(),
                    self.fresh()
                );
                let condition = self.random.boolean();
                vec![
                    tuple,
                    format!("if cond({condition}) {{ drop({name}.1); }}"),
                    format!("step({});", self.fresh()),
                ]
            }
            Statement::Dyn => vec![
                format!("let v{}: Box<dyn Named> = Box::new(D({}));", self.fresh(), self.fresh()),
                format!("step({});", self.fresh()),
            ],
            Statement::Iterate => {
                let items = self.droppers("D", 2, 4);
                let identifier = self.fresh();
                vec![
                    format!("vec![{items}].into_iter().for_each(|item| {{"),
                    format!("    step({identifier} + item.0);"),
                    "});".to_string(),
                ]
            }
            Statement::LabeledBreak => {
                let label = format!("'l{}", self.fresh());
                let mut lines =
                    vec![format!("{label}: {{"), format!("    let held = D({});", self.fresh())];
                let before = self.block(depth + 1, &mut Vec::new(), 2);
                lines.extend(indent(before, 1));
                let condition = self.random.boolean();
                lines.push(format!("    if cond({condition}) {{ break {label}; }}"));
                let after = self.block(depth + 1, &mut Vec::new(), 2);
                lines.extend(indent(after, 1));
                lines.push("}".to_string());
                lines
            }
            Statement::EarlyReturn => vec![format!("{}();", self.early_return_helper(depth))],
            Statement::Scope => {
                let mut lines = vec!["{".to_string()];
                let body = self.block(depth + 1, &mut Vec::new(), 4);
                lines.extend(indent(body, 1));
                lines.push("}".to_string());
                lines
            }
            Statement::If => {
                let condition = self.random.boolean();
                let mut lines = vec![format!("if cond({condition}) {{")];
                let then_body = self.block(depth + 1, &mut Vec::new(), 3);
                lines.extend(indent(then_body, 1));
                lines.push("} else {".to_string());
                let else_body = self.block(depth + 1, &mut Vec::new(), 3);
                lines.extend(indent(else_body, 1));
                lines.push("}".to_string());
                lines
            }
            Statement::Loop => {
                let index = format!("i{}", self.fresh());
                let iterations = self.random.range(1, 3);
                let mut lines = vec![
                    format!("for {index} in 0..{iterations}u32 {{"),
                    format!("    let w = D({} * 100 + {index});", self.fresh()),
                ];
                let body = self.block(depth + 1, &mut Vec::new(), 3);
                lines.extend(indent(body, 1));
                lines.push("}".to_string());
                lines
            }
            Statement::Match => {
                let name = format!("m{}", self.fresh());
                let condition = self.random.boolean();
                let value = self.enum_value();
                let mut lines = vec![
                    format!("let {name} = if cond({condition}) {{ {value} }} else {{ E::C }};"),
                    format!("match {name} {{"),
                    "    E::A(first) => {".to_string(),
                ];
                let first_arm = self.block(depth + 2, &mut Vec::new(), 2);
                lines.extend(indent(first_arm, 2));
                lines.extend([
                    "    }".to_string(),
                    "    E::B(first, second) => {".to_string(),
                    "        drop(second);".to_string(),
                ]);
                let second_arm = self.block(depth + 2, &mut Vec::new(), 2);
                lines.extend(indent(second_arm, 2));
                lines.push("    }".to_string());
                lines.push(format!("    E::C => step({}),", self.fresh()));
                lines.push("}".to_string());
                lines
            }
            Statement::Call => {
                let name = self.helper(depth);
                vec![format!("{name}(D({}));", self.fresh())]
            }
            Statement::Result => {
                let name = self.result_helper(depth);
                vec![format!("let r{} = {name}();", self.fresh())]
            }
            Statement::Closure => {
                let name = format!("c{}", self.fresh());
                let mut lines = vec![
                    format!("let {name} = {{"),
                    format!("    let captured = D({});", self.fresh()),
                    "    move || {".to_string(),
                ];
                let body = self.block(depth + 2, &mut Vec::new(), 2);
                lines.extend(indent(body, 2));
                lines.extend([
                    "        drop(captured);".to_string(),
                    "    }".to_string(),
                    "};".to_string(),
                ]);
                let condition = self.random.boolean();
                lines.push(format!("if cond({condition}) {{ {name}(); }}"));
                lines
            }
            Statement::Catch => {
                let identifier = self.fresh();
                let mut lines =
                    vec!["let caught = panic::catch_unwind(AssertUnwindSafe(|| {".to_string()];
                let body = self.block(depth + 1, &mut Vec::new(), 3);
                lines.extend(indent(body, 1));
                lines.push("}));".to_string());
                lines.push(format!(
                    "log(if caught.is_err() {{ CAUGHT }} else {{ NOT_CAUGHT }}, {identifier});"
                ));
                lines
            }
            Statement::MaybeMove => {
                if scope.is_empty() {
                    return vec![format!("step({});", self.fresh())];
                }
                let name = scope.remove(self.random.index(scope.len()));
                let condition = self.random.boolean();
                vec![format!("if cond({condition}) {{ drop({name}); }}")]
            }
        }
    }

    /// Add a helper function that takes a value with a destructor as argument, and return its name.
    fn helper(&mut self, depth: u32) -> String {
        self.helper_count += 1;
        let name = format!("h{}", self.helper_count);
        let body = self.block(depth + 1, &mut vec!["argument".to_string()], 3);
        let mut lines =
            vec![self.inline_attribute().to_string(), format!("fn {name}(argument: D) {{")];
        lines.extend(indent(body, 1));
        lines.push("}".to_string());
        self.helpers.push(lines);
        name
    }

    /// Add a helper function that may return `Err` early while a guard is alive, as `?` does, and
    /// return its name.
    fn result_helper(&mut self, depth: u32) -> String {
        self.helper_count += 1;
        let name = format!("r{}", self.helper_count);
        let mut body = self.block(depth + 1, &mut Vec::new(), 2);
        let condition = self.random.boolean();
        body.push(format!("if cond({condition}) {{ return Err({}); }}", self.fresh()));
        body.extend(self.block(depth + 1, &mut Vec::new(), 2));
        body.push("Ok(())".to_string());
        let mut lines = vec![
            self.inline_attribute().to_string(),
            format!("fn {name}() -> Result<(), u32> {{"),
            format!("    let guard = D({});", self.fresh()),
        ];
        lines.extend(indent(body, 1));
        lines.push("}".to_string());
        self.helpers.push(lines);
        name
    }

    /// Add a helper function that may `return` from a nested scope, which drops the values of both
    /// scopes, and return its name.
    fn early_return_helper(&mut self, depth: u32) -> String {
        self.helper_count += 1;
        let name = format!("e{}", self.helper_count);
        let mut body = vec![
            format!("let outer = D({});", self.fresh()),
            "{".to_string(),
            format!("    let inner = D({});", self.fresh()),
        ];
        let inner_body = self.block(depth + 1, &mut Vec::new(), 2);
        body.extend(indent(inner_body, 1));
        let condition = self.random.boolean();
        body.push(format!("    if cond({condition}) {{ return; }}"));
        body.push("}".to_string());
        body.extend(self.block(depth + 1, &mut Vec::new(), 2));
        let mut lines = vec![self.inline_attribute().to_string(), format!("fn {name}() {{")];
        lines.extend(indent(body, 1));
        lines.push("}".to_string());
        self.helpers.push(lines);
        name
    }
}

/// Indent every line by `levels` levels of four spaces.
fn indent(lines: Vec<String>, levels: usize) -> Vec<String> {
    let prefix = "    ".repeat(levels);
    lines.into_iter().map(|line| format!("{prefix}{line}")).collect()
}

#[cfg(test)]
mod tests {
    use super::Generator;

    #[test]
    fn a_seed_always_gives_the_same_program() {
        assert_eq!(Generator::new(7).program(), Generator::new(7).program());
        assert_ne!(Generator::new(7).program(), Generator::new(8).program());
    }
}
