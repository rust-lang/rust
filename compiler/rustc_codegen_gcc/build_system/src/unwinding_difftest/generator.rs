//! Generates random programs that record every step and destructor call, and panic at the step
//! given as their first argument (none: never panic).

const PRELUDE: &str = r##"#![allow(unused, unused_must_use, irrefutable_let_patterns)]
use std::cell::Cell;
use std::hint::black_box;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

thread_local! {
    static STEPS: Cell<i64> = const { Cell::new(0) };
    static PANIC_AT: Cell<i64> = const { Cell::new(-1) };
}

// Recording cannot unwind, so that destructors which only record cannot unwind either.
static LOG: [AtomicU64; 4096] = [const { AtomicU64::new(0) }; 4096];
static LOG_LENGTH: AtomicUsize = AtomicUsize::new(0);
static LOG_PRINTED: AtomicUsize = AtomicUsize::new(0);

const STEP: u64 = 1;
const DROP: u64 = 2;
const PANICKING_DROP: u64 = 3;
const CAUGHT: u64 = 4;
const NOT_CAUGHT: u64 = 5;

fn log(kind: u64, id: u32) {
    let index = LOG_LENGTH.fetch_add(1, Ordering::Relaxed);
    if let Some(entry) = LOG.get(index) {
        entry.store(kind << 32 | id as u64, Ordering::Relaxed);
    }
}

fn print_log() {
    let length = LOG_LENGTH.load(Ordering::Relaxed).min(LOG.len());
    for index in LOG_PRINTED.swap(length, Ordering::Relaxed)..length {
        let entry = LOG[index].load(Ordering::Relaxed);
        let id = entry as u32;
        match entry >> 32 {
            STEP => println!("s{id}"),
            DROP => println!("d{id}"),
            PANICKING_DROP => println!("pd{id}"),
            CAUGHT => println!("c{id}:true"),
            NOT_CAUGHT => println!("c{id}:false"),
            _ => unreachable!(),
        }
    }
}

fn step(id: u32) {
    log(STEP, id);
    let now = STEPS.with(|steps| {
        steps.set(steps.get() + 1);
        steps.get()
    });
    if now == PANIC_AT.with(Cell::get) {
        panic!("p{id}");
    }
}

struct D(u32);

impl Drop for D {
    fn drop(&mut self) {
        log(DROP, self.0);
    }
}

/// A destructor that can itself panic, which also unwinds out of drop glue.
struct P(u32);

impl Drop for P {
    fn drop(&mut self) {
        log(PANICKING_DROP, self.0);
        step(self.0);
    }
}

enum E {
    A(D),
    B(D, D),
    C,
}

struct Fields {
    first: D,
    middle: P,
    last: D,
}

trait Named {
    fn name(&self) -> u32;
}

impl Named for D {
    fn name(&self) -> u32 {
        self.0
    }
}

fn cond(value: bool) -> bool {
    black_box(value)
}
"##;

const MAIN: &str = r##"
fn main() {
    let panic_at = std::env::args().nth(1).map(|argument| argument.parse().unwrap()).unwrap_or(-1);
    PANIC_AT.with(|cell| cell.set(panic_at));
    // The log is printed at every panic too, so that it is complete when a panic aborts.
    panic::set_hook(Box::new(|_| print_log()));
    let result = panic::catch_unwind(|| body());
    print_log();
    if LOG_LENGTH.load(Ordering::Relaxed) > LOG.len() {
        println!("log overflow");
    }
    println!("end:{}", result.is_err());
    println!("steps:{}", STEPS.with(Cell::get));
}
"##;

/// SplitMix64, so that a seed gives the same program on every machine.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    /// A number in `low..=high`.
    fn range(&mut self, low: u32, high: u32) -> u32 {
        low + (self.next() % u64::from(high - low + 1)) as u32
    }

    fn index(&mut self, length: usize) -> usize {
        (self.next() % length as u64) as usize
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }

    fn choose<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.index(items.len())]
    }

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

    fn fresh(&mut self) -> u32 {
        let value = self.next_id;
        self.next_id += 1;
        value
    }

    fn inline_attribute(&mut self) -> &'static str {
        self.random.choose(&["#[inline(never)]", "#[inline(always)]", ""])
    }

    fn enum_value(&mut self) -> String {
        match self.random.index(3) {
            0 => format!("E::A(D({}))", self.fresh()),
            1 => format!("E::B(D({}), D({}))", self.fresh(), self.fresh()),
            _ => "E::C".to_string(),
        }
    }

    fn droppers(&mut self, name: &str, low: u32, high: u32) -> String {
        let count = self.random.range(low, high);
        (0..count).map(|_| format!("{name}({})", self.fresh())).collect::<Vec<_>>().join(", ")
    }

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
