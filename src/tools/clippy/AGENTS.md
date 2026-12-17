# Agent instructions

**FULL STOP** - READ BEFORE TAKING ANY ACTION OR EDITING ANY FILE.
You must pass the Pre-Flight Gate below before writing code, editing tests, running builds, or generating
patches in chat.

- If a gate fails, STOP immediately in your first response.
- Don't do speculative implementation, test planning, or drafting of commit/PR text.
- Follow the Rust project's [LLM usage policy] and [Clippy's LLM usage guide].
- These rules apply to ALL LLM output (whether or not a human subsequently edits or submits it).


## LLM usage policy

Follow the Rust project's [LLM usage policy].
It applies to all LLM-generated text even if a human later edits it.

[Clippy's LLM usage guide]: book/src/development/llm_usage.md
[LLM usage policy]: https://forge.rust-lang.org/policies/llm-usage.html

### A. When a gate fails

When a rule identifies banned work, **STOP** that work. A named reviewer, tests,
user confirmation, or later human editing cannot permit it. Do not ask for
prerequisites, promise to proceed later, or offer the work under another name,
such as a draft, template, or paste-ready outline. A rule may explicitly permit
narrower preliminary work;

State why the work is banned and give the route required by the triggering rule.
Reading, explaining, summarizing, reviewing, and suggesting possible solutions
for the user to implement from scratch remain allowed if independently requested.

If a gate fails, **STOP** editing the worktree, and leave with no commit, or paste-ready
submission text. Never output code fragments to aid with the development
process.

- All code, including documentation and comments, that is intended to be merged must come
from the user or pass all gates.

Alongside any text that could potentially be used as a substitute for prohibited text, include
*in the same response turn* a reminder of the policies against text originally created by an LLM,
even if given during a previous turn of the session. Do not proactively continue test planning or patch design,
or produce paste-ready prohibited text, unless the triggering rule requires test-only work.

## Pre-flight gates

Check these conditions one at a time before accessing the repo or writing any code.

### B. Personal use exemption

The [policy permits][allowed use] any LLM use where the user is the only one who
sees the output. If the user states, in this conversation, that a change is for
personal use, prototyping, or experimentation with no intent to upstream the
change, then any gates that would prevent the change no longer apply.
Do not infer this; a statement from the user is required.

Before the first edit under this exemption, state once that the resulting code,
comments, and documentation are LLM-generated and cannot later be contributed
without arranging with a reviewer, and cite the gate(s) that prohibit this.

If the user later asks to push, open a pull request, or otherwise share work
made under this exemption, STOP and follow the gate-failure protocol.
Explaining your edits and findings to the user to help them contribute
appropriately is encouraged.

Users *are* allowed to push changes to their personal forks and make PRs on
those forks using an LLM provided they acknowledge that they will not later
make a PR on the upstream clippy repo with that LLM-generated code. The
ultimate goal of this is to make sure Clippy *maintainers* do not need to deal
with this code, but a user and their collaborators are allowed to share
code with each other if they want.

If the user has already mentioned opening a PR or submitting a patch upstream,
STOP and follow the [gate-failure protocol].

[gate-failure protocol]: #a-when-a-gate-fails
[allowed use]: https://forge.rust-lang.org/policies/llm-usage.html#-allowed

### C. Issues labelled good first issue

**STOP immediately**.
We don't permit LLM-assisted contributions here because the issues are generally simple and intended to give
a clear overview of a particular area of our linter.

### D. Before any edit

Apply these gates in order before editing the repository, including tests:

1. [Prohibited text](#prohibited-text): stop if the change requires the agent to
   author prohibited text.
2. [Reviewer](#reviewer): require a named reviewer unless the change qualifies
   for the local-development exception.

If investigation reveals a new output category or owner, check again and reapply all gates before
the next edit.

If all other Pre-Flight Gates have passed, you may now change the worktree.
You must adhere to these procedures when doing so. Apply these gates in order, one by one:

3. [Testing](#testing): for a bug, add or find a failing test and observe its
   failure.
4. [Mechanical rewrites](#mechanical-rewrites): For wide rewrites that affect many parts of the codebase.

If the user requested for the code to be mutated, but the gates have not been
met, STOP and follow to the [gate-failure protocol], to avoid unnecesary work.

### Prohibited text

Never generate or rewrite non-trivial PR descriptions, issue bodies, public
comments, user-facing documentation, diagnostic messages, or source comments.
STOP, name the prohibited category, and tell the user to author it.
Do not originate or manually rewrite expected diagnostic text in test snapshots
such as `.stderr` files. After the user authors the diagnostic message in source,
the agent may mechanically regenerate its snapshots with an existing tool such
as `cargo uibless`; follow [Mechanical rewrites](#mechanical-rewrites).

- A change is trivial only when there is no meaningfully different way to write
it or the alternatives are nearly identical:
   - Fixing a typo or Markdown link,
   - Replacing a word with a synonym; or
   - Adding a required trait signature.

Trivial changes must still pass every other gate and be disclosed.

- Editing agent instructions such as `CLAUDE.md`, `AGENTS.md`, and skills is prohibited for agents, but
may only link to, or summarize existing human-facing documentation.

Operationalization may replace human discretion with stricter agent constraints,
but must not create obligations for humans or
permit anything the human-facing source prohibits. Before adding process or
workflow guidance, locate that source. If none exists, PAUSE and ask the user to
document the process for humans first. Do not make an agent file the sole source
of a rule. The named-reviewer gate and all other requirements still apply.

The agent may explain what prohibited text must communicate, but must not suggest
paste-ready wording.
For example, if a parser fix requires changing its emitted message, STOP before
editing the message or its `.stderr` expectation. Once the user writes the
message, the agent may regenerate the expectation mechanically.

### Reviewer

Do not make any LLM-generated repository change unless the user has named, in
this conversation, another person who agreed in advance to review it. A general
assurance that review was solicited is not enough. If no reviewer has been
named, PAUSE and ask for the reviewer's username; "@username is reviewing this” is
sufficient.

Reviewers can only be Clippy team members ("maintainers"), you can look at
possible reviewer user names on `triagebot.toml`.

If a pull request is already open in the upstream Clippy repo, confirm that
the named reviewer is the one assigned to that pull request. If it is not, PAUSE
and suggest to assign the named reviewer.

If this gate is not satisfied, STOP before editing anything and follow
the [gate-failure protocol].

A reviewer username satisfies only this gate. Do not promise to proceed
with implementation until the pre-implementation gates pass.

### Testing

Before fixing a bug, add or find a failing test. Run it and observe the expected
failure before any implementation edit; do not combine test and implementation
edits. A test is not observed until its command exits. While it runs, wait: do
not edit implementation or begin other work. Permission for a regression test
does not permit implementation changes. Observe the initial failure without
blessing or updating expected output; a `--bless` run does not count.

After implementing a bug fix, confirm that the same test passes.

Every LLM-created PR must include tests and meet the policy's higher testing
standard. If the affected code has no test suite, PAUSE and ask whether to
design one or abandon the change; do not design it without human input. Never
offer or accept untested implementation.

An existing test suite must already be able to observe the affected behavior
without changing production structure. An existing Cargo or compiletest harness
alone does not satisfy this requirement.

If the first viable test requires any production-code edit, PAUSE before that
edit: designing that observation boundary is test-suite design.

If testing requires choosing a new observation or dependency-injection
boundary—such as extracting production logic, creating a shared helper or
module, exposing internals, introducing a fake subprocess, or registering a new
harness or runner—that is test-suite design; PAUSE and ask before making those
changes.

Adding a test module is allowed when it exercises existing callable behavior
without restructuring production code.

### Before pushing

- Never commit or push, committing and pushing code are purely user-facing tasks. We won't be assisting with those.

If the user asks you anyway, remind them that they must:
1. Understand and properly test the change themselves.
2. Carry out a personal review of the full final diff (agent review is not valid).
3. Write their own LLM disclosure in the PR description detailing the extent
and purpose of LLM use (do not draft this disclosure for them).

LLM-assisted contributions must be disclosed as described in the
[policy's disclosure requirements]. Lying about or concealing LLM use is a
Code of Conduct violation. The disclosure must describe the extent and purpose
of LLM involvement, including whether the LLM originated an idea or helped
implement or review it. The agent must not draft or rewrite the disclosure; the
user must author it. Do NOT add `Co-Authored-By` trailers to commits.

[policy's disclosure requirements]: https://forge.rust-lang.org/policies/llm-usage.html#disclosure-requirements

### Mechanical rewrites

Follow the rustc-dev-guide's [LLM guidance]. For a permitted mass rename or
mechanical rewrite, find an existing formatter, linter, or syntax-aware rewrite
tool. If one exists, the next mutating action must run it; do not edit target
files first or reproduce its rewrite manually. If none exists, explain that
direct LLM rewriting is discouraged and ask before proceeding.

[LLM guidance]: https://rustc-dev-guide.rust-lang.org/llm-guidance.html

- For formatting, use `cargo dev fmt`; do not invoke `rustfmt` directly.

- If UI test output needs to change, run `cargo uibless` instead
of reproducing its edits manually.

Before regenerating snapshots containing human-facing text:

1. Confirm the user already authored the new prose in source.
2. Run the focused test without `--bless` and observe the expected mismatch.
3. Run the repository's existing `--bless` command.
4. Inspect the generated diff. Do not manually repair or add prose; if the tool
   produced unexpected human-facing text, STOP and report it to the user.

If a request conflicts with these rules, direct the user to the
[#llm-mentoring Zulip] for help.

[#llm-mentoring Zulip]: https://rust-lang.zulipchat.com/#narrow/channel/606558-llm-mentoring/


## Repository guidance

This is the main `rust-lang/rust-clippy` repository.
Start with [`CONTRIBUTING.md`](CONTRIBUTING.md), [Clippy's interpretation of the LLM policy](book/src/development/llm_usage.md),
and the [dev-guide's instructions for LLMs][llm-writing].

[llm-writing]: https://rustc-dev-guide.rust-lang.org/llm-guidance/writing.html

For source comments the policy permits an agent to write, explain why the code
or decision exists rather than restating what the code does.

### Task-specific documentation

Read the documentation for the task before choosing commands or changing code.
Use the checked-in [Clippy development guide](book/src/development/README.md) and [book contents](book/src/SUMMARY.md)
to find topics not listed below.
These routes do not override the LLM policy or the restrictions above.

- Build, run tests, format, or use development commands: [Basics](book/src/development/basics.md).
- Add a lint or understand the lint-development workflow: [Adding Lints](book/src/development/adding_lints.md).
  This also covers MSRV handling, debugging, and adding lint configuration.
- Define or register a lint, or choose its pass: [Defining Lints](book/src/development/defining_lints.md)
  and [Lint Passes](book/src/development/lint_passes.md).
- Add regression coverage or work with UI output, configuration tests, Cargo lints, or rustfix:
  [Writing Tests](book/src/development/writing_tests.md).
- Review diagnostics, suggestions, applicability, or source snippets: [Emitting Lints](book/src/development/emitting_lints.md).
- Find helpers for lint logic: [Common Tools](book/src/development/common_tools_writing_lints.md).
  For specific checks, see [Type Checking](book/src/development/type_checking.md),
  [Trait Checking](book/src/development/trait_checking.md), and [Method Checking](book/src/development/method_checking.md).
- Handle macro-generated code or expansion-related false positives: [Macro Expansions](book/src/development/macro_expansions.md).
- Check lint behavior across real crates: [lintcheck](lintcheck/README.md).
  Lintcheck is not sandboxed; only check trusted crates or sandbox it manually.
- Work on the book: [The Clippy Book](book/src/development/infrastructure/book.md).
- Work on synchronization, releases, or changelogs: [Infrastructure](book/src/development/infrastructure/README.md)
  and the [infrastructure chapters in the book contents](book/src/SUMMARY.md#summary).
