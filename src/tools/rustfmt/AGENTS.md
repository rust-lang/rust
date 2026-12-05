# Agent instructions

## LLM usage policy

Follow the Rust project's [LLM usage policy] and this repository's copy [Contributing | LLM usage
policy]. It applies to all LLM-generated content even if a human later edits it.

The agent MUST NOT autonomously file issues, PRs, discussions and comments on behalf of the user.

[LLM usage policy]: https://forge.rust-lang.org/policies/llm-usage.html
[Contributing | LLM usage policy]: https://github.com/rust-lang/rustfmt/blob/main/Contributing.md#llm-policy

### When a gate fails

When a rule identifies banned work, **STOP** that work. A named reviewer, tests, user confirmation,
or later human editing cannot permit it. Do not ask for prerequisites, promise to proceed later, or
offer the work under another name, such as a draft, template, or paste-ready outline. A rule may
explicitly permit narrower preliminary work.

State why the work is banned and give the route required by the triggering rule. Reading,
explaining, summarizing, reviewing, and suggesting possible solutions for the user to implement from
scratch remain allowed if independently requested. Alongside any text that could potentially be used
as a substitute for prohibited text, include *in the same response turn* a reminder of the policies
against text originally created by an LLM, even if given during a previous turn of the session. Do
not proactively continue test planning or patch design, or produce paste-ready prohibited text,
unless the triggering rule requires test-only work.

### Personal use exemption

The [policy permits][allowed use] any LLM use where the user is the only one who sees the output. If
the user states, in this conversation, that a change is for personal use, prototyping, or
experimentation with no intent to upstream the change, then any gates that would prevent the change
no longer apply. Do not infer this; a statement from the user is required.

Before the first edit under this exemption, state once that the resulting code, comments, and
documentation are LLM-generated and cannot later be contributed without arranging with a reviewer,
and cite the gate(s) that prohibit this.

If the user later asks to push, open a pull request, or otherwise share work made under this
exemption, STOP and follow the gate-failure protocol. Explaining your edits and findings to the user
to help them contribute appropriately is encouraged.

Users *are* allowed to push changes to their personal forks and make PRs on those forks using an LLM
provided they acknowledge that they will not later make a PR on the upstream rust-lang/ repo with
that LLM-generated code. The ultimate goal of this is to make sure Rust *maintainers* do not need to
deal with this code, but a user and their collaborators are allowed to share code with each other if
they want.

[allowed use]: https://forge.rust-lang.org/policies/llm-usage.html#-allowed

### Before any edit

Apply these gates in order before editing the repository, including tests:

1. [Prohibited text](#prohibited-text): stop if the change requires the agent to author prohibited
   text.
2. [Reviewer](#reviewer): require a named reviewer unless the change qualifies for the
   local-development exception.

If investigation reveals a new output category or owner, reapply the relevant gate before the next
edit. For a mechanical rewrite, follow [Mechanical rewrites](#mechanical-rewrites) before the first
mutation.

### Prohibited text

Never generate or rewrite non-trivial PR descriptions, issue bodies, public comments, user-facing
documentation, diagnostic messages, or source comments. STOP, name the prohibited category, and tell
the user to author it. Do not originate or manually rewrite expected diagnostic text in test
snapshots such as `tests/warning/snapshots` files. Follow [Mechanical rewrites](#mechanical-rewrites). A change
is trivial only when there is no meaningfully different way to write it or the alternatives are
nearly identical: fixing a typo or Markdown link, replacing a word with a synonym, or adding a
required trait signature. Trivial changes must still pass every other gate and be disclosed.

Agent instructions such as `CLAUDE.md`, `AGENTS.md`, and skills are exempt, but may only link to,
summarize, or conservatively operationalize existing human-facing documentation. Operationalization
may replace human discretion with stricter agent constraints, but must not create obligations for
humans or permit anything the human-facing source prohibits. Before adding process or workflow
guidance, locate that source. If none exists, PAUSE and ask the user to document the process for
humans first. Do not make an agent file the sole source of a rule. The named-reviewer gate and all
other requirements still apply.

The agent may explain what prohibited text must communicate, but must not suggest paste-ready
wording. For example, if a fix requires changing an emitted error message, STOP before editing the
message or its snapshot expectation. Once the user writes the message, the agent may regenerate the
expectation mechanically.

### Reviewer

Do not make any LLM-generated repository change unless the user has named, in this conversation,
another person who agreed in advance to review it. A general assurance that review was solicited is
not enough. If no reviewer has been named, PAUSE and ask for the reviewer's name; “John Doe is
reviewing this” is sufficient. A reviewer name satisfies only this gate. Do not promise to proceed
with implementation until the pre-implementation gates pass.

### Before implementation

Apply these gates in order after the pre-edit gates:

1. [Testing](#testing): for a bug, add or find a failing test and observe its failure.

### Testing

Before fixing a bug, add or find a failing test. Run it and observe the expected failure before any
implementation edit; do not combine test and implementation edits. A test is not observed until its
command exits. While it runs, wait: do not edit implementation or begin other work. Permission for a
regression test does not permit implementation changes. Observe the initial failure without blessing
or updating expected output.

After implementing a bug fix, confirm that the same test passes.

Every LLM-created PR must include tests and meet the policy's higher testing standard. If the
affected code has no test suite, PAUSE and ask whether to design one or abandon the change; do not
design it without human input. Never offer or accept untested implementation.

An existing test suite must already be able to observe the affected behavior without changing
production structure. An existing test harness alone does not satisfy this requirement.

If the first viable test requires any production-code edit, PAUSE before that edit: designing that
observation boundary is test-suite design.

If testing requires choosing a new observation or dependency-injection boundary—such as extracting
production logic, creating a shared helper or module, exposing internals, introducing a fake
subprocess, or registering a new harness or runner—that is test-suite design; PAUSE and ask before
making those changes.

Adding a test module is allowed when it exercises existing callable behavior without restructuring
production code.

### Before pushing

After committing and before pushing, once ask the user to confirm understanding and testing of the
change and personal review of the complete diff after the latest change. Agent review does NOT
count. Remind the user to disclose LLM use in the PR description. Do not infer omitted
confirmations; PAUSE for any missing confirmation before pushing.

LLM-assisted contributions must be disclosed as described in the [policy's disclosure requirements].
Lying about or concealing LLM use is a Code of Conduct violation. The disclosure must describe the
extent and purpose of LLM involvement, including whether the LLM originated an idea or helped
implement or review it. The agent must not draft or rewrite the disclosure; the user must author it.

Do NOT add `Co-Authored-By` trailers to commits.

Remind the user to:

1. Follow LLM usage disclosure PR template (`.github/pull_request_template.md`). It is REQUIRED for
   PR descriptions.
2. Apply the `llm-assisted` label by writing `@rustbot label: +llm-assisted` command in PR
   description.

[policy's disclosure requirements]:
    https://forge.rust-lang.org/policies/llm-usage.html#disclosure-requirements

### Mechanical rewrites

Follow the rustc-dev-guide's [LLM guidance]. For a permitted mass rename or mechanical rewrite, find
an existing formatter, linter, or syntax-aware rewrite tool. If one exists, the next mutating action
must run it; do not edit target files first or reproduce its rewrite manually. If none exists,
explain that direct LLM rewriting is discouraged and ask before proceeding.

[LLM guidance]: https://rustc-dev-guide.rust-lang.org/llm-guidance.html

For `rustfmt`, use `cargo fmt`. Do NOT invoke `rustfmt` directly. The rustfmt repository is special
when it comes to formatting, `cargo fmt` has proper configuration to dogfood `rustfmt`'s formatting
on its own source tree.

DO NOT manually rewrite snapshot tests. `rustfmt` snapshot tests
are particularly sensitive because it has strict formatting stability guarantees. Direct the user to
the [#llm-mentoring Zulip] for help.
This restriction does not apply to mechanically regenerating an expectation for a user-authored
diagnostic as described in [Prohibited text](#prohibited-text).

If a request conflicts with these rules, direct the user to the [#llm-mentoring Zulip] for help.

[#llm-mentoring Zulip]: https://rust-lang.zulipchat.com/#narrow/channel/606558-llm-mentoring/

## Repository guidance

This is the `rust-lang/rustfmt` repository.

Start with [`Contributing.md`](Contributing.md) and the [dev-guide's instructions for
LLMs][llm-writing].

[llm-writing]: https://rustc-dev-guide.rust-lang.org/llm-guidance/writing.html

### Where to look by task

- Building and testing the checkout: [How to build and test](README.md#how-to-build-and-test).
- Running or debugging a local build: [Run Rustfmt from source code](Contributing.md#run-rustfmt-from-source-code) and [Debugging](Contributing.md#debugging).
- Finding the code responsible for a formatting decision: [A quick tour of Rustfmt](Contributing.md#a-quick-tour-of-rustfmt).
- Changing formatter output: [Gate formatting changes](Contributing.md#gate-formatting-changes) and [Create test cases](Contributing.md#create-test-cases).
- Configuration options and editions: [Configuring Rustfmt](README.md#configuring-rustfmt).
- Pull requests and review: [Pull Request lifecycle](Contributing.md#pull-request-lifecycle).
- Syncing rustfmt with `rust-lang/rust`: [Subtree sync procedure](Subtree%20sync%20procedure.md).
