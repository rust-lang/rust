We place restrictions on using AI (e.g. LLMs) when contributing to rust-analyzer.

**AI should not be used to generate comments when communicating with maintainers**.
We expect comments on our projects to be written by humans.
We may hide any comments that we believe are AI generated.

If you are opening an issue, we expect you to describe the problem in your own words.

If you are opening a pull request, we expect you to be able to explain the proposed changes in your own words. This includes the pull request body and responses to questions.

**We do not allow autonomous agents to be used to open pull requests or issues to our projects**.
We will close any pull requests that we believe were created autonomously.

If you wish to include context from an interaction with AI in your comments, it must be in a quote block (e.g., using `>`) and disclosed as such.
It must be accompanied by human commentary explaining the relevance and implications of the context.
Do not share long snippets.

We understand that AI is useful when communicating as a non-native English speaker.
If you are using AI to edit your comments for this purpose, please take the time to ensure it reflects your own voice and ideas.
If using AI for translation, we recommend writing in your native language and including the AI translation in a quote block.

**If you use AI for _any_ part of a PR process, you must disclose that in the PR description**.

This includes research without writing any code.

**If you want to use AI to write code, you must have a team member that has agreed to reviewed it _before_ you open the PR**.

PRs with AI-written code and no pre-arranged reviewer will be closed, and moderation actions may be taken.

If you do have a reviewer, say that in the PR description and also include `r? <reviewer>` to automatically assign them.

If you are looking for a reviewer, you can post that in [the dedicated Zulip channel](https://rust-lang.zulipchat.com/#narrow/channel/185405-t-compiler.2Frust-analyzer/topic/Asking.20maintainers.20to.20review.20AI-written.20PRs/with/650736247). Note: we do not guarantee you will find one.

**AI must not be used to author code for E-easy+E-has-instructions issues**.

E-easy issues are usually easier for maintainers to just fix directly than write instructions for. When we write instructions for them, we do that because this provides an opportunity for newcomers to learn the codebase. Using AI to author the code for you annihilates this benefit.

AI *may* be used to understand the codebase for E-easy+E-has-instructions contributions, but not to write any code.

When using AI to author changes to *analysis* - the code responsible for analyzing Rust code and not for implementing IDE features, including
but not limited to: type inference, MIR, name resolution, macro expansion - generally anything in the crates `parser`, `mbe`, `hir-expand`, `hir-def`, `hir-ty`, `hir-ide`,
although there are exceptions; **including when using AI only to analyze bugs and not to write code**, you are required to include a citation
of the rustc code responsible for the change you did, along with an explanation of how your change follows from it in case this is not immediately clear.

The reason for that is that it is almost impossible to be fully correct in analysis if we implement things differently from rustc. We should not guess
how to fix bugs in analysis without looking at the rustc code.
