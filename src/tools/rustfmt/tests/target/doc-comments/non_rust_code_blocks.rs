//@ rustfmt-format_code_in_doc_comments: true

// we shouldn't touch non-rust codeblocks
// rust-lang/rustfmt#6609
// rust-lang/rustfmt#6015

/// ```text
///
/// This is a non-rust code block
/// ```
struct S;

/// Some comment.
///
/// ```text
/// This is a non-rust code block
///
///
/// ```
struct S;

/// ```text
///
/// This is a non-rust code block
struct S;

/// Some comment.
///
/// ```text
/// This is a non-rust code block
///
///
struct S;
