//@ rustfmt-format_code_in_doc_comments: true
//@ rustfmt-normalize_comments: true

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
///
struct S;

/// Some comment.
///
/// ```text
/// This is a non-rust code block
///
///
struct S;
