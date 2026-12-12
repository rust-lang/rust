use rustc_lint_defs::{LintId, LintName};
use rustc_macros::{Decodable, Encodable, PrintAttribute, StableHash};
use rustc_serialize::{Decodable, Decoder, Encodable, Encoder};
use rustc_span::{Span, Symbol, sym};
use thin_vec::ThinVec;

use crate::{HashIgnoredAttrId, PrintAttribute};

#[derive(Clone, Copy, Debug, StableHash, Encodable, Decodable, PrintAttribute)]
pub enum LintCheckKind {
    Allow,
    Warn,
    Deny,
    Forbid,
    Expect,
}

impl LintCheckKind {
    pub fn sym(self) -> Symbol {
        match self {
            LintCheckKind::Allow => sym::allow,
            LintCheckKind::Warn => sym::warn,
            LintCheckKind::Deny => sym::deny,
            LintCheckKind::Forbid => sym::forbid,
            LintCheckKind::Expect => sym::expect,
        }
    }
}

/// A lint check attribute.
///
/// For example `#[deny(clippy::blah, reason = "reason")]` is lowered into this.
///
/// These are smooshed and flattened together;
/// ```rust
/// #[allow(dead_code)]
/// #[deny(unused, unsafe_code)]
/// # const _: () = ();
/// ```
/// is lowered into
/// ```text
/// #[attr = LintCheck([
///    LintCheck { lint_name: "dead_code", kind: Allow },
///    LintCheck { lint_name: "unused", kind: Deny },
///    LintCheck { lint_name: "unsafe_code", kind: Deny },
/// ])]
/// ```
#[derive(Clone, Debug, StableHash, PrintAttribute)]
pub struct LintCheck {
    /// The full normalized lint name of an existing lint, including the tool name.
    /// This may not be what the user wrote down, in case of renamed lints the new lint name is here.
    /// The above implies that `LintStore::find_lints` is guaranteed to find this lint using this symbol.
    ///
    /// For example, `single_use_lifetime` is changed to `single_use_lifetimes`.
    pub lint_name_normalized: LintName,
    pub lint_ids: ThinVec<LintId>,
    pub kind: LintCheckKind,
    pub reason: Option<Symbol>,
    /// Needed by `LintExpectationId` to track fulfilled expectations
    pub attr_id: HashIgnoredAttrId,
    /// The span of the attribute this lintcheck came from.
    ///
    /// Like mentioned above, multiple lint attributes and multiple lints
    /// inside one attribute are all smooshed and flattened together, so
    /// multiple `LintCheck`s can have the same `attr_span`.
    pub attr_span: Span,
    /// The span of the entire lint name.
    ///
    /// #[deny(foo::bar::baz)]
    ///        ^^^^^^^^^^^^^
    pub lint_span: Span,
}

impl<E: Encoder> Encodable<E> for LintCheck {
    fn encode(&self, _s: &mut E) {
        unreachable!("Lint-check attributes are never encoded.")
    }
}

impl<D: Decoder> Decodable<D> for LintCheck {
    fn decode(_d: &mut D) -> Self {
        unreachable!("Lint-check attributes are never decoded.")
    }
}
