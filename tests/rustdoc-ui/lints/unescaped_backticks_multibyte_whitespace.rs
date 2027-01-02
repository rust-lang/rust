// This test ensures that rustdoc's `unescaped_backticks` lint does not panic
// when encountering multi-byte Unicode whitespace before an unescaped backtick.
//@ compile-flags: -Drustdoc::unescaped_backticks

/// a foo`
//~^ ERROR unescaped backtick
pub fn nbsp_whitespace() {}

/// a foo`
//~^ ERROR unescaped backtick
pub fn em_space_whitespace() {}

/// a　foo`
//~^ ERROR unescaped backtick
pub fn ideographic_whitespace() {}

#[doc = "a\u{00a0}foo`"]
//~^ ERROR unescaped backtick
pub fn attr_nbsp_whitespace() {}

#[doc = "a\u{3000}foo`"]
//~^ ERROR unescaped backtick
pub fn attr_ideographic_whitespace() {}
