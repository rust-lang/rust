#![attr = LintCheck([LintCheck {lint_name_normalized: LintName { tool: None, name: "incomplete_features" },
lint_ids: [INCOMPLETE_FEATURES], kind: Allow}])]
#![attr = Feature([fn_delegation#0])]
extern crate std;
#[attr = PreludeImport]
use ::std::prelude::rust_2015::*;
//@ pretty-compare-only
//@ pretty-mode:hir
//@ pp-exact:inline-attribute.pp


mod to_reuse {
    fn foo(x: usize) -> usize { x }
}

// Check that #[inline(hint)] is added to foo reuse
#[attr = Inline(Hint)]
fn bar(arg0: _) -> _ { to_reuse::foo(self + 1) }

trait Trait {
    fn foo(&self) { }
    fn foo1(&self) { }
    fn foo2(&self) { }
    fn foo3(&self) { }
    fn foo4(&self) { }
}

impl Trait for u8 { }

struct S(u8);

mod to_import {
    fn check(arg: &'_ u8) -> &'_ u8 { arg }
}

impl Trait for S {
    // Check that #[inline(hint)] is added to foo reuse
    #[attr = Inline(Hint)]
    fn foo(self: _)
        ->
            _ {
        // Check that #[inline(hint)] is added to foo0 reuse inside another reuse
        #[attr = Inline(Hint)]
        fn foo0(arg0: _) -> _ { to_reuse::foo(self + 1) }

        // Check that #[inline(hint)] is added when other attributes present in inner reuse
        #[attr = Cold]
        #[attr = MustUse]
        #[attr = Deprecated {deprecation: Deprecation {since: Unspecified},
        is_inner: false}]
        #[attr = Inline(Hint)]
        fn foo1(arg0: _) -> _ { to_reuse::foo(self / 2) }

        // Check that #[inline(never)] is preserved in inner reuse
        #[attr = Inline(Never)]
        fn foo2(arg0: _) -> _ { to_reuse::foo(self / 2) }

        // Check that #[inline(always)] is preserved in inner reuse
        #[attr = Inline(Always)]
        fn foo3(arg0: _) -> _ { to_reuse::foo(self / 2) }

        // Check that #[inline(never)] is preserved when there are other attributes in inner reuse
        #[attr = Cold]
        #[attr = MustUse]
        #[attr = Inline(Never)]
        #[attr = Deprecated {deprecation: Deprecation {since: Unspecified},
        is_inner: false}]
        fn foo4(arg0: _) -> _ { to_reuse::foo(self / 2) }
        Trait::foo(self)
    }

    // Check that #[inline(hint)] is added when there are other attributes present in trait reuse
    #[attr = Cold]
    #[attr = MustUse]
    #[attr = Deprecated {deprecation: Deprecation {since: Unspecified},
    is_inner: false}]
    #[attr = Inline(Hint)]
    fn foo1(self: _) -> _ { Trait::foo1(self.0) }

    // Check that #[inline(never)] is preserved in trait reuse
    #[attr = Inline(Never)]
    fn foo2(self: _) -> _ { Trait::foo2(self.0) }

    // Check that #[inline(always)] is preserved in trait reuse
    #[attr = Inline(Always)]
    fn foo3(self: _) -> _ { Trait::foo3(self.0) }

    // Check that #[inline(never)] is preserved when there are other attributes in trait reuse
    #[attr = Cold]
    #[attr = MustUse]
    #[attr = Inline(Never)]
    #[attr = Deprecated {deprecation: Deprecation {since: Unspecified},
    is_inner: false}]
    fn foo4(self: _) -> _ { Trait::foo4(self.0) }
}

fn main() { }
