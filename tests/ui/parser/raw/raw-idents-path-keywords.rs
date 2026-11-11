#![feature(impl_restriction, mut_restriction, super_let)]
#![allow(dead_code, non_camel_case_types)]

struct r#Self;
struct r#self;
struct r#super;
struct r#crate;

struct Other;

impl Other {
    fn self_type(value: r#Self) -> r#Self {
        let _: Self = Other;
        let _: r#Self = value;
        value
    }
}

fn raw_type_parameter<r#Self>(_: r#Self) {}

fn raw_paths() {
    let _: r#self = r#self;
    let _: r#super = r#super;
    let _: r#crate = r#crate;
}

mod path_segments {
    struct r#self;

    type SelfSegment = self::r#self;
    type SuperSegment = super::r#super;
    type CrateSegment = crate::r#crate;
}

// deliberately confusing formatting to ensure it's not parsed as visibilities
// this is equivalent to `pub r#self, pub r#super, pub r#crate`
struct PublicFields(pub(r#self), pub(r#super), pub(r#crate));

// `r#self` is not a receiver, but the type defined above
fn foo(r#self: ()) {} //~ ERROR mismatched types

mod parent {
    mod child {
        pub impl(r#self) trait TestSelf {} //~ ERROR incorrect `impl` restriction
        pub impl(r#super) trait TestSuper {} //~ ERROR incorrect `impl` restriction
        pub impl(r#crate) trait TestCrate {} //~ ERROR incorrect `impl` restriction
        pub struct MutSelf(pub mut(r#self) ()); //~ ERROR incorrect `mut` restriction
        pub struct MutSuper(pub mut(r#super) ()); //~ ERROR incorrect `mut` restriction
        pub struct MutCrate(pub mut(r#crate) ()); //~ ERROR incorrect `mut` restriction
    }
}

fn test() {
    r#super let _ = (); //~ ERROR found keyword `let`
}

extern crate r#self; //~ ERROR can't find crate for `r#self`

fn main() {}
