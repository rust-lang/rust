#![warn(clippy::empty_enums)]

enum Empty {}
//~^ empty_enums

mod issue15910 {
    enum NotReallyEmpty {
        #[cfg(false)]
        Hidden,
    }

    enum OneVisibleVariant {
        #[cfg(false)]
        Hidden,
        Visible,
    }

    enum CfgInsideVariant {
        Variant(#[cfg(false)] String),
    }
}

#[clippy::msrv = "1.100.0"]
enum AtMsrv {}
//~^ empty_enums

#[clippy::msrv = "1.99.1"]
enum BelowEmpty {}

fn main() {}
