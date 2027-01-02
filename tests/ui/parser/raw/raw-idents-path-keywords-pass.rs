//@ run-pass
//@ revisions: e2015 e2018 e2021 e2024
//@[e2015] edition:2015
//@[e2018] edition:2018
//@[e2021] edition:2021
//@[e2024] edition:2024

#![allow(dead_code, non_camel_case_types)]

trait RawKeywordPath {
    const IS_RAW: bool;
}

struct r#Self;
struct r#self;
struct r#super;
struct r#crate;
struct Other;
struct RootMarker;

impl RawKeywordPath for Other {
    const IS_RAW: bool = false;
}

impl RawKeywordPath for r#Self {
    const IS_RAW: bool = true;
}

impl RawKeywordPath for r#self {
    const IS_RAW: bool = true;
}

impl RawKeywordPath for r#super {
    const IS_RAW: bool = true;
}

impl RawKeywordPath for r#crate {
    const IS_RAW: bool = true;
}

// The parentheses are superfluous; this is a tuple struct with three fields with raw keyword types.
struct PublicFields(pub(r#self), pub(r#super), pub(r#crate));

impl Other {
    fn check() {
        assert!(!<Self as RawKeywordPath>::IS_RAW);
        assert!(<r#Self as RawKeywordPath>::IS_RAW);
    }
}

fn raw_type_parameter<r#Self: RawKeywordPath>(_: r#Self) {
    assert!(<r#Self as RawKeywordPath>::IS_RAW);
}

mod parent {
    struct Marker;

    mod r#self {
        pub(crate) struct Marker;
    }

    mod r#super {
        pub(crate) struct Marker;
    }

    mod r#crate {
        pub(crate) struct Marker;
    }

    pub(crate) mod child {
        use super::r#crate;
        use super::r#self;
        use super::r#super;
        use crate::RawKeywordPath;

        struct Marker;

        impl RawKeywordPath for self::Marker {
            const IS_RAW: bool = false;
        }

        impl RawKeywordPath for r#self::Marker {
            const IS_RAW: bool = true;
        }

        impl RawKeywordPath for super::Marker {
            const IS_RAW: bool = false;
        }

        impl RawKeywordPath for r#super::Marker {
            const IS_RAW: bool = true;
        }

        impl RawKeywordPath for crate::RootMarker {
            const IS_RAW: bool = false;
        }

        impl RawKeywordPath for r#crate::Marker {
            const IS_RAW: bool = true;
        }

        pub(crate) fn check() {
            assert!(!<self::Marker as RawKeywordPath>::IS_RAW);
            assert!(!<super::Marker as RawKeywordPath>::IS_RAW);
            assert!(!<crate::RootMarker as RawKeywordPath>::IS_RAW);

            assert!(<r#self::Marker as RawKeywordPath>::IS_RAW);
            assert!(<r#super::Marker as RawKeywordPath>::IS_RAW);
            assert!(<r#crate::Marker as RawKeywordPath>::IS_RAW);
        }
    }
}

mod receiver {
    pub(crate) struct Method;

    impl Method {
        pub(crate) fn check(r#self: ()) { // r#self is not a receiver type
            let _: () = r#self;
        }
    }
}

mod raw_crate_metavariable {
    macro_rules! passthrough {
        ($r#crate:ident) => {
            $r#crate
        };
    }

    pub(crate) fn check() {
        let r#crate = 42;
        assert_eq!(passthrough!(r#crate), 42);
    }
}

fn main() {
    assert!(<r#Self as RawKeywordPath>::IS_RAW);
    assert!(<r#self as RawKeywordPath>::IS_RAW);
    assert!(<r#super as RawKeywordPath>::IS_RAW);
    assert!(<r#crate as RawKeywordPath>::IS_RAW);

    let _: r#Self = r#Self;
    let _: r#self = r#self;
    let _: r#super = r#super;
    let _: r#crate = r#crate;
    let _ = PublicFields(r#self, r#super, r#crate);

    Other::check();
    raw_type_parameter(r#Self);
    parent::child::check();
    receiver::Method::check(());
    raw_crate_metavariable::check();
}
