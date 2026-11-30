//@ edition: 2024
//@ ignore-compare-mode-polonius (explicit revisions)
//@ revisions: nll polonius
//@ [nll] compile-flags: -Zpolonius=off
//@ [polonius] compile-flags: -Zpolonius=next

// Both opaque lifetime arguments are live. However, the hidden type requires
// `'b: 'a`, an implied bound available when defining `f`. The unreachable call
// instantiates that relationship in `main`, but the relationship is not
// available later when the same opaque type is reused as a generic argument.
// Without propagating the relationship, Polonius loses the loan when it flows
// from `'b` to `'a`.

#![forbid(unsafe_code)]
#![allow(unused_assignments)]

trait Tr<'x, 'y> {
    fn cast(value: &'y String) -> &'x String;
}

impl<'x, 'y: 'x> Tr<'x, 'y> for () {
    fn cast(value: &'y String) -> &'x String {
        value
    }
}

fn cast<'a, 'b, T: Tr<'a, 'b>>(_: Option<&T>, value: &'b String) -> &'a String {
    T::cast(value)
}

mod direct {
    use super::*;

    fn f<'a, 'b>(_: &'a &'b ()) -> impl Tr<'a, 'b> {
        ()
    }

    fn check() {
        let value = ();
        let reference = &value;
        let string = String::from("hello");

        let mut type_link = None;
        if false {
            let item = f(&reference);
            type_link = Some(&item);
            type_link = None;
        }

        let reference = cast(type_link, &string);
        drop(string);
        //[nll,polonius]~^ ERROR cannot move out of `string` because it is borrowed
        println!("{reference}");
    }
}

mod transitive {
    use super::*;

    fn f<'a, 'b, 'c>(_: &'a &'b (), _: &'b &'c ()) -> impl Tr<'a, 'c> + use<'a, 'c> {
        ()
    }

    fn check() {
        let value = ();
        let reference = &value;
        let nested_reference = &reference;
        let string = String::from("hello");

        let mut type_link = None;
        if false {
            let item = f(&nested_reference, &reference);
            type_link = Some(&item);
            type_link = None;
        }

        let reference = cast(type_link, &string);
        drop(string);
        //[nll,polonius]~^ ERROR cannot move out of `string` because it is borrowed
        println!("{reference}");
    }
}

mod explicit_and_implied {
    // The explicit `'a: 'b` bound and WF of the first argument (`'b: 'c`) together make the
    // hidden `&'a String` type satisfy the opaque's `'c` bound. The uncaptured `'b` must be
    // eliminated only after combining both sources.
    fn f<'a: 'b, 'b, 'c>(_: &'c &'b (), value: &'a String) -> impl Sized + 'c + use<'a, 'c> {
        value
    }

    fn check() {
        let value = ();
        let reference = &value;
        let string = String::from("hello");
        let opaque = f(&reference, &string);
        drop(string);
        //[nll,polonius]~^ ERROR cannot move out of `string` because it is borrowed
        drop(opaque);
    }
}

mod structural_wrapper {
    use super::*;

    struct Wrapper<'a, 'b, T>(&'a &'b (), T);

    static UNIT: () = ();
    static REFERENCE: &() = &UNIT;

    fn f<'a, 'b>() -> Wrapper<'a, 'b, impl Tr<'a, 'b> + use<'a, 'b>> {
        Wrapper(&REFERENCE, ())
    }

    fn unwrap<'a, 'b, T>(_: &'a &'b (), wrapper: Wrapper<'a, 'b, T>) -> T {
        wrapper.1
    }

    fn check() {
        let value = ();
        let reference = &value;
        let string = String::from("hello");

        let mut type_link = None;
        if false {
            let item = unwrap(&reference, f());
            type_link = Some(&item);
            type_link = None;
        }

        let reference = cast(type_link, &string);
        drop(string);
        //[nll,polonius]~^ ERROR cannot move out of `string` because it is borrowed
        println!("{reference}");
    }
}

mod type_outlives_wrapper {
    trait Tr<'y> {
        fn cast<'x>(&'x self, value: &'y String) -> &'x String;
    }

    struct StaticHidden;

    impl<'y> Tr<'y> for StaticHidden {
        fn cast<'x>(&'x self, _: &'y String) -> &'x String {
            unreachable!()
        }
    }

    struct Wrapper<'a, T: 'a>(&'a (), T);

    static UNIT: () = ();

    // The complete return type requires the opaque to outlive `'a`, so its captured `'b` must be
    // live for `'a`.
    fn f<'a, 'b>(_: &'b String) -> Wrapper<'a, impl Tr<'b> + use<'a, 'b>> {
        Wrapper(&UNIT, StaticHidden)
    }

    fn check() {
        let string = String::from("hello");
        let wrapper = f(&string);
        let reference = wrapper.1.cast(&string);
        drop(string);
        //[nll,polonius]~^ ERROR cannot move out of `string` because it is borrowed
        println!("{reference}");
    }
}

mod rpitit {
    use super::*;

    trait Maker {
        fn make<'a, 'b>(_: &'a &'b ()) -> impl Tr<'a, 'b>;
    }

    impl Maker for () {
        fn make<'a, 'b>(_: &'a &'b ()) -> impl Tr<'a, 'b> {}
    }

    fn check<M: Maker>() {
        let value = ();
        let reference = &value;
        let string = String::from("hello");

        let mut type_link = None;
        if false {
            let item = M::make(&reference);
            type_link = Some(&item);
            type_link = None;
        }

        let reference = cast(type_link, &string);
        drop(string);
        //[nll,polonius]~^ ERROR cannot move out of `string` because it is borrowed
        println!("{reference}");
    }
}

fn main() {}
