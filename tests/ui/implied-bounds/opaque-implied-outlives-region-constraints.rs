//@ edition: 2024
//@ ignore-compare-mode-polonius (explicit revisions)
//@ revisions: nll polonius
//@ [nll] compile-flags: -Zpolonius=off
//@ [polonius] compile-flags: -Zpolonius=next
//@ [polonius] known-bug: unknown

// We can have an opaque type where implied bounds in the parent's environment
// and signature allow the hidden type to implement the necessary trait bounds,
// which can further use those implied bounds in trait implementations.
// We can use those trait implementations, without even requiring the lifetimes
// in the hidden type itself, to do lifetime subtyping. To properly propagate
// loans, we need to maintain the correct implied bounds so that outlives'
// relationships are maintained at the points where they matter.

// This test demonstrates that *region constraints* generated from proving implied
// bounds of the parent (at each point where the opaque is live) are necessary
// to propagate loans correctly.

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

// `'b: 'a`, an implied bound available when defining `f`. The unreachable call
// instantiates that relationship in `main`, but the relationship is not
// available later when the same opaque type is reused as a generic argument.
// Without propagating the relationship, Polonius loses the loan when it flows
// from `'b` to `'a`.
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
        //[nll]~^ ERROR cannot move out of `string` because it is borrowed
        println!("{reference}");
    }
}

mod direct_with_outer_item {
    use super::*;

    fn f<'a, 'b>(_: &'a &'b ()) -> impl Tr<'a, 'b> {
        ()
    }

    fn check() {
        let value = ();
        let reference = &value;
        let string = String::from("hello");

        let item;
        let mut type_link = None;
        if false {
            item = f(&reference);
            type_link = Some(&item);
            type_link = None;
        }

        let reference = cast(type_link, &string);
        drop(string);
        //[nll]~^ ERROR cannot move out of `string` because it is borrowed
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
        //[nll]~^ ERROR cannot move out of `string` because it is borrowed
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
        //[nll]~^ ERROR cannot move out of `string` because it is borrowed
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
        //[nll]~^ ERROR cannot move out of `string` because it is borrowed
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
        //[nll]~^ ERROR cannot move out of `string` because it is borrowed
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
        // FIXME: still unsound with Polonius
        drop(string);
        //[nll]~^ ERROR cannot move out of `string` because it is borrowed
        println!("{reference}");
    }
}

mod projection_outlives {
    use std::cell::Cell;

    trait Family {
        type Assoc: Copy;
    }

    impl<T: Copy> Family for T {
        type Assoc = T;
    }

    trait Borrowed: Copy {
        fn get<'a>(self) -> &'a String
        where
            Self: 'a;
    }

    impl Borrowed for &String {
        fn get<'a>(self) -> &'a String
        where
            Self: 'a,
        {
            self
        }
    }

    trait Store<'a, T> {
        fn set(&self, value: T);
        fn get(&self) -> Option<&'a String>;
    }

    impl<'a, T: Borrowed + 'a> Store<'a, T> for Cell<Option<T>> {
        fn set(&self, value: T) {
            Cell::set(self, Some(value));
        }

        fn get(&self) -> Option<&'a String> {
            Cell::get(self).map(Borrowed::get)
        }
    }

    fn make_one<'a, 'c, S: Family>(
        _: Option<&'c S::Assoc>,
    ) -> impl Store<'c, S::Assoc> + Default + 'a
    where
        S::Assoc: Borrowed + 'a,
    {
        Cell::<Option<S::Assoc>>::new(None)
    }

    fn make_two<'a, 'b, 'c, S: Family>(
        _: Option<&'c S::Assoc>,
    ) -> impl Store<'c, S::Assoc> + Default + 'a + 'b
    where
        S::Assoc: Borrowed + 'a + 'b,
    {
        Cell::<Option<S::Assoc>>::new(None)
    }

    fn default_like<T: Default>(_: Option<&T>) -> T {
        T::default()
    }

    fn one_bound() {
        let string = String::from("hello");
        let mut type_link = None;
        if false {
            let item = make_one::<&String>(None);
            type_link = Some(&item);
            type_link = None;
        }

        let item = default_like(type_link);
        item.set(&string);
        let reference = item.get().unwrap();
        drop(item);
        drop(string);
        //[nll]~^ ERROR cannot move out of `string` because it is borrowed
        println!("{reference}");
    }

    fn two_bounds() {
        let string = String::from("hello");
        let mut type_link = None;
        if false {
            let item = make_two::<&String>(None);
            type_link = Some(&item);
            type_link = None;
        }

        let item = default_like(type_link);
        item.set(&string);
        let reference = item.get().unwrap();
        drop(item);
        drop(string);
        //[nll]~^ ERROR cannot move out of `string` because it is borrowed
        println!("{reference}");
    }
}

mod projection_in_closure {
    use std::fmt::Display;

    trait Lending {
        type Item<'x>: Display;
        fn borrow(s: &str) -> Self::Item<'_>;
    }

    impl Lending for () {
        type Item<'x> = &'x str;

        fn borrow(s: &str) -> &str {
            s
        }
    }

    trait Erase<'a, T> {
        fn erase(value: T) -> Box<dyn Display + 'a>;
    }

    impl<'a, T: Display + 'a> Erase<'a, T> for () {
        fn erase(value: T) -> Box<dyn Display + 'a> {
            Box::new(value)
        }
    }

    // The input implies `C::Item<'x>: 'a`, which the hidden type needs to implement `Erase`.
    fn make<'a, 'x, C: Lending>(_: Option<&'a C::Item<'x>>) -> impl Erase<'a, C::Item<'x>> {}

    fn erase<'a, T, E: Erase<'a, T>>(_: Option<&E>, value: T) -> Box<dyn Display + 'a> {
        E::erase(value)
    }

    fn check<C: Lending>() {
        (|| {
            let string = String::from("hello");

            let mut type_link = None;
            if false {
                type_link = Some(&make::<C>(None));
                type_link = None;
            }

            // Decomposing `C::Item<'x>: 'a` here gives us the `'x: 'a` edge
            // from the borrow of `string` to the trait object.
            let erased = erase(type_link, C::borrow(&string));
            drop(string);
            //[nll]~^ ERROR cannot move out of `string` because it is borrowed
            println!("{erased}");
        })();
    }
}

fn main() {}
