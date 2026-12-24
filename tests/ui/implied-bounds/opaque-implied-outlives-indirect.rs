//@ edition: 2024
//@ revisions: nll polonius
//@ ignore-compare-mode-polonius (explicit revisions)
//@ [nll] compile-flags: -Zpolonius=off
//@ [polonius] compile-flags: -Zpolonius=next
//@ known-bug: #142239

// In opaque-implied-outlives-type-test.rs, the opaque is a generic argument
// of a function item in MIR. Here we use the opaque indirectly.
//
// In each case, `E` is the return type of `make`. Its hidden type `T` only
// satisfies the `'a` bound because the input `&'a T` implies `T: 'a`.

#![feature(return_type_notation)]
#![forbid(unsafe_code)]

use std::marker::PhantomData;

trait Empty {}
impl<T> Empty for T {}

trait Make<'a>: Copy {
    fn make(value: &'a Self) -> impl From<Self> + 'a {
        *value
    }
}

impl<'a, T: Copy> Make<'a> for T {}

trait Identity {
    type Id;
}

impl<T> Identity for T {
    type Id = T;
}

struct Wrapper<T, E> {
    value: T,
    marker: PhantomData<E>,
}

trait Erase {
    fn erase(&self) -> Box<dyn Empty>;
}

mod associated_const {
    use super::*;

    impl<T: Make<'static>, E> Wrapper<T, E>
    where
        T::make(..): Identity<Id = E>,
        E: From<T> + 'static,
    {
        const ERASE: fn(T) -> Box<dyn Empty> = |value| Box::new(E::from(value));
    }

    pub fn hide(value: &String) -> Box<dyn Empty> {
        // `E` occurs in `Wrapper<T, E>::ERASE` but not in the function pointer type.
        Wrapper::ERASE(value)
    }
}

mod aggregate {
    use super::*;

    impl<T: Make<'static>, E> Erase for Wrapper<T, E>
    where
        T::make(..): Identity<Id = E>,
        E: From<T> + 'static,
    {
        fn erase(&self) -> Box<dyn Empty> {
            Box::new(E::from(self.value))
        }
    }

    pub fn hide(value: &String) -> Box<dyn Empty> {
        // The aggregate carries `E`. The call through the trait object doesn't.
        let wrapper: &dyn Erase = &Wrapper { value, marker: PhantomData };
        wrapper.erase()
    }
}

mod blanket_impl {
    use super::*;

    impl<T: Make<'static>, E> Erase for T
    where
        T::make(..): Identity<Id = E>,
        E: From<T> + 'static,
    {
        fn erase(&self) -> Box<dyn Empty> {
            Box::new(E::from(*self))
        }
    }

    pub fn hide(value: &String) -> Box<dyn Empty> {
        // Only impl selection mentions `E`. The callee is `<&String as Erase>::erase`.
        value.erase()
    }
}

mod free_fn {
    use super::Empty;

    fn make<'a, T: Copy>(value: &'a T) -> impl From<T> + 'a {
        *value
    }

    trait Erase {
        fn erase(&self) -> Box<dyn Empty>;
    }

    // `FnOnce` lets us name the opaque without return type notation.
    impl<T: Copy, F, A, E> Erase for (T, F, Option<A>)
    where
        F: FnOnce(A) -> E,
        E: From<T> + 'static,
    {
        fn erase(&self) -> Box<dyn Empty> {
            Box::new(E::from(self.0))
        }
    }

    pub fn hide(value: &String) -> Box<dyn Empty> {
        // `None` lets us infer the argument type of `make` without constructing it.
        // FIXME: still unsound. This coercion should require `value: &'static String`.
        let wrapper: &dyn Erase = &(value, make, None);
        wrapper.erase()
    }
}

fn main() {
    let s = String::from("hello");
    let erased = [
        associated_const::hide(&s),
        aggregate::hide(&s),
        blanket_impl::hide(&s),
        free_fn::hide(&s),
    ];
    drop(s);
    drop(erased);
}
