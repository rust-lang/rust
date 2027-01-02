#![deny(self_type_conversion)]
//@ edition:2024

struct C {
    #[cfg(true)]
    foo: (),
}
#[cfg(true)]
struct D {
    foo: (),
}
#[cfg(true)]
enum Enum1 {
    Variant {
        field: (),
    }
}
enum Enum2 {
    #[cfg(true)]
    Variant {
        field: (),
    }
}
enum Enum3 {
    #[cfg(true)]
    Variant {
        field: (),
    }
}
enum Enum4 {
    Variant {
        field: (),
    }
}
#[cfg(true)]
mod e {
    pub(crate) struct F {
        pub(crate) foo: (),
    }
    pub(crate) const G: () = ();
}
#[cfg(true)]
const H: () = ();

trait T {
    type Assoc: Into<u64>;

    fn foo(&self) -> Self::Assoc;
}

impl T for () {
    type Assoc = u64;
    fn foo(&self) -> u64 { 0 }
}

struct I;

fn question_mark() -> Result<I, I> {
    // Ok, `?` expands to an `.into()` call, but we shouldn't complain about that
    Ok(Err(I)?)
}

macro_rules! in_macro {
    ($expr:expr) => {
        $expr.into()
    }
}
macro_rules! in_macro_2 {
    ($expr:expr) => {
        $expr.into()
        //~^ ERROR useless conversion to the same type: `()`
        //~| ERROR useless conversion to the same type: `u16`
    }
}
macro_rules! in_macro_3 {
    ($expr1:expr, $expr2:expr) => {
        // FIXME: should likely complain about `$expr1` only, but now it doesn't complain at all.
        ($expr1.into(), $expr2.into())
    }
}
macro_rules! in_macro_4 {
    ($expr1:expr, $expr2:expr) => {
        ($expr1.into(), $expr2.into())
        //~^ ERROR useless conversion to the same type: `()`
        //~| ERROR useless conversion to the same type: `()`
        //~| ERROR useless conversion to the same type: `()`
        //~| ERROR useless conversion to the same type: `u16`
    }
}
macro_rules! in_macro_5 {
    ($expr1:expr, $expr2:expr) => {
        ($expr1.into(), $expr2.into())
    }
}

macro_rules! multiple_arms_ok {
    ($($ty:ty: $expr:expr,)*) => {
        $(
            let _: $ty = $expr.into();
        )*
    }
}

macro_rules! multiple_arms {
    ($($ty:ty: $expr:expr,)*) => {
        $(
            let _: $ty = $expr.into();
            //~^ ERROR useless conversion to the same type: `()`
            //~| ERROR useless conversion to the same type: `u64`
        )*
    }
}

struct Source;
mod re_export {
    cfg_select! {
        _ => {
            mod select {
                pub(crate) use crate::Source as Target;
            }
            use select as rename;
        }
    }

    pub(crate) use rename::Target;
}

fn into(x: re_export::Target) -> Source {
    x.into() // Ok because `foo::Target` is re-exported from a `cfg`d module
}

fn main() {
    let c = C { foo: ().into() }; // Ok, field `C.foo` is behind a `cfg` attr
    let () = c.foo.into(); // Ok, field `C.foo` is behind a `cfg` attr
    let d = D { foo: ().into() }; // Ok, `D` is behind a `cfg` attr
    let () = d.foo.into(); // Ok, `D` is behind a `cfg` attr
    let f = e::F { foo: ().into() }; // Ok, `e` is behind a `cfg` attr
    let () = f.foo.into(); // Ok, `e` is behind a `cfg` attr
    let () = e::G.into(); // Ok, `e` is behind a `cfg` attr
    let () = H.into(); // Ok, `H` is behind a `cfg` attr
    let _ = ().foo(); // Ok, `T::Assoc` has an `Into<_>` bound
    let () = in_macro!(()); // Ok, there's another macro expansion where the `.into()` isn't useless
    let _: u64 = in_macro!(0u16); // Ok, the expanded `.into()` isn't entirelyl uselses
    let () = in_macro_2!(());  // Not ok, pointing into the macro
    let _: u16 = in_macro_2!(0u16); // Not ok, pointing into the macro
    let _: ((), ()) = in_macro_3!((), ()); // Should complain about the first argument, but doesn't
    let _: ((), u64) = in_macro_3!((), 0u16); // because *one* of the `.into()` wasn't useless.
    let _: ((), ()) = in_macro_4!((), ()); // Not ok, because both into calls are useless
    let _: ((), u16) = in_macro_4!((), 0u16); // Not ok, because both into calls are useless
    let _: ((), ()) = in_macro_5!((), ()); // Ok, because the next call is not useless
    let _: (u64, u64) = in_macro_5!(0u16, 0u16); // Ok
    multiple_arms_ok! {
        (): (), // Ok because of the next line
        u64: 0u16,
    }
    multiple_arms! {
        (): (),
        u64: 0u64,
    }
    let _ = Enum1::Variant { field: ().into() }; // Ok, `Enum1` is behind a `cfg` attr
    let _ = Enum2::Variant { field: ().into() }; // Ok, `Enum2::Variant` is behind a `cfg` attr
    let _ = Enum3::Variant { field: ().into() }; // Ok, `field` is behind a `cfg` attr
    let _ = Enum4::Variant { field: ().into() }; //~ ERROR: useless conversion
}
