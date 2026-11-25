//@ aux-crate: dep=const-eval-priv.rs
//@ run-pass

#![feature(type_info)]

use std::any::TypeId;
use std::marker::PhantomData;

struct A;
impl A {
    fn a<'a, 'b>(_: &'a str, _: &'b str) -> &'a str {
        //~^ WARN associated items `a`, `b`, `C`, and `D` are never used [dead_code]
        "mrow"
    }
    fn b(_: &'static str) {}

    const C: fn() -> &'static str = || "mrow";
    const D: for<'a> fn(&'a ()) -> &'a str = |()| "mrow";
}

struct B<T> {
    d: PhantomData<T>,
}
impl<T> B<T> {
    fn a(_: T) -> String {
        //~^ WARN associated items `a` and `B` are never used [dead_code]
        "mrow".to_string()
    }

    const B: Option<T> = None;
}

struct C<'a> {
    d: &'a str,
    //~^ WARN field `d` is never read [dead_code]
}
impl<'a> C<'a> {
    fn a(_: &'a str) {}
    //~^ WARN associated function `a` is never used [dead_code]
}

fn c<'a, 'b>() {
    //~^ WARN function `c` is never used [dead_code]
    // 'a is erased
    const {
        let type_id_a = TypeId::of::<A>();
        assert!(type_id_a.get_impl_fn_ptr::<fn(&'a str, &'b str) -> &'a str>("a").is_none())
    }
}

fn main() {
    const {
        // Tests the querying of non-public items from another crate (const-eval-priv.rs)
        // Items should only be visible if they are visible from the const block in which
        // they are queried. Querying impl items in (const-eval-priv.rs)::A should return Some,
        // but querying them from this this file returns None.

        let type_id_foo = TypeId::of::<dep::Foo>();

        assert!(
            dep::A == true
                && type_id_foo.get_impl_fn_ptr::<fn() -> i32>("meow").is_none()
                && type_id_foo.get_impl_fn_ty("meow").is_none()
                && type_id_foo.get_impl_const("Bar").is_none()
                && type_id_foo.get_impl_fn_ptr::<fn() -> i32>("bwa").is_some()
                && type_id_foo.get_impl_fn_ty("bwa").is_some()
                && type_id_foo.get_impl_const("Aaa").is_some()
        );

        // Other tests
        let type_id_a = TypeId::of::<A>();

        assert!(
            type_id_a.get_impl_fn_ptr::<for<'a, 'b> fn(&'a str, &'b str) -> &'a str>("a").is_some()
        );
        assert!(
            type_id_a.get_impl_fn_ptr::<for<'b> fn(&'b str, &'b str) -> &'b str>("a").is_none()
        );
        assert!(
            type_id_a.get_impl_fn_ptr::<for<'b, 'c> fn(&'b str, &'c str) -> &'c str>("a").is_none()
        );

        assert!(type_id_a.get_impl_const("C").is_some());
        assert!(type_id_a.get_impl_const("D").is_some());

        assert!(type_id_a.get_impl_fn_ptr::<fn(&'static str)>("b").is_none());

        let type_id_b = TypeId::of::<B<i32>>();
        assert!(type_id_b.get_impl_fn_ptr::<fn(i32)>("b").is_none());
        assert!(type_id_b.get_impl_const("B").is_none());

        assert!(TypeId::of::<C>().get_impl_fn_ptr::<for<'a> fn(&'a str)>("b").is_none());
    };
}
