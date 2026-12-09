//@ aux-crate: dep=const-eval-priv.rs
//@ run-pass

#![feature(type_info)]
use std::any::TypeId;

const fn type_id_of_val<T: 'static>(_: &T) -> TypeId {
    //~^ WARN function `type_id_of_val` is never used
    TypeId::of::<T>()
}

struct A;
//~^ WARN struct `A` is never constructed
impl A {
    fn a<'a, 'b>(_: &'a str, _: &'b str) -> &'a str {
        //~^ WARN associated function `a` is never used [dead_code]
        "mrow"
    }
}

fn c<'a, 'b>() {
    //~^ WARN function `c` is never used [dead_code]
    // 'a & 'b are erased
    const {
        let type_id_a = type_id_of_val(&A::a);
        assert!(type_id_a.fn_def_to_fn_ptr::<fn(&'a str, &'b str) -> &'a str>().is_none());
        assert!(
            type_id_a.fn_def_to_fn_ptr::<for<'c, 'd> fn(&'c str, &'d str) -> &'c str>().is_some()
        );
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
                // not visible from here
                && type_id_foo.get_impl_fn_ty("meow").is_none()
                && type_id_foo.get_impl_const("Bar").is_none()
                // visible from here
                && type_id_foo.get_impl_fn_ty("bwa").is_some()
                && type_id_foo.get_impl_const("Aaa").is_some()
        );
    };
}
