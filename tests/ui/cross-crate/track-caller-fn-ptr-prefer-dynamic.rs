//@ run-pass
//@ needs-dynamic-linking
//@ needs-crate-type: dylib
//@ aux-build:track_caller_fn_ptr_aux.rs
//@ compile-flags: -Cprefer-dynamic -Ccodegen-units=2 -Copt-level=0

extern crate track_caller_fn_ptr_aux as aux;

use std::hint::black_box;

mod other_cgu {
    use std::hint::black_box;

    use super::aux;

    #[inline(never)]
    pub fn exercise() {
        let f: fn() -> usize = aux::tracked;
        assert_eq!(black_box(f)(), 1);

        let g: fn() -> usize = aux::generic_tracked::<i32>;
        assert_eq!(black_box(g)(), 2);

        let obj: &dyn aux::MyTrait = &aux::S;
        assert_eq!(black_box(obj).method(), 3);

        assert_eq!(aux::inlined_fn(), 4);
    }
}

fn main() {
    let f: fn() -> usize = aux::tracked;
    assert_eq!(black_box(f)(), 1);

    let g: fn() -> usize = aux::generic_tracked::<i32>;
    assert_eq!(black_box(g)(), 2);

    let obj: &dyn aux::MyTrait = &aux::S;
    assert_eq!(black_box(obj).method(), 3);

    let m: fn(&aux::S) -> usize = <aux::S as aux::MyTrait>::method;
    assert_eq!(black_box(m)(&aux::S), 3);

    assert_eq!(aux::inlined_fn(), 4);

    other_cgu::exercise();
}
