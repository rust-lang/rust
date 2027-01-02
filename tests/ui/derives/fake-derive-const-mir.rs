//@ run-pass
//@ compile-flags: -Zvalidate-mir

#![feature(derive_const, const_trait_impl, const_clone, default_field_values)]

#[derive_const(Clone)]
struct Number(i32);

const CLONED: Number = Number(3).clone();

#[derive(Default)]
#[expect(unevaluated_default_field_value)]
struct Record<T> {
    value: T,
    count: usize = 45,
}

#[derive(Default)]
enum Choice {
    Other,
    #[default]
    Selected { value: u8 = 12 },
}

fn main() {
    assert_eq!(CLONED.0, 3);
    let record = Record::<String>::default();
    assert_eq!((record.value, record.count), (String::new(), 45));
    let _ = Choice::Other;
    assert!(matches!(Choice::default(), Choice::Selected { value: 12 }));
}
