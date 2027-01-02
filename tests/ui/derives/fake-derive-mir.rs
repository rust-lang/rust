//@ run-pass
//@ compile-flags: -Zvalidate-mir

#![allow(dead_code)]

use std::cmp::Ordering::*;
use std::hash::{DefaultHasher, Hash, Hasher};

#[derive(Clone, Default, Debug, Hash, Eq, PartialEq, Ord, PartialOrd)]
#[repr(i16)]
enum Message<T> {
    Pair(T, u32) = 42,
    #[default]
    Empty = -7,
    Named { key: u8, value: T } = 4,
}

#[repr(packed)]
#[derive(Clone, Copy, Debug, Hash, PartialEq)]
struct Packed<'a, T>(u8, &'a T);

#[derive(Copy, Clone)]
union Bits {
    word: u32,
}

#[derive(Debug)]
struct Tail<T: ?Sized>(u8, T);

#[derive(PartialEq)]
enum Tag {
    A,
    B,
}

#[derive(PartialEq)]
struct Scalars(bool, char, i32, u16, f64);

#[derive(Hash)]
struct Unit;

fn hash(x: impl Hash) -> u64 {
    let mut state = DefaultHasher::new();
    x.hash(&mut state);
    state.finish()
}

fn main() {
    assert!(Tag::A == Tag::A && Tag::A != Tag::B);
    let scalars = |f| Scalars(true, 'λ', -2, 3, f);
    assert!(scalars(0.0) == scalars(-0.0));
    assert!(scalars(f64::NAN) != scalars(f64::NAN));
    assert!(Wrapper(Observed(1)) < Wrapper(Observed(2)));
    assert!(Borrowed(&[Observed(1)]) < Borrowed(&[Observed(2)]));
    use Message::*;
    let a = Pair("abc".to_owned(), 2);
    let b = Pair("abc".to_owned(), 3);
    let c = Named { key: 1, value: "value".to_owned() };
    assert_eq!(a, a.clone());
    assert_ne!(a, b);
    assert_ne!(a, c);
    assert_eq!(a.cmp(&b), Less);
    assert_eq!(a.partial_cmp(&b), Some(Less));
    assert_eq!(c.cmp(&a), Less);
    assert!(c < a);
    assert_eq!(Message::<String>::default(), Empty);
    assert_eq!(Empty.cmp(&a), Less);
    assert_eq!(Empty.partial_cmp(&c), Some(Less));
    assert_eq!(Empty::<u8>.partial_cmp(&Empty), Some(Equal));
    assert_eq!(Pair(f32::NAN, 2).partial_cmp(&Pair(1.0, 1)), None);
    assert_eq!(hash(&a), hash((42i16, "abc", 2u32)));
    assert_eq!(hash(Empty::<u8>), hash(-7i16));
    assert_eq!(hash(Unit), hash(()));
    assert_eq!(format!("{a:?}"), "Pair(\"abc\", 2)");
    assert_eq!(format!("{c:#?}"), "Named {\n    key: 1,\n    value: \"value\",\n}");
    assert_eq!(format!("{:?}", Empty::<u8>), "Empty");
    let tail: &Tail<[u16]> = &Tail(1, [2, 3]);
    assert_eq!(tail.0, 1);
    assert_eq!(format!("{tail:?}"), "Tail(1, [2, 3])");
    let value = String::from("text");
    let p = Packed(1, &value);
    assert_eq!(p.clone(), p);
    assert_eq!(hash(&p), hash((1u8, &value)));
    assert_eq!(format!("{p:?}"), "Packed(1, \"text\")");
    assert_eq!(unsafe { Bits { word: 123 }.clone().word }, 123);
}

#[derive(PartialEq, Eq, Ord)]
struct Observed(u8);

impl PartialOrd for Observed {
    fn partial_cmp(&self, _: &Self) -> Option<std::cmp::Ordering> {
        panic!()
    }
}

#[derive(PartialEq, Eq, Ord, PartialOrd)]
struct Wrapper(Observed);

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Borrowed<'a, const N: usize>(&'a [Observed; N]);
