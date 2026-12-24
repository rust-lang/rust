//@ run-pass
//@ needs-unwind
//@ compile-flags: -Zvalidate-mir

use std::cell::RefCell;
use std::panic::catch_unwind;

thread_local! {
    static EVENTS: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

struct Field(u8);

impl Drop for Field {
    fn drop(&mut self) {
        EVENTS.with(|events| events.borrow_mut().push(self.0));
    }
}

impl Clone for Field {
    fn clone(&self) -> Self {
        assert_ne!(self.0, 3);
        Self(self.0)
    }
}

impl Default for Field {
    fn default() -> Self {
        Self(4)
    }
}

struct Fails;

impl Default for Fails {
    fn default() -> Self {
        panic!()
    }
}

#[derive(Clone)]
struct Triple<T>(T, T, T);

#[derive(Default)]
#[allow(dead_code)]
struct Pair(Field, Fails);

fn main() {
    let value = Triple(Field(1), Field(2), Field(3));
    assert!(catch_unwind(|| value.clone()).is_err());
    EVENTS.with(|events| assert_eq!(events.take(), [2, 1]));
    assert!(catch_unwind(Pair::default).is_err());
    EVENTS.with(|events| assert_eq!(events.take(), [4]));
    drop(value);
    EVENTS.with(|events| assert_eq!(events.take(), [1, 2, 3]));
}
