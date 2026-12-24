//@ check-pass

#![deny(dead_code, unfulfilled_lint_expectations)]

#[derive(Hash)]
struct Hashed(u8);

#[derive(PartialEq)]
enum Compared {
    Item { value: u8 },
    #[expect(dead_code)]
    Unused(u8),
}

#[derive(PartialOrd)]
struct Ordered(u8);

impl PartialEq for Ordered {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

#[derive(Ord, Eq)]
struct Total(u8);

impl PartialEq for Total {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl PartialOrd for Total {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, Copy, Default, Eq)]
struct Trivial(#[expect(dead_code)] u8);

impl PartialEq for Trivial {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

fn main() {
    let _ = Hashed(1);
    let _ = Compared::Item { value: 2 };
    let _ = Ordered(3);
    let _ = Total(4);
    let _ = Trivial(5);
}
