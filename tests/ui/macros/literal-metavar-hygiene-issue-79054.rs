//@ run-pass

macro_rules! outer {
    ($x:literal) => {
        macro_rules! inner {
            ($x) => { true };
            ($_y:literal) => { false };
        }
    };
}

outer!(5);


fn main() {
    assert!(inner!(5));
    assert!(!inner!(6));
}
