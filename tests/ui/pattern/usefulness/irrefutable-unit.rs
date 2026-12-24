//@ run-pass

pub fn main() {
    let ((),()) = ((),());
}

//@ reference: patterns.tuple.refutable
