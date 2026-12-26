//@ build-pass

#![expect(unreachable_code)]

fn main() {
    let x: &[isize] = &[1, 2, 3, 4, 5];
    panic!();
    // In dead code, you can mutably index an immutable slice
    let _foo = &mut x[2..4];
}
