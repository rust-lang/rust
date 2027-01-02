// We can't treat `reuse` as the start of a delegation item if it's followed by `::` since `reuse`
// is but a weak keyword and `reuse::segment` should continue to denote a path where the first
// segment is called `reuse`. So in order to `reuse` a global path, you need to force it using `k#`.
//
// See also <https://github.com/rust-lang/rust/issues/168491>.

//@ check-pass
//@ edition: 2021..
#![feature(fn_delegation, forced_keywords)]

k#reuse ::std::array::repeat;

fn main() {
    let _: [_; 3] = repeat("reuse!");

    k#reuse ::std::mem::discriminant;

    let _ = discriminant(&None::<()>);
}
