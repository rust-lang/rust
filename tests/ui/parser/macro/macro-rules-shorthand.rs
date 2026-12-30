//@ run-rustfix

// Regression test for #96014.
macro_rules! count_tts($($t:tt)*) { 0 }
//~^ ERROR `macro_rules!` does not support single-matcher shorthand

fn main() {
    let _ = count_tts!(a b c);
    macro_rules! pair($key:ident => $value:expr) { (stringify!($key), $value) }
    //~^ ERROR `macro_rules!` does not support single-matcher shorthand
    let _ = pair!(x => 1);
}
