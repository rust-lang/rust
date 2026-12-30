// Regression test for #96014.
macro_rules! count_tts($($t:tt)*) { 0 }
//~^ ERROR macros that expand to items must be delimited with braces or followed by a semicolon
//~| ERROR expected item, found `{`

fn main() {
    let _ = count_tts!(a b c);
}
