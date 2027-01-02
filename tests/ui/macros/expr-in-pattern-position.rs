//! Regression test for #158243
macro_rules! id {
    ($x:expr) => {
        $x
    };
}
fn main() {
    |id!((|| {
         //~^ ERROR: arbitrary expressions aren't allowed in patterns
         use std::ops::Add;
         1.add(3);
     }))| {};

    |a,
     id!({
         //~^ ERROR: arbitrary expressions aren't allowed in patterns
         let x = ();
         || {
             use std::ops::Add;
             1.add(3);
         }
     }),
     b| {};
}
