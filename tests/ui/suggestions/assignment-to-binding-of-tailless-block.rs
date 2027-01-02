//@ dont-require-annotations: HELP
fn main() {
    let v = {






        2; //~ HELP: remove this semicolon
    };





    let x = {
        ();






        v
    };






    let y = x;






    if let 42 = y {} //~ ERROR: mismatched types







    assert!(42 == y); //~ ERROR: can't compare
    assert!(y == 42); //~ ERROR: mismatched types
}
