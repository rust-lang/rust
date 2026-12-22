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







    // FIXME: the following should also point at `v` and suggest removal of the `;` (#55076).
    assert!(42 == y); //~ ERROR: can't compare
}
