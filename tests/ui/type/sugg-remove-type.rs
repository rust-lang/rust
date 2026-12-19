// Suggest the user to remove the type annotation if a
// same local variable exsists.

fn main(){
    let mut _a = 13;
    _a: u32 = 42;
    //~^ ERROR expected identifier, found `:`
    //|^ SUGG remove type annotation
    //|^ SUGG introduce a new binding
}
