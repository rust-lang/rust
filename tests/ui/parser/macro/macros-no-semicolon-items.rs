macro_rules! foo()  //~ ERROR semicolon
                    //~| ERROR macros must contain at least one rule

macro_rules! bar {
    ($($tokens:tt)*) => {}
}

bar!( //~ ERROR semicolon
    blah
    blah
    blah
)

macro_rules! item_then_block {
    ($item:item $block:block) => {};
}

item_then_block! { macro_rules! nested() {} } //~ ERROR semicolon

fn main() {
    macro_rules! baz(() => {}) //~ ERROR semicolon
    { baz!(); }
}
