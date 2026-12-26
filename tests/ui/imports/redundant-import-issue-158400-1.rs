#![deny(redundant_imports)]
//~^ NOTE the lint level is defined here

macro_rules! identity {
    ($($tt:tt)*) => {
        $($tt)*
    };
}

identity! {
    #[path = "auxiliary/aux-issue-158400.rs"]
    pub mod foo; //~? ERROR the item `None` is imported redundantly
}

#[allow(unused)]
fn main() {}
