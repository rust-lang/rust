//@ check-pass

macro_rules! wat {
    ($($tt:tt)*) => {}
}

fn main(){
    #[deny(keyword_idents_2024)]
    //~^ WARN the `deny` attribute cannot be used on macro calls
    wat!(gen);
}
