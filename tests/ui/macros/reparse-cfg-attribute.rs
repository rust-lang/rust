macro_rules! mac {
    ($e : expr) => {
        #[cfg($e)]
        fn func(); //~ ERROR: free function without a body
    };
}

mac!(any(sum as float));
//~^ ERROR expected one of `(`, `)`, `,`, `::`, or `=`, found keyword `as`

fn main() {}
