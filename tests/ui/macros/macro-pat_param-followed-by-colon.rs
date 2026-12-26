//@ revisions: e2018 e2024
//@[e2018] edition:2018
//@[e2024] edition:2024
//@ check-pass
//@ reference: macro.decl.follow-set.token-pat_param

macro_rules! match_closure {
    (let $name:ident = |$arg:pat_param : $argty:ty| -> $ret:ty $body:block) => {
        fn $name($arg: $argty) -> $ret $body
    };
}

match_closure!(let say_hi = |name: &str| -> () {
    println!("hi, {name}!");
});

fn main() {
    say_hi("world");
}
