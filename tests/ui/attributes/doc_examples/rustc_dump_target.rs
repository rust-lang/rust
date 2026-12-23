//@ dont-require-annotations: ERROR
//@ compile-flags: --crate-type lib -Z ui-testing=no

#![feature(rustc_attrs)]
#![feature(stmt_expr_attributes)]

#[rustc_dump_target]
const _: () = {};

fn main(){
    let x = #[rustc_dump_target] 42;

    #[rustc_dump_target] (x + 1);

    #[rustc_dump_target]
    42_i8.abs();

    #[rustc_dump_target]
    {}

    #[rustc_dump_target]
    {};
}
