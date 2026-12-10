//@ ignore-arm
//@ normalize-stderr: "target `[^`]+` does not support" -> "target `<TARGET>` does not support"

#![feature(where_clause_attrs)]

fn test()
where
    #[instruction_set(arm::a32)]
    //~^ ERROR does not support `#[instruction_set(arm::*)]`
    //~| ERROR the `instruction_set` attribute cannot be used on where predicates
    (): Copy,
{
}

fn main() {}
