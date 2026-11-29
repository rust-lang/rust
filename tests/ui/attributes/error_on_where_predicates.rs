//@ only-x86_64

#![feature(where_clause_attrs)]
#![feature(diagnostic_on_const)]
#![feature(diagnostic_on_move)]
#![feature(diagnostic_on_type_error)]
#![feature(diagnostic_on_unknown)]

fn test1()
where
    #[link_name = "example"]
    //~^ ERROR the `link_name` attribute cannot be used on where predicates
    (): Copy,
{
}

fn test2()
where
    #[cold]
    //~^ ERROR the `cold` attribute cannot be used on where predicates
    (): Copy,
{
}

fn test3()
where
    #[unsafe(no_mangle)]
    //~^ ERROR the `no_mangle` attribute cannot be used on where predicates
    (): Copy,
{
}

fn test4()
where
    #[diagnostic::on_const(note = "testing")]
    //~^ WARN the `diagnostic::on_const` attribute cannot be used on where predicates
    (): Copy,
{
}

fn test5()
where
    #[diagnostic::on_move(note = "testing")]
    //~^ WARN the `diagnostic::on_move` attribute cannot be used on where predicates
    (): Copy,
{
}

fn test6()
where
    #[diagnostic::on_type_error(note = "testing")]
    //~^ WARN the `diagnostic::on_type_error` attribute cannot be used on where predicates
    (): Copy,
{
}

fn test7()
where
    #[diagnostic::on_unknown(note = "testing")]
    //~^ WARN the `diagnostic::on_unknown` attribute cannot be used on where predicates
    (): Copy,
{
}

fn test8()
where
    #[instruction_set(arm::a32)]
    //~^ ERROR target `x86_64-unknown-linux-gnu` does not support `#[instruction_set(arm::*)]`
    //~| ERROR the `instruction_set` attribute cannot be used on where predicates
    (): Copy,
{
}

fn test9()
where
    #[path = "somefile.rs"]
    //~^ ERROR the `path` attribute cannot be used on where predicates
    (): Copy,
{
}

fn main() {}
