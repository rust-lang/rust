//@ check-pass
//@ edition: 2021

fn foo<'r#struct>() {}

fn hr<T>() where for<'r#struct> T: Into<&'r#struct ()> {}

trait Foo<'r#struct> {}

trait Bar<'r#struct> {
    fn method(&'r#struct self) {}
    fn method2(self: &'r#struct Self) {}
}

fn labeled() {
    'r#struct: loop {
        break 'r#struct;
    }
}

fn main() {}

//@ reference: lex.token.life.intro
//@ reference: lex.token.life.raw.allowed
//@ reference: lex.token.life.raw.intro
//@ reference: lex.token.life.syntax
