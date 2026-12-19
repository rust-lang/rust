//@ check-pass
//@ edition: 2024

#![crate_type = "lib"]
#![feature(return_type_notation)]

trait HasBar {
    async fn bar()
    where
        Self::bar(..): Sync;

    async fn baz(&self)
    where
        <Self as HasBar>::baz(..): Sync;
}

fn foo<T: HasBar>()
where
    <T as HasBar>::bar(..): Sync,
    T::baz(..): Sync,
{
}

trait Mutual {
    async fn a(_: &'static str)
    where
        Self::b(..): Sized;

    async fn b(_: &'static str)
    where
        Self::a(..): Sized;
}

fn mutual<T: Mutual>()
where
    <T as Mutual>::a(..): Sized,
{
}
