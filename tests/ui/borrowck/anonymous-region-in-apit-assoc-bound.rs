// Regression test for https://github.com/rust-lang/rust/issues/124340

#![feature(anonymous_lifetime_in_impl_trait)]

trait Producer {
    type Output;
    fn produce(self) -> Self::Output;
}

trait SomeTrait<'a> {}

fn force_same_lifetime<'a>(_: &'a i32, _: impl SomeTrait<'a>) {}
fn force_mut<'a>(_: &mut &'a i32, _: &'a mut i32) {}

fn foo<'a>(s: &'a i32, producer: impl Producer<Output: SomeTrait<'_>>) {
    force_same_lifetime(s, producer.produce());
    //~^ ERROR lifetime may not live long enough
}

fn closure_capture(producer: impl Producer<Output: SomeTrait<'_>>) {
    let _ = |s: &i32| {
        force_same_lifetime(s, producer.produce());
        //~^ ERROR borrowed data escapes outside of closure
    };
}

fn destructured_arg<'a>(s: &'a i32, (producer,): (impl Producer<Output: SomeTrait<'_>>,)) {
    force_same_lifetime(s, producer.produce());
    //~^ ERROR lifetime may not live long enough
}

fn nested_assoc_eq<'a>(s: &mut &'a i32, p: impl Producer<Output: Producer<Output = &'_ mut i32>>) {
    force_mut(s, p.produce().produce());
    //~^ ERROR lifetime may not live long enough
}

fn main() {}
