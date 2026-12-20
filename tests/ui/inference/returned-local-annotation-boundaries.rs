// Do not infer annotation hints from unrelated locals, coercion targets, closures,
// or destructuring declarations.

#[derive(Default)]
struct Something { value: i32 }
trait Trait {}

fn unrelated() -> Something {
    let value = Default::default();
    //~^ ERROR type annotations needed
    let _ = value.value;
    Something { value: 0 }
}

fn coercion() -> Box<dyn Trait> {
    let value = Default::default();
    //~^ ERROR type annotations needed
    let _ = value.field;
    value
}

fn closure() -> Something {
    let _ = || {
        let value = Default::default();
        //~^ ERROR type annotations needed
        let _ = value.value;
        value
    };
    Something { value: 0 }
}

fn later_known() -> Something {
    // The return type describes value2, not the entire tuple declaration.
    let (mut value1, mut value2) = Default::default();
    //~^ ERROR type annotations needed
    value1 = 100;
    value2.value = 100;
    value2
}

fn make<T: Default>() -> &'static T {
    Box::leak(Box::new(T::default()))
}

fn deref_coercion() -> &'static str {
    // FIXME: The suggested `&str` fails both the initializer's bounds and the method lookup.
    // The valid annotation below shows that the return type need not be the local's type.
    let value = make();
    //~^ ERROR type annotations needed
    let _ = value.capacity();
    value
}

fn annotated_deref_coercion() -> &'static str {
    let value: &'static String = make();
    let _ = value.capacity();
    value
}

fn captured_use() {
    let value = Default::default();
    //~^ ERROR type annotations needed
    let _ = value.value;
    let _ = || {
        // An annotation in a nested body must not supply a hint for the captured local.
        let _: Something = value;
    };
}

fn shadowed_use() -> Something {
    let value = Default::default();
    //~^ ERROR type annotations needed
    let _ = value.value;
    let value = Something { value: 0 };
    value
}

fn main() {}
