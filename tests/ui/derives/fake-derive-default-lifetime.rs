//@ run-pass
//@ compile-flags: -Zvalidate-mir

struct Inner<'a>(&'a str);

impl Default for Inner<'static> {
    fn default() -> Self {
        Inner("default")
    }
}

#[derive(Default)]
struct Outer<'a>(Inner<'a>);

fn get<'a>(_: &'a str) -> Outer<'a> {
    Outer::default()
}

fn main() {
    let text = String::new();
    assert_eq!(get(&text).0.0, "default");
}
