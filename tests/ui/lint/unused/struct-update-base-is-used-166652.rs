//@ check-pass
//@ edition: 2024

#![deny(unused_variables)]
#![warn(unused_assignments)]

#[derive(Clone, Copy, Default)]
struct Margins {
    top: i32,
    left: i32,
}

struct NotCopy {
    a: String,
}

macro_rules! reset {
    ($base:expr) => {
        Margins { top: 0, left: 0, ..$base }
    };
}

fn param(group: Margins) -> Margins {
    Margins { top: 0, left: 0, ..group }
}

fn let_binding() -> Margins {
    let group = Margins::default();
    Margins { top: 0, left: 0, ..group }
}

fn closure_param() -> impl Fn(Margins) -> Margins {
    |group| Margins { top: 0, left: 0, ..group }
}

fn used_in_closure() -> Margins {
    let group = Margins::default();
    let f = || Margins { top: 0, left: 0, ..group };
    f()
}

fn used_in_macro_in_closure() -> Margins {
    let group = Margins::default();
    let f = || reset!(group);
    f()
}

fn maybe_reassigned(reassign: bool) -> Margins {
    let mut group = Margins::default();
    if reassign {
        group = Margins { top: 1, left: 1 };
    }
    Margins { top: 0, left: 0, ..group }
}

fn overwritten_after(mut group: Margins) -> Margins {
    let margins = Margins { top: 0, left: 0, ..group };
    group = Margins::default(); //~ WARN value assigned to `group` is never read
    margins
}

fn field_of_base(pair: (Margins, i32)) -> Margins {
    Margins { top: 0, left: 0, ..pair.0 }
}

fn not_copy(base: NotCopy) -> NotCopy {
    NotCopy { a: String::new(), ..base }
}

fn main() {
    param(Margins::default());
    let_binding();
    closure_param()(Margins::default());
    used_in_closure();
    used_in_macro_in_closure();
    maybe_reassigned(true);
    overwritten_after(Margins::default());
    field_of_base((Margins::default(), 0));
    not_copy(NotCopy { a: String::new() });
}
