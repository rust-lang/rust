// Demonstrate that we still consider keyword `box` to begin expressions (`can_begin_expr`) even
// though we officially no longer support box expressions (#108471).
// It means that we take the first rule and fail immediately afterward.

// NOTE: Don't consider removing `box` as its reserved for potential future use.

macro_rules! mk {
    ($e:expr) => {};
    (box $e:expr) => {};
}

mk!(box 0); //~ ERROR expected expression, found reserved keyword `box`

fn main() {}
