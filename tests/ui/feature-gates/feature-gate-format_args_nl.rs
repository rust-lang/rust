use std::format_args_nl; //~ ERROR: use of unstable

fn main() {
    format_args_nl!(""); //~ ERROR: use of unstable
}
