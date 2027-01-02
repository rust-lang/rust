//@ run-pass

#[track_caller]
fn main() {
    println!("{}: oh yes", std::panic::Location::caller());
}
