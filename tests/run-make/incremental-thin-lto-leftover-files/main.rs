fn main() {
    println!("{}", dep::value() + if cfg!(changed_main) { 1 } else { 0 });
}
