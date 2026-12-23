// A local #[track_caller] frame is not user-relevant, so no row is listed for it.
#[track_caller]
fn tracked() {
    let value = 1;
    let _ = value;
}

fn main() {
    tracked();
    let after = 2;
    let _ = after;
}
