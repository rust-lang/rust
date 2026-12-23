// This should fail even without validation
//@compile-flags: -Zmiri-disable-validation

struct Human;

#[expect(invalid_value)]
fn main() {
    let _x: ! = unsafe {
        std::mem::transmute::<Human, !>(Human) //~ ERROR: entering unreachable code
    };
}
