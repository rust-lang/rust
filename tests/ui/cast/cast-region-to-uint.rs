//@ run-pass

pub fn main() {
    let x: isize = 3;
    println!("&x={:x}", (&x as *const isize as usize));
}

//@ reference: expr.as.pointer-as-int
