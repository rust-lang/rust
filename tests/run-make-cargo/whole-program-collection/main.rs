// CHECK: @A = dso_local constant [1 x i8] zeroinitializer, align 1
// CHECK: define {{.*}}@wpc_add(

unsafe extern "C" {
    safe fn wpc_add(a: u32, b: u32) -> u32;
}

fn main() {
    std::hint::black_box(dep::A);

    assert_eq!(wpc_add(2, 3), 5);

    // Each thread has its own counter.
    assert_eq!(dep::increment_counter(), 1);
    std::thread::spawn(|| assert_eq!(dep::increment_counter(), 1)).join().unwrap();
    assert_eq!(dep::increment_counter(), 2);

    // Generic code from another crate, which also exercises the allocator.
    assert_eq!(dep::sum(vec![1u8, 2, 3]), 6);

    // Unwind through a frame from another crate. This needs the personality function.
    std::panic::set_hook(Box::new(|_| {}));
    let result = std::panic::catch_unwind(|| dep::do_panic("expected panic"));
    assert_eq!(result.unwrap_err().downcast_ref::<String>().unwrap(), "expected panic");

    println!("whole-program-collection works");
}
