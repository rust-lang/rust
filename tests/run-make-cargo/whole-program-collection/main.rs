// CHECK: @A = dso_local constant [1 x i8] zeroinitializer, align 1

fn main() {
    std::hint::black_box(dep::A);
}
