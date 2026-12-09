// Compiler:
//
// Run-time:
//   status: 0

#[cfg(all(target_arch = "x86_64", not(windows)))]
mod tests {
    use std::hint::black_box;
    use std::mem::transmute;

    #[derive(Clone, Copy)]
    #[repr(C)]
    union FloatUnion {
        first: f32,
        second: f32,
    }

    #[repr(C)]
    struct FloatUnionPair {
        union: FloatUnion,
        float: f32,
    }

    #[inline(never)]
    extern "C" fn swap_floats(value: FloatUnionPair) -> FloatUnionPair {
        FloatUnionPair {
            union: FloatUnion { first: value.float },
            float: unsafe { value.union.second },
        }
    }

    // The C ABI passes `FloatUnionPair` in an SSE register, like `f64`. Calling the function with
    // `f64` fails if the backend passes the union as an integer.
    pub fn union_of_floats() {
        let swap: extern "C" fn(f64) -> f64 =
            unsafe { transmute(swap_floats as extern "C" fn(FloatUnionPair) -> FloatUnionPair) };
        let swapped = black_box(swap)(unsafe { transmute::<[f32; 2], f64>([1.0, 2.0]) });
        assert_eq!(unsafe { transmute::<f64, [f32; 2]>(swapped) }, [2.0, 1.0]);
    }

    #[repr(C)]
    struct FloatUnionsAndInteger {
        unions: [FloatUnion; 2],
        integer: u64,
    }

    #[inline(never)]
    extern "C" fn sum(value: FloatUnionsAndInteger) -> f32 {
        unsafe { value.unions[0].first + value.unions[1].first + value.integer as f32 }
    }

    // The C ABI passes `FloatUnionsAndInteger` in an SSE register and an integer register, like
    // separate `f64` and `u64` parameters.
    pub fn union_of_floats_and_integer() {
        let sum: extern "C" fn(f64, u64) -> f32 =
            unsafe { transmute(sum as extern "C" fn(FloatUnionsAndInteger) -> f32) };
        let floats = unsafe { transmute::<[f32; 2], f64>([1.0, 2.0]) };
        assert_eq!(black_box(sum)(floats, 4), 7.0);
    }

    #[derive(Debug, PartialEq)]
    #[repr(C)]
    struct ThreeIntegers {
        first: u32,
        second: u32,
        third: u32,
    }

    #[inline(never)]
    extern "C" fn rotate(value: ThreeIntegers) -> ThreeIntegers {
        ThreeIntegers { first: value.second, second: value.third, third: value.first }
    }

    // The C ABI passes this 12-byte struct in two 8-byte registers.
    pub fn aggregate_smaller_than_registers() {
        let rotate = black_box(rotate as extern "C" fn(ThreeIntegers) -> ThreeIntegers);
        let rotated = rotate(ThreeIntegers { first: 1, second: 2, third: 3 });
        assert_eq!(rotated, ThreeIntegers { first: 2, second: 3, third: 1 });
    }
}

fn main() {
    #[cfg(all(target_arch = "x86_64", not(windows)))]
    {
        tests::union_of_floats();
        tests::union_of_floats_and_integer();
        tests::aggregate_smaller_than_registers();
    }
}
