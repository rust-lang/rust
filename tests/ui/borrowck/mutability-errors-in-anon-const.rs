// Regression test for https://github.com/rust-lang/rust/issues/164572

type ArrayMutBorrow = [u32; {
    let mut x = 2;
    let y = &mut x;
    let w = &mut **&mut y;
    //~^ ERROR cannot borrow `y` as mutable, as it is not declared as mutable
    *y
}];

type ArrayMapIndex = [u32; {
    let _ = |m: std::collections::HashMap<i32, i32>| {
        m[&0] = 1;
        //~^ ERROR cannot assign to data in an index of `HashMap<i32, i32>`
    };
    0
}];

struct S;
impl S {
    fn iter(&self) -> core::slice::Iter<'_, i32> {
        [].iter()
    }
    fn iter_mut(&mut self) -> core::slice::IterMut<'_, i32> {
        [].iter_mut()
    }
}

type ArrayForLoop = [u32; {
    let _ = |s: S| {
        for x in s.iter() {
            *x = 1;
            //~^ ERROR cannot assign to `*x`, which is behind a `&` reference
        }
    };
    0
}];

type ArrayClosureIterMut = [u32; {
    let _ = |s: [i32; 2]| {
        let _ = s.iter().map(|x| *x = 1);
        //~^ ERROR cannot assign to `*x`, which is behind a `&` reference
    };
    0
}];

type ArrayClosureMethodArg = [u32; {
    let _ = |o: Option<i32>| {
        let _ = o.inspect(|x| {
            *x = 1;
            //~^ ERROR cannot assign to `*x`, which is behind a `&` reference
        });
    };
    0
}];

type ArrayClosureFnArg = [u32; {
    let _ = || {
        let _ = std::option::Option::inspect(Some(0), |x| {
            *x = 1;
            //~^ ERROR cannot assign to `*x`, which is behind a `&` reference
        });
    };
    0
}];

fn fn_nested_anon_const() {
    let _: [u32; {
        let _ = |m: std::collections::HashMap<i32, i32>| {
            m[&0] = 1;
            //~^ ERROR cannot assign to data in an index of `HashMap<i32, i32>`
        };
        0
    }];
}

fn main() {}
