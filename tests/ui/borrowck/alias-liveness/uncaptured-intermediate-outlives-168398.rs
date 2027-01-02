//@ edition: 2024
//@ ignore-compare-mode-polonius (explicit revisions)
//@ revisions: nll polonius
//@ [nll] compile-flags: -Znext-solver=globally -Zpolonius=off
//@ [polonius] compile-flags: -Znext-solver=globally -Zpolonius=next

// Regression test for #168398

trait Id<'b> {
    type Ty: FnOnce(i32) + 'b;
    fn make(r: &'b mut i32) -> Self::Ty;
}

impl<'b> Id<'b> for () {
    type Ty = Box<dyn FnOnce(i32) + 'b>;
    fn make(r: &'b mut i32) -> Self::Ty {
        Box::new(move |v| *r = v)
    }
}

fn check(r: impl FnOnce(i32), alias: &mut i32) -> i32 {
    *alias = 2;
    r(3);
    *alias
}

fn capture_explicit<'a, 'b, 'c: 'a, T: Id<'b>>(
    r: &'b mut i32,
) -> impl FnOnce(i32) + 'a + 'b + use<'a, 'b, T>
where
    <T as Id<'b>>::Ty: 'c,
{
    T::make(r)
}

fn capture_implied<'a, 'b, 'c: 'a, T: Id<'b>>(
    r: &'b mut i32,
    _: Option<&'c <T as Id<'b>>::Ty>,
) -> impl FnOnce(i32) + 'a + 'b + use<'a, 'b, T> {
    T::make(r)
}

fn capture_late_bound_implied<'a, 'b, 'c, T: Id<'b>>(
    r: &'b mut i32,
    _: &'a &'c (),
    _: Option<&'c <T as Id<'b>>::Ty>,
) -> impl FnOnce(i32) + 'a + 'b + use<'a, 'b, T> {
    T::make(r)
}

fn capture_multi_hop<'a, 'b, 'c: 'a, 'd: 'c, T: Id<'b>>(
    r: &'b mut i32,
) -> impl FnOnce(i32) + 'a + 'b + use<'a, 'b, T>
where
    <T as Id<'b>>::Ty: 'd,
{
    T::make(r)
}

fn test_explicit() {
    let mut x = 1;
    let r = capture_explicit::<()>(&mut x);
    let _ = check(r, &mut x);
    //~^ ERROR cannot borrow `x` as mutable more than once at a time
}

fn test_implied() {
    let mut x = 1;
    let r = capture_implied::<()>(&mut x, None);
    let _ = check(r, &mut x);
    //~^ ERROR cannot borrow `x` as mutable more than once at a time
}

fn test_late_bound_implied() {
    let mut x = 1;
    let unit = ();
    let unit_ref = &unit;
    let r = capture_late_bound_implied::<()>(&mut x, &unit_ref, None);
    let _ = check(r, &mut x);
    //~^ ERROR cannot borrow `x` as mutable more than once at a time
}

fn test_multi_hop() {
    let mut x = 1;
    let r = capture_multi_hop::<()>(&mut x);
    let _ = check(r, &mut x);
    //~^ ERROR cannot borrow `x` as mutable more than once at a time
}

mod static_precision {
    trait Tr {
        type Assoc;
        fn get(self) -> Self::Assoc;
    }

    impl<'q> Tr for &'q u8 {
        type Assoc = &'static str;
        fn get(self) -> &'static str {
            "hi"
        }
    }

    fn via_static<'a, 'b, 'c: 'static, T: Tr>(t: T) -> impl Sized + 'a + 'b + use<'a, 'b, T>
    where
        T::Assoc: 'c,
    {
        t.get()
    }

    fn wrong_direction<'a: 'c, 'b, 'c, T: Tr>(t: T) -> impl Sized + 'a + 'b + use<'a, 'b, T>
    where
        T::Assoc: 'c,
    {
        let _ = t;
    }

    pub fn run() {
        let escaped;
        {
            let v = vec![42u8];
            escaped = via_static(&v[0]);
        }
        let _ = escaped;

        let escaped2;
        {
            let v = vec![42u8];
            escaped2 = wrong_direction(&v[0]);
        }
        let _ = escaped2;
    }
}

fn main() {
    test_explicit();
    test_implied();
    test_late_bound_implied();
    test_multi_hop();
    static_precision::run();
}
