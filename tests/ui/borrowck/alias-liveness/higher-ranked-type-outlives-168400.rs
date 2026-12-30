//@ edition: 2024
//@ ignore-compare-mode-polonius (explicit revisions)
//@ revisions: nll polonius
//@ [nll] compile-flags: -Znext-solver=globally -Zpolonius=off
//@ [polonius] compile-flags: -Znext-solver=globally -Zpolonius=next

// Regression test for #168400

trait Id<'x, 'b> {
    type Ty: FnOnce(i32) + 'b;
    fn make(r: &'b mut i32) -> Self::Ty;
}

impl<'x, 'b> Id<'x, 'b> for () {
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

fn capture_rpit<'a, 'b, T>(r: &'b mut i32) -> impl FnOnce(i32) + 'a + 'b
where
    T: for<'x> Id<'x, 'b>,
    for<'x> <T as Id<'x, 'b>>::Ty: 'a,
{
    <T as Id<'b, 'b>>::make(r)
}

fn capture_rpit_intermediate<'a, 'b, 'c: 'a, T>(
    r: &'b mut i32,
) -> impl FnOnce(i32) + 'a + 'b + use<'a, 'b, T>
where
    T: for<'x> Id<'x, 'b>,
    for<'x> <T as Id<'x, 'b>>::Ty: 'c,
{
    <T as Id<'b, 'b>>::make(r)
}

trait HrTrait: for<'x, 'b> Id<'x, 'b> {
    type Assoc<'a, 'b>: FnOnce(i32) + 'a + 'b
    where
        for<'x> <Self as Id<'x, 'b>>::Ty: 'a;

    fn capture<'a, 'b>(r: &'b mut i32) -> Self::Assoc<'a, 'b>
    where
        for<'x> <Self as Id<'x, 'b>>::Ty: 'a;
}

trait NonHrGatTrait: for<'b> Id<'b, 'b> {
    type Assoc<'a, 'b>: FnOnce(i32) + 'a + 'b
    where
        <Self as Id<'b, 'b>>::Ty: 'a;

    fn capture<'a, 'b>(r: &'b mut i32) -> Self::Assoc<'a, 'b>
    where
        <Self as Id<'b, 'b>>::Ty: 'a;
}

struct Wrapper<U>(U);

impl<'x, 'b, U: Id<'x, 'b>> Id<'x, 'b> for Wrapper<U> {
    type Ty = U::Ty;
    fn make(r: &'b mut i32) -> Self::Ty {
        U::make(r)
    }
}

impl<U: for<'x, 'b> Id<'x, 'b>> HrTrait for Wrapper<U> {
    type Assoc<'a, 'b> = <Self as Id<'b, 'b>>::Ty
    where
        for<'x> <Self as Id<'x, 'b>>::Ty: 'a;

    fn capture<'a, 'b>(r: &'b mut i32) -> Self::Assoc<'a, 'b>
    where
        for<'x> <Self as Id<'x, 'b>>::Ty: 'a,
    {
        <Self as Id<'b, 'b>>::make(r)
    }
}

impl<U: for<'b> Id<'b, 'b>> NonHrGatTrait for Wrapper<U> {
    type Assoc<'a, 'b> = <Self as Id<'b, 'b>>::Ty
    where
        <Self as Id<'b, 'b>>::Ty: 'a;

    fn capture<'a, 'b>(r: &'b mut i32) -> Self::Assoc<'a, 'b>
    where
        <Self as Id<'b, 'b>>::Ty: 'a,
    {
        <Self as Id<'b, 'b>>::make(r)
    }
}

mod hr_precision {
    trait Tr<'x> {
        type Assoc;
        fn get(self) -> Self::Assoc;
    }

    impl<'x, 'q> Tr<'x> for &'q u8 {
        type Assoc = &'static str;
        fn get(self) -> &'static str {
            "hi"
        }
    }

    fn hr_static<'a, 'b, T>(t: T) -> impl Sized + 'a + 'b
    where
        T: for<'x> Tr<'x>,
        for<'x> <T as Tr<'x>>::Assoc: 'static,
    {
        <T as Tr<'a>>::get(t)
    }

    fn hr_bound_rhs<'a, T>(t: T) -> impl Sized + 'a
    where
        T: for<'x> Tr<'x>,
        for<'x> <T as Tr<'x>>::Assoc: 'x,
    {
        <T as Tr<'a>>::get(t)
    }

    pub fn run() {
        let escaped1;
        {
            let v = vec![42u8];
            escaped1 = hr_static(&v[0]);
        }
        let _ = escaped1;

        let escaped2;
        {
            let v = vec![42u8];
            escaped2 = hr_bound_rhs(&v[0]);
        }
        let _ = escaped2;
    }
}

fn test_rpit() {
    let mut x = 1;
    let r = capture_rpit::<()>(&mut x);
    let _ = check(r, &mut x);
    //~^ ERROR cannot borrow `x` as mutable more than once at a time
}

fn test_rpit_intermediate() {
    let mut x = 1;
    let r = capture_rpit_intermediate::<()>(&mut x);
    let _ = check(r, &mut x);
    //~^ ERROR cannot borrow `x` as mutable more than once at a time
}

fn test_hr_gat<T: HrTrait>()
where
    for<'x, 'a> <T as Id<'x, 'a>>::Ty: 'a,
{
    let mut x = 1;
    let r = T::capture(&mut x);
    let _ = check(r, &mut x);
    //~^ ERROR cannot borrow `x` as mutable more than once at a time
}

fn test_non_hr_gat<T: NonHrGatTrait>()
where
    for<'a> <T as Id<'a, 'a>>::Ty: 'a,
{
    let mut x = 1;
    let r = T::capture(&mut x);
    let _ = check(r, &mut x);
    //~^ ERROR cannot borrow `x` as mutable more than once at a time
}

fn main() {
    test_rpit();
    test_rpit_intermediate();
    test_hr_gat::<Wrapper<()>>();
    test_non_hr_gat::<Wrapper<()>>();
    hr_precision::run();
}
