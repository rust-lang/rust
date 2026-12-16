pub struct A;
pub fn before() -> u32 {
    1
}

#[pm::fn_at_call_site]
impl A {
    pub fn a(&self) -> u32 {
        1
    }
}

/// The whole function starts at the attribute.
#[pm::fn_at_call_site]
fn private() -> u32 {
    println!("{}", 1);
    4
}

pub fn call_private() -> u32 {
    private()
}

#[pm::ret_at_call_site]
impl A {
    pub fn b(&self) -> u32 {
        2
    }
}

#[derive(pm::Generate)]
pub struct D;

macro_rules! function {
    ($name:ident) => {
        pub fn $name() -> u32 {
            3
        }
    };
}

function!(c);
