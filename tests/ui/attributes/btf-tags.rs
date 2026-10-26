#![feature(btf_tags, extern_types)]
#![crate_type = "lib"]

#[btf_decl_tag("ok")]
#[btf_decl_tag("ok2")]
pub struct S {
    #[btf_decl_tag("ok")]
    #[btf_type_tag("ok")]
    pub p: *const u8,
}

#[btf_decl_tag("ok")]
pub union U {
    #[btf_decl_tag("ok")]
    pub x: u32,
}

#[btf_decl_tag("ok")]
#[btf_type_tag("ok")]
pub static G: u32 = 0;

#[btf_decl_tag("ok")]
pub fn params(#[btf_decl_tag("ok")] #[btf_type_tag("ok")] p: *const u8) {}

// On functions and methods, `btf_type_tag` applies to the return type.
#[btf_decl_tag("ok")]
#[btf_type_tag("ok")]
pub fn ret(p: *const u8) -> *const u8 {
    p
}

impl S {
    #[btf_type_tag("ok")]
    pub fn inherent(&self) -> *const u8 {
        self.p
    }
}

pub trait T {
    #[btf_type_tag("ok")]
    fn provided(&self) -> *const u8 {
        0 as *const u8
    }

    #[btf_type_tag("x")] //~ ERROR the `btf_type_tag` attribute cannot be used on required trait methods
    fn required(&self) -> *const u8;
}

impl T for S {
    #[btf_type_tag("ok")]
    fn required(&self) -> *const u8 {
        self.p
    }
}

unsafe extern "C" {
    #[btf_decl_tag("ok")]
    #[btf_type_tag("ok")]
    fn foreign_fn(#[btf_decl_tag("ok")] #[btf_type_tag("ok")] p: *const u8) -> *const u8;

    #[btf_decl_tag("ok")]
    #[btf_type_tag("ok")]
    static FOREIGN_STATIC: *const u8;

    #[btf_type_tag("x")] //~ ERROR the `btf_type_tag` attribute cannot be used on foreign types
    type ForeignType;
}

#[btf_decl_tag] //~ ERROR malformed `btf_decl_tag` attribute input
pub fn word() {}

#[btf_decl_tag = "x"] //~ ERROR malformed `btf_decl_tag` attribute input
pub fn name_value() {}

#[btf_decl_tag("")] //~ ERROR malformed `btf_decl_tag` attribute input
pub fn empty() {}

#[btf_decl_tag("a", "b")] //~ ERROR malformed `btf_decl_tag` attribute input
pub fn two() {}

#[btf_type_tag(1)] //~ ERROR malformed `btf_type_tag` attribute input
pub static NOT_STR: u32 = 0;

#[btf_type_tag("x")] //~ ERROR the `btf_type_tag` attribute cannot be used on structs
pub struct TypeTagOnStruct;

#[btf_decl_tag("x")] //~ ERROR the `btf_decl_tag` attribute cannot be used on enums
pub enum E {
    A,
}

#[btf_decl_tag("x")] //~ ERROR the `btf_decl_tag` attribute cannot be used on constants
pub const C: u32 = 0;
