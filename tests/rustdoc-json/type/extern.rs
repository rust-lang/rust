#![feature(extern_types)]

extern "C" {
    /// c_abi
    pub type Foo;
}

//@ is "$.index[?(@.docs[0].text=='c_abi')].name" '"Foo"'
//@ is "$.index[?(@.name=='Foo')].inner.extern_type.extern_abi" '{"C": {"unwind": false}}'

extern "Rust" {
    pub type Bar;
}

//@ is "$.index[?(@.name=='Bar')].inner.extern_type.extern_abi" '"Rust"'
