//@ edition: 2021

extern "C" {
    //@ is '$.index[?(@.name=="A")].inner.static.is_unsafe'  true
    //@ is '$.index[?(@.name=="A")].inner.static.is_mutable' false
    //@ is '$.index[?(@.name=="A")].inner.static.extern_abi' '{"C": {"unwind": false}}'
    pub static A: i32;
    //@ is '$.index[?(@.name=="B")].inner.static.is_unsafe'  true
    //@ is '$.index[?(@.name=="B")].inner.static.is_mutable' true
    //@ is '$.index[?(@.name=="B")].inner.static.extern_abi' '{"C": {"unwind": false}}'
    pub static mut B: i32;

    // items in unadorned `extern` blocks cannot have safety qualifiers
}

unsafe extern "C" {
    //@ is '$.index[?(@.name=="C")].inner.static.is_unsafe'  true
    //@ is '$.index[?(@.name=="C")].inner.static.is_mutable' false
    //@ is '$.index[?(@.name=="C")].inner.static.extern_abi' '{"C": {"unwind": false}}'
    pub static C: i32;
    //@ is '$.index[?(@.name=="D")].inner.static.is_unsafe'  true
    //@ is '$.index[?(@.name=="D")].inner.static.is_mutable' true
    //@ is '$.index[?(@.name=="D")].inner.static.extern_abi' '{"C": {"unwind": false}}'
    pub static mut D: i32;

    //@ is '$.index[?(@.name=="E")].inner.static.is_unsafe'  false
    //@ is '$.index[?(@.name=="E")].inner.static.is_mutable' false
    //@ is '$.index[?(@.name=="E")].inner.static.extern_abi' '{"C": {"unwind": false}}'
    pub safe static E: i32;
    //@ is '$.index[?(@.name=="F")].inner.static.is_unsafe'  false
    //@ is '$.index[?(@.name=="F")].inner.static.is_mutable' true
    //@ is '$.index[?(@.name=="F")].inner.static.extern_abi' '{"C": {"unwind": false}}'
    pub safe static mut F: i32;

    //@ is '$.index[?(@.name=="G")].inner.static.is_unsafe'  true
    //@ is '$.index[?(@.name=="G")].inner.static.is_mutable' false
    //@ is '$.index[?(@.name=="G")].inner.static.extern_abi' '{"C": {"unwind": false}}'
    pub unsafe static G: i32;
    //@ is '$.index[?(@.name=="H")].inner.static.is_unsafe'  true
    //@ is '$.index[?(@.name=="H")].inner.static.is_mutable' true
    //@ is '$.index[?(@.name=="H")].inner.static.extern_abi' '{"C": {"unwind": false}}'
    pub unsafe static mut H: i32;
}

unsafe extern "Rust" {
    //@ is '$.index[?(@.name=="I")].inner.static.extern_abi' '"Rust"'
    pub safe static I: i32;
}

//@ ismany '$.index[?(@.inner.static)].inner.static.expr' null null null null null null null null null
//@ ismany '$.index[?(@.inner.static)].inner.static.type.primitive' '"i32"' '"i32"' '"i32"' '"i32"' '"i32"' '"i32"' '"i32"' '"i32"' '"i32"'
