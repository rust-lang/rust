//@ only-x86

//@ is "$.index[?(@.name=='abi_thiscall')].inner.function.header.abi" '{"Thiscall": {"unwind": false}}'
pub extern "thiscall" fn abi_thiscall(this: *mut u8) {}

//@ is "$.index[?(@.name=='abi_thiscall_unwind')].inner.function.header.abi" '{"Thiscall": {"unwind": true}}'
pub extern "thiscall-unwind" fn abi_thiscall_unwind(this: *mut u8) {}
