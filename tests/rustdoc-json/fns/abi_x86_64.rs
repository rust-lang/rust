//@ only-x86_64

//@ is "$.index[?(@.name=='abi_efiapi')].inner.function.header.abi" \"EfiApi\"
pub extern "efiapi" fn abi_efiapi() {}

unsafe extern "custom" {
    //@ is "$.index[?(@.name=='abi_custom')].inner.function.header.abi" \"Custom\"
    pub fn abi_custom();
}
