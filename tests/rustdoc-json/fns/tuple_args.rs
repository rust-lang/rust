// This test ensures that if a tuple only has one argument, it always ends with a comma.
// It also checks that the `..` is correctly displayed.

//@ is "$.index[?(@.name=='unpack')].inner.function.sig.inputs[0][0]" '"((x, y),)"'
pub fn unpack(((x, y),): ((u8, u8),)) -> u8 {
    x + y
}

//@ is "$.index[?(@.name=='first')].inner.function.sig.inputs[0][0]" '"(x, ..)"'
pub fn first((x, ..): (u8, u8)) -> u8 {
    x
}

//@ is "$.index[?(@.name=='last')].inner.function.sig.inputs[0][0]" '"(.., x)"'
pub fn last((.., x): (u8, u8)) -> u8 {
    x
}

//@ is "$.index[?(@.name=='only_dotdot')].inner.function.sig.inputs[0][0]" '"(..,)"'
pub fn only_dotdot((..): (u8, u8)) -> u8 {
    0
}
