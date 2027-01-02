//@ has default_params/struct.Positive.html \
//      '//div[@id="synthetic-implementations-list"]' \
//      'impl<A, const N: usize> Send for Positive<A, N>'
pub struct Positive<A = (), const N: usize = 1>(A);

//@ has default_params/struct.Negative.html \
//      '//div[@id="synthetic-implementations-list"]' \
//      'impl<A, const N: usize> !Send for Negative<A, N>'
pub struct Negative<A = (), const N: usize = 1>(*const A);
