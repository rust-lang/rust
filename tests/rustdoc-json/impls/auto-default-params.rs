//@ count "$.index[?(@.inner.impl.is_negative==false && @.inner.impl.trait.path=='Send')].inner.impl.generics.params[*]" 2
//@ is "$.index[?(@.inner.impl.is_negative==false && @.inner.impl.trait.path=='Send')].inner.impl.generics.params[0].name" '"A"'
//@ is "$.index[?(@.inner.impl.is_negative==false && @.inner.impl.trait.path=='Send')].inner.impl.generics.params[0].kind.type.default" null
//@ is "$.index[?(@.inner.impl.is_negative==false && @.inner.impl.trait.path=='Send')].inner.impl.generics.params[1].name" '"N"'
//@ is "$.index[?(@.inner.impl.is_negative==false && @.inner.impl.trait.path=='Send')].inner.impl.generics.params[1].kind.const.default" null

//@ is "$.index[?(@.name=='Positive')].inner.struct.generics.params[0].kind.type.default" '{"tuple": []}'
//@ is "$.index[?(@.name=='Positive')].inner.struct.generics.params[1].kind.const.default" '"1"'
pub struct Positive<A = (), const N: usize = 1>(A);

//@ count "$.index[?(@.inner.impl.is_negative==true && @.inner.impl.trait.path=='Send')].inner.impl.generics.params[*]" 2
//@ is "$.index[?(@.inner.impl.is_negative==true && @.inner.impl.trait.path=='Send')].inner.impl.generics.params[0].name" '"A"'
//@ is "$.index[?(@.inner.impl.is_negative==true && @.inner.impl.trait.path=='Send')].inner.impl.generics.params[0].kind.type.default" null
//@ is "$.index[?(@.inner.impl.is_negative==true && @.inner.impl.trait.path=='Send')].inner.impl.generics.params[1].name" '"N"'
//@ is "$.index[?(@.inner.impl.is_negative==true && @.inner.impl.trait.path=='Send')].inner.impl.generics.params[1].kind.const.default" null

//@ is "$.index[?(@.name=='Negative')].inner.struct.generics.params[0].kind.type.default" '{"tuple": []}'
//@ is "$.index[?(@.name=='Negative')].inner.struct.generics.params[1].kind.const.default" '"1"'
pub struct Negative<A = (), const N: usize = 1>(*const A);
