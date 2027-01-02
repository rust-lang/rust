//@ aux-build:add-docs.rs

extern crate inner;


//@ has add_docs/struct.MyStruct.html
//@ hasraw add_docs/struct.MyStruct.html "Doc comment from ‘pub use’,"
//@ hasraw add_docs/struct.MyStruct.html "Doc comment from definition"
//@ snapshot struct.MyStruct.html - '//details[@class="toggle top-doc"]'
/// Doc comment from 'pub use',
pub use inner::MyStruct;
