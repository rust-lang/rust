// This test ensures that methods for `dyn` impls are listed.

// ignore-tidy-file-linelength

#![crate_name = "foo"]

//@ has foo/trait.Tr.html
//@ has - '//section[@id="rustdoc-toc"]/h3/a[@href="#implementations"]' 'Associated Functions'
//@ has - '//section[@id="rustdoc-toc"]/ul[@class="block method"]/li/a[@href="#method.make"]' 'make'
//@ has - '//section[@id="rustdoc-toc"]/h3/a[@href="#implementations"]' 'Methods'
//@ has - '//section[@id="rustdoc-toc"]/ul[@class="block method"]/li/a[@href="#method.inherent"]' 'inherent'
//@ has - '//section[@id="main-content"]//section[@id="method.make"]' ''
//@ has - '//section[@id="main-content"]//section[@id="method.inherent"]' ''
//@ has - '//section[@id="rustdoc-toc"]/h3/a[@href="#trait-implementations"]' 'Trait Implementations'
//@ has - '//section[@id="rustdoc-toc"]/ul[@class="block trait-implementation"]//a[@href="#impl-Other-for-dyn+Tr"]' 'Other'
//@ has - '//section[@id="main-content"]//section[@id="impl-Other-for-dyn+Tr"]' ''
pub trait Tr {
    fn required(&self);
}

impl dyn Tr {
    pub fn make() {}
    pub fn inherent(&self) {}
}

pub trait Other {}
impl Other for dyn Tr {}
