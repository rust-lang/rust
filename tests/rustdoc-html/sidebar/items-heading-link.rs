// This test ensures some headings in module's sidebar.

#![crate_name = "foo"]

// At crate-level, we should have "Crate Items" (including `all.html`), otherwise
// it should be "Module Items".
//@ has foo/index.html
//@ has - '//section[@id="rustdoc-toc"]/h3/a[@href="#modules"]' 'Crate Items'
//@ has foo/all.html
//@ has - '//section[@id="rustdoc-toc"]/h3/a[@href="#structs"]' 'Crate Items'
//@ has foo/sub/index.html
//@ has - '//section[@id="rustdoc-toc"]/h3/a[@href="#structs"]' 'Module Items'
pub mod sub {
    pub struct Foo;
    pub fn bar() {}
}

// We ensure that, even if the module is empty, the `In crate...` element is present in the
// sidebar.

//@ has foo/empty/index.html
//@ has - '//div[@id="rustdoc-modnav"]/h2[@class="in-crate"]/a[@href="../index.html"]' 'In crate foo'
pub mod empty {}
