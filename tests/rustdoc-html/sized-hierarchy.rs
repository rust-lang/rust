//@ revisions: enabled disabled
#![cfg_attr(enabled, feature(sized_hierarchy))]
#![crate_name = "it"]

pub mod param {
    use std::fmt::Display;
    use std::marker::{MetaSized, PhantomData as Ph, PointeeSized};

    //@ has 'it/param/fn.sz.html'
    //@ has - '//*[@class="rust item-decl"]' 'sz<T>'
    pub fn sz<T: Sized>() {}

    //@ has 'it/param/fn.meta_sz.html'
    //@[disabled] has - '//*[@class="rust item-decl"]' 'meta_sz<T: ?Sized>'
    //@[enabled] has - '//*[@class="rust item-decl"]' 'meta_sz<T: MetaSized>'
    pub fn meta_sz<T: MetaSized>() {}

    //@ has 'it/param/fn.mayb_sz.html'
    //@[disabled] has - '//*[@class="rust item-decl"]' 'mayb_sz<T: ?Sized>'
    //@[enabled] has - '//*[@class="rust item-decl"]' 'mayb_sz<T: MetaSized>'
    pub fn mayb_sz<T: ?Sized>() {}

    //@ has 'it/param/fn.pnte_sz.html'
    //@[disabled] has - '//*[@class="rust item-decl"]' 'pnte_sz<T: ?Sized>'
    //@[enabled] has - '//*[@class="rust item-decl"]' 'pnte_sz<T: PointeeSized>'
    pub fn pnte_sz<T: PointeeSized>() {}

    //@ has 'it/param/trait.Parent.html'
    pub trait Parent<P: PointeeSized, M: MetaSized, S: Sized> {
        //@ has - '//*[@id="method.pnte_sz_to_meta_sz"]' \
        //        'pnte_sz_to_meta_sz()where P: MetaSized'
        fn pnte_sz_to_meta_sz() where P: MetaSized {}

        //@ has - '//*[@id="method.meta_sz_to_sz"]' \
        //        'meta_sz_to_sz()where M: Sized'
        fn meta_sz_to_sz() where M: Sized {}

        //@ has - '//*[@id="method.pnte_sz_to_pnte_sz"]' \
        //        'pnte_sz_to_pnte_sz()where P: PointeeSized'
        fn pnte_sz_to_pnte_sz() where P: PointeeSized {}

        //@ has - '//*[@id="method.meta_sz_to_meta_sz"]' \
        //        'meta_sz_to_meta_sz()where M: MetaSized'
        fn meta_sz_to_meta_sz() where M: MetaSized {}

        //@ has - '//*[@id="method.sz_to_sz"]' \
        //        'sz_to_sz()where S: Sized'
        fn sz_to_sz() where S: Sized {}

        //@ has - '//*[@id="method.sz_to_meta_sz"]' \
        //        'sz_to_meta_sz()where S: MetaSized'
        fn sz_to_meta_sz() where S: MetaSized {}

        //@ has - '//*[@id="method.sz_to_pnte_sz"]' \
        //        'sz_to_pnte_sz()where S: PointeeSized'
        fn sz_to_pnte_sz() where S: PointeeSized {}

        //@ has - '//*[@id="method.meta_sz_to_pnte_sz"]' \
        //        'meta_sz_to_pnte_sz()where M: PointeeSized'
        fn meta_sz_to_pnte_sz() where M: PointeeSized {}
    }
}

pub mod apit {
    use std::fmt::Display;
    use std::marker::{MetaSized, PointeeSized};
    pub use std::marker::PhantomData as P;

    //@ has 'it/apit/fn.sz.html'
    //@ has - '//*[@class="rust item-decl"]' 'sz(_: impl Sized)'
    pub fn sz(_: impl Sized) {}

    //@ has 'it/apit/fn.meta_sz.html'
    //@[disabled] has - '//*[@class="rust item-decl"]' 'meta_sz(_: P<impl ?Sized>)'
    //@[enabled] has - '//*[@class="rust item-decl"]' 'meta_sz(_: P<impl MetaSized>)'
    pub fn meta_sz(_: P<impl MetaSized>) {}

    //@ has 'it/apit/fn.mayb_sz.html'
    //@[disabled] has - '//*[@class="rust item-decl"]' 'mayb_sz(_: P<impl ?Sized>)'
    //@[enabled] has - '//*[@class="rust item-decl"]' 'mayb_sz(_: P<impl MetaSized>)'
    pub fn mayb_sz(_: P<impl ?Sized>) {}

    //@ has 'it/apit/fn.pnte_sz.html'
    //@[disabled] has - '//*[@class="rust item-decl"]' 'pnte_sz(_: P<impl ?Sized>)'
    //@[enabled] has - '//*[@class="rust item-decl"]' 'pnte_sz(_: P<impl PointeeSized>)'
    pub fn pnte_sz(_: P<impl PointeeSized>) {}

    //@ has 'it/apit/fn.x_sz.html'
    //@ has - '//*[@class="rust item-decl"]' 'x_sz(_: impl Display)'
    pub fn x_sz(_: impl Display + Sized) {}

    //@ has 'it/apit/fn.x_meta_sz.html'
    //@[disabled] has - '//*[@class="rust item-decl"]' 'x_meta_sz(_: P<impl Display + ?Sized>)'
    //@[enabled] has - '//*[@class="rust item-decl"]' 'x_meta_sz(_: P<impl Display + MetaSized>)'
    pub fn x_meta_sz(_: P<impl Display + MetaSized>) {}

    //@ has 'it/apit/fn.x_mayb_sz.html'
    //@[disabled] has - '//*[@class="rust item-decl"]' 'x_mayb_sz(_: P<impl Display + ?Sized>)'
    //@[enabled] has - '//*[@class="rust item-decl"]' 'x_mayb_sz(_: P<impl Display + MetaSized>)'
    pub fn x_mayb_sz(_: P<impl Display + ?Sized>) {}

    //@ has 'it/apit/fn.x_pnte_sz.html'
    //@[disabled] has - '//*[@class="rust item-decl"]' 'x_pnte_sz(_: P<impl Display + ?Sized>)'
    //@[enabled] has - '//*[@class="rust item-decl"]' 'x_pnte_sz(_: P<impl Display + PointeeSized>)'
    pub fn x_pnte_sz(_: P<impl Display + PointeeSized>) {}
}

pub mod rpit {
    use std::fmt::Display;
    use std::marker::{MetaSized, PointeeSized};
    pub use std::marker::PhantomData as P;

    //@ has 'it/rpit/fn.sz.html'
    //@ has - '//*[@class="rust item-decl"]' '-> impl Sized'
    pub fn sz() -> impl Sized {}

    //@ has 'it/rpit/fn.meta_sz.html'
    //@[disabled] has - '//*[@class="rust item-decl"]' '-> P<impl ?Sized>'
    //@[enabled] has - '//*[@class="rust item-decl"]' '-> P<impl MetaSized>'
    pub fn meta_sz() -> P<impl MetaSized> {
        P::<()>
    }

    //@ has 'it/rpit/fn.mayb_sz.html'
    //@[disabled] has - '//*[@class="rust item-decl"]' '-> P<impl ?Sized>'
    //@[enabled] has - '//*[@class="rust item-decl"]' '-> P<impl MetaSized>'
    pub fn mayb_sz() -> P<impl ?Sized> {
        P::<()>
    }

    //@ has 'it/rpit/fn.pnte_sz.html'
    //@[disabled] has - '//*[@class="rust item-decl"]' '-> P<impl ?Sized>'
    //@[enabled] has - '//*[@class="rust item-decl"]' '-> P<impl PointeeSized>'
    pub fn pnte_sz() -> P<impl PointeeSized> {
        P::<()>
    }

    //@ has 'it/rpit/fn.x_sz.html'
    //@ has - '//*[@class="rust item-decl"]' '-> impl Display'
    pub fn x_sz() -> impl Display + Sized {
        P::<&str>
    }

    //@ has 'it/rpit/fn.x_meta_sz.html'
    //@[disabled] has - '//*[@class="rust item-decl"]' '-> P<impl Display + ?Sized>'
    //@[enabled] has - '//*[@class="rust item-decl"]' '-> P<impl Display + MetaSized>'
    pub fn x_meta_sz() -> P<impl Display + MetaSized> {
        P::<&str>
    }

    //@ has 'it/rpit/fn.x_mayb_sz.html'
    //@[disabled] has - '//*[@class="rust item-decl"]' '-> P<impl Display + ?Sized>'
    //@[enabled] has - '//*[@class="rust item-decl"]' '-> P<impl Display + MetaSized>'
    pub fn x_mayb_sz() -> P<impl Display + ?Sized> {
        P::<&str>
    }

    //@ has 'it/rpit/fn.x_pnte_sz.html'
    //@[disabled] has - '//*[@class="rust item-decl"]' '-> P<impl Display + ?Sized>'
    //@[enabled] has - '//*[@class="rust item-decl"]' '-> P<impl Display + PointeeSized>'
    pub fn x_pnte_sz() -> P<impl Display + PointeeSized> {
        P::<&str>
    }
}

pub mod assoc_ty_item_bounds {
    use std::fmt::Display;
    use std::marker::{MetaSized, PhantomData as Ph, PointeeSized};

    //@ has 'it/assoc_ty_item_bounds/trait.Trait.html'
    pub trait Trait {
        //@ matches - '//*[@id="associatedtype.Sz"]//h4[@class="code-header"]' 'type Sz$'
        type Sz: Sized;

        //@[disabled] matches - '//*[@id="associatedtype.MetaSz"]//h4[@class="code-header"]' \
        //                      'type MetaSz: \?Sized$'
        //@[enabled] matches - '//*[@id="associatedtype.MetaSz"]//h4[@class="code-header"]' \
        //                      'type MetaSz: MetaSized$'
        type MetaSz: MetaSized;

        //@[disabled] matches - '//*[@id="associatedtype.MaybSz"]//h4[@class="code-header"]' \
        //                      'type MaybSz: \?Sized$'
        //@[enabled] matches - '//*[@id="associatedtype.MaybSz"]//h4[@class="code-header"]' \
        //                      'type MaybSz: MetaSized$'
        type MaybSz: ?Sized;

        //@[disabled] matches - '//*[@id="associatedtype.PnteSz"]//h4[@class="code-header"]' \
        //                      'type PnteSz: \?Sized$'
        //@[enabled] matches - '//*[@id="associatedtype.PnteSz"]//h4[@class="code-header"]' \
        //                      'type PnteSz: PointeeSized$'
        type PnteSz: PointeeSized;
    }
}

pub mod trait_super_bounds {
    use std::fmt::Display;
    use std::marker::{MetaSized, PhantomData as Ph, PointeeSized};

    //@ has 'it/trait_super_bounds/trait.Sz.html' '//*[@class="rust item-decl"]' \
    //      'trait Sz: Sized {'
    pub trait Sz: Sized {}

    //@ has 'it/trait_super_bounds/trait.MetaSz.html' '//*[@class="rust item-decl"]' \
    //      'trait MetaSz {'
    pub trait MetaSz: MetaSized {}

    //@ has 'it/trait_super_bounds/trait.PnteSz.html'
    //@[disabled] has - '//*[@class="rust item-decl"]' 'trait PnteSz {'
    //@[enabled] has - '//*[@class="rust item-decl"]' 'trait PnteSz: PointeeSized {'
    pub trait PnteSz: PointeeSized {}
}

//@ has it/type.Obj.html
//@ has - '//*[@class="rust item-decl"]//code' 'type Obj = dyn MetaSized;'
pub type Obj = dyn std::marker::MetaSized;
