#![feature(decl_macro)]

mod inner {
    pub struct Secret(pub u32);
    pub fn helper_fn() -> u32 {
        42
    }
}

// Case 1: private `use` in defining module and private parent module.
mod macro_parent {
    use crate::inner::Secret;

    pub mod macro_mod {
        use crate::inner::helper_fn;

        pub macro read_parent_and_local() {
            (super::Secret(1), helper_fn())
        }
    }
}
pub use macro_parent::macro_mod::read_parent_and_local;

// Case 2: `pub use` inside `pub(crate) mod p` (nominal vis < Public, so `is_reachable(p)` is
// false).
pub mod n {
    pub(crate) mod p {
        pub use crate::inner::helper_fn;
    }

    pub macro via_pub_crate_mod() {
        p::helper_fn()
    }
}

// Case 3: `pub use` inside `pub mod deep` nested in `pub(crate) mod hidden` re-exported as
// `alias`.
mod outer {
    pub(crate) mod hidden {
        pub mod deep {
            pub use crate::inner::Secret;
        }
    }

    pub(crate) use self::hidden as alias;
}

pub mod api {
    pub macro via_aliased_hidden_mod() {
        crate::outer::alias::deep::Secret(2)
    }
}

// Case 4: exported `pub macro` calling a `pub(crate)` opaque macro in a private module
// that accesses a private `use` in that private module.
mod priv_helper_macros {
    use crate::inner::helper_fn;

    pub(crate) macro inner_macro() {
        helper_fn()
    }
}

pub macro call_transitive_opaque_macro() {
    priv_helper_macros::inner_macro!()
}

// Case 5: exported `macro_rules!` (`SemiOpaque`) resolves `$crate::...` using call-site
// privacy, so private `use`s in its defining module and `pub(crate) use`s can be pruned
// while public re-exports remain resolvable.
mod semi_opaque_mod {
    use crate::inner::Secret as PrivateAlias;

    pub use crate::inner::helper_fn as pub_helper;
    pub(crate) use crate::inner::Secret as CrateSecret;

    #[macro_export]
    macro_rules! call_via_dollar_crate {
        () => {
            $crate::pub_helper_reexport()
        };
    }

    // Keep unused private imports silenced without changing resolution.
    const _: fn() -> PrivateAlias = || CrateSecret(0);
}
pub use semi_opaque_mod::pub_helper as pub_helper_reexport;
