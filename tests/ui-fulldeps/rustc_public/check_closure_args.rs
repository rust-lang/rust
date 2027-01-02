//@ run-pass
//! Tests rustc_public API for getting args of a closure type and with additional information
//@ ignore-stage1
//@ ignore-cross-compile
//@ ignore-remote
//@ edition: 2021

#![feature(rustc_private)]

extern crate rustc_middle;

extern crate rustc_driver;
extern crate rustc_interface;
#[macro_use]
extern crate rustc_public;

use std::io::Write;
use std::ops::ControlFlow;
use rustc_public::ty::{ClosureArgs, RigidTy, TyKind};
use rustc_public::{Crate, CrateDef};

const CRATE_NAME: &str = "crate_closure_body";

fn test_closure_args() -> ControlFlow<()> {
    let crate_items = rustc_public::all_local_items();
    let local_crate = rustc_public::local_crate();

    check_adt_args(&local_crate);

    for item in crate_items {
        let item_ty = item.ty();
        match &item_ty.kind() {
            TyKind::RigidTy(RigidTy::Closure(closure_def, args)) => {
                let closure_args = args.as_closure(closure_def.def_id()).expect("closure");
                check_closure_args(closure_args);
            }
            _ => {}
        }
    }

    ControlFlow::Continue(())
}

fn check_adt_args(local_crate: &Crate) {
    let adts = local_crate.adts();

    let my_struct = adts
        .iter()
        .find(|adt| adt.0.trimmed_name() == "MyStruct")
        .expect("Failed to find MyStruct");

    let TyKind::RigidTy(RigidTy::Adt(def, args)) = my_struct.ty().kind() else {
        panic!("Expected MyStruct to be an ADT type");
    };

    let result = args.as_closure(def.def_id());

    assert!(
        result.is_err(),
        "Expected an error when converting ADT args into closure args"
    );

    assert_eq!(
        result.unwrap_err().to_string(),
        "Type is not a closure"
    );
}



fn check_closure_args(args: ClosureArgs) {
    let parts = args.split();

    // split(): last 3 args are the synthetics, rest are parent args.
    assert!(
        parts.parent_args.len() + 3 == args.args.0.len(),
        "split should partition args into parent + 3 synthetics",
    );

    // Verify parent args and the three synthetic closure args.
    assert_eq!(
        parts.parent_args.len() + 3,
        args.args.0.len(),
        "Expected parent args + 3 synthetic args"
    );

    // Verify closure kind.
    assert_eq!(
        args.kind_ty(),
        *parts.closure_kind_ty,
        "Closure kind type mismatch"
    );

    assert!(
        matches!(args.kind_ty().kind(), TyKind::RigidTy(_)),
        "Expected closure kind to be a rigid type"
    );

    // Verify closure signature.
    assert_eq!(
        args.sig_as_fn_ptr_ty(),
        *parts.closure_sig_as_fn_ptr_ty,
        "Closure signature type mismatch"
    );

    // sig_as_fn_ptr_ty(): must be a fn-pointer type and match the split field.
    assert!(
        matches!(
            args.sig_as_fn_ptr_ty().kind(),
            TyKind::RigidTy(RigidTy::FnPtr(_))
        ),
        "Expected closure signature to be a FnPtr"
    );

    // Verify captured upvars.
    assert_eq!(
        args.tupled_upvars_ty(),
        *parts.tupled_upvars_ty,
        "Tupled upvars type mismatch"
    );


    // tupled_upvars_ty(): must be a tuple type and match the split field.
    assert!(
        matches!(
            args.tupled_upvars_ty().kind(),
            TyKind::RigidTy(RigidTy::Tuple(_))
        ),
        "Expected tupled upvars to be a Tuple"
    );
}



fn main() {
    let path = "closure_body.rs";
    generate_input(&path).unwrap();
    let args = &[
        "rustc".to_string(),
        "-Cpanic=abort".to_string(),
        "--crate-name".to_string(),
        CRATE_NAME.to_string(),
        path.to_string(),
    ];
    run!(args, test_closure_args).unwrap();
}

fn generate_input(path: &str) -> std::io::Result<()> {
    let mut file = std::fs::File::create(path)?;
    write!(
        file,
        r#"
        pub struct MyStruct<T> {{
             pub arg1: T,
             pub arg2: T,
        }}

        fn incr(y: i32) -> i32 {{
            y + 1
        }}

        fn main() {{
            let cl_incr = |x: i32| {{
                incr(x)
            }};

            let _= cl_incr(5);
        }}
    "#
    )?;
    Ok(())
}
