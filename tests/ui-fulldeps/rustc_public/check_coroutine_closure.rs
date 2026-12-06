//@ run-pass
//! Tests `rustc_public` lowering and inspection of async closures (`CoroutineClosure`).

//@ ignore-stage1
//@ ignore-cross-compile
//@ ignore-remote
//@ edition: 2024

#![feature(rustc_private)]

extern crate rustc_driver;
extern crate rustc_interface;
extern crate rustc_middle;
#[macro_use]
extern crate rustc_public;

use std::collections::HashSet;
use std::io::Write;
use std::ops::ControlFlow;

use rustc_middle::ty::TyCtxt;
use rustc_public::mir::mono::Instance;
use rustc_public::mir::visit::Location;
use rustc_public::mir::{Body, MirVisitor, TerminatorKind};
use rustc_public::ty::{
    CoroutineClosureDef, GenericArgKind, GenericArgs, RegionKind, RigidTy, Ty, TyKind,
};
use rustc_public::visitor::{Visitable, Visitor};
use rustc_public::{CrateDef, ItemKind, rustc_internal};

const CRATE_NAME: &str = "coroutine_closure_input";

struct TypeCollector {
    seen: Vec<(Ty, CoroutineClosureDef, GenericArgs)>,
}

impl TypeCollector {
    fn new() -> Self {
        Self { seen: Vec::new() }
    }

    fn record_ty(&mut self, ty: Ty) {
        if let TyKind::RigidTy(RigidTy::CoroutineClosure(def, args)) = ty.kind() {
            self.seen.push((ty, def, args));
        }
    }
}

impl Visitor for TypeCollector {
    type Break = ();

    fn visit_ty(&mut self, ty: &Ty) -> ControlFlow<Self::Break> {
        self.record_ty(*ty);
        ty.super_visit(self)
    }
}

struct BodyTypeVisitor<'a> {
    collector: &'a mut TypeCollector,
}

impl MirVisitor for BodyTypeVisitor<'_> {
    fn visit_ty(&mut self, ty: &Ty, _location: Location) {
        let _ = ty.visit(self.collector);
        self.super_ty(ty)
    }
}

fn check_body(body: &Body, collector: &mut TypeCollector, name: &str) {
    for (_local, decl) in body.local_decls() {
        let _ = decl.ty.kind();
        let _ = decl.ty.visit(collector);
    }

    let mut mir_visitor = BodyTypeVisitor { collector };
    mir_visitor.visit_body(body);

    let mut dump_buf = Vec::new();
    body.dump(&mut dump_buf, name).unwrap();
    assert!(!dump_buf.is_empty(), "expected non-empty MIR dump for `{name}`");
}

fn test_coroutine_closure(tcx: TyCtxt<'_>) -> ControlFlow<()> {
    let mut collector = TypeCollector::new();
    let local_items = rustc_public::all_local_items();
    assert!(!local_items.is_empty());

    for item in &local_items {
        assert_eq!(item.kind(), ItemKind::Fn, "unexpected item kind for `{}`", item.name());

        let item_ty = item.ty();
        collector.record_ty(item_ty);

        if let Some(body) = item.body() {
            check_body(&body, &mut collector, &item.trimmed_name());
        }
    }

    assert!(!collector.seen.is_empty(), "expected at least one CoroutineClosure type");

    let mut unique_defs = HashSet::new();
    let mut checked_non_lifetime_roundtrip = false;
    let mut saw_lifetime_closure = false;
    let mut checked_tys = HashSet::new();

    for (ty, def, args) in collector.seen {
        unique_defs.insert(def);
        if !checked_tys.insert(ty) {
            continue;
        }

        let reconstructed = Ty::new_coroutine_closure(def, args.clone());
        let TyKind::RigidTy(RigidTy::CoroutineClosure(rec_def, _)) = reconstructed.kind() else {
            panic!(
                "expected CoroutineClosure from Ty::new_coroutine_closure, got {reconstructed:?}"
            );
        };
        assert_eq!(rec_def, def);

        // `Region::internal` erases non-erased regions (such as early-bound `'a` in `with_ref`),
        // so `Ty::new_coroutine_closure` preserves exact `Ty` equality when no non-erased
        // lifetime arguments appear directly in `args`.
        let has_non_erased_lifetime = args.0.iter().any(|arg| {
            matches!(arg, GenericArgKind::Lifetime(reg) if reg.kind != RegionKind::ReErased)
        });
        if has_non_erased_lifetime {
            saw_lifetime_closure = true;
        } else {
            assert_eq!(reconstructed, ty);
            checked_non_lifetime_roundtrip = true;
        }

        let internal_ty = rustc_internal::internal(tcx, ty);
        assert!(
            matches!(internal_ty.kind(), rustc_middle::ty::TyKind::CoroutineClosure(..)),
            "expected internal ty::CoroutineClosure, got {internal_ty:?}",
        );
        assert_eq!(rustc_internal::stable(internal_ty), ty);

        assert!(ty.layout().unwrap().shape().is_sized());
        assert!(!def.name().is_empty());
        assert!(!def.trimmed_name().is_empty());
        if def.trimmed_name().contains("with_ref") {
            saw_lifetime_closure = true;
        }
    }

    assert!(
        unique_defs.len() >= 5,
        "expected at least 5 distinct CoroutineClosureDefs, got {}",
        unique_defs.len(),
    );
    assert!(checked_non_lifetime_roundtrip);
    assert!(saw_lifetime_closure);

    let entry = rustc_public::entry_fn().expect("expected entry_fn");
    let entry_instance = Instance::try_from(entry).expect("expected entry instance");
    let entry_body = entry_instance.body().expect("expected entry body");

    let mut saw_entry_coroutine_closure = false;
    for (_local, decl) in entry_body.local_decls() {
        if matches!(decl.ty.kind(), TyKind::RigidTy(RigidTy::CoroutineClosure(..))) {
            saw_entry_coroutine_closure = true;
        }
    }
    assert!(saw_entry_coroutine_closure, "expected a CoroutineClosure local in entry body");

    let mut resolved_calls = 0;
    for bb in &entry_body.blocks {
        if let TerminatorKind::Call { func, .. } = &bb.terminator.kind {
            if let TyKind::RigidTy(RigidTy::FnDef(def, args)) =
                func.ty(entry_body.locals()).unwrap().kind()
            {
                let resolved = Instance::resolve(def, &args).unwrap();
                assert!(!resolved.mangled_name().is_empty());
                resolved_calls += 1;
            }
        }
    }
    assert!(resolved_calls > 0, "expected at least one resolved call in entry body");

    ControlFlow::Continue(())
}

fn main() {
    let path = "coroutine_closure_input.rs";
    generate_input(path).unwrap();
    let args = &[
        "rustc".to_string(),
        "-Cpanic=abort".to_string(),
        "--edition".to_string(),
        "2024".to_string(),
        "--crate-name".to_string(),
        CRATE_NAME.to_string(),
        path.to_string(),
    ];
    run_with_tcx!(args, test_coroutine_closure).unwrap();
}

fn generate_input(path: &str) -> std::io::Result<()> {
    let mut file = std::fs::File::create(path)?;
    write!(
        file,
        r#"
        async fn await_async_closure() -> i32 {{
            let add = async |x: i32| x + 1;
            add(1).await
        }}

        fn with_ref<'a>(r: &'a i32) {{
            let c = async || *r;
            let _ = c();
        }}

        fn main() {{
            let add = async |x: i32| x + 1;
            let _ = add(1);

            let y = 1i32;
            let c_ref = async || y;
            let _ = c_ref();

            let mut n = 0i32;
            let mut c_mut = async || {{
                n += 1;
                n
            }};
            let _ = c_mut();

            let s = String::from("hi");
            let c_move = async move || s;
            let _ = c_move();

            let _ = await_async_closure();

            let v = 42i32;
            with_ref(&v);
        }}
        "#
    )?;
    Ok(())
}
