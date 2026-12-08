use base_db::SourceDatabase;
use expect_test::Expect;
use hir_def::{DefWithBodyId, ModuleDefId, expr_store::Body, hir::Expr};
use salsa::EventKind;
use test_fixture::{ChangeFixture, WithFixture};

use crate::{InferenceResult, method_resolution::TraitImpls, test_db::TestDB};

use super::visit_module;

#[test]
fn typing_whitespace_inside_a_function_should_not_invalidate_types() {
    let (mut db, pos) = TestDB::with_position(
        "
//- /lib.rs
fn foo() -> i32 {
    $01 + 1
}",
    );
    execute_assert_events(
        &db,
        || {
            let module = db.module_for_file(pos.file_id.file_id(&db));
            let crate_def_map = module.def_map(&db);
            visit_module(&db, crate_def_map, module, &mut |def| {
                if let ModuleDefId::FunctionId(it) = def {
                    InferenceResult::of(&db, DefWithBodyId::from(it));
                }
            });
        },
        &[("InferenceResult < 'db >::for_body_", 1)],
        expect_test::expect![[r#"
            [
                "source_root_crates",
                "crate_local_def_map",
                "file_item_tree_query",
                "HirFileId::ast_id_map_",
                "EditionedFileId::parse_",
                "real_span_map",
                "InferenceResult < 'db >::for_body_",
                "FunctionSignature::of_",
                "FunctionSignature::with_source_map_",
                "AttrFlags::query_",
                "Body::of_",
                "Body::with_source_map_",
                "trait_environment_query",
                "lang_items",
                "crate_lang_items",
                "UnstableFeatures::query_",
                "crate_extern_prelude",
                "GenericPredicates::query_with_diagnostics_",
                "fn_sig_for_fn",
                "ExprScopes::body_expr_scopes_",
                "body_upvars_mentioned",
            ]
        "#]],
    );

    let new_text = "
fn foo() -> i32 {
    1
    +
    1
}";

    db.set_file_text(pos.file_id.file_id(&db), new_text);

    execute_assert_events(
        &db,
        || {
            let module = db.module_for_file(pos.file_id.file_id(&db));
            let crate_def_map = module.def_map(&db);
            visit_module(&db, crate_def_map, module, &mut |def| {
                if let ModuleDefId::FunctionId(it) = def {
                    InferenceResult::of(&db, DefWithBodyId::from(it));
                }
            });
        },
        &[("InferenceResult < 'db >::for_body_", 0)],
        expect_test::expect![[r#"
            [
                "EditionedFileId::parse_",
                "HirFileId::ast_id_map_",
                "file_item_tree_query",
                "real_span_map",
                "AttrFlags::query_",
                "FunctionSignature::with_source_map_",
                "FunctionSignature::of_",
                "Body::with_source_map_",
                "Body::of_",
            ]
        "#]],
    );
}

#[test]
fn typing_inside_a_function_should_not_invalidate_types_in_another() {
    let (mut db, pos) = TestDB::with_position(
        "
//- /lib.rs
fn foo() -> f32 {
    1.0 + 2.0
}
fn bar() -> i32 {
    $01 + 1
}
fn baz() -> i32 {
    1 + 1
}",
    );
    execute_assert_events(
        &db,
        || {
            let module = db.module_for_file(pos.file_id.file_id(&db));
            let crate_def_map = module.def_map(&db);
            visit_module(&db, crate_def_map, module, &mut |def| {
                if let ModuleDefId::FunctionId(it) = def {
                    InferenceResult::of(&db, DefWithBodyId::from(it));
                }
            });
        },
        &[("InferenceResult < 'db >::for_body_", 3)],
        expect_test::expect![[r#"
            [
                "source_root_crates",
                "crate_local_def_map",
                "file_item_tree_query",
                "HirFileId::ast_id_map_",
                "EditionedFileId::parse_",
                "real_span_map",
                "InferenceResult < 'db >::for_body_",
                "FunctionSignature::of_",
                "FunctionSignature::with_source_map_",
                "AttrFlags::query_",
                "Body::of_",
                "Body::with_source_map_",
                "trait_environment_query",
                "lang_items",
                "crate_lang_items",
                "UnstableFeatures::query_",
                "crate_extern_prelude",
                "GenericPredicates::query_with_diagnostics_",
                "fn_sig_for_fn",
                "ExprScopes::body_expr_scopes_",
                "body_upvars_mentioned",
                "InferenceResult < 'db >::for_body_",
                "FunctionSignature::of_",
                "FunctionSignature::with_source_map_",
                "AttrFlags::query_",
                "Body::of_",
                "Body::with_source_map_",
                "trait_environment_query",
                "GenericPredicates::query_with_diagnostics_",
                "fn_sig_for_fn",
                "ExprScopes::body_expr_scopes_",
                "body_upvars_mentioned",
                "InferenceResult < 'db >::for_body_",
                "FunctionSignature::of_",
                "FunctionSignature::with_source_map_",
                "AttrFlags::query_",
                "Body::of_",
                "Body::with_source_map_",
                "trait_environment_query",
                "GenericPredicates::query_with_diagnostics_",
                "fn_sig_for_fn",
                "ExprScopes::body_expr_scopes_",
                "body_upvars_mentioned",
            ]
        "#]],
    );

    let new_text = "
fn foo() -> f32 {
    1.0 + 2.0
}
fn bar() -> i32 {
    53
}
fn baz() -> i32 {
    1 + 1
}
";

    db.set_file_text(pos.file_id.file_id(&db), new_text);

    execute_assert_events(
        &db,
        || {
            let module = db.module_for_file(pos.file_id.file_id(&db));
            let crate_def_map = module.def_map(&db);
            visit_module(&db, crate_def_map, module, &mut |def| {
                if let ModuleDefId::FunctionId(it) = def {
                    InferenceResult::of(&db, DefWithBodyId::from(it));
                }
            });
        },
        &[("InferenceResult < 'db >::for_body_", 1)],
        expect_test::expect![[r#"
            [
                "EditionedFileId::parse_",
                "HirFileId::ast_id_map_",
                "file_item_tree_query",
                "real_span_map",
                "AttrFlags::query_",
                "FunctionSignature::with_source_map_",
                "FunctionSignature::of_",
                "Body::with_source_map_",
                "Body::of_",
                "AttrFlags::query_",
                "FunctionSignature::with_source_map_",
                "FunctionSignature::of_",
                "Body::with_source_map_",
                "Body::of_",
                "InferenceResult < 'db >::for_body_",
                "ExprScopes::body_expr_scopes_",
                "body_upvars_mentioned",
                "AttrFlags::query_",
                "FunctionSignature::with_source_map_",
                "FunctionSignature::of_",
                "Body::with_source_map_",
                "Body::of_",
            ]
        "#]],
    );
}

#[test]
fn adding_struct_invalidates_infer() {
    let (mut db, pos) = TestDB::with_position(
        "
//- /lib.rs
fn foo() -> i32 {
    1 + 1
}

fn bar() -> f32 {
    2.0 * 3.0
}
$0",
    );
    execute_assert_events(
        &db,
        || {
            let module = db.module_for_file(pos.file_id.file_id(&db));
            let _crate_def_map = module.def_map(&db);
            TraitImpls::for_crate(&db, module.krate(&db));
        },
        &[("TraitImpls < 'db >::for_crate_", 1)],
        expect_test::expect![[r#"
            [
                "source_root_crates",
                "crate_local_def_map",
                "file_item_tree_query",
                "HirFileId::ast_id_map_",
                "EditionedFileId::parse_",
                "real_span_map",
                "TraitImpls < 'db >::for_crate_",
                "lang_items",
                "crate_lang_items",
                "UnstableFeatures::query_",
                "crate_extern_prelude",
            ]
        "#]],
    );

    let new_text = "
fn foo() -> i32 {
    1 + 1
}

fn bar() -> f32 {
    2.0 * 3.0
}

pub struct NewStruct {
    field: i32,
}
";

    db.set_file_text(pos.file_id.file_id(&db), new_text);

    execute_assert_events(
        &db,
        || {
            let module = db.module_for_file(pos.file_id.file_id(&db));
            let _crate_def_map = module.def_map(&db);
            TraitImpls::for_crate(&db, module.krate(&db));
        },
        &[("TraitImpls < 'db >::for_crate_", 1)],
        expect_test::expect![[r#"
            [
                "EditionedFileId::parse_",
                "HirFileId::ast_id_map_",
                "file_item_tree_query",
                "real_span_map",
                "crate_local_def_map",
                "TraitImpls < 'db >::for_crate_",
                "UnstableFeatures::query_",
            ]
        "#]],
    );
}

#[test]
fn adding_enum_query_log() {
    let (mut db, pos) = TestDB::with_position(
        "
//- /lib.rs
fn foo() -> i32 {
    1 + 1
}

fn bar() -> f32 {
    2.0 * 3.0
}
$0",
    );
    execute_assert_events(
        &db,
        || {
            let module = db.module_for_file(pos.file_id.file_id(&db));
            let _crate_def_map = module.def_map(&db);
            TraitImpls::for_crate(&db, module.krate(&db));
        },
        &[("TraitImpls < 'db >::for_crate_", 1)],
        expect_test::expect![[r#"
            [
                "source_root_crates",
                "crate_local_def_map",
                "file_item_tree_query",
                "HirFileId::ast_id_map_",
                "EditionedFileId::parse_",
                "real_span_map",
                "TraitImpls < 'db >::for_crate_",
                "lang_items",
                "crate_lang_items",
                "UnstableFeatures::query_",
                "crate_extern_prelude",
            ]
        "#]],
    );

    let new_text = "
fn foo() -> i32 {
    1 + 1
}

fn bar() -> f32 {
    2.0 * 3.0
}

pub enum SomeEnum {
    A,
    B
}
";

    db.set_file_text(pos.file_id.file_id(&db), new_text);

    execute_assert_events(
        &db,
        || {
            let module = db.module_for_file(pos.file_id.file_id(&db));
            let _crate_def_map = module.def_map(&db);
            TraitImpls::for_crate(&db, module.krate(&db));
        },
        &[("TraitImpls < 'db >::for_crate_", 1)],
        expect_test::expect![[r#"
            [
                "EditionedFileId::parse_",
                "HirFileId::ast_id_map_",
                "file_item_tree_query",
                "real_span_map",
                "crate_local_def_map",
                "TraitImpls < 'db >::for_crate_",
                "UnstableFeatures::query_",
            ]
        "#]],
    );
}

#[test]
fn adding_use_query_log() {
    let (mut db, pos) = TestDB::with_position(
        "
//- /lib.rs
fn foo() -> i32 {
    1 + 1
}

fn bar() -> f32 {
    2.0 * 3.0
}
$0",
    );
    execute_assert_events(
        &db,
        || {
            let module = db.module_for_file(pos.file_id.file_id(&db));
            let _crate_def_map = module.def_map(&db);
            TraitImpls::for_crate(&db, module.krate(&db));
        },
        &[("TraitImpls < 'db >::for_crate_", 1)],
        expect_test::expect![[r#"
            [
                "source_root_crates",
                "crate_local_def_map",
                "file_item_tree_query",
                "HirFileId::ast_id_map_",
                "EditionedFileId::parse_",
                "real_span_map",
                "TraitImpls < 'db >::for_crate_",
                "lang_items",
                "crate_lang_items",
                "UnstableFeatures::query_",
                "crate_extern_prelude",
            ]
        "#]],
    );

    let new_text = "
use std::collections::HashMap;

fn foo() -> i32 {
    1 + 1
}

fn bar() -> f32 {
    2.0 * 3.0
}
";

    db.set_file_text(pos.file_id.file_id(&db), new_text);

    execute_assert_events(
        &db,
        || {
            let module = db.module_for_file(pos.file_id.file_id(&db));
            let _crate_def_map = module.def_map(&db);
            TraitImpls::for_crate(&db, module.krate(&db));
        },
        &[("TraitImpls < 'db >::for_crate_", 1)],
        expect_test::expect![[r#"
            [
                "EditionedFileId::parse_",
                "HirFileId::ast_id_map_",
                "file_item_tree_query",
                "real_span_map",
                "crate_local_def_map",
                "TraitImpls < 'db >::for_crate_",
                "UnstableFeatures::query_",
            ]
        "#]],
    );
}

#[test]
fn adding_impl_query_log() {
    let (mut db, pos) = TestDB::with_position(
        "
//- /lib.rs
fn foo() -> i32 {
    1 + 1
}

fn bar() -> f32 {
    2.0 * 3.0
}

pub struct SomeStruct {
    field: i32,
}
$0",
    );
    execute_assert_events(
        &db,
        || {
            let module = db.module_for_file(pos.file_id.file_id(&db));
            let _crate_def_map = module.def_map(&db);
            TraitImpls::for_crate(&db, module.krate(&db));
        },
        &[("TraitImpls < 'db >::for_crate_", 1)],
        expect_test::expect![[r#"
            [
                "source_root_crates",
                "crate_local_def_map",
                "file_item_tree_query",
                "HirFileId::ast_id_map_",
                "EditionedFileId::parse_",
                "real_span_map",
                "TraitImpls < 'db >::for_crate_",
                "lang_items",
                "crate_lang_items",
                "UnstableFeatures::query_",
                "crate_extern_prelude",
            ]
        "#]],
    );

    let new_text = "
fn foo() -> i32 {
    1 + 1
}

fn bar() -> f32 {
    2.0 * 3.0
}

pub struct SomeStruct {
    field: i32,
}

impl SomeStruct {
    pub fn new(value: i32) -> Self {
        Self { field: value }
    }
}
";

    db.set_file_text(pos.file_id.file_id(&db), new_text);

    execute_assert_events(
        &db,
        || {
            let module = db.module_for_file(pos.file_id.file_id(&db));
            let _crate_def_map = module.def_map(&db);
            TraitImpls::for_crate(&db, module.krate(&db));
        },
        &[("TraitImpls < 'db >::for_crate_", 1)],
        expect_test::expect![[r#"
            [
                "EditionedFileId::parse_",
                "HirFileId::ast_id_map_",
                "file_item_tree_query",
                "real_span_map",
                "crate_local_def_map",
                "TraitImpls < 'db >::for_crate_",
                "UnstableFeatures::query_",
            ]
        "#]],
    );
}

// FIXME(next-solver): does this test make sense with fast path?
#[test]
fn add_struct_invalidates_trait_solve() {
    let (mut db, file_id) = TestDB::with_single_file(
        "
//- /main.rs crate:main
struct SomeStruct;

trait Trait<T> {
    fn method(&self) -> T;
}
impl Trait<u32> for SomeStruct {}

fn main() {
    let s = SomeStruct;
    s.method();
    s.$0
}",
    );

    execute_assert_events(
        &db,
        || {
            let module = db.module_for_file(file_id.file_id(&db));
            let crate_def_map = module.def_map(&db);
            let mut defs: Vec<DefWithBodyId> = vec![];
            visit_module(&db, crate_def_map, module, &mut |it| {
                let def = match it {
                    ModuleDefId::FunctionId(it) => it.into(),
                    ModuleDefId::EnumVariantId(it) => it.into(),
                    ModuleDefId::ConstId(it) => it.into(),
                    ModuleDefId::StaticId(it) => it.into(),
                    _ => return,
                };
                defs.push(def);
            });

            for def in defs {
                let _inference_result = InferenceResult::of(&db, def);
            }
        },
        // FIXME: What does this test check for now? trait_solve_shim is no longer a query
        &[("trait_solve_shim", 0)],
        expect_test::expect![[r#"
            [
                "source_root_crates",
                "crate_local_def_map",
                "file_item_tree_query",
                "HirFileId::ast_id_map_",
                "EditionedFileId::parse_",
                "real_span_map",
                "TraitItems::query_with_diagnostics_",
                "Body::of_",
                "Body::with_source_map_",
                "AttrFlags::query_",
                "ImplItems::of_",
                "InferenceResult < 'db >::for_body_",
                "TraitSignature::of_",
                "TraitSignature::with_source_map_",
                "AttrFlags::query_",
                "FunctionSignature::of_",
                "FunctionSignature::with_source_map_",
                "AttrFlags::query_",
                "Body::of_",
                "Body::with_source_map_",
                "trait_environment_query",
                "lang_items",
                "crate_lang_items",
                "UnstableFeatures::query_",
                "crate_extern_prelude",
                "GenericPredicates::query_with_diagnostics_",
                "GenericPredicates::query_with_diagnostics_",
                "fn_sig_for_fn",
                "body_upvars_mentioned",
                "InferenceResult < 'db >::for_body_",
                "FunctionSignature::of_",
                "FunctionSignature::with_source_map_",
                "trait_environment_query",
                "GenericPredicates::query_with_diagnostics_",
                "fn_sig_for_fn",
                "ExprScopes::body_expr_scopes_",
                "StructSignature::of_",
                "StructSignature::with_source_map_",
                "AttrFlags::query_",
                "GenericPredicates::query_with_diagnostics_",
                "InherentImpls < 'db >::for_crate_",
                "TraitImpls < 'db >::for_crate_and_deps_",
                "TraitImpls < 'db >::for_crate_",
                "impl_trait_with_diagnostics",
                "ImplSignature::of_",
                "ImplSignature::with_source_map_",
                "impl_self_ty_with_diagnostics",
                "AttrFlags::query_",
                "GenericPredicates::query_with_diagnostics_",
                "impl_super_outlives",
                "body_upvars_mentioned",
            ]
        "#]],
    );

    let new_text = "
//- /main.rs crate:main
struct AnotherStruct;

struct SomeStruct;

trait Trait<T> {
    fn method(&self) -> T;
}
impl Trait<u32> for SomeStruct {}

fn main() {
    let s = SomeStruct;
    s.method();
    s.$0
}";

    db.set_file_text(file_id.file_id(&db), new_text);

    execute_assert_events(
        &db,
        || {
            let module = db.module_for_file(file_id.file_id(&db));
            let crate_def_map = module.def_map(&db);
            let mut defs: Vec<DefWithBodyId> = vec![];

            visit_module(&db, crate_def_map, module, &mut |it| {
                let def = match it {
                    ModuleDefId::FunctionId(it) => it.into(),
                    ModuleDefId::EnumVariantId(it) => it.into(),
                    ModuleDefId::ConstId(it) => it.into(),
                    ModuleDefId::StaticId(it) => it.into(),
                    _ => return,
                };
                defs.push(def);
            });

            for def in defs {
                let _inference_result = InferenceResult::of(&db, def);
            }
        },
        &[("trait_solve_shim", 0)],
        expect_test::expect![[r#"
            [
                "EditionedFileId::parse_",
                "HirFileId::ast_id_map_",
                "file_item_tree_query",
                "real_span_map",
                "crate_local_def_map",
                "TraitItems::query_with_diagnostics_",
                "Body::with_source_map_",
                "AttrFlags::query_",
                "Body::of_",
                "ImplItems::of_",
                "InferenceResult < 'db >::for_body_",
                "AttrFlags::query_",
                "TraitSignature::with_source_map_",
                "AttrFlags::query_",
                "FunctionSignature::with_source_map_",
                "FunctionSignature::of_",
                "Body::with_source_map_",
                "Body::of_",
                "UnstableFeatures::query_",
                "GenericPredicates::query_with_diagnostics_",
                "GenericPredicates::query_with_diagnostics_",
                "fn_sig_for_fn",
                "body_upvars_mentioned",
                "InferenceResult < 'db >::for_body_",
                "FunctionSignature::with_source_map_",
                "GenericPredicates::query_with_diagnostics_",
                "fn_sig_for_fn",
                "ExprScopes::body_expr_scopes_",
                "StructSignature::with_source_map_",
                "AttrFlags::query_",
                "GenericPredicates::query_with_diagnostics_",
                "InherentImpls < 'db >::for_crate_",
                "TraitImpls < 'db >::for_crate_",
                "ImplSignature::with_source_map_",
                "ImplSignature::of_",
                "impl_trait_with_diagnostics",
                "impl_self_ty_with_diagnostics",
                "AttrFlags::query_",
                "GenericPredicates::query_with_diagnostics_",
                "body_upvars_mentioned",
            ]
        "#]],
    );
}

#[test]
fn dependency_impl_edits_update_trait_solving() {
    let (mut db, files) = TestDB::with_many_files(
        r#"
//- /dep.rs crate:dep
pub trait Trait { fn method(self) -> u32; }
pub struct S;
//- /main.rs crate:main deps:dep
use dep::Trait;
fn example(x: dep::S) -> u32 { x.method() }
"#,
    );
    let dep = files[0].file_id(&db);
    let main = files[1].file_id(&db);
    let dep_text = db.file_text(dep).text(&db).to_string();
    let check = |db: &TestDB, resolves, query_runs| {
        execute_assert_event_counts(
            db,
            || {
                let module = db.module_for_file(main);
                let def_map = module.def_map(db);
                let Some(ModuleDefId::FunctionId(function)) =
                    def_map[module].scope.declarations().next()
                else {
                    panic!("expected a function");
                };
                let body = Body::of(db, function.into());
                let Expr::Block { tail: Some(call), .. } = body[body.root_expr()] else {
                    panic!("expected a method call in tail position");
                };
                let inference = InferenceResult::of(db, function);
                assert_eq!(inference.method_resolution(call).is_some(), resolves);
            },
            &[("TraitImpls < 'db >::for_crate_and_deps_", query_runs)],
        );
    };

    // Prime the query with no impl for this trait.
    check(&db, false, 1);

    let with_impl = format!("{dep_text}\nimpl Trait for S {{ fn method(self) -> u32 {{ 0 }} }}");
    db.set_file_text(dep, &with_impl);
    // Adding the first impl in a dependency must refresh the index.
    check(&db, true, 1);

    db.set_file_text(dep, &with_impl.replace("{ 0 }", "{ 1 }"));
    // A body-only edit doesn't change which crates implement the trait.
    check(&db, true, 0);

    db.set_file_text(dep, &dep_text);
    // Removing the last impl must clear the trait's index entry.
    check(&db, false, 1);
}

#[test]
fn adding_a_reverse_dependency_does_not_invalidate_trait_impl_lookup() {
    let fixture = r#"
//- /dep.rs crate:dep
pub trait Trait { fn method(self) -> u32; }
pub struct S;
impl Trait for S { fn method(self) -> u32 { 0 } }
//- /main.rs crate:main deps:dep
use dep::Trait;
fn example(x: dep::S) -> u32 { x.method() }
//- /downstream.rs crate:downstream
"#;
    let (mut db, files) = TestDB::with_many_files(fixture);
    let main = files[1].file_id(&db);
    let infer = |db: &TestDB| {
        let module = db.module_for_file(main);
        let def_map = module.def_map(db);
        let Some(ModuleDefId::FunctionId(function)) = def_map[module].scope.declarations().next()
        else {
            panic!("expected a function");
        };
        let body = Body::of(db, function.into());
        let Expr::Block { tail: Some(call), .. } = body[body.root_expr()] else {
            panic!("expected a method call in tail position");
        };
        let inference = InferenceResult::of(db, function);
        assert!(inference.method_resolution(call).is_some());
    };
    let query = "TraitImpls < 'db >::for_crate_and_deps_";
    // Prime the query before changing the crate graph.
    execute_assert_event_counts(&db, || infer(&db), &[(query, 1)]);

    let fixture = fixture.replace("crate:downstream", "crate:downstream deps:main");
    let graph = ChangeFixture::parse(&fixture).change.source_change.crate_graph.unwrap();
    graph.set_in_db(&mut db);

    // Adding an edge from `downstream` to `main` doesn't change `main`'s dependencies.
    execute_assert_event_counts(&db, || infer(&db), &[(query, 0)]);
}

fn execute_assert_events(
    db: &TestDB,
    f: impl FnOnce(),
    required: &[(&str, usize)],
    expect: Expect,
) {
    execute_check_events(db, f, required, Some(expect));
}

fn execute_assert_event_counts(db: &TestDB, f: impl FnOnce(), required: &[(&str, usize)]) {
    execute_check_events(db, f, required, None);
}

fn execute_check_events(
    db: &TestDB,
    f: impl FnOnce(),
    required: &[(&str, usize)],
    expect: Option<Expect>,
) {
    crate::attach_db(db, || {
        let (executed, events) = db.log_executed(f);
        if let Some(expect) = expect {
            expect.assert_debug_eq(&executed);
        }
        for (event, count) in required {
            let n = executed.iter().filter(|it| it.contains(event)).count();
            assert_eq!(
                n,
                *count,
                "Expected {event} to be executed {count} times, but only got {n}:\n \
             Executed: {executed:#?}\n \
             Event log: {events:#?}",
                events = events
                    .iter()
                    .filter(|event| !matches!(event.kind, EventKind::WillCheckCancellation))
                    .map(|event| { format!("{:?}", event.kind) })
                    .collect::<Vec<_>>(),
            );
        }
    });
}
