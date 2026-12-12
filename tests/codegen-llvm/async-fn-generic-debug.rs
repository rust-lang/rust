// Check that an async fn with generics has a template parameter on the
// top-level structure type, but not on the variants.
//
//@ revisions: MSVC NONMSVC
//@[MSVC] only-msvc
//@[NONMSVC] ignore-msvc
//@ compile-flags: -C debuginfo=2
//@ edition: 2018

async fn foo() {}
async fn async_fn_test<const N: usize, T>() {
    foo().await;
    let s = String::from("foo");
    foo().await;
}

// CHECK-DAG:   [[EMPTY:![0-9]*]] = !{}
//
// NONMSVC-DAG: [[ASYNC_FN:!.*]] = !DINamespace(name: "async_fn_test"
// MSVC-DAG:    [[GEN:!.*]] = !DICompositeType(tag: DW_TAG_union_type, name: "enum2$<async_fn_generic_debug::async_fn_test::async_fn_env$0<123,u16> >",{{.*}}templateParams: [[PARAMS:![0-9]*]],
// NONMSVC-DAG: [[GEN:!.*]] = !DICompositeType(tag: DW_TAG_structure_type, name: "{async_fn_env#0}<123, u16>", scope: [[ASYNC_FN]],{{.*}}templateParams: [[PARAMS:![0-9]*]],
//
// MSVC-DAG:    !DICompositeType(tag: DW_TAG_structure_type, name: "Variant0", scope: [[GEN]],{{.*}}templateParams: [[EMPTY]],
// NONMSVC-DAG: !DICompositeType(tag: DW_TAG_variant_part, scope: [[GEN]],{{.*}}templateParams: [[EMPTY]],
// CHECK:       !DICompositeType(tag: DW_TAG_structure_type, name: "Unresumed", scope: [[GEN]]
// CHECK-NOT:   templateParams:
// CHECK-SAME:  )
// CHECK:       !DICompositeType(tag: DW_TAG_structure_type, name: "Returned", scope: [[GEN]]
// CHECK-NOT:   templateParams:
// CHECK-SAME:  )
// CHECK:       !DICompositeType(tag: DW_TAG_structure_type, name: "Panicked", scope: [[GEN]]
// CHECK-NOT:   templateParams:
// CHECK-SAME:  )
// CHECK:       !DICompositeType(tag: DW_TAG_structure_type, name: "Suspend0", scope: [[GEN]],{{.*}}templateParams: [[EMPTY]],
// CHECK:       !DICompositeType(tag: DW_TAG_structure_type, name: "Suspend1", scope: [[GEN]],{{.*}}templateParams: [[EMPTY]],
//
// CHECK-DAG:   [[PARAMS]] = !{[[PARAM_T:![0-9]+]]}
// CHECK:       [[PARAM_T]] = !DITemplateTypeParameter(name: "T", type: [[TYPE_U16:![0-9]+]])
// MSVC-DAG:    [[TYPE_U16]] = !DIDerivedType(tag: DW_TAG_typedef, name: "u16"
// NONMSVC-DAG: [[TYPE_U16]] = !DIBasicType(name: "u16", size: 16, encoding: DW_ATE_unsigned)

fn main() {
    let _dummy = async_fn_test::<123, u16>();
}
