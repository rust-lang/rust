//@ revisions: MSVC NONMSVC
//@[MSVC] only-msvc
//@[NONMSVC] ignore-msvc
//@ compile-flags: -g -Copt-level=3

// Check that an enum with generics has a template parameter on the enum, but not on the variants.

#![crate_type = "lib"]

// MSVC-DAG: ![[TYPE:[0-9]+]] = !DICompositeType(tag: DW_TAG_union_type, name: "enum2$<enum_debug_generics::Foo<u8> >",{{.*}}templateParams: ![[PARAMS:[0-9]+]],
// NONMSVC-DAG: ![[TYPE:[0-9]+]] = !DICompositeType(tag: DW_TAG_structure_type, name: "Foo<u8>",{{.*}}templateParams: ![[PARAMS:[0-9]+]],
// CHECK-DAG: ![[PARAMS]] = !{![[PARAM_T:[0-9]+]]}
// CHECK-DAG: ![[PARAM_T]] = !DITemplateTypeParameter(name: "T", type: ![[TYPE_U8:[0-9]+]])
// MSVC-DAG: ![[TYPE_U8]] = !DIDerivedType(tag: DW_TAG_typedef, name: "u8"
// NONMSVC-DAG: ![[TYPE_U8]] = !DIBasicType(name: "u8", size: 8, encoding: DW_ATE_unsigned)
// CHECK-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "Bar", scope: ![[TYPE]],{{.*}}templateParams: ![[EMPTY:[0-9]+]],
// CHECK-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "Baz", scope: ![[TYPE]],{{.*}}templateParams: ![[EMPTY]],
// CHECK-DAG: ![[EMPTY]] = !{}
enum Foo<T> {
    Bar(T),
    Baz(u32),
}

#[no_mangle]
pub fn test() {
    let bar = Foo::<u8>::Bar(123);
}
