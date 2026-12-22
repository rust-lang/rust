#![allow(dead_code)]

use std::any::{Any, TypeId};
use std::mem::type_info::{Const, Generic, GenericType, TypeKind};
use std::mem::{Alignment, offset_of};
use std::ops::FnPtr;

mod runtime;

#[test]
fn test_arrays() {
    // Normal array.
    assert!(matches!(TypeKind::of::<[u16; 4]>(), TypeKind::Array));
    const {
        let ty_id = TypeId::of::<[u16; 4]>();
        assert!(ty_id.element_ty() == Some(TypeId::of::<u16>()));
        assert!(ty_id.array_len() == 4);
        assert!(ty_id.name() == "");
    }

    // Zero-length array.
    assert!(matches!(TypeKind::of::<[bool; 0]>(), TypeKind::Array));
    const {
        let ty_id = TypeId::of::<[bool; 0]>();
        assert!(ty_id.element_ty() == Some(TypeId::of::<bool>()));
        assert!(ty_id.array_len() == 0);
    }
}

#[test]
fn test_slices() {
    assert!(matches!(TypeKind::of::<[usize]>(), TypeKind::Slice));
    const {
        assert!(TypeId::of::<[usize]>().element_ty() == Some(TypeId::of::<usize>()));
    }
}

#[test]
fn test_never() {
    assert!(matches!(TypeKind::of::<!>(), TypeKind::Never));
}

#[test]
fn test_tuples() {
    const {
        let ty_id = TypeId::of::<()>();
        assert!(ty_id.size() == Some(size_of::<()>()));
        assert!(ty_id.alignment() == Alignment::of::<()>());
        assert!(ty_id.variants() == 1);
        assert!(ty_id.fields(0) == 0);
        assert!(ty_id.name() == "");

        let ty_id = TypeId::of::<(u8,)>();
        assert!(ty_id.size() == Some(size_of::<(u8,)>()));
        assert!(ty_id.alignment() == Alignment::of::<(u8,)>());
        assert!(ty_id.variants() == 1);
        assert!(ty_id.fields(0) == 1);
        assert!(ty_id.field(0, 0).type_id() == TypeId::of::<u8>());

        let ty_id = TypeId::of::<(u8, u16)>();
        assert!(ty_id.size() == Some(size_of::<(u8, u16)>()));
        assert!(ty_id.alignment() == Alignment::of::<(u8, u16)>());
        assert!(ty_id.variants() == 1);
        assert!(ty_id.fields(0) == 2);
        assert!(ty_id.field(0, 0).type_id() == TypeId::of::<u8>());
        assert!(ty_id.field(0, 1).type_id() == TypeId::of::<u16>());
    }
}

#[test]
fn test_structs() {
    const {
        #[reflective_tool::TestStruct]
        ///test-doc
        struct TestStruct {
            #[reflective_tool::first(1)]
            #[reflective_tool::first(2)]
            #[doc = "first-doc 1"]
            ///first-doc 2
            pub f3_first: u8,
            #[reflective_tool::second]
            ///    second-doc
            pub f0_second: u16,
            pub f1_reference: &'static u16,
            f2_third: u32,
        }

        let ty_id = TypeId::of::<TestStruct>();
        assert!(!ty_id.non_exhaustive());
        assert!(ty_id.size() == Some(size_of::<TestStruct>()));
        assert!(ty_id.alignment() == Alignment::of::<TestStruct>());
        assert!(ty_id.reflected_attrs() == &["#[reflective_tool::TestStruct]"]);
        assert!(ty_id.docs() == &["test-doc"]);
        assert!(ty_id.name() == "TestStruct");
        assert!(ty_id.variants() == 1);
        assert!(ty_id.fields(0) == 3);
        assert!(ty_id.field(0, 2).type_id() == TypeId::of::<u8>());
        assert!(ty_id.field(0, 2).offset() == offset_of!(TestStruct, f3_first));
        assert!(ty_id.field(0, 2).name() == "f3_first");
        assert!(
            ty_id.field(0, 2).reflected_attrs()
                == &["#[reflective_tool::first(1)]", "#[reflective_tool::first(2)]"]
        );
        assert!(ty_id.field(0, 2).docs() == &["first-doc 1", "first-doc 2"]);
        assert!(ty_id.field(0, 0).type_id() == TypeId::of::<u16>());
        assert!(ty_id.field(0, 0).offset() == offset_of!(TestStruct, f0_second));
        assert!(ty_id.field(0, 0).name() == "f0_second");
        assert!(ty_id.field(0, 0).reflected_attrs() == &["#[reflective_tool::second]"]);
        assert!(ty_id.field(0, 0).docs() == &["    second-doc"]);
        assert!(ty_id.field(0, 1).type_id() == TypeId::of::<&u16>());
        assert!(ty_id.field(0, 1).offset() == offset_of!(TestStruct, f1_reference));
        assert!(ty_id.field(0, 1).name() == "f1_reference");
        assert!(ty_id.field(0, 1).docs() == &[""; 0]);
    }

    const {
        #[non_exhaustive]
        struct NonExhaustive {
            a: u8,
        }

        assert!(TypeId::of::<NonExhaustive>().non_exhaustive());
    }

    const {
        struct TupleStruct(bool, pub u8, pub u16);

        let ty_id = TypeId::of::<TupleStruct>();
        assert!(ty_id.size() == Some(size_of::<TupleStruct>()));
        assert!(ty_id.name() == "TupleStruct");
        assert!(ty_id.variants() == 1);
        assert!(ty_id.fields(0) == 2);
        assert!(ty_id.field(0, 0).type_id() == TypeId::of::<u8>());
        assert!(ty_id.field(0, 0).name() == "1");
        assert!(ty_id.field(0, 0).docs() == &[""; 0]);
        assert!(ty_id.field(0, 1).type_id() == TypeId::of::<u16>());
        assert!(ty_id.field(0, 1).name() == "2");
        assert!(ty_id.field(0, 1).docs() == &[""; 0]);
    }

    const {
        #[reflective_tool::a]
        ///doc
        struct Generics<'a, T, const C: u64> {
            pub a: &'a T,
        }

        let ty_id = TypeId::of::<Generics<'static, i32, 1_u64>>();
        assert!(ty_id.docs() == &["doc"]);
        assert!(ty_id.name() == "Generics");
        assert!(ty_id.fields(0) == 1);
        assert!(ty_id.generics().len() == 3);
        assert!(ty_id.reflected_attrs() == &["#[reflective_tool::a]"]);

        let Generic::Lifetime(_) = ty_id.generics()[0] else { panic!() };
        let Generic::Type(GenericType { ty: generic_ty, .. }) = ty_id.generics()[1] else {
            panic!()
        };
        assert!(generic_ty == TypeId::of::<i32>());
        let Generic::Const(Const { ty: const_ty, .. }) = ty_id.generics()[2] else { panic!() };
        assert!(const_ty == TypeId::of::<u64>());
    }
}

#[test]
fn test_unions() {
    const {
        #[reflective_tool::a]
        ///test-doc 1
        ///test-doc 2
        union TestUnion {
            #[reflective_tool::first]
            #[doc = "first-doc"]
            pub a1_first: i16,
            #[reflective_tool::second]
            ///second-doc
            pub a0_second: u16,
            a2_third: u16,
        }

        let ty_id = TypeId::of::<TestUnion>();
        assert!(ty_id.size() == Some(size_of::<TestUnion>()));
        assert!(ty_id.docs() == &["test-doc 1", "test-doc 2"]);
        assert!(ty_id.name() == "TestUnion");
        assert!(ty_id.variants() == 1);
        assert!(ty_id.fields(0) == 2);
        assert!(ty_id.reflected_attrs() == &["#[reflective_tool::a]"]);
        assert!(ty_id.field(0, 1).name() == "a1_first");
        assert!(ty_id.field(0, 1).docs() == &["first-doc"]);
        assert!(ty_id.field(0, 1).type_id() == TypeId::of::<i16>());
        assert!(ty_id.field(0, 1).reflected_attrs() == &["#[reflective_tool::first]"]);
        assert!(ty_id.field(0, 0).name() == "a0_second");
        assert!(ty_id.field(0, 0).docs() == &["second-doc"]);
        assert!(ty_id.field(0, 0).type_id() == TypeId::of::<u16>());
        assert!(ty_id.field(0, 0).reflected_attrs() == &["#[reflective_tool::second]"]);
    }

    const {
        #[reflective_tool::a]
        ///doc
        union Generics<'a, T: Copy, const C: u64> {
            pub a: T,
            pub z: &'a (),
        }

        let ty_id = TypeId::of::<Generics<'static, i32, 1_u64>>();
        assert!(ty_id.docs() == &["doc"]);
        assert!(ty_id.name() == "Generics");
        assert!(ty_id.fields(0) == 2);
        assert!(ty_id.reflected_attrs() == &["#[reflective_tool::a]"]);
        assert!(ty_id.field(0, 1).offset() == offset_of!(Generics<'static, i32, 1_u64>, a));
        assert!(ty_id.field(0, 1).offset() == offset_of!(Generics<'static, i32, 1_u64>, z));

        assert!(ty_id.generics().len() == 3);
        let Generic::Lifetime(_) = ty_id.generics()[0] else { panic!() };
        let Generic::Type(GenericType { ty: generic_ty, .. }) = ty_id.generics()[1] else {
            panic!()
        };
        assert!(generic_ty == TypeId::of::<i32>());
        let Generic::Const(Const { ty: const_ty, .. }) = ty_id.generics()[2] else { panic!() };
        assert!(const_ty == TypeId::of::<u64>());
    }
}

#[test]
fn test_enums() {
    const {
        #[reflective_tool::a]
        ///doc
        pub enum E {
            #[reflective_tool::some]
            ///somedoc
            V1Some(u32),
            #[reflective_tool::none]
            ///nonedoc
            V0None,
            #[reflective_tool::foomp]
            #[non_exhaustive]
            ///foompdoc
            V2Foomp {
                a: (),
                #[reflective_tool::b]
                ///bdoc
                b: &'static str,
            },
        }

        let ty_id = TypeId::of::<E>();
        assert!(!ty_id.non_exhaustive());
        assert!(ty_id.size() == Some(size_of::<E>()));
        assert!(ty_id.reflected_attrs() == &["#[reflective_tool::a]"]);
        assert!(ty_id.docs() == &["doc"]);
        assert!(ty_id.name() == "E");
        assert!(ty_id.variants() == 3);

        assert!(ty_id.variant(1).name() == "V1Some");
        assert!(ty_id.variant(1).reflected_attrs() == &["#[reflective_tool::some]"]);
        assert!(ty_id.variant(1).docs() == &["somedoc"]);
        assert!(!ty_id.variant(1).non_exhaustive());
        assert!(ty_id.fields(1) == 1);
        assert!(ty_id.field(1, 0).type_id() == TypeId::of::<u32>());

        assert!(ty_id.variant(0).name() == "V0None");
        assert!(ty_id.variant(0).reflected_attrs() == &["#[reflective_tool::none]"]);
        assert!(ty_id.variant(0).docs() == &["nonedoc"]);
        assert!(!ty_id.variant(0).non_exhaustive());
        assert!(ty_id.fields(0) == 0);

        assert!(ty_id.variant(2).name() == "V2Foomp");
        assert!(ty_id.variant(2).reflected_attrs() == &["#[reflective_tool::foomp]"]);
        assert!(ty_id.variant(2).docs() == &["foompdoc"]);
        assert!(ty_id.variant(2).non_exhaustive());
        assert!(ty_id.fields(2) == 2);
        assert!(ty_id.field(2, 0).type_id() == TypeId::of::<()>());
        assert!(ty_id.field(2, 1).type_id() == TypeId::of::<&str>());
        assert!(ty_id.field(2, 1).name() == "b");
        assert!(ty_id.field(2, 1).reflected_attrs() == &["#[reflective_tool::b]"]);
        assert!(ty_id.field(2, 1).docs() == &["bdoc"]);

        assert!(ty_id.generics().is_empty());
    }

    const {
        let ty_id = TypeId::of::<Option<i32>>();
        assert!(ty_id.size() == Some(size_of::<Option<i32>>()));
        assert!(ty_id.name() == "Option");
        assert!(ty_id.variants() == 2);
        assert!(ty_id.generics().len() == 1);
        assert!(ty_id.fields(0) == 0); // None
        assert!(ty_id.fields(1) == 1);
        assert!(ty_id.field(1, 0).type_id() == TypeId::of::<i32>());

        let Generic::Type(GenericType { ty: generic_ty, .. }) = ty_id.generics()[0] else {
            panic!()
        };
        assert!(generic_ty == TypeId::of::<i32>());
    }
}

#[test]
fn test_primitives() {
    use TypeKind::*;

    const {
        let Bool = (const { TypeKind::of::<bool>() }) else { panic!() };
        let ty_id = TypeId::of::<bool>();
        assert!(ty_id.size() == Some(size_of::<bool>()));
        assert!(ty_id.reflected_attrs() == &[""; 0]);
        assert!(ty_id.docs() == &[""; 0]);
        assert!(ty_id.name().is_empty());
        assert!(ty_id.variants() == 1);

        let Char = (const { TypeKind::of::<char>() }) else { panic!() };
        let ty_id = TypeId::of::<char>();
        assert!(ty_id.size() == Some(size_of::<char>()));
        assert!(ty_id.reflected_attrs() == &[""; 0]);
        assert!(ty_id.docs() == &[""; 0]);
        assert!(ty_id.name().is_empty());
        assert!(ty_id.variants() == 1);

        let Int = (const { TypeKind::of::<i32>() }) else { panic!() };
        let ty_id = TypeId::of::<i32>();
        assert!(ty_id.is_signed());
        assert!(ty_id.size() == Some(size_of::<i32>()));
        assert!(ty_id.reflected_attrs() == &[""; 0]);
        assert!(ty_id.docs() == &[""; 0]);
        assert!(ty_id.name().is_empty());
        assert!(ty_id.variants() == 1);

        let Int = (const { TypeKind::of::<isize>() }) else { panic!() };
        let ty_id = TypeId::of::<isize>();
        assert!(ty_id.is_signed());
        assert!(ty_id.size() == Some(size_of::<isize>()));
        assert!(ty_id.reflected_attrs() == &[""; 0]);
        assert!(ty_id.docs() == &[""; 0]);
        assert!(ty_id.name().is_empty());
        assert!(ty_id.variants() == 1);

        let Int = (const { TypeKind::of::<u32>() }) else { panic!() };
        let ty_id = TypeId::of::<u32>();
        assert!(!ty_id.is_signed());
        assert!(ty_id.size() == Some(size_of::<u32>()));
        assert!(ty_id.reflected_attrs() == &[""; 0]);
        assert!(ty_id.docs() == &[""; 0]);
        assert!(ty_id.name().is_empty());
        assert!(ty_id.variants() == 1);

        let Int = (const { TypeKind::of::<usize>() }) else { panic!() };
        let ty_id = TypeId::of::<usize>();
        assert!(!ty_id.is_signed());
        assert!(ty_id.size() == Some(size_of::<usize>()));
        assert!(ty_id.reflected_attrs() == &[""; 0]);
        assert!(ty_id.docs() == &[""; 0]);
        assert!(ty_id.name().is_empty());
        assert!(ty_id.variants() == 1);

        let Float = (const { TypeKind::of::<f32>() }) else { panic!() };
        let ty_id = TypeId::of::<f32>();
        assert!(ty_id.size() == Some(size_of::<f32>()));
        assert!(ty_id.reflected_attrs() == &[""; 0]);
        assert!(ty_id.docs() == &[""; 0]);
        assert!(ty_id.name().is_empty());
        assert!(ty_id.variants() == 1);

        let Str = (const { TypeKind::of::<str>() }) else { panic!() };
        let ty_id = TypeId::of::<str>();
        assert!(ty_id.size() == None);
        assert!(ty_id.reflected_attrs() == &[""; 0]);
        assert!(ty_id.docs() == &[""; 0]);
        assert!(ty_id.name().is_empty());
        assert!(ty_id.variants() == 1);
    }
}

#[test]
fn test_references() {
    use TypeKind::Reference;

    // Immutable reference.
    let Reference = TypeKind::of::<&u8>() else { panic!() };
    const {
        let ty = TypeId::of::<&u8>();
        assert!(ty.points_to() == Some(TypeId::of::<u8>()));
        assert!(ty.name().is_empty());
        assert!(!ty.points_mutably());
    }

    // Mutable references.
    let Reference = TypeKind::of::<&mut u64>() else { panic!() };
    const {
        let ty = TypeId::of::<&mut u64>();
        assert!(ty.points_to() == Some(TypeId::of::<u64>()));
        assert!(ty.points_mutably());
    }

    // Wide references.
    let Reference = TypeKind::of::<&dyn Any>() else { panic!() };
    const {
        let ty = TypeId::of::<&dyn Any>();
        assert!(ty.points_to() == Some(TypeId::of::<dyn Any>()));
        assert!(!ty.points_mutably());
    }
}

#[test]
fn test_pointers() {
    use TypeKind::Pointer;

    // Immutable pointer.
    let Pointer = TypeKind::of::<*const u8>() else { panic!() };
    const {
        let ty = TypeId::of::<*const u8>();
        assert!(ty.points_to() == Some(TypeId::of::<u8>()));
        assert!(ty.name().is_empty());
        assert!(!ty.points_mutably());
    }

    // Mutable pointer.
    let Pointer = TypeKind::of::<*mut u64>() else { panic!() };
    const {
        let ty = TypeId::of::<*mut u64>();
        assert!(ty.points_to() == Some(TypeId::of::<u64>()));
        assert!(ty.points_mutably());
    }

    // Wide pointer.
    let Pointer = TypeKind::of::<*const dyn Any>() else { panic!() };
    const {
        let ty = TypeId::of::<*const dyn Any>();
        assert!(ty.points_to() == Some(TypeId::of::<dyn Any>()));
        assert!(!ty.points_mutably());
    }
}

#[test]
fn test_dynamic_traits() {
    use std::collections::HashSet;
    use std::mem::type_info::DynTraitPredicate;
    trait A<T> {}

    trait B<const CONST_NUM: i32> {
        type Foo;
    }

    trait FooTrait<'a, 'b, const CONST_NUM: i32> {}

    trait ProjectorTrait<'a, 'b> {}

    fn preds_of<T: ?Sized + 'static>() -> &'static [DynTraitPredicate] {
        const { TypeId::of::<T>().dyn_trait() }.unwrap().predicates
    }

    fn pred<'a>(preds: &'a [DynTraitPredicate], want: TypeId) -> &'a DynTraitPredicate {
        preds
            .iter()
            .find(|p| p.trait_ty.ty == want)
            .unwrap_or_else(|| panic!("missing predicate for {want:?}"))
    }

    fn assert_typeid_set_eq(actual: &[TypeId], expected: &[TypeId]) {
        let actual_set: HashSet<TypeId> = actual.iter().copied().collect();
        let expected_set: HashSet<TypeId> = expected.iter().copied().collect();
        assert_eq!(actual.len(), actual_set.len(), "duplicates present: {actual:?}");
        assert_eq!(
            actual_set, expected_set,
            "unexpected ids.\nactual: {actual:?}\nexpected: {expected:?}"
        );
    }

    fn assert_predicates_exact(preds: &[DynTraitPredicate], expected_pred_ids: &[TypeId]) {
        let actual_pred_ids: Vec<TypeId> = preds.iter().map(|p| p.trait_ty.ty).collect();
        assert_typeid_set_eq(&actual_pred_ids, expected_pred_ids);
    }

    // dyn Send
    {
        let preds = preds_of::<dyn Send>();
        assert_predicates_exact(preds, &[TypeId::of::<dyn Send>()]);

        const TYPE_ID: TypeId = TypeId::of::<dyn Send>();
        assert!(pred(preds, TYPE_ID).trait_ty.is_auto);
        assert!(const { TYPE_ID.name() } == "Send");
    }

    // dyn A<i32>
    {
        let preds = preds_of::<dyn A<i32>>();
        assert_predicates_exact(preds, &[TypeId::of::<dyn A<i32>>()]);

        const TYPE_ID: TypeId = TypeId::of::<dyn A<i32>>();
        assert!(!pred(preds, TYPE_ID).trait_ty.is_auto);
        assert!(const { TYPE_ID.name() } == "A");
    }

    // dyn B<5, Foo = i32>
    {
        let preds = preds_of::<dyn B<5, Foo = i32>>();
        assert_predicates_exact(preds, &[TypeId::of::<dyn B<5, Foo = i32>>()]);

        const TYPE_ID: TypeId = TypeId::of::<dyn B<5, Foo = i32>>();
        assert!(!pred(preds, TYPE_ID).trait_ty.is_auto);
        assert!(const { TYPE_ID.name() } == "B");
    }

    // dyn for<'a> FooTrait<'a, 'a, 7>
    {
        let preds = preds_of::<dyn for<'a> FooTrait<'a, 'a, 7>>();
        assert_predicates_exact(preds, &[TypeId::of::<dyn for<'a> FooTrait<'a, 'a, 7>>()]);

        const TYPE_ID: TypeId = TypeId::of::<dyn for<'a> FooTrait<'a, 'a, 7>>();
        assert!(!pred(preds, TYPE_ID).trait_ty.is_auto);
        assert!(const { TYPE_ID.name() } == "FooTrait");
    }

    // dyn FooTrait<'static, 'static, 7>
    {
        let preds = preds_of::<dyn FooTrait<'static, 'static, 7>>();
        assert_predicates_exact(preds, &[TypeId::of::<dyn FooTrait<'static, 'static, 7>>()]);

        const TYPE_ID: TypeId = TypeId::of::<dyn FooTrait<'static, 'static, 7>>();
        assert!(!pred(preds, TYPE_ID).trait_ty.is_auto);
        assert!(const { TYPE_ID.name() } == "FooTrait");
    }

    // dyn for<'a, 'b> FooTrait<'a, 'b, 7>
    {
        let preds = preds_of::<dyn for<'a, 'b> FooTrait<'a, 'b, 7>>();
        assert_predicates_exact(preds, &[TypeId::of::<dyn for<'a, 'b> FooTrait<'a, 'b, 7>>()]);

        const TYPE_ID: TypeId = TypeId::of::<dyn for<'a, 'b> FooTrait<'a, 'b, 7>>();
        assert!(!pred(preds, TYPE_ID).trait_ty.is_auto);
        assert!(const { TYPE_ID.name() } == "FooTrait");
    }

    // dyn for<'a, 'b> ProjectorTrait<'a, 'b>
    {
        let preds = preds_of::<dyn for<'a, 'b> ProjectorTrait<'a, 'b>>();
        assert_predicates_exact(preds, &[TypeId::of::<dyn for<'a, 'b> ProjectorTrait<'a, 'b>>()]);

        const TYPE_ID: TypeId = TypeId::of::<dyn for<'a, 'b> ProjectorTrait<'a, 'b>>();
        assert!(!pred(preds, TYPE_ID).trait_ty.is_auto);
        assert!(const { TYPE_ID.name() } == "ProjectorTrait");
    }

    // dyn for<'a> FooTrait<'a, 'a, 7> + Send + Sync
    {
        let preds = preds_of::<dyn for<'a> FooTrait<'a, 'a, 7> + Send + Sync>();
        assert_predicates_exact(
            preds,
            &[
                TypeId::of::<dyn for<'a> FooTrait<'a, 'a, 7>>(),
                TypeId::of::<dyn Send>(),
                TypeId::of::<dyn Sync>(),
            ],
        );

        const TYPE_ID: TypeId = TypeId::of::<dyn for<'a> FooTrait<'a, 'a, 7>>();
        assert!(!pred(preds, TYPE_ID).trait_ty.is_auto);
        assert!(const { TYPE_ID.name() } == "FooTrait");

        let type_id: TypeId = TypeId::of::<dyn Send>();
        assert!(pred(preds, type_id).trait_ty.is_auto);

        let type_id: TypeId = TypeId::of::<dyn Sync>();
        assert!(pred(preds, type_id).trait_ty.is_auto);
    }
}

#[test]
fn test_impl_fn() {
    const fn type_id_of_val<T: 'static>(_: &T) -> TypeId {
        TypeId::of::<T>()
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse2")]
    fn targeted() {}

    const {
        assert!(type_id_of_val(&std::mem::transmute::<i32, u32>).fn_def_to_code().is_none());
        assert!(
            type_id_of_val(&std::mem::transmute::<i32, u32>)
                .fn_def_to_fn_ptr::<unsafe fn(i32) -> u32>()
                .is_none()
        );

        #[cfg(target_arch = "x86_64")]
        assert!(type_id_of_val(&targeted).fn_def_to_fn_ptr::<unsafe fn()>().is_some());
    }

    fn identity<T>(x: T) -> T {
        x
    }
    let (identity_ptr, identity_code) = const {
        let type_id_ident = type_id_of_val(&identity::<i32>);
        (
            type_id_ident.fn_def_to_fn_ptr::<fn(i32) -> i32>().unwrap(),
            type_id_ident.fn_def_to_code().unwrap(),
        )
    };
    let identity_code_ptr = unsafe { <fn(i32) -> i32>::from_ptr(identity_code) };
    assert!(identity_code_ptr(12) == 12);
    assert!(identity_ptr(12) == 12);

    struct A;
    impl A {
        fn a(_: i32, _: ()) -> i64 {
            0
        }
        fn b(self) -> Vec<()> {
            vec![]
        }
    }

    struct AA;

    impl A {
        unsafe fn c() {}
        extern "C" fn e() {}
        fn f(_: &'static str) -> &'static str {
            "meow"
        }
        fn g<'a, 'b>(_: &'a str, _: &'b str) -> &'a str {
            ""
        }
    }

    trait Foo {
        fn h() -> () {}
    }
    impl Foo for A {}

    const TYPE_ID_A: TypeId = TypeId::of::<A>();

    // Non-function TypeId returns None
    const {
        assert!(TypeId::of::<i32>().fn_def_to_fn_ptr::<fn()>().is_none());
        assert!(TypeId::of::<i32>().fn_def_to_code().is_none());
    }

    const {
        assert!(TYPE_ID_A.get_impl_fn_ty("a").unwrap() == type_id_of_val(&A::a));
        assert!(TYPE_ID_A.get_impl_fn_ty("b").unwrap() == type_id_of_val(&A::b));
        assert!(TYPE_ID_A.get_impl_fn_ty("c").unwrap() == type_id_of_val(&A::c));
        assert!(TYPE_ID_A.get_impl_fn_ty("e").unwrap() == type_id_of_val(&A::e));
        assert!(TYPE_ID_A.get_impl_fn_ty("f").unwrap() == type_id_of_val(&A::f));
        assert!(TYPE_ID_A.get_impl_fn_ty("g").unwrap() == type_id_of_val(&A::g));

        assert!(TYPE_ID_A.get_impl_fn_ty("z").is_none());
        assert!(TYPE_ID_A.get_impl_fn_ty("").is_none()); // Tests for #167373
        assert!(TYPE_ID_A.get_impl_fn_ty("let").is_none());
        assert!(TYPE_ID_A.get_impl_fn_ty("🦀").is_none());
    }

    let (a_code, a_ptr) = const {
        let a_ty = type_id_of_val(&A::a);
        assert!(a_ty.fn_def_to_fn_ptr::<fn(i32, ())>().is_none());
        assert!(a_ty.fn_def_to_fn_ptr::<extern "Rust" fn(i32, ()) -> i64>().is_some());
        assert!(a_ty.fn_def_to_fn_ptr::<extern "C" fn(i32, ()) -> i64>().is_none());
        assert!(a_ty.fn_def_to_fn_ptr::<unsafe fn(i32, ()) -> i64>().is_none());
        let a_code = a_ty.fn_def_to_code().unwrap();
        let a_ptr = a_ty.fn_def_to_fn_ptr::<fn(i32, ()) -> i64>().unwrap();
        (a_code, a_ptr)
    };
    let a_ptr_code = unsafe { <fn(i32, ()) -> i64>::from_ptr(a_code) };
    assert!(a_ptr_code(1, ()) == 0);
    assert!(a_ptr(1, ()) == 0);

    let (b_code, b_ptr) = const {
        let b_ty = type_id_of_val(&A::b);
        assert!(b_ty.fn_def_to_fn_ptr::<fn(AA) -> Vec<()>>().is_none());
        let b_code = b_ty.fn_def_to_code().unwrap();
        let b_ptr = b_ty.fn_def_to_fn_ptr::<fn(A) -> Vec<()>>().unwrap();
        (b_code, b_ptr)
    };
    let b_ptr_code = unsafe { <fn(A) -> Vec<()>>::from_ptr(b_code) };

    assert!(b_ptr_code(A) == vec![]);
    assert!(b_ptr(A) == vec![]);

    let (c_code, c_ptr) = const {
        let c_ty = type_id_of_val(&A::c);
        assert!(c_ty.fn_def_to_fn_ptr::<fn()>().is_none());
        let c_ptr = c_ty.fn_def_to_fn_ptr::<unsafe fn()>().unwrap();
        let c_code = c_ty.fn_def_to_code().unwrap();
        (c_code, c_ptr)
    };
    let c_ptr_code = unsafe { <unsafe fn()>::from_ptr(c_code) };
    unsafe { c_ptr_code() };
    unsafe { c_ptr() };

    let (e_code, e_ptr) = const {
        let e_ty = type_id_of_val(&A::e);
        assert!(e_ty.fn_def_to_fn_ptr::<extern "system" fn() -> ()>().is_none());
        let e_ptr = e_ty.fn_def_to_fn_ptr::<extern "C" fn()>().unwrap();
        let e_code = e_ty.fn_def_to_code().unwrap();

        (e_code, e_ptr)
    };
    let e_ptr_code = unsafe { <extern "C" fn()>::from_ptr(e_code) };
    e_ptr();
    e_ptr_code();

    // functions with early bound lifetimes in the signature aren't queryable
    const {
        let f_ty = type_id_of_val(&A::f);
        assert!(f_ty.fn_def_to_fn_ptr::<fn(&'static str) -> &'static str>().is_none());
        assert!(f_ty.fn_def_to_fn_ptr::<for<'a> fn(&'a str) -> &'a str>().is_none());
    }

    // expected ty and actual ty regions are correctly compared
    let (g_code, g_ptr) = const {
        let g_ty = type_id_of_val(&A::g);
        assert!(g_ty.fn_def_to_fn_ptr::<for<'a, 'b> fn(&'a str, &'b str) -> &'a str>().is_some());
        assert!(g_ty.fn_def_to_fn_ptr::<for<'b, 'a> fn(&'a str, &'b str) -> &'a str>().is_some());
        assert!(g_ty.fn_def_to_fn_ptr::<for<'b, 'c> fn(&'b str, &'c str) -> &'c str>().is_none());

        let g_ptr = g_ty.fn_def_to_fn_ptr::<for<'b> fn(&'b str, &'b str) -> &'b str>().unwrap();
        let g_code = g_ty.fn_def_to_code().unwrap();
        (g_code, g_ptr)
    };
    let g_ptr_code = unsafe { <for<'b> fn(&'b str, &'b str) -> &'b str>::from_ptr(g_code) };
    assert!(g_ptr_code("a", "b") == "");
    assert!(g_ptr("a", "b") == "");

    // trait functions and non-existent functions aren't queryable
    const {
        assert!(TYPE_ID_A.get_impl_fn_ty("h").is_none());
        assert!(TYPE_ID_A.get_impl_fn_ty("non-existent").is_none());
    }

    struct B<T: 'static> {
        b: T,
    }
    impl<T> B<T> {
        fn a(_: T) {}
        fn d<P>(_: P) {}
        fn e<'a>(_: &'a ()) {}

        const B: () = {
            TypeId::of::<Self>().get_impl_fn_ty("a").unwrap();
            TypeId::of::<Self>().get_impl_fn_ty("e").unwrap();
        };
    }
    trait Bar {}
    impl<T: Bar> B<T> {
        fn c() {}
    }

    impl<'a, T: 'static> B<T> {
        fn b(_: &'a ()) {}

        const C: () = {
            // impl's with lifetimes aren't queryable
            assert!(TypeId::of::<Self>().get_impl_fn_ty("b").is_none());
        };
    }

    const {
        let _ = B::<i32>::B;
        let _ = B::<i32>::C;

        let type_id = TypeId::of::<B<i32>>();

        // check if generics are applied
        assert!(type_id.get_impl_fn_ty("a").unwrap() == type_id_of_val(&B::<i32>::a));

        // generic fn items should be None
        assert!(type_id.get_impl_fn_ty("d").is_none());

        // check if paramenv is checked
        assert!(type_id.get_impl_fn_ty("c").is_none());
    }
}

#[test]
fn test_impl_const() {
    struct A;
    impl A {
        const ONE: i32 = 1;
        const TWO: &'static i32 = &Self::ONE;
        const THREE: i32 = Self::ONE;
        const STR: &'static str = "hello";
    }

    trait Bar {
        const FOUR: i32 = 4;
    }
    impl Bar for A {}

    const {
        let type_id = TypeId::of::<A>();

        let (ty, ptr) = type_id.get_impl_const("ONE").unwrap();
        assert!(ty == TypeId::of::<i32>());
        assert!(unsafe { *(ptr as *const i32) } == 1);

        let (ty, ptr) = type_id.get_impl_const("TWO").unwrap();
        assert!(ty == TypeId::of::<&'static i32>());
        assert!(unsafe { **(ptr as *const &'static i32) } == 1);

        let (ty, ptr) = type_id.get_impl_const("THREE").unwrap();
        assert!(ty == TypeId::of::<i32>());
        assert!(unsafe { *(ptr as *const i32) } == 1);

        let (ty, ptr) = type_id.get_impl_const("STR").unwrap();
        assert!(ty == TypeId::of::<&'static str>());
        assert!(unsafe { *(ptr as *const &'static str) } == "hello");

        assert!(type_id.get_impl_const("FOUR").is_none());
        assert!(type_id.get_impl_const("").is_none());
        assert!(type_id.get_impl_const("DOES_NOT_EXIST").is_none());
    }

    struct B<T: 'static> {
        _b: T,
    }
    impl<Z: 'static> B<Z> {
        const SIZE: usize = size_of::<Z>();

        const CHECK_GENERIC: () = {
            let (ty, ptr) = TypeId::of::<Self>().get_impl_const("SIZE").unwrap();
            assert!(ty == TypeId::of::<usize>());
            assert!(unsafe { *(ptr as *const usize) } == size_of::<Z>());
        };
    }
    impl B<i32> {
        const SPECIALIZED: i32 = 99;

        const CHECK_SPECIALIZED: () = {
            let (ty, ptr) = TypeId::of::<Self>().get_impl_const("SPECIALIZED").unwrap();
            assert!(ty == TypeId::of::<i32>());
            assert!(unsafe { *(ptr as *const i32) } == 99);
        };
    }

    const {
        let _ = B::<i32>::CHECK_SPECIALIZED;
        let _ = B::<i8>::CHECK_GENERIC;

        let type_id = TypeId::of::<B<i32>>();
        let (ty, ptr) = type_id.get_impl_const("SIZE").unwrap();
        assert!(ty == TypeId::of::<usize>());
        assert!(unsafe { *(ptr as *const usize) } == size_of::<i32>());

        let (ty, ptr) = type_id.get_impl_const("SPECIALIZED").unwrap();
        assert!(ty == TypeId::of::<i32>());
        assert!(unsafe { *(ptr as *const i32) } == 99);

        assert!(TypeId::of::<B<u8>>().get_impl_const("SPECIALIZED").is_none());
    }
}
