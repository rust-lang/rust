//@ compile-flags: -C debuginfo=2 -C opt-level=0
#![crate_type = "lib"]
#![feature(btf_tags)]

use std::ffi::c_void;

#[btf_decl_tag("g_tag")]
#[btf_type_tag("g_ptr")]
#[no_mangle]
pub static mut G: *mut u32 = core::ptr::null_mut();

#[btf_decl_tag("s_tag")]
pub struct S {
    #[btf_decl_tag("f_tag")]
    pub a: u32,
    #[btf_type_tag("user")]
    #[btf_type_tag("rcu")]
    pub p: *const u64,
    pub plain: *const u64,
    // Only the outermost pointer is tagged.
    #[btf_type_tag("outer")]
    pub pp: *mut *mut u32,
}

#[btf_decl_tag("u_tag")]
pub union U {
    #[btf_decl_tag("uf_tag")]
    pub x: u32,
    pub y: f32,
}

#[btf_decl_tag("fn_tag")]
#[no_mangle]
pub fn func(
    #[btf_decl_tag("arg_tag")]
    #[btf_type_tag("user")]
    buf: *mut u8,
    s: &S,
    u: U,
) -> u32 {
    unsafe { *buf as u32 + s.a + u.x }
}

#[no_mangle]
pub fn untagged(buf: *mut u8) -> u8 {
    unsafe { *buf }
}

// A `#[btf_type_tag]` on a function applies to its return type.
#[btf_decl_tag("ret_fn_tag")]
#[btf_type_tag("arena")]
#[no_mangle]
pub fn ret_tagged(p: *mut u32) -> *mut u32 {
    p
}

// A tagged `*mut c_void` is still C's `void *`, i.e. a pointer without a base type.
#[no_mangle]
pub fn void_param(#[btf_type_tag("v")] p: *mut c_void) -> *mut c_void {
    p
}

unsafe extern "C" {
    #[btf_decl_tag("kfunc_tag")]
    #[btf_type_tag("kf_ret")]
    fn kfunc(
        #[btf_decl_tag("arg:nullable")]
        #[btf_type_tag("kf_user")]
        p: *mut u32,
        n: u32,
    ) -> *mut u64;

    // Only parameter types are tagged, so no parameter variables are needed.
    fn kfunc_type_tag_only(#[btf_type_tag("kf_user")] p: *mut u32);

    #[btf_decl_tag("ksym_tag")]
    #[btf_type_tag("percpu")]
    static ksym: *mut u32;
}

#[no_mangle]
pub fn use_foreign(p: *mut u32) -> *mut u64 {
    unsafe {
        kfunc_type_tag_only(p);
        kfunc(ksym, 1)
    }
}

impl S {
    #[btf_type_tag("rcu")]
    pub fn method_ret_tagged(&self) -> *const u64 {
        self.p
    }
}

// CHECK-DAG: !DIGlobalVariable(name: "G",{{.*}} type: ![[G_TY:[0-9]+]],{{.*}} annotations: ![[G_ANN:[0-9]+]])
// CHECK-DAG: ![[G_ANN]] = !{![[G_TAG:[0-9]+]]}
// CHECK-DAG: ![[G_TAG]] = !{!"btf_decl_tag", !"g_tag"}
// CHECK-DAG: ![[G_TY]] = !DIDerivedType(tag: DW_TAG_pointer_type, name: "*mut u32",{{.*}} annotations: ![[G_PTR_ANN:[0-9]+]])
// CHECK-DAG: ![[G_PTR_ANN]] = !{![[G_PTR_TAG:[0-9]+]]}
// CHECK-DAG: ![[G_PTR_TAG]] = !{!"btf_type_tag", !"g_ptr"}

// CHECK-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "S",{{.*}} annotations: ![[S_ANN:[0-9]+]])
// CHECK-DAG: ![[S_ANN]] = !{![[S_TAG:[0-9]+]]}
// CHECK-DAG: ![[S_TAG]] = !{!"btf_decl_tag", !"s_tag"}
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "a",{{.*}} annotations: ![[A_ANN:[0-9]+]])
// CHECK-DAG: ![[A_ANN]] = !{![[A_TAG:[0-9]+]]}
// CHECK-DAG: ![[A_TAG]] = !{!"btf_decl_tag", !"f_tag"}
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "p",{{.*}} baseType: ![[P_TY:[0-9]+]],
// CHECK-DAG: ![[P_TY]] = !DIDerivedType(tag: DW_TAG_pointer_type, name: "*const u64",{{.*}} annotations: ![[P_ANN:[0-9]+]])
// CHECK-DAG: ![[P_ANN]] = !{![[USER:[0-9]+]], ![[RCU:[0-9]+]]}
// CHECK-DAG: ![[USER]] = !{!"btf_type_tag", !"user"}
// CHECK-DAG: ![[RCU]] = !{!"btf_type_tag", !"rcu"}
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "plain",{{.*}} baseType: ![[PLAIN_TY:[0-9]+]],
// CHECK-DAG: ![[PLAIN_TY]] = !DIDerivedType(tag: DW_TAG_pointer_type, name: "*const u64",{{.*}} align: {{[0-9]+}}{{(, dwarfAddressSpace: 0)?}})

// CHECK-DAG: !DICompositeType(tag: DW_TAG_union_type, name: "U",{{.*}} annotations: ![[U_ANN:[0-9]+]])
// CHECK-DAG: ![[U_ANN]] = !{![[U_TAG:[0-9]+]]}
// CHECK-DAG: ![[U_TAG]] = !{!"btf_decl_tag", !"u_tag"}
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "x",{{.*}} annotations: ![[X_ANN:[0-9]+]])
// CHECK-DAG: ![[X_ANN]] = !{![[X_TAG:[0-9]+]]}
// CHECK-DAG: ![[X_TAG]] = !{!"btf_decl_tag", !"uf_tag"}

// CHECK-DAG: distinct !DISubprogram(name: "func",{{.*}} type: ![[FUNC_TY:[0-9]+]],{{.*}} annotations: ![[FN_ANN:[0-9]+]])
// CHECK-DAG: ![[FN_ANN]] = !{![[FN_TAG:[0-9]+]]}
// CHECK-DAG: ![[FN_TAG]] = !{!"btf_decl_tag", !"fn_tag"}
// CHECK-DAG: ![[FUNC_TY]] = !DISubroutineType(types: ![[FUNC_TYS:[0-9]+]])
// CHECK-DAG: ![[FUNC_TYS]] = !{!{{[0-9]+}}, ![[BUF_TY:[0-9]+]], !{{[0-9]+}}, !{{[0-9]+}}}
// CHECK-DAG: ![[BUF_TY]] = !DIDerivedType(tag: DW_TAG_pointer_type, name: "*mut u8",{{.*}} annotations: ![[BUF_TY_ANN:[0-9]+]])
// CHECK-DAG: ![[BUF_TY_ANN]] = !{![[USER]]}
// CHECK-DAG: !DILocalVariable(name: "buf", arg: 1,{{.*}} type: ![[BUF_TY]],{{.*}} annotations: ![[ARG_ANN:[0-9]+]])
// CHECK-DAG: ![[ARG_ANN]] = !{![[ARG_TAG:[0-9]+]]}
// CHECK-DAG: ![[ARG_TAG]] = !{!"btf_decl_tag", !"arg_tag"}

// CHECK-DAG: distinct !DISubprogram(name: "ret_tagged",{{.*}} type: ![[RET_FUNC_TY:[0-9]+]],{{.*}} annotations: ![[RET_FN_ANN:[0-9]+]])
// CHECK-DAG: ![[RET_FN_ANN]] = !{![[RET_FN_TAG:[0-9]+]]}
// CHECK-DAG: ![[RET_FN_TAG]] = !{!"btf_decl_tag", !"ret_fn_tag"}
// CHECK-DAG: ![[RET_FUNC_TY]] = !DISubroutineType(types: ![[RET_FUNC_TYS:[0-9]+]])
// CHECK-DAG: ![[RET_FUNC_TYS]] = !{![[RET_TY:[0-9]+]], ![[RET_ARG_TY:[0-9]+]]}
// CHECK-DAG: ![[RET_TY]] = !DIDerivedType(tag: DW_TAG_pointer_type, name: "*mut u32",{{.*}} annotations: ![[RET_TY_ANN:[0-9]+]])
// CHECK-DAG: ![[RET_TY_ANN]] = !{![[ARENA:[0-9]+]]}
// CHECK-DAG: ![[ARENA]] = !{!"btf_type_tag", !"arena"}
// CHECK-DAG: ![[RET_ARG_TY]] = !DIDerivedType(tag: DW_TAG_pointer_type, name: "*mut u32",{{.*}} align: {{[0-9]+}}{{(, dwarfAddressSpace: 0)?}})

// Only the outermost pointer of `S::pp` is tagged: its pointee is the plain `*mut u32`, which
// `RET_ARG_TY` already matched.
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "pp",{{.*}} baseType: ![[PP_TY:[0-9]+]],
// CHECK-DAG: ![[PP_TY]] = !DIDerivedType(tag: DW_TAG_pointer_type, name: "*mut *mut u32", baseType: ![[RET_ARG_TY]],{{.*}} annotations: ![[PP_ANN:[0-9]+]])
// CHECK-DAG: ![[PP_ANN]] = !{![[OUTER:[0-9]+]]}
// CHECK-DAG: ![[OUTER]] = !{!"btf_type_tag", !"outer"}

// CHECK-DAG: distinct !DISubprogram(name: "method_ret_tagged",{{.*}} type: ![[METHOD_TY:[0-9]+]],
// CHECK-DAG: ![[METHOD_TY]] = !DISubroutineType(types: ![[METHOD_TYS:[0-9]+]])
// CHECK-DAG: ![[METHOD_TYS]] = !{![[METHOD_RET_TY:[0-9]+]], !{{[0-9]+}}}
// CHECK-DAG: ![[METHOD_RET_TY]] = !DIDerivedType(tag: DW_TAG_pointer_type, name: "*const u64",{{.*}} annotations: ![[METHOD_RET_ANN:[0-9]+]])
// CHECK-DAG: ![[METHOD_RET_ANN]] = !{![[RCU]]}

// Tags belong to the declaration, so they must not leak into other uses of the same type.
// CHECK-DAG: distinct !DISubprogram(name: "untagged",{{.*}} type: ![[UNTAGGED_TY:[0-9]+]],{{.*}} retainedNodes:
// CHECK-DAG: ![[UNTAGGED_TY]] = !DISubroutineType(types: ![[UNTAGGED_TYS:[0-9]+]])
// CHECK-DAG: ![[UNTAGGED_TYS]] = !{!{{[0-9]+}}, ![[PLAIN_BUF_TY:[0-9]+]]}
// CHECK-DAG: ![[PLAIN_BUF_TY]] = !DIDerivedType(tag: DW_TAG_pointer_type, name: "*mut u8",{{.*}} align: {{[0-9]+}}{{(, dwarfAddressSpace: 0)?}})

// CHECK-DAG: distinct !DISubprogram(name: "void_param",{{.*}} type: ![[VOID_FN_TY:[0-9]+]],
// CHECK-DAG: ![[VOID_FN_TY]] = !DISubroutineType(types: ![[VOID_FN_TYS:[0-9]+]])
// CHECK-DAG: ![[VOID_FN_TYS]] = !{![[VOID_PTR:[0-9]+]], ![[VOID_PTR_V:[0-9]+]]}
// CHECK-DAG: ![[VOID_PTR]] = !DIDerivedType(tag: DW_TAG_pointer_type, name: "*mut core::ffi::c_void", baseType: null,{{.*}} align: {{[0-9]+}}{{(, dwarfAddressSpace: 0)?}})
// CHECK-DAG: ![[VOID_PTR_V]] = !DIDerivedType(tag: DW_TAG_pointer_type, name: "*mut core::ffi::c_void", baseType: null,{{.*}} annotations: ![[V_ANN:[0-9]+]])
// CHECK-DAG: ![[V_ANN]] = !{![[V_TAG:[0-9]+]]}
// CHECK-DAG: ![[V_TAG]] = !{!"btf_type_tag", !"v"}

// Foreign items: the tags go on the declarations.
// CHECK-DAG: !DISubprogram(name: "kfunc",{{.*}} type: ![[KFUNC_TY:[0-9]+]],{{.*}} spFlags: 0, templateParams: !{{[0-9]+}}, retainedNodes: ![[KFUNC_NODES:[0-9]+]], annotations: ![[KFUNC_ANN:[0-9]+]])
// CHECK-DAG: ![[KFUNC_ANN]] = !{![[KFUNC_TAG:[0-9]+]]}
// CHECK-DAG: ![[KFUNC_TAG]] = !{!"btf_decl_tag", !"kfunc_tag"}
// CHECK-DAG: ![[KFUNC_TY]] = !DISubroutineType(types: ![[KFUNC_TYS:[0-9]+]])
// CHECK-DAG: ![[KFUNC_TYS]] = !{![[KF_RET_TY:[0-9]+]], ![[KF_P_TY:[0-9]+]], ![[KF_U32:[0-9]+]]}
// CHECK-DAG: ![[KF_RET_TY]] = !DIDerivedType(tag: DW_TAG_pointer_type, name: "*mut u64",{{.*}} annotations: ![[KF_RET_ANN:[0-9]+]])
// CHECK-DAG: ![[KF_RET_ANN]] = !{![[KF_RET_TAG:[0-9]+]]}
// CHECK-DAG: ![[KF_RET_TAG]] = !{!"btf_type_tag", !"kf_ret"}
// CHECK-DAG: ![[KF_P_TY]] = !DIDerivedType(tag: DW_TAG_pointer_type, name: "*mut u32",{{.*}} annotations: ![[KF_USER_ANN:[0-9]+]])
// CHECK-DAG: ![[KF_USER_ANN]] = !{![[KF_USER:[0-9]+]]}
// CHECK-DAG: ![[KF_USER]] = !{!"btf_type_tag", !"kf_user"}
// CHECK-DAG: ![[KFUNC_NODES]] = !{![[KF_P_VAR:[0-9]+]], ![[KF_N_VAR:[0-9]+]]}
// CHECK-DAG: ![[KF_P_VAR]] = !DILocalVariable(name: "p", arg: 1,{{.*}} type: ![[KF_P_TY]],{{.*}} annotations: ![[KF_P_ANN:[0-9]+]])
// CHECK-DAG: ![[KF_P_ANN]] = !{![[KF_P_TAG:[0-9]+]]}
// CHECK-DAG: ![[KF_P_TAG]] = !{!"btf_decl_tag", !"arg:nullable"}
// CHECK-DAG: ![[KF_N_VAR]] = !DILocalVariable(name: "n", arg: 2,{{.*}} type: ![[KF_U32]])

// CHECK-DAG: !DISubprogram(name: "kfunc_type_tag_only",{{.*}} type: ![[KTT_TY:[0-9]+]],{{.*}} spFlags: 0, templateParams: !{{[0-9]+}})
// CHECK-DAG: ![[KTT_TY]] = !DISubroutineType(types: ![[KTT_TYS:[0-9]+]])
// The tagged pointer is the same (uniqued) node as `kfunc`'s first parameter type.
// CHECK-DAG: ![[KTT_TYS]] = !{null, ![[KF_P_TY]]}

// CHECK-DAG: !DIGlobalVariable(name: "ksym",{{.*}} type: ![[KSYM_TY:[0-9]+]], isLocal: false, isDefinition: false,{{.*}} annotations: ![[KSYM_ANN:[0-9]+]])
// CHECK-DAG: ![[KSYM_ANN]] = !{![[KSYM_TAG:[0-9]+]]}
// CHECK-DAG: ![[KSYM_TAG]] = !{!"btf_decl_tag", !"ksym_tag"}
// CHECK-DAG: ![[KSYM_TY]] = !DIDerivedType(tag: DW_TAG_pointer_type, name: "*mut u32",{{.*}} annotations: ![[KSYM_PTR_ANN:[0-9]+]])
// CHECK-DAG: ![[KSYM_PTR_ANN]] = !{![[PERCPU:[0-9]+]]}
// CHECK-DAG: ![[PERCPU]] = !{!"btf_type_tag", !"percpu"}
