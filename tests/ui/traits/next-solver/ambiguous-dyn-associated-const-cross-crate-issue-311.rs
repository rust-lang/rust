//@ aux-build: dyn-assoc-const-aux-issue-311.rs
//@ revisions: metadata codegen
//@ compile-flags: -Znext-solver
//@[metadata] check-pass
//@[codegen] build-fail
//@ forbid-output: internal compiler error

// Checking metadata does not require evaluating this constant.
// Codegen does, and must report the ambiguity without an ICE.
extern crate dyn_assoc_const_aux_issue_311 as aux;

fn main() {
    println!("{}", aux::Adapter::<aux::Conflicting>::SIZE);
}

//[codegen]~? ERROR unable to normalize

//@ normalize-stderr: "\n\n$" -> "\n"
