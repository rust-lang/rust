use rustc_data_structures::fx::FxHashSet;
use rustc_hir::def_id::{CrateNum, LOCAL_CRATE};
use rustc_middle::diagnostics::DuplicateEiiImpls;
use rustc_middle::middle::dependency_format::Linkage;
use rustc_session::Session;
use rustc_span::Symbol;

use crate::CrateInfo;

fn eii_impl_crate_name(crate_info: &CrateInfo, cnum: CrateNum) -> Symbol {
    if cnum == LOCAL_CRATE {
        crate_info.local_crate_name
    } else {
        crate_info.crate_name[&cnum]
    }
}

pub(super) fn check_externally_implementable_item_linkage(
    sess: &Session,
    crate_info: &CrateInfo,
) {
    if crate_info.eii_linkage.is_empty() {
        return;
    }

    // A crate can request multiple linked outputs with overlapping dependency
    // formats, so report each underlying conflict once.
    let mut emitted = FxHashSet::default();

    // This needs the dependency formats selected for the final artifact. The
    // earlier EII pass still handles missing impls and duplicate explicit impls.
    for dependency_formats in crate_info.dependency_formats.values() {
        for (eii_index, eii) in crate_info.eii_linkage.iter().enumerate() {
            let Some(explicit_impl) = eii.impls.first() else {
                continue;
            };

            // If the explicit impl is already coming from a dylib, that dylib
            // has already resolved the default-vs-explicit choice.
            if matches!(
                dependency_formats.get(explicit_impl.impl_crate),
                Some(Linkage::Dynamic | Linkage::IncludedFromDylib)
            ) {
                continue;
            }

            let Some(default_impl) = &eii.default_impl else {
                continue;
            };

            if !matches!(
                dependency_formats.get(default_impl.impl_crate),
                Some(Linkage::Dynamic | Linkage::IncludedFromDylib)
            ) {
                continue;
            }

            if !emitted.insert(eii_index) {
                continue;
            }

            sess.dcx().emit_err(DuplicateEiiImpls {
                name: eii.name,
                first_span: explicit_impl.span,
                first_crate: eii_impl_crate_name(crate_info, explicit_impl.impl_crate),
                second_span: default_impl.span,
                second_crate: eii_impl_crate_name(crate_info, default_impl.impl_crate),
                help: (),
                additional_crates: None,
                num_additional_crates: 0,
                additional_crate_names: String::new(),
            });
        }
    }
}