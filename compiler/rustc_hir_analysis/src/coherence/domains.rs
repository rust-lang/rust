//! Check impls shared across crates with `-Zcoherence-mode`.

use rustc_data_structures::fx::{FxIndexMap, FxIndexSet};
use rustc_hir::def_id::{CrateNum, LOCAL_CRATE};
use rustc_middle::traits::specialization_graph::OverlapMode;
use rustc_middle::ty::TyCtxt;
use rustc_structures::CrateType;
use rustc_trait_selection::traits::specialize::{self, ImplRole};

pub(crate) fn check(tcx: TyCtxt<'_>) {
    // An rlib can be used in different programs. Check the graph at the executable.
    if tcx.crate_types() == [CrateType::Rlib] {
        return;
    }

    let crates = tcx.crates(());
    let mut domains = FxIndexMap::<_, Vec<_>>::default();
    for cnum in std::iter::once(LOCAL_CRATE).chain(crates.iter().copied()) {
        if let Some(domain) = tcx.coherence_domain(cnum) {
            domains.entry(domain).or_default().push(cnum);
        }
    }
    if domains.is_empty() {
        return;
    }
    if tcx.crate_types().iter().any(|ty| !matches!(ty, CrateType::Rlib | CrateType::Executable)) {
        tcx.dcx()
            .struct_err("coherence domains currently support only `rlib` and executable outputs")
            .with_note("native libraries can be combined without a shared Rust coherence check")
            .emit_err();
        return;
    }

    // When there are multiple crates within a coherence domain, ordinary
    // coherence checking only provides a *partial* check. When compiling the
    // executable, we need to check that coherence holds.
    //
    // To do this, we redo coherence again, treating each coherence domain as if
    // it was a crate.
    for (domain, members) in domains {
        // If the domain is only one crate, then ordinary coherence covered everything
        if members.len() == 1 {
            continue;
        }

        let mut impl_role = FxIndexMap::default();
        for &cnum in crates {
            let deps = tcx.crate_dependencies(cnum);

            // Did the crate depend on any member of this domain
            let seen = members.iter().find(|c| deps.contains(c));
            // Did the crate *not* depend on any member of this domain
            let missing = members.iter().find(|c| !deps.contains(c));
            // Is the crate part of the domain itself
            let in_domain = tcx.coherence_domain(cnum) == Some(domain);
            match (seen, missing) {
                // The crate did not depend on the domain
                (None, _) => {
                    impl_role.insert(cnum, ImplRole::Record);
                }
                // If this crate saw all the members of the domain, then
                // ordinary coherence would be sufficient to catch any overlap
                (Some(_), None) => {
                    impl_role.insert(cnum, ImplRole::Skip);
                }
                // If this crate is in the domain but didn't see the remaining
                // members of the domain, then we need to check coherence
                // against the rest of the domain
                (Some(_), Some(_)) if in_domain => {
                    impl_role.insert(cnum, ImplRole::Check);
                }
                (Some(&seen), Some(&missing)) => {
                    tcx.dcx()
                        .struct_err(format!(
                            "crate `{}` was compiled with only part of coherence domain `{domain}`",
                            tcx.crate_name(cnum),
                        ))
                        .with_note(format!(
                            "it depends on `{}` but was compiled without `{}`",
                            tcx.crate_name(seen),
                            tcx.crate_name(missing),
                        ))
                        .emit_err();
                    return;
                }
            }
        }

        check_trait_impls(tcx, &impl_role);
    }
}

/// Check for overlapping trait impls for deferred coherence
fn check_trait_impls(tcx: TyCtxt<'_>, impl_role: &FxIndexMap<CrateNum, ImplRole>) {
    let mut traits = FxIndexSet::default();
    for (&cnum, _) in impl_role.iter().filter(|(_, role)| matches!(role, ImplRole::Check)) {
        for &id in tcx.trait_impls_in_crate(cnum) {
            traits.insert(tcx.impl_trait_id(id));
        }
    }

    for trait_id in traits {
        let _ = specialize::build_specialization_graph(
            tcx,
            trait_id,
            OverlapMode::Stable,
            |impl_def_id| impl_role.get(&impl_def_id.krate).copied().unwrap_or(ImplRole::Skip),
        );
    }
}
