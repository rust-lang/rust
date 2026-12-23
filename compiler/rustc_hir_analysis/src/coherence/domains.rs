//! Check impls shared across crates with `-Zcoherence-mode`.

use rustc_data_structures::fx::FxIndexMap;
use rustc_hir::def_id::LOCAL_CRATE;
use rustc_middle::ty::TyCtxt;
use rustc_structures::CrateType;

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

    // A crate outside a domain that sees one member must see them all.
    for (domain, members) in domains {
        if members.len() == 1 {
            continue;
        }
        for &cnum in crates {
            if tcx.coherence_domain(cnum) == Some(domain) {
                continue;
            }
            let deps = tcx.crate_dependencies(cnum);
            let Some(&seen) = members.iter().find(|c| deps.contains(c)) else { continue };
            let Some(&missing) = members.iter().find(|c| !deps.contains(c)) else { continue };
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
