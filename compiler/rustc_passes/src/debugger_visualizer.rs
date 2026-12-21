//! Detecting usage of the `#[debugger_visualizer]` attribute.

use rustc_attr_ir::{Attribute, DebugVisualizer, find_attr};
use rustc_hir::def_id::CRATE_DEF_ID;
use rustc_middle::middle::debugger_visualizer::DebuggerVisualizerFile;
use rustc_middle::query::{LocalCrate, Providers};
use rustc_middle::ty::TyCtxt;

use crate::diagnostics::DebugVisualizerUnreadable;

fn collect(tcx: TyCtxt<'_>, attrs: &[Attribute], visualizers: &mut Vec<DebuggerVisualizerFile>) {
    let Some(found) = find_attr!(attrs, DebuggerVisualizer(v) => v) else {
        return;
    };
    for DebugVisualizer { span, visualizer_type, path } in found {
        let file = match tcx.sess.resolve_path(path.as_str(), *span) {
            Ok(file) => file,
            Err(err) => {
                err.emit();
                return;
            }
        };

        match tcx.sess.source_map().load_binary_file(&file) {
            Ok((source, _)) => {
                visualizers.push(DebuggerVisualizerFile::new(source, *visualizer_type, file));
            }
            Err(error) => {
                tcx.sess.dcx().emit_err(DebugVisualizerUnreadable {
                    span: *span,
                    file: &file,
                    error,
                });
            }
        }
    }
}

/// The attribute is only allowed on modules, so only their attributes are looked at, instead of
/// walking the whole crate.
fn debugger_visualizers(tcx: TyCtxt<'_>, _: LocalCrate) -> Vec<DebuggerVisualizerFile> {
    let mut visualizers = Vec::new();
    collect(tcx, tcx.hir_krate_attrs(), &mut visualizers);
    for module in tcx.hir_crate_items(()).submodules() {
        let module = module.to_local_def_id();
        if module != CRATE_DEF_ID {
            collect(tcx, tcx.hir_attrs(tcx.local_def_id_to_hir_id(module)), &mut visualizers);
        }
    }

    // We are collecting visualizers in source order, which is deterministic,
    // so we don't need to do any explicit sorting in order to get a
    // deterministic query result
    visualizers
}

pub(crate) fn provide(providers: &mut Providers) {
    providers.debugger_visualizers = debugger_visualizers;
}
