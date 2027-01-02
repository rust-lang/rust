use std::hash::Hash;
use std::path::{Path, PathBuf};

use rustc_data_structures::stable_hash::StableHasher;
use rustc_fs_util::try_canonicalize;
use rustc_hashes::Hash128;
use rustc_session::config::OutputFilenames;
use rustc_session::output::OutputType;

use crate::{CompiledModules, CrateInfo};

/// Returns the metadata and symbols object paths for a native link.
pub(super) fn object_paths(
    outputs: &OutputFilenames,
    out_filename: &Path,
    compiled_modules: &CompiledModules,
    crate_info: &CrateInfo,
) -> (PathBuf, PathBuf) {
    // Different outputs can share a stem. Distinguish them by their complete
    // filenames and, for a shared temps directory, an emitted module name.
    let module = compiled_modules
        .modules
        .iter()
        .filter(|m| m.object.is_some() || m.global_asm_object.is_some())
        .map(|m| m.name.as_str())
        .min();
    let mut hasher = StableHasher::new();
    out_filename.file_name().hash(&mut hasher);
    module.hash(&mut hasher);
    if module.is_none() {
        // Without an emitted module (e.g. -Zno-codegen), distinguish
        // outputs relative to the directory containing the linker inputs.
        // Resolve symlinks because different paths can share that directory.
        let parent = out_filename.parent().unwrap_or(Path::new("."));
        let parent = try_canonicalize(parent.join(".")).unwrap_or_else(|_| parent.to_owned());
        let relative = try_canonicalize(outputs.temps_directory().join("."))
            .ok()
            .and_then(|base| pathdiff::diff_paths(&parent, base));
        relative.as_deref().unwrap_or(&parent).hash(&mut hasher);
    }
    crate_info.local_crate_name.as_str().hash(&mut hasher);
    let key = hasher.finish::<Hash128>().as_u128();
    let object = |kind: &str| {
        outputs.temp_path_for_cgu(OutputType::Object, &format!("rustc_link_{kind}.{key:032x}"))
    };
    (object("metadata"), object("symbols"))
}
