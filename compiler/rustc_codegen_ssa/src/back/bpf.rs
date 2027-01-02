use std::fs;
use std::path::Path;

use object::read::archive::ArchiveFile;
use rustc_data_structures::fx::FxIndexSet;
use rustc_session::Session;
use rustc_structures::{CrateType, NativeLibKind};
use rustc_target::spec::LinkerFlavor;

use super::link::{
    are_upstream_rust_objects_already_included, each_linked_rlib, find_native_static_library,
    ignored_for_lto, relevant_lib,
};
use super::metadata::search_for_section;
use super::rmeta_link;
use crate::traits::CodegenBackend;
use crate::{CompiledModules, CrateInfo, diagnostics};

const BITCODE_MAGIC: &[u8] = b"BC\xC0\xDE";
const ARCHIVE_MAGIC: &[u8] = b"!<arch>\n";

/// rustc links BPF itself unless `-C linker` or `-C linker-flavor` is given, or the codegen
/// backend can't. Linker arguments were written for `bpf-linker` (e.g. `--btf`), and rustc only
/// links bitcode, of crates and static libraries, so linker arguments and other native libraries
/// also select `bpf-linker`.
pub(crate) fn links_in_rustc(sess: &Session, crate_info: &CrateInfo) -> bool {
    let target_link_args = [
        &sess.target.pre_link_args,
        &sess.target.late_link_args,
        &sess.target.late_link_args_dynamic,
        &sess.target.late_link_args_static,
        &sess.target.post_link_args,
    ]
    .into_iter()
    .any(|args| args.get(&LinkerFlavor::Bpf).is_some_and(|args| !args.is_empty()));
    let native_libs =
        crate_info.used_libraries.iter().chain(crate_info.native_libraries.values().flatten()).any(
            |lib| relevant_lib(sess, lib) && !matches!(lib.kind, NativeLibKind::Static { .. }),
        );
    sess.target.linker_flavor == LinkerFlavor::Bpf
        && sess.bpf_link_supported
        && sess.opts.cg.linker.is_none()
        && sess.opts.cg.linker_flavor.is_none()
        && sess.opts.cg.link_args.is_empty()
        && sess.opts.unstable_opts.pre_link_args.is_empty()
        && !target_link_args
        && !native_libs
}

pub(crate) fn link(
    sess: &Session,
    codegen_backend: &dyn CodegenBackend,
    crate_type: CrateType,
    out: &Path,
    compiled_modules: &CompiledModules,
    crate_info: &CrateInfo,
) {
    let read = |path: &Path| {
        fs::read(path).unwrap_or_else(|error| {
            sess.dcx().emit_fatal(diagnostics::BpfReadInput { path, error: error.to_string() })
        })
    };
    let mut inputs = Vec::new();
    let objects = compiled_modules.modules.iter().chain(&compiled_modules.allocator_module);
    for path in objects.filter_map(|module| module.object.as_deref()) {
        inputs.push((path.display().to_string(), read(path)));
    }
    let native_libs = sess.opts.unstable_opts.link_native_libraries;
    let mut upstream_libs = Vec::new();
    let res = each_linked_rlib(crate_info, Some(crate_type), &mut |cnum, rlib| {
        let data = read(rlib);
        let libs = &crate_info.native_libraries[&cnum];
        let link = rmeta_link::read_from_data(&data, rlib, sess.target.is_like_aix);
        // With LTO, the crate's Rust code is already in the local module, but the static
        // libraries bundled into its rlib are not.
        let merged = are_upstream_rust_objects_already_included(sess)
            && !ignored_for_lto(sess, crate_info, cnum);
        let rust_object = |member: &str| {
            link.as_ref().is_none_or(|link| link.rust_object_files.iter().any(|f| f == member))
        };
        // Static libraries bundled as archives, which are linked if their `cfg` holds.
        let packed: Vec<&str> = match &link {
            Some(link) if native_libs => libs
                .iter()
                .zip(&link.native_lib_filenames)
                .filter(|(lib, _)| relevant_lib(sess, lib))
                .filter_map(|(_, filename)| filename.as_deref())
                .collect(),
            _ => Vec::new(),
        };
        let keep = |member: &str| !(merged && rust_object(member));
        add_archive(sess, &mut inputs, rlib, &data, &keep, &|member| packed.contains(&member));
        upstream_libs.extend(libs);
    });
    if let Err(e) = res {
        sess.dcx().emit_fatal(e);
    }

    // Static libraries that are linked by name: those of the local crate, and those that
    // upstream crates don't bundle.
    if native_libs {
        let local = crate_info.used_libraries.iter().map(|lib| (lib, false));
        let upstream = upstream_libs.into_iter().map(|lib| (lib, true));
        let mut paths = FxIndexSet::default();
        for (lib, upstream) in local.chain(upstream) {
            if let NativeLibKind::Static { bundle, .. } = lib.kind
                && (!upstream || bundle == Some(false))
                && relevant_lib(sess, lib)
            {
                paths.insert(find_native_static_library(lib.name.as_str(), lib.verbatim, sess));
            }
        }
        for path in paths {
            let data = read(&path);
            add_archive(sess, &mut inputs, &path, &data, &|_| true, &|_| false);
        }
    }

    // Don't leave a partial object behind if code generation fails.
    let remove_output = rustc_data_structures::defer(|| {
        let _ = fs::remove_file(out);
    });
    let exports = &crate_info.exported_symbols[&crate_type];
    codegen_backend.link_bpf_bitcode(sess, &inputs, exports, out);
    remove_output.disable();
}

/// Adds the bitcode members of the archive `data` that `keep` accepts, and those of the
/// archives in it that `nested` accepts.
fn add_archive(
    sess: &Session,
    inputs: &mut Vec<(String, Vec<u8>)>,
    path: &Path,
    data: &[u8],
    keep: &dyn Fn(&str) -> bool,
    nested: &dyn Fn(&str) -> bool,
) {
    let name = path.display().to_string();
    if let Err(error) = add_bitcode_members(inputs, path, &name, data, keep, nested) {
        sess.dcx().emit_fatal(diagnostics::BpfReadInput { path, error });
    }
}

fn add_bitcode_members(
    inputs: &mut Vec<(String, Vec<u8>)>,
    path: &Path,
    name: &str,
    data: &[u8],
    keep: &dyn Fn(&str) -> bool,
    nested: &dyn Fn(&str) -> bool,
) -> Result<(), String> {
    let archive = ArchiveFile::parse(data).map_err(|e| e.to_string())?;
    for member in archive.members() {
        let member = member.map_err(|e| e.to_string())?;
        let member_name = String::from_utf8_lossy(member.name());
        let member_data = member.data(data).map_err(|e| e.to_string())?;
        let member_path = format!("{name}({member_name})");
        if member_data.starts_with(BITCODE_MAGIC) {
            if keep(&member_name) {
                inputs.push((member_path, member_data.to_vec()));
            }
        } else if nested(&member_name) {
            // rustc wraps the static libraries that it bundles as archives in an object file.
            let lib = if member_data.starts_with(ARCHIVE_MAGIC) {
                member_data
            } else {
                search_for_section(path, member_data, ".bundled_lib")?
            };
            add_bitcode_members(inputs, path, &member_path, lib, &|_| true, &|_| false)?;
        }
    }
    Ok(())
}
