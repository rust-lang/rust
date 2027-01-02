/*
 * FIXME(antoyo): implement equality in libgccjit based on https://zpz.github.io/blog/overloading-equality-operator-in-cpp-class-hierarchy/ (for type equality?)
 * For Thin LTO, this might be helpful:
 * In gcc 4.6 -fwhopr was removed and became default with -flto. The non-whopr path can still be executed via -flto-partition=none.
 * Or the new incremental LTO (https://www.phoronix.com/news/GCC-Incremental-LTO-Patches)?
 *
 * Maybe some missing optimizations enabled by rustc's LTO is in there: https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html
 * Like -fipa-icf (should be already enabled) and maybe -fdevirtualize-at-ltrans.
 * FIXME: disable debug info always being emitted. Perhaps this slows down things?
 *
 * FIXME(antoyo): remove the patches.
 */

#![feature(rustc_private)]
#![recursion_limit = "256"]
#![warn(rust_2018_idioms)]
#![warn(unused_lifetimes)]
#![deny(clippy::pattern_type_mismatch)]
#![expect(clippy::uninlined_format_args)]
#![allow(clippy::collapsible_match)]

// The rustc crates we need
extern crate rustc_abi;
extern crate rustc_apfloat;
extern crate rustc_ast;
extern crate rustc_attr_ir;
extern crate rustc_codegen_ssa;
extern crate rustc_data_structures;
extern crate rustc_errors;
extern crate rustc_fs_util;
extern crate rustc_hir;
#[cfg(feature = "master")]
extern crate rustc_interface;
extern crate rustc_log;
extern crate rustc_macros;
extern crate rustc_middle;
extern crate rustc_session;
extern crate rustc_span;
extern crate rustc_symbol_mangling;
extern crate rustc_target;
extern crate rustc_type_ir;

// This prevents duplicating functions and statics that are already part of the host rustc process.
#[expect(unused_extern_crates)]
extern crate rustc_driver;

mod abi;
mod allocator;
mod asm;
mod atomics;
mod attributes;
mod back;
mod base;
mod builder;
mod callee;
mod common;
mod consts;
mod context;
mod coverageinfo;
mod debuginfo;
mod declare;
mod diagnostics;
mod gcc_util;
mod int;
mod intrinsic;
mod mono_item;
mod type_;
mod type_of;

use std::any::Any;
use std::ffi::CString;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::{env, fs};

#[cfg(feature = "master")]
use gccjit::TargetInfo;
use gccjit::{CType, Context, OptimizationLevel};
use rustc_ast::expand::allocator::AllocatorMethod;
use rustc_codegen_ssa::back::lto::ThinModule;
use rustc_codegen_ssa::back::write::{
    CodegenContext, FatLtoInput, ModuleConfig, OngoingCodegen, PendingLto, SharedEmitter,
    TargetMachineFactoryFn, ThinLtoInput,
};
use rustc_codegen_ssa::base::codegen_crate;
use rustc_codegen_ssa::target_features::{self, rust_target_features};
use rustc_codegen_ssa::traits::{CodegenBackend, ExtraBackendMethods, WriteBackendMethods};
use rustc_codegen_ssa::{
    CachedModuleCodegen, CompiledModule, CompiledModules, CrateInfo, ModuleCodegen, TargetConfig,
};
use rustc_data_structures::profiling::SelfProfilerRef;
use rustc_data_structures::smallvec::SmallVec;
use rustc_data_structures::sync::IntoDynSyncSend;
use rustc_errors::DiagCtxt;
use rustc_middle::dep_graph::IncrCompSession;
use rustc_middle::ty::TyCtxt;
use rustc_session::config::{OptLevel, OutputFilenames};
use rustc_session::{CodegenBackendInit, EarlySession, Session};
use rustc_span::{Symbol, sym};
use rustc_target::spec::{RelocModel, TargetTuple};
use tempfile::TempDir;

use crate::back::lto::ModuleBuffer;
use crate::gcc_util::{target_cpu, to_gcc_features, to_gcc_target_info_feature};

pub struct PrintOnPanic<F: Fn() -> String>(pub F);

impl<F: Fn() -> String> Drop for PrintOnPanic<F> {
    fn drop(&mut self) {
        if ::std::thread::panicking() {
            println!("{}", (self.0)());
        }
    }
}

#[cfg(not(feature = "master"))]
#[derive(Debug)]
pub struct TargetInfo {
    supports_128bit_integers: bool,
}

#[cfg(not(feature = "master"))]
impl TargetInfo {
    fn cpu_supports(&self, _feature: &str) -> bool {
        false
    }

    fn supports_target_dependent_type(&self, typ: CType) -> bool {
        match typ {
            CType::UInt128t | CType::Int128t => {
                if self.supports_128bit_integers {
                    return true;
                }
            }
            _ => (),
        }
        false
    }
}

type SharedTargetInfo = Arc<IntoDynSyncSend<TargetInfo>>;

#[derive(Clone)]
pub struct BackendConfig {
    /// Target info computed with the "base" target features, *without* `-Ctarget-feature`.
    target_info: SharedTargetInfo,
    lto_supported: bool,
}

#[derive(Clone)]
pub struct GccCodegenBackend {
    // `None` before `init`, `Some` after.
    pub config: Option<BackendConfig>,
}

impl GccCodegenBackend {
    fn config(&self) -> &BackendConfig {
        self.config.as_ref().expect("target info not initialized")
    }

    #[cfg(feature = "master")]
    fn set_personality_function(&self, tcx: TyCtxt<'_>) {
        let personality_symbol = rustc_symbol_mangling::eh_personality_symbol(tcx);
        gccjit::set_global_personality_function_name(
            &CString::new(personality_symbol).expect("symbol name shouldn't contain NUL"),
        );
    }
}

fn load_libgccjit_if_needed(libgccjit_target_lib_file: &Path) {
    if gccjit::is_loaded() {
        // Do not load a libgccjit second time.
        return;
    }

    let path = libgccjit_target_lib_file.to_str().expect("libgccjit path");

    let string = CString::new(path).expect("string to libgccjit path");

    if let Err(error) = gccjit::load(&string) {
        panic!("Cannot load libgccjit.so: {}", error);
    }
}

impl CodegenBackend for GccCodegenBackend {
    fn name(&self) -> &'static str {
        "gcc"
    }

    fn init(&mut self, sess: &EarlySession) -> (CodegenBackendInit, TargetConfig) {
        fn file_paths(sysroot_path: &Path, sess: &EarlySession) -> Vec<PathBuf> {
            let rustlib_path = rustc_target::relative_target_rustlib_path(
                sysroot_path,
                rustc_session::config::host_tuple(),
            );
            let lib_path = sysroot_path.join(rustlib_path).join("codegen-backends").join("lib");
            let rust_target_path =
                lib_path.join(sess.opts.target_triple.tuple()).join("libgccjit.so");
            let mut paths = vec![rust_target_path];
            if matches!(sess.opts.target_triple, TargetTuple::TargetJson { .. }) {
                let llvm_target_path =
                    lib_path.join(sess.target.llvm_target.as_ref()).join("libgccjit.so");
                paths.push(llvm_target_path);
            }

            paths
        }

        // If the user sets the CG_GCCJIT_LIBRARY_PATH environment variable, then we'll load the
        // library from there or panic if we can't find or load it.
        if let Ok(custom_path) = env::var("CG_GCCJIT_LIBRARY_PATH").as_deref() {
            if let Ok(true) = fs::exists(custom_path) {
                load_libgccjit_if_needed(&PathBuf::from(custom_path));
            }

            if !gccjit::is_loaded() {
                panic!("Could not load gccjit from CG_GCCJIT_LIBRARY_PATH: {}", custom_path);
            }
        } else {
            // We use all_paths() instead of only path() in case the path specified by --sysroot is
            // invalid.
            // This is the case for instance in Rust for Linux where they specify --sysroot=/dev/null.
            'sysroot: for path in sess.opts.sysroot.all_paths() {
                for libgccjit_target_lib_file in file_paths(path, sess) {
                    if let Ok(true) = fs::exists(&libgccjit_target_lib_file) {
                        load_libgccjit_if_needed(&libgccjit_target_lib_file);
                        break 'sysroot;
                    }
                }
            }

            if !gccjit::is_loaded() {
                let mut paths = vec![];

                for path in sess.opts.sysroot.all_paths() {
                    for libgccjit_target_lib_file in file_paths(path, sess) {
                        paths.push(libgccjit_target_lib_file);
                    }
                }

                paths.dedup();
                panic!("Could not load libgccjit.so. Attempted paths: {:#?}", paths);
            }
        }

        // Get GCC features *without* `-Ctarget-feature`.
        let mut backend_target_features = gcc_util::base_gcc_features(sess);

        #[cfg(feature = "master")]
        {
            gccjit::set_lang_name(c"GNU Rust");

            // Get the second TargetInfo with the correct CPU features by setting the arch.
            // This is used to populate `cfg(target_feature)`, so we only include the base
            // backend feature here, matching the LLVM backend.
            let context = Context::default();
            if let Some(option) = gcc_util::target_cpu_option(sess) {
                context.add_command_line_option(&option);
            }
            gcc_util::add_target_info_feature_options(
                &context,
                &sess.target.arch,
                &backend_target_features,
            );
            // libgccjit always passes -fPIC, which some targets reject (e.g. MIPS without -mabicalls).
            gcc_util::add_pic_option(&context, sess.relocation_model());

            self.config = Some(BackendConfig {
                target_info: Arc::new(IntoDynSyncSend(context.get_target_info())),
                lto_supported: gccjit::is_lto_supported(),
            });
        }

        #[cfg(not(feature = "master"))]
        {
            let temp_dir = TempDir::new().expect("cannot create temporary directory");
            let temp_file = temp_dir.keep().join("result.asm");
            let check_context = Context::default();
            check_context.set_print_errors_to_stderr(false);
            gcc_util::add_pic_option(&check_context, sess.relocation_model());
            let _int128_ty = check_context.new_c_type(CType::UInt128t);
            // NOTE: we cannot just call compile() as this would require other files than libgccjit.so.
            // The compilation fails without 128-bit integers, which is the answer, not an error.
            #[allow(clippy::disallowed_methods)]
            let supports_128bit_integers = check_context
                .compile_to_file(
                    gccjit::OutputKind::Assembler,
                    temp_file.to_str().expect("path to str"),
                )
                .is_ok();
            let target_info = TargetInfo { supports_128bit_integers };
            self.config = Some(BackendConfig {
                target_info: Arc::new(IntoDynSyncSend(target_info)),
                lto_supported: false,
            });
        }

        // Add `-Ctarget-feature`. This will later be picked up by `new_context` and `from_fn_attrs`.
        target_features::flag_to_backend_features(
            sess,
            gcc_util::extend_with_gcc_features_for_rust_feature(sess, &mut backend_target_features),
        );

        let init = CodegenBackendInit {
            backend_target_features,
            replaced_rustc_intrinsics: vec![],
            fallback_rustc_intrinsics: vec![sym::type_id_eq],
            thin_lto_supported: false,
        };

        (init, target_config(sess, &self.config().target_info))
    }

    fn target_cpu(&self, sess: &Session) -> String {
        target_cpu(sess).into_owned()
    }

    fn codegen_crate(&self, tcx: TyCtxt<'_>) -> Box<dyn Any> {
        #[cfg(feature = "master")]
        self.set_personality_function(tcx);
        Box::new(codegen_crate(self.clone(), tcx))
    }

    fn join_codegen(
        &self,
        ongoing_codegen: Box<dyn Any>,
        sess: &Session,
        incr_comp_session: Option<&mut IncrCompSession>,
    ) -> Box<dyn Any> {
        ongoing_codegen
            .downcast::<OngoingCodegen<GccCodegenBackend>>()
            .expect("Expected GccCodegenBackend's OngoingCodegen, found Box<Any>")
            .join(sess, incr_comp_session)
    }

    fn perform_lto(
        &self,
        pending_lto: Box<dyn Any>,
        sess: &Session,
        incr_comp_session: Option<&mut IncrCompSession>,
        crate_info: &CrateInfo,
        output_filenames: &OutputFilenames,
    ) -> CompiledModules {
        pending_lto
            .downcast::<PendingLto<GccCodegenBackend>>()
            .expect("Expected GccCodegenBackend's PendingLto, found Box<Any>")
            .perform_lto(self.clone(), sess, incr_comp_session, crate_info, output_filenames)
    }
}

impl ExtraBackendMethods for GccCodegenBackend {
    type Module = GccContext;

    fn codegen_allocator(
        &self,
        tcx: TyCtxt<'_>,
        module_name: &str,
        methods: &[AllocatorMethod],
    ) -> Self::Module {
        let mut mods = GccContext {
            context: Arc::new(SyncContext::new(gcc_util::new_context(tcx.sess))),
            relocation_model: tcx.sess.relocation_model(),
            lto_mode: LtoMode::None,
            lto_supported: self.config().lto_supported,
            temp_dir: None,
        };

        unsafe {
            allocator::codegen(tcx, &mut mods, module_name, methods);
        }
        mods
    }

    fn compile_codegen_unit(
        &self,
        tcx: TyCtxt<'_>,
        cgu_name: Symbol,
        _bitcode_needed: bool,
    ) -> (ModuleCodegen<Self::Module>, u64) {
        let config = self.config();
        base::compile_codegen_unit(tcx, cgu_name, config.target_info.clone(), config.lto_supported)
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum LtoMode {
    None,
    /// Combines the object files into one with `ld -r`, without LTO.
    CombineOnly,
    Fat,
}

pub struct GccContext {
    context: Arc<SyncContext>,
    /// This field is needed in order to be able to set the flag -fPIC when necessary when doing
    /// LTO.
    relocation_model: RelocModel,
    lto_mode: LtoMode,
    lto_supported: bool,
    // Temporary directory used by LTO. We keep it here so that it's not removed before linking.
    temp_dir: Option<TempDir>,
}

impl GccContext {
    /// Makes GCC emit LTO IR, unless `lto1`, which compiles that IR later, is missing.
    /// Returns whether the options were added.
    fn add_lto_options(&self) -> bool {
        if self.lto_supported {
            self.context.add_command_line_option("-flto=auto");
            self.context.add_command_line_option("-flto-partition=one");
        }
        self.lto_supported
    }
}

struct SyncContext {
    context: Context<'static>,
}

impl SyncContext {
    fn new(context: Context<'static>) -> Self {
        Self { context }
    }
}

impl Deref for SyncContext {
    type Target = Context<'static>;

    fn deref(&self) -> &Self::Target {
        &self.context
    }
}

unsafe impl Send for SyncContext {}
// FIXME(antoyo): that shouldn't be Sync. Parallel compilation is currently disabled with "CodegenBackend::supports_parallel()".
unsafe impl Sync for SyncContext {}

impl WriteBackendMethods for GccCodegenBackend {
    type Module = GccContext;
    type TargetMachine = ();
    type ModuleBuffer = ModuleBuffer;
    type ThinData = ();

    fn supports_parallel(&self) -> bool {
        false
    }

    fn target_machine_factory(&self, _sess: &Session) -> TargetMachineFactoryFn<Self> {
        // FIXME(antoyo): set opt level.
        Arc::new(|_, _| ())
    }

    fn optimize_and_codegen_fat_lto(
        sess: &Session,
        cgcx: &CodegenContext,
        shared_emitter: &SharedEmitter,
        _tm_factory: TargetMachineFactoryFn<Self>,
        // FIXME(bjorn3): Limit LTO exports to these symbols
        _exported_symbols_for_lto: &[String],
        each_linked_rlib_for_lto: &[PathBuf],
        modules: Vec<FatLtoInput<Self>>,
    ) -> CompiledModule {
        back::lto::run_fat(sess, cgcx, shared_emitter, each_linked_rlib_for_lto, modules)
    }

    fn run_thin_lto(
        _sess: &Session,
        _cgcx: &CodegenContext,
        _incr_comp_session: Option<&IncrCompSession>,
        // FIXME(bjorn3): Limit LTO exports to these symbols
        _exported_symbols_for_lto: &[String],
        _each_linked_rlib_for_lto: &[PathBuf],
        _modules: Vec<ThinLtoInput<Self>>,
    ) -> (Vec<ThinModule<Self>>, Vec<CachedModuleCodegen>) {
        unreachable!()
    }

    fn optimize(
        _cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _shared_emitter: &SharedEmitter,
        module: &mut ModuleCodegen<Self::Module>,
        config: &ModuleConfig,
    ) {
        module.module_llvm.context.set_optimization_level(to_gcc_opt_level(config.opt_level));
    }

    fn optimize_and_codegen_thin(
        _cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _shared_emitter: &SharedEmitter,
        _tm_factory: TargetMachineFactoryFn<Self>,
        _thin: ThinModule<Self>,
    ) -> CompiledModule {
        unreachable!()
    }

    fn codegen(
        cgcx: &CodegenContext,
        prof: &SelfProfilerRef,
        shared_emitter: &SharedEmitter,
        module: ModuleCodegen<Self::Module>,
        config: &ModuleConfig,
    ) -> CompiledModule {
        let dcx = DiagCtxt::new(Box::new(shared_emitter.clone()));
        let dcx = dcx.handle();
        back::write::codegen(cgcx, prof, dcx, module, config, None)
    }

    fn serialize_module(_module: Self::Module, _is_thin: bool) -> Self::ModuleBuffer {
        unimplemented!();
    }
}

/// This is the entrypoint for a hot plugged rustc_codegen_gccjit
#[unsafe(no_mangle)]
pub fn __rustc_codegen_backend() -> Box<dyn CodegenBackend> {
    Box::new(GccCodegenBackend { config: None })
}

fn to_gcc_opt_level(optlevel: Option<OptLevel>) -> OptimizationLevel {
    match optlevel {
        None => OptimizationLevel::None,
        Some(level) => match level {
            OptLevel::No => OptimizationLevel::None,
            OptLevel::Less => OptimizationLevel::Limited,
            OptLevel::More => OptimizationLevel::Standard,
            OptLevel::Aggressive => OptimizationLevel::Aggressive,
            OptLevel::Size | OptLevel::SizeMin => OptimizationLevel::Limited,
        },
    }
}

/// Returns the features that should be set in `cfg(target_feature)`.
fn target_config(sess: &EarlySession, target_info: &SharedTargetInfo) -> TargetConfig {
    // Compute Rust features from backend features. This also adds `-Ctarget-feature`.
    let rust_target_features = rust_target_features(
        sess,
        |feature| {
            to_gcc_features(&sess.target, feature)
                .into_iter()
                .map(|feature| (feature, /* inverted */ false))
                .collect::<SmallVec<[_; 2]>>()
        },
        |feature| {
            let gccjit_feature_name = to_gcc_target_info_feature(sess, feature);
            target_info.cpu_supports(gccjit_feature_name)
            /*
              adx, aes, avx, avx2, avx512bf16, avx512bitalg, avx512bw, avx512cd, avx512dq, avx512er, avx512f, avx512fp16, avx512ifma,
              avx512pf, avx512vbmi, avx512vbmi2, avx512vl, avx512vnni, avx512vp2intersect, avx512vpopcntdq,
              bmi1, bmi2, cmpxchg16b, ermsb, f16c, fma, fxsr, gfni, lzcnt, movbe, pclmulqdq, popcnt, rdrand, rdseed, rtm,
              sha, sse, sse2, sse3, sse4.1, sse4.2, sse4a, ssse3, tbm, vaes, vpclmulqdq, xsave, xsavec, xsaveopt, xsaves
            */
        },
    );

    let has_reliable_f16 = target_info.supports_target_dependent_type(CType::Float16);
    let has_reliable_f16b = target_info.supports_target_dependent_type(CType::BFloat16);
    let has_reliable_f128 = target_info.supports_target_dependent_type(CType::Float128);

    TargetConfig {
        rust_target_features,
        // There are no known bugs with GCC support for f16 or f128
        has_reliable_f16,
        has_reliable_f16_math: has_reliable_f16,
        has_reliable_f16b,
        has_reliable_f128,
        has_reliable_f128_math: has_reliable_f128,
    }
}
