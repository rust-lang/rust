use std::path::Path;
use std::{env, fs};

use gccjit::{Context, OutputKind};
use rustc_codegen_ssa::back::link::ensure_removed;
use rustc_codegen_ssa::back::write::{BitcodeSection, CodegenContext, EmitObj, ModuleConfig};
use rustc_codegen_ssa::{CompiledModule, ModuleCodegen};
use rustc_data_structures::profiling::SelfProfilerRef;
use rustc_errors::DiagCtxtHandle;
use rustc_fs_util::link_or_copy;
use rustc_log::tracing::debug;
use rustc_session::output::OutputType;
use rustc_target::spec::SplitDebuginfo;

use crate::diagnostics::{CompileFailed, CopyBitcode, WriteLlvmIr};
use crate::gcc_util::{add_pic_option, default_target_options};
use crate::{GccContext, LtoMode};

/// Compiles `context` to `path` and turns a libgccjit failure into a rustc error.
pub(crate) fn compile_to_file(
    context: &Context<'_>,
    kind: OutputKind,
    path: &str,
    dcx: DiagCtxtHandle<'_>,
) {
    ensure_removed(dcx, Path::new(path));
    #[expect(clippy::disallowed_methods)]
    if let Err(gcc_err) = context.compile_to_file(kind, path) {
        dcx.emit_fatal(CompileFailed { path, gcc_err });
    }
}

pub(crate) fn codegen(
    cgcx: &CodegenContext,
    prof: &SelfProfilerRef,
    dcx: DiagCtxtHandle<'_>,
    module: ModuleCodegen<GccContext>,
    config: &ModuleConfig,
    lto_cpu_option: Option<&str>,
) -> CompiledModule {
    let _timer = prof.generic_activity_with_arg("GCC_module_codegen", &*module.name);
    {
        let context = &module.module_llvm.context;

        let lto_mode = module.module_llvm.lto_mode;

        let bc_out = cgcx.output_filenames.temp_path_for_cgu(OutputType::Bitcode, &module.name);
        let obj_out = cgcx.output_filenames.temp_path_for_cgu(OutputType::Object, &module.name);

        if config.bitcode_needed() {
            let _timer =
                prof.generic_activity_with_arg("GCC_module_codegen_make_bitcode", &*module.name);

            // FIXME(antoyo)
            /*if let Some(bitcode_filename) = bc_out.file_name() {
                cgcx.prof.artifact_size(
                    "llvm_bitcode",
                    bitcode_filename.to_string_lossy(),
                    data.len() as u64,
                );
            }*/

            if config.emit_bc || config.emit_obj == EmitObj::Bitcode {
                let _timer = prof
                    .generic_activity_with_arg("GCC_module_codegen_emit_bitcode", &*module.name);
                module.module_llvm.add_lto_options();
                let path = bc_out.to_str().expect("path to str");
                compile_to_file(context, OutputKind::ObjectFile, path, dcx);
            }

            if config.emit_obj == EmitObj::ObjectCode(BitcodeSection::Full) {
                let _timer = prof
                    .generic_activity_with_arg("GCC_module_codegen_embed_bitcode", &*module.name);
                if module.module_llvm.add_lto_options() {
                    context.add_command_line_option("-ffat-lto-objects");
                }
                // FIXME(antoyo): Send -plugin/usr/lib/gcc/x86_64-pc-linux-gnu/11.1.0/liblto_plugin.so to linker (this should be done when specifying the appropriate rustc cli argument).
                let path = bc_out.to_str().expect("path to str");
                compile_to_file(context, OutputKind::ObjectFile, path, dcx);
            }
        }

        let llvm_ir = if config.emit_ir {
            let out =
                cgcx.output_filenames.temp_path_for_cgu(OutputType::LlvmAssembly, &module.name);
            ensure_removed(dcx, &out);
            if let Err(err) = fs::write(&out, "") {
                dcx.emit_err(WriteLlvmIr { path: &out, err });
            }
            Some(out)
        } else {
            None
        };

        let assembly = if config.emit_asm {
            let _timer =
                prof.generic_activity_with_arg("GCC_module_codegen_emit_asm", &*module.name);
            let path = cgcx.output_filenames.temp_path_for_cgu(OutputType::Assembly, &module.name);
            compile_to_file(
                context,
                OutputKind::Assembler,
                path.to_str().expect("path to str"),
                dcx,
            );
            Some(path)
        } else {
            None
        };

        let emit_dwarf_obj =
            cgcx.target_can_use_split_dwarf && cgcx.split_debuginfo == SplitDebuginfo::Unpacked;
        let dwarf_object = emit_dwarf_obj.then(|| {
            let dwo_out = cgcx.output_filenames.temp_path_dwo_for_cgu(&module.name);
            // A leftover file can be a hard link to a file in the incremental cache.
            ensure_removed(dcx, &dwo_out);
            dwo_out
        });

        let object = match config.emit_obj {
            EmitObj::ObjectCode(_) => {
                let _timer =
                    prof.generic_activity_with_arg("GCC_module_codegen_emit_obj", &*module.name);
                if env::var("CG_GCCJIT_DUMP_MODULE_NAMES").as_deref() == Ok("1") {
                    println!("Module {}", module.name);
                }
                if env::var("CG_GCCJIT_DUMP_ALL_MODULES").as_deref() == Ok("1")
                    || env::var("CG_GCCJIT_DUMP_MODULE").as_deref() == Ok(&module.name)
                {
                    println!("Dumping reproducer {}", module.name);
                    let _ = fs::create_dir("/tmp/reproducers");
                    // FIXME(antoyo): segfault in dump_reproducer_to_file() might be caused by
                    // transmuting an rvalue to an lvalue.
                    // Segfault is actually in gcc::jit::reproducer::get_identifier_as_lvalue
                    context.dump_reproducer_to_file(format!("/tmp/reproducers/{}.c", module.name));
                    println!("Dumped reproducer {}", module.name);
                }
                if env::var("CG_GCCJIT_DUMP_TO_FILE").as_deref() == Ok("1") {
                    let _ = fs::create_dir("/tmp/gccjit_dumps");
                    let path = &format!("/tmp/gccjit_dumps/{}.c", module.name);
                    context.set_debug_info(true);
                    context.dump_to_file(path, true);
                }
                if lto_mode != LtoMode::None {
                    let fat_lto = lto_mode == LtoMode::Fat;
                    if fat_lto {
                        module.module_llvm.add_lto_options();

                        // NOTE: without -fuse-linker-plugin, we get the following error:
                        // lto1: internal compiler error: decompressed stream: Destination buffer is too small
                        // FIXME(antoyo): since we do not do LTO when the linker is invoked anymore, perhaps
                        // the following flag is not necessary anymore.
                        context.add_driver_option("-fuse-linker-plugin");
                    }

                    context.add_driver_option("-Wl,-r");
                    // NOTE: we need -nostdlib, otherwise, we get the following error:
                    // /usr/bin/ld: cannot find -lgcc_s: No such file or directory
                    context.add_driver_option("-nostdlib");

                    let path = obj_out.to_str().expect("path to str");

                    if fat_lto {
                        let lto_path = format!("{}.lto", path);
                        // FIXME(antoyo): The LTO frontend generates the following warning:
                        // ../build_sysroot/sysroot_src/library/core/src/num/dec2flt/lemire.rs:150:15: warning: type of ‘_ZN4core3num7dec2flt5table17POWER_OF_FIVE_12817ha449a68fb31379e4E’ does not match original declaration [-Wlto-type-mismatch]
                        // 150 |     let (lo5, hi5) = POWER_OF_FIVE_128[index];
                        //     |               ^
                        // lto1: note: ‘_ZN4core3num7dec2flt5table17POWER_OF_FIVE_12817ha449a68fb31379e4E’ was previously declared here
                        //
                        // This option is to mute it to make the UI tests pass with LTO enabled.
                        context.add_driver_option("-Wno-lto-type-mismatch");
                        // NOTE: this doesn't actually generate an executable. With the above
                        // flags, it combines the .o files together in another .o.
                        compile_to_file(context, OutputKind::Executable, &lto_path, dcx);

                        let context = Context::default();
                        // The LTO frontend receives these options through the GCC driver.
                        let Ok(arch) = cgcx.target_arch.parse();
                        for &option in default_target_options(&arch) {
                            context.add_driver_option(option);
                        }

                        // This driver runs the LTO frontend in a fresh context. Without the CPU
                        // option it can select the CPU GCC was configured for.
                        if let Some(option) = lto_cpu_option {
                            context.add_driver_option(option);
                        }

                        // NOTE: these two options are needed to invoke LTO to produce an object file.
                        // We need to initiate a second compilation because the arguments "-x lto"
                        // needs to be at the very beginning.
                        context.add_driver_option("-x");
                        context.add_driver_option("lto");
                        add_pic_option(&context, module.module_llvm.relocation_model);
                        context.add_driver_option(lto_path);

                        compile_to_file(&context, OutputKind::ObjectFile, path, dcx);
                    } else {
                        // NOTE: this doesn't actually generate an executable. With the above
                        // flags, it combines the .o files together in another .o.
                        compile_to_file(context, OutputKind::Executable, path, dcx);
                    }
                } else {
                    let path = obj_out.to_str().expect("path to str");
                    compile_to_file(context, OutputKind::ObjectFile, path, dcx);
                }

                Some(obj_out)
            }

            EmitObj::Bitcode => {
                debug!("copying bitcode {:?} to obj {:?}", bc_out, obj_out);
                if let Err(err) = link_or_copy(&bc_out, &obj_out, true /* allow_overwrite */) {
                    dcx.emit_err(CopyBitcode { err });
                }

                if !config.emit_bc {
                    debug!("removing_bitcode {:?}", bc_out);
                    ensure_removed(dcx, &bc_out);
                }

                Some(obj_out)
            }

            EmitObj::None => None,
        };

        let bytecode = config
            .emit_bc
            .then(|| cgcx.output_filenames.temp_path_for_cgu(OutputType::Bitcode, &module.name));
        CompiledModule {
            name: module.name,
            kind: module.kind,
            object,
            global_asm_object: None,
            dwarf_object,
            bytecode,
            assembly,
            llvm_ir,
        }
    }
}

pub(crate) fn save_temp_bitcode(
    cgcx: &CodegenContext,
    _module: &ModuleCodegen<GccContext>,
    _name: &str,
) {
    if !cgcx.save_temps {
        return;
    }
    unimplemented!();
    /*unsafe {
        let ext = format!("{}.bc", name);
        let cgu = Some(&module.name[..]);
        let path = cgcx.output_filenames.temp_path_ext(&ext, cgu);
        let cstr = path_to_c_string(&path);
        let llmod = module.module_llvm.llmod();
        llvm::LLVMWriteBitcodeToFile(llmod, cstr.as_ptr());
    }*/
}
