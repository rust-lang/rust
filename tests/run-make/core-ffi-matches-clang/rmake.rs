//@ needs-force-clang-based-tests
use std::sync::Mutex;

use run_make_support::{bare_rustc, clang, rustc, serde_json};
use serde_json::Value;

// Compare the Rust target specifications against clang.

const SKIPPED_TARGETS: &[&str] = &[
    // Clang doesn't include built-in support for the C-SKY architecture
    "csky-unknown-linux-gnuabiv2",
    // GPU target with different memory model/type system - C type sizes don't map cleanly
    "amdgcn-amd-amdhsa",
    // Clang doesn't support the AArch64 ILP32 ABI on Linux
    "aarch64-unknown-linux-gnu_ilp32",
    "aarch64_be-unknown-linux-gnu_ilp32",
];

// These targets are recognized by LLVM, but rustc deviates from clang.
const MISMATCHING_TARGETS: &[&str] = &[
    // Clang uses unsigned char, GCC and rustc use signed char
    "thumbv7a-sony-vita-eabihf",
    // FIXME: remove when https://github.com/rust-lang/rust/pull/166571 is merged.
    "x86_64-unknown-uefi",
    "aarch64-unknown-uefi",
    // FIXME(llvm24): see https://github.com/llvm/llvm-project/pull/222304.
    "sparc-unknown-none-elf",
];

// These targets are mapped because clang doesn't recognize the left-side variants
const MAPPED_TARGETS: &[(&str, &str)] = &[
    ("aarch64-unknown-l4re-uclibc", "aarch64-unknown-l4re"),
    // FIXME(llvm24): see https://github.com/llvm/llvm-project/pull/232705.
    ("aarch64-unknown-uefi", "aarch64-unknown-windows"),
    ("powerpc-unknown-linux-gnuspe", "powerpc-unknown-linux-gnu"),
    ("powerpc-unknown-linux-muslspe", "powerpc-unknown-linux-musl"),
];

const EXTRA_CLANG_ARGS: &[(&str, &[&str])] = &[
    // The spe feature changes the C types but is not implied by the target tuple.
    ("powerpc-unknown-linux-gnuspe", &["-mspe"]),
    ("powerpc-unknown-linux-muslspe", &["-mspe"]),
    ("powerpc-wrs-vxworks-spe", &["-mspe"]),
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Integer {
    #[default]
    I8,
    I16,
    I32,
    I64,
    I128,
}

impl Integer {
    fn from_bytes(n: u8) -> Result<Self, String> {
        match n {
            1 => Ok(Self::I8),
            2 => Ok(Self::I16),
            4 => Ok(Self::I32),
            8 => Ok(Self::I64),
            16 => Ok(Self::I128),
            _ => Err(format!("unexpected byte count {n}")),
        }
    }

    fn from_str(t: &str) -> Result<Self, String> {
        match t {
            "i8" => Ok(Self::I8),
            "i16" => Ok(Self::I16),
            "i32" => Ok(Self::I32),
            "i64" => Ok(Self::I64),
            "i128" => Ok(Self::I128),
            _ => Err(format!("unexpected type name {t}")),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Signedness {
    #[default]
    Signed,
    Unsigned,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Float {
    #[default]
    F16,
    F32,
    F64,
    F80,
    F128,
    PpcF128,
}

impl Float {
    fn from_bytes(n: u8) -> Result<Self, String> {
        match n {
            2 => Ok(Self::F16),
            4 => Ok(Self::F32),
            8 => Ok(Self::F64),
            16 => Ok(Self::F128),
            _ => Err(format!("unexpected byte count {n}")),
        }
    }

    // The size cannot differentiate IEEE f128 from PPC f128.
    fn from_mant_digits(n: u8) -> Result<Self, String> {
        match n {
            11 => Ok(Self::F16),
            24 => Ok(Self::F32),
            53 => Ok(Self::F64),
            64 => Ok(Self::F80),
            106 => Ok(Self::PpcF128),
            113 => Ok(Self::F128),
            _ => Err(format!("unexpected mantissa digit count {n}")),
        }
    }

    fn from_str(t: &str) -> Result<Self, String> {
        match t {
            "f16" => Ok(Self::F16),
            "f32" => Ok(Self::F32),
            "f64" => Ok(Self::F64),
            "x87_f80" => Ok(Self::F80),
            "f128" => Ok(Self::F128),
            "ppcf128" => Ok(Self::PpcF128),
            _ => Err(format!("unexpected type name {t}")),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct CTypes {
    c_char: Signedness,
    c_short: Integer,
    c_int: Integer,
    c_long: Integer,
    c_longlong: Integer,

    c_float: Float,
    c_double: Float,
    c_longdouble: Float,
}

#[derive(Debug, PartialEq, Eq)]
enum Mismatch<'a> {
    Mismatch {
        rust_target: &'a str,
        llvm_target: &'a str,
        rustc_ctypes: CTypes,
        clang_ctypes: CTypes,
    },
    UnexpectedMatch {
        rust_target: &'a str,
        llvm_target: &'a str,
        rustc_ctypes: CTypes,
        clang_ctypes: CTypes,
    },
}

fn main() {
    let mut mismatches = Mutex::new(Vec::new());
    let m = &mismatches;

    let available_parallelism = std::thread::available_parallelism().unwrap().get() as usize;

    let targets_json =
        rustc().arg("--print").arg("all-target-specs-json").arg("-Z").arg("unstable-options").run();

    let j: Value = serde_json::from_str(&targets_json.stdout_utf8()).unwrap();
    let targets = j.as_object().unwrap().iter().collect::<Vec<_>>();

    std::thread::scope(|s| {
        for chunk in targets.chunks(targets.len().div_ceil(available_parallelism)) {
            s.spawn(move || {
                for (target, v) in chunk {
                    let Some(llvm_target) = v["llvm-target"].as_str() else {
                        panic!("could not parse target specification for {target}");
                    };

                    if SKIPPED_TARGETS.contains(&llvm_target) {
                        continue;
                    }

                    let expect_mismatch = MISMATCHING_TARGETS.contains(&llvm_target);

                    let llvm_target = MAPPED_TARGETS
                        .iter()
                        .find(|&&(from, _)| from == llvm_target)
                        .map(|&(_, to)| to)
                        .unwrap_or(llvm_target);

                    let extra_clang_args = EXTRA_CLANG_ARGS
                        .iter()
                        .find(|&&(t, _)| t == *target)
                        .map(|&(_, args)| args)
                        .unwrap_or(&[]);

                    let rustc_ctypes = get_sizes_rustc(target);
                    let clang_ctypes = get_sizes_clang(target, llvm_target, extra_clang_args);

                    if expect_mismatch && rustc_ctypes == clang_ctypes {
                        m.lock().unwrap().push(Mismatch::UnexpectedMatch {
                            rust_target: target,
                            llvm_target,
                            rustc_ctypes,
                            clang_ctypes,
                        });
                    } else if !expect_mismatch && rustc_ctypes != clang_ctypes {
                        m.lock().unwrap().push(Mismatch::Mismatch {
                            rust_target: target,
                            llvm_target,
                            rustc_ctypes,
                            clang_ctypes,
                        });
                    }
                }
            });
        }
    });

    let mismatches = mismatches.into_inner().unwrap();

    for mismatch in &mismatches {
        eprintln!("{:#?}", mismatch);
    }

    assert_eq!(mismatches.len(), 0)
}

fn get_sizes_rustc(target: &str) -> CTypes {
    let cfg_output =
        bare_rustc().arg("--print").arg("cfg").arg("--target").arg(target).run_unchecked();

    if !cfg_output.status().success() {
        panic!("rustc rejected {target} (llvm-target {target}):\n{}", cfg_output.stderr_utf8());
    }

    let mut c_types = CTypes::default();

    for line in cfg_output.stdout_utf8().lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };

        let value = value.trim_matches('"');

        match key {
            "target_c_char" => {
                c_types.c_char = match value {
                    "i8" => Signedness::Signed,
                    "u8" => Signedness::Unsigned,
                    _ => panic!("invalid value for `target_c_char`: {value}"),
                }
            }
            "target_c_short" => c_types.c_short = Integer::from_str(value).unwrap(),
            "target_c_int" => c_types.c_int = Integer::from_str(value).unwrap(),
            "target_c_long" => c_types.c_long = Integer::from_str(value).unwrap(),
            "target_c_longlong" => c_types.c_longlong = Integer::from_str(value).unwrap(),
            "target_c_float" => c_types.c_float = Float::from_str(value).unwrap(),
            "target_c_double" => c_types.c_double = Float::from_str(value).unwrap(),
            "target_c_longdouble" => c_types.c_longdouble = Float::from_str(value).unwrap(),
            _ => continue,
        }
    }

    c_types
}

fn get_sizes_clang(rust_target: &str, llvm_target: &str, extra_args: &[&str]) -> CTypes {
    // Run Clang's preprocessor for the relevant target, printing default macro definitions.
    let clang_output = clang()
        .args(&["-nogpulib", "-E", "-dM", "-x", "c", "/dev/null", "-target", llvm_target])
        .args(extra_args)
        .run_unchecked();

    if !clang_output.status().success() {
        panic!(
            "clang rejected {rust_target} (llvm-target {llvm_target}):\n{}",
            clang_output.stderr_utf8()
        );
    }

    let mut c_types = CTypes::default();

    for line in clang_output.stdout_utf8().lines() {
        let Some(("#define", rest)) = line.split_once(' ') else {
            continue;
        };

        let Some((name, value)) = rest.split_once(' ') else {
            continue;
        };

        let Ok(value) = value.parse() else {
            continue;
        };

        match name {
            "__CHAR_UNSIGNED__" => c_types.c_char = Signedness::Unsigned,
            "__SIZEOF_SHORT__" => c_types.c_short = Integer::from_bytes(value).unwrap(),
            "__SIZEOF_INT__" => c_types.c_int = Integer::from_bytes(value).unwrap(),
            "__SIZEOF_LONG__" => c_types.c_long = Integer::from_bytes(value).unwrap(),
            "__SIZEOF_LONG_LONG__" => c_types.c_longlong = Integer::from_bytes(value).unwrap(),
            "__SIZEOF_FLOAT__" => c_types.c_float = Float::from_bytes(value).unwrap(),
            "__SIZEOF_DOUBLE__" => c_types.c_double = Float::from_bytes(value).unwrap(),
            "__LDBL_MANT_DIG__" => c_types.c_longdouble = Float::from_mant_digits(value).unwrap(),
            _ => continue,
        }
    }

    c_types
}
