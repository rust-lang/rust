//@ needs-force-clang-based-tests
use run_make_support::{clang, rustc, serde_json};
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

// These targets are mapped because clang doesn't recognize the left-side variants
const MAPPED_TARGETS: &[(&str, &str)] = &[
    ("aarch64-unknown-l4re-uclibc", "aarch64-unknown-l4re"),
    ("aarch64-unknown-uefi", "aarch64-unknown-windows"),
    ("powerpc-unknown-linux-gnuspe", "powerpc-unknown-linux-gnu"),
    ("powerpc-unknown-linux-muslspe", "powerpc-unknown-linux-musl"),
];

#[derive(Debug, Clone, Copy, Default)]
struct ClangSizesInBytes {
    char_is_signed: bool,
    double: u8,
    float: u8,
    int128: u8,
    int: u8,
    long_double: u8,
    long_long: u8,
    long: u8,
    pointer: u8,
    ptrdiff_t: u8,
    short: u8,
    size_t: u8,
}

#[derive(Debug, Clone)]
struct TargetSpec {
    llvm_target: String,
    c_int_width: u8,
    pointer_width: u8,
}

impl TargetSpec {
    fn from_object(v: &serde_json::Value) -> Option<Self> {
        let llvm_target = v["llvm-target"].as_str()?.to_owned();
        let pointer_width = v["target-pointer-width"].as_i64()? as u8;
        let c_int_width = v["target-c-int-width"].as_i64().unwrap_or(32) as u8;

        Some(Self { llvm_target, c_int_width, pointer_width })
    }
}

fn main() {
    let targets_json =
        rustc().arg("--print").arg("all-target-specs-json").arg("-Z").arg("unstable-options").run();

    let j: Value = serde_json::from_str(&targets_json.stdout_utf8()).unwrap();
    for (target, v) in j.as_object().unwrap() {
        let Some(target_spec) = TargetSpec::from_object(v) else {
            panic!("could not parse target specification for {target}");
        };

        let llvm_target: &str = target_spec.llvm_target.as_str();

        if SKIPPED_TARGETS.contains(&llvm_target) {
            continue;
        }

        let target_to_use = MAPPED_TARGETS
            .iter()
            .find(|&&(from, _)| from == llvm_target)
            .map(|&(_, to)| to)
            .unwrap_or(llvm_target);

        // Run Clang's preprocessor for the relevant target, printing default macro definitions.
        let clang_output = clang()
            .args(&["-nogpulib", "-E", "-dM", "-x", "c", "/dev/null", "-target", target_to_use])
            .run_unchecked();

        if !clang_output.status().success() {
            panic!(
                "clang rejected {target} (llvm-target {target_to_use}):\n{}",
                clang_output.stderr_utf8()
            );
        }

        let mut clang_sizes = ClangSizesInBytes::default();
        clang_sizes.char_is_signed = true;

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
                "__SIZEOF_DOUBLE__" => clang_sizes.double = value,
                "__SIZEOF_FLOAT__" => clang_sizes.float = value,
                "__SIZEOF_INT128__" => clang_sizes.int128 = value,
                "__SIZEOF_INT__" => clang_sizes.int = value,
                "__SIZEOF_LONG_DOUBLE__" => clang_sizes.long_double = value,
                "__SIZEOF_LONG_LONG__" => clang_sizes.long_long = value,
                "__SIZEOF_LONG__" => clang_sizes.long = value,
                "__SIZEOF_POINTER__" => clang_sizes.pointer = value,
                "__SIZEOF_PTRDIFF_T__" => clang_sizes.ptrdiff_t = value,
                "__SIZEOF_SHORT__" => clang_sizes.short = value,
                "__SIZEOF_SIZE_T__" => clang_sizes.size_t = value,
                "__CHAR_UNSIGNED__" => clang_sizes.char_is_signed = false,
                _ => continue,
            }
        }

        println!("--- {target} ---");

        assert_eq!(target_spec.c_int_width, 8 * clang_sizes.int);
        assert_eq!(target_spec.pointer_width, 8 * clang_sizes.pointer);
    }
}
