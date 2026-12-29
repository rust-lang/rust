use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::core::builder::Builder;
use crate::core::session::Session;
use crate::utils::helpers::{
    TestFilterCategory, check_cfg_arg, envify, extract_beta_rev, hex_encode,
    is_valid_test_suite_arg, make, set_file_times, submodule_path_of_paths, symlink_dir,
};
use crate::utils::tests::TestCtx;

#[test]
fn test_make() {
    for (host, make_path) in vec![
        ("dragonfly", PathBuf::from("gmake")),
        ("netbsd", PathBuf::from("gmake")),
        ("freebsd", PathBuf::from("gmake")),
        ("openbsd", PathBuf::from("gmake")),
        ("linux", PathBuf::from("make")),
        // for checking the default
        ("_", PathBuf::from("make")),
    ] {
        assert_eq!(make(host), make_path);
    }
}

#[test]
fn test_beta_rev_parsing() {
    // single digit revision
    assert_eq!(extract_beta_rev("1.99.9-beta.7 (xxxxxx)"), Some("7".to_string()));
    // multiple digits
    assert_eq!(extract_beta_rev("1.99.9-beta.777 (xxxxxx)"), Some("777".to_string()));
    // nightly channel (no beta revision)
    assert_eq!(extract_beta_rev("1.99.9-nightly (xxxxxx)"), None);
    // stable channel (no beta revision)
    assert_eq!(extract_beta_rev("1.99.9 (xxxxxxx)"), None);
    // invalid string
    assert_eq!(extract_beta_rev("invalid"), None);
}

#[test]
fn test_string_to_hex_encode() {
    let input_string = "Hello, World!";
    let hex_string = hex_encode(input_string);
    assert_eq!(hex_string, "48656c6c6f2c20576f726c6421");
}

#[test]
fn test_check_cfg_arg() {
    assert_eq!(check_cfg_arg("bootstrap", None), "--check-cfg=cfg(bootstrap)");
    assert_eq!(
        check_cfg_arg("target_arch", Some(&["s360"])),
        "--check-cfg=cfg(target_arch,values(\"s360\"))"
    );
    assert_eq!(
        check_cfg_arg("target_os", Some(&["nixos", "nix2"])),
        "--check-cfg=cfg(target_os,values(\"nixos\",\"nix2\"))"
    );
}

#[test]
fn test_symlink_dir() {
    let config = TestCtx::new().config("check").no_dry_run().create_config();
    let tempdir = config.tempdir().join(".tmp-dir");
    let link_path = config.tempdir().join(".tmp-link");

    fs::create_dir_all(&tempdir).unwrap();
    symlink_dir(&config, &tempdir, &link_path).unwrap();

    let link_source = fs::read_link(&link_path).unwrap();
    assert_eq!(link_source, tempdir);

    fs::remove_dir(tempdir).unwrap();

    #[cfg(windows)]
    fs::remove_dir(link_path).unwrap();
    #[cfg(not(windows))]
    fs::remove_file(link_path).unwrap();
}

#[test]
fn test_set_file_times_sanity_check() {
    let config = TestCtx::new().config("check").create_config();
    let tempfile = config.tempdir().join(".tmp-file");

    {
        File::create(&tempfile).unwrap().write_all(b"dummy value").unwrap();
        assert!(tempfile.exists());
    }

    // This might only fail on Windows (if file is default read-only then we try to modify file
    // times).
    let unix_epoch = std::time::SystemTime::UNIX_EPOCH;
    let target_time = fs::FileTimes::new().set_accessed(unix_epoch).set_modified(unix_epoch);
    set_file_times(&tempfile, target_time).unwrap();

    let found_metadata = fs::metadata(tempfile).unwrap();
    assert_eq!(found_metadata.accessed().unwrap(), unix_epoch);
    assert_eq!(found_metadata.modified().unwrap(), unix_epoch)
}

#[test]
fn test_submodule_path_of() {
    let submodules = vec!["src/tools/cargo".to_string(), "src/llvm-project".to_string()];

    assert_eq!(submodule_path_of_paths(&submodules, "invalid/path"), None);
    assert_eq!(
        submodule_path_of_paths(&submodules, "src/tools/cargo"),
        Some("src/tools/cargo".to_string())
    );
    assert_eq!(
        submodule_path_of_paths(&submodules, "src/llvm-project"),
        Some("src/llvm-project".to_string())
    );
    // Make sure subdirs are handled properly
    assert_eq!(
        submodule_path_of_paths(&submodules, "src/tools/cargo/random-subdir"),
        Some("src/tools/cargo".to_string())
    );
    // Make sure paths that only share a string prefix with a submodule are not matched.
    assert_eq!(submodule_path_of_paths(&submodules, "src/tools/cargo-vendor"), None);
}

#[test]
fn test_envify() {
    struct Case {
        input: &'static str,
        expected: &'static str,
    }
    let cases = &[
        Case { input: "x86_64-unknown-linux-gnu", expected: "X86_64_UNKNOWN_LINUX_GNU" },
        // Arbitrary target containing `.` from the tier-3 target list.
        Case { input: "thumbv8m.base-none-eabi", expected: "THUMBV8M_BASE_NONE_EABI" },
    ];

    for &Case { input, expected } in cases {
        let actual = envify(input);
        assert_eq!(actual, expected, "input = {input:?}");
    }
}

#[test]
fn test_is_valid_test_suite_arg() {
    let sess = Session::new(TestCtx::new().config("test").create_config());
    let builder = Builder::new(&sess);
    assert!(builder.src.is_absolute());

    let suite = Path::new("tests").join("ui");
    let dir = suite.join("lint");
    let file = dir.join("bad-lint-cap.rs");
    let other_suite = Path::new("tests").join("rustdoc-gui");

    let file_filter = Path::new("lint").join("bad-lint-cap.rs");
    let cases = [
        (&file, TestFilterCategory::Arg(file_filter.to_str().unwrap())),
        (&dir, TestFilterCategory::Arg("lint")),
        (&suite, TestFilterCategory::Fullsuite),
        (&other_suite, TestFilterCategory::Uninteresting),
    ];

    for (relative, expected) in cases {
        for path in [relative.clone(), Path::new(".").join(relative), builder.src.join(relative)] {
            let actual = is_valid_test_suite_arg(&path, &suite, &builder);
            assert_eq!(actual, expected, "path = {path:?}");
        }
    }
}
