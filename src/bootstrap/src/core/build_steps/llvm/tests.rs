use std::collections::HashMap;
use std::path::Path;

use super::llvm_build_config_stamp;
use crate::utils::build_stamp::BuildStamp;

#[test]
fn empty_build_config_keeps_existing_stamp() {
    let stamp = BuildStamp::new(Path::new("."))
        .add_stamp("hash")
        .add_stamp(llvm_build_config_stamp(&HashMap::new()));

    assert_eq!(stamp.stamp(), "hash");
}

#[test]
fn llvm_build_config_stamp_is_deterministic() {
    assert_eq!(llvm_build_config_stamp(&HashMap::new()), "");

    let config = HashMap::from([
        ("CMAKE_INSTALL_RPATH_USE_LINK_PATH".to_string(), "ON".to_string()),
        ("CMAKE_BUILD_TYPE".to_string(), "Release".to_string()),
    ]);

    assert_eq!(
        llvm_build_config_stamp(&config),
        r#"[("CMAKE_BUILD_TYPE", "Release"), ("CMAKE_INSTALL_RPATH_USE_LINK_PATH", "ON")]"#
    );
}
