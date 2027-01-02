use std::collections::HashMap;

use super::Llvm;

#[test]
fn cache_key_changes_with_optimize() {
    let mut config = Llvm::default();
    config.optimize = Some(false);
    assert_ne!(Llvm::default().cache_key(), config.cache_key());
}

#[test]
fn cache_key_changes_with_build_config() {
    let mut config = Llvm::default();
    config.build_config = Some(HashMap::from([("A".to_string(), "1".to_string())]));
    assert_ne!(Llvm::default().cache_key(), config.cache_key());
}

#[test]
fn cache_key_sorts_build_config() {
    let mut a = Llvm::default();
    a.build_config = Some(HashMap::from([
        ("B".to_string(), "2".to_string()),
        ("A".to_string(), "1".to_string()),
    ]));
    let mut b = Llvm::default();
    b.build_config = Some(HashMap::from([
        ("A".to_string(), "1".to_string()),
        ("B".to_string(), "2".to_string()),
    ]));
    assert_eq!(a.cache_key(), b.cache_key());
}

#[test]
fn cache_key_treats_empty_build_config_as_none() {
    let mut config = Llvm::default();
    config.build_config = Some(HashMap::new());
    assert_eq!(Llvm::default().cache_key(), config.cache_key());
}

#[test]
fn cache_key_changes_with_bolt_ldflags() {
    let mut config = Llvm::default();
    config.bolt_ldflags = Some("-Wl,-q".to_string());
    assert_ne!(Llvm::default().cache_key(), config.cache_key());
}

#[test]
fn cache_key_ignores_non_build_options() {
    let mut config = Llvm::default();
    config.link_jobs = Some(4);
    config.enable_warnings = Some(true);
    assert_eq!(Llvm::default().cache_key(), config.cache_key());
}

#[test]
fn cache_key_ignores_component_toggles() {
    let mut config = Llvm::default();
    config.enzyme = Some(true);
    config.tpde = Some(true);
    assert_eq!(Llvm::default().cache_key(), config.cache_key());
}
