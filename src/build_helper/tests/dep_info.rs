use build_helper::dep_info::MakeDepInfo;
use camino::Utf8PathBuf;
use indexmap::IndexSet;

#[test]
fn make_dep_info_keeps_unique_utf8_paths_in_encounter_order() {
    let dep_info: MakeDepInfo =
        "build/a.o: src/東京.rs src/a.rs src/東京.rs\nbuild/a.d: src/a.rs src/café.rs\n"
            .parse()
            .unwrap();

    assert_eq!(
        dep_info.0.into_iter().collect::<Vec<_>>(),
        vec![
            Utf8PathBuf::from("src/東京.rs"),
            Utf8PathBuf::from("src/a.rs"),
            Utf8PathBuf::from("src/café.rs"),
        ]
    );
}

#[test]
fn make_dep_info_parses_escaped_spaces_as_exact_paths() {
    let dep_info: MakeDepInfo =
        "build/consumer\\ output.o: build/liba.rmeta build/nested\\ dir/libb.rmeta\n"
            .parse()
            .unwrap();

    assert_eq!(
        dep_info,
        MakeDepInfo(IndexSet::from_iter([
            Utf8PathBuf::from("build/liba.rmeta"),
            Utf8PathBuf::from("build/nested dir/libb.rmeta"),
        ]))
    );
}

#[test]
fn make_dep_info_keeps_hash_and_dollar_inside_paths() {
    let dep_info: MakeDepInfo = "build/a.o: src/has#hash.rs src/has$dollar.rs\n".parse().unwrap();

    assert_eq!(
        dep_info,
        MakeDepInfo(IndexSet::from_iter([
            Utf8PathBuf::from("src/has#hash.rs"),
            Utf8PathBuf::from("src/has$dollar.rs"),
        ]))
    );
}

#[test]
fn make_dep_info_reads_file_rules_and_ignores_env_dep_comments() {
    let dep_info: MakeDepInfo =
        "build/a.d: src/lib.rs src/module.rs\n\nsrc/lib.rs:\nsrc/module.rs:\n\n# env-dep:KEY=value\n"
            .parse()
            .unwrap();

    assert_eq!(
        dep_info,
        MakeDepInfo(IndexSet::from_iter([
            Utf8PathBuf::from("src/lib.rs"),
            Utf8PathBuf::from("src/module.rs"),
        ]))
    );
}

#[test]
fn make_dep_info_accepts_crlf_line_endings() {
    let dep_info: MakeDepInfo = "build/a.o: src/lib.rs src/module.rs\r\n".parse().unwrap();

    assert_eq!(
        dep_info,
        MakeDepInfo(IndexSet::from_iter([
            Utf8PathBuf::from("src/lib.rs"),
            Utf8PathBuf::from("src/module.rs"),
        ]))
    );
}

#[test]
fn make_dep_info_separates_windows_targets_from_verbatim_prerequisites() {
    let dep_info: MakeDepInfo =
        "C:\\build\\a.o: \\\\?\\C:\\src\\lib.rs C:\\build\\liba.rmeta\n".parse().unwrap();

    assert_eq!(
        dep_info,
        MakeDepInfo(IndexSet::from_iter([
            Utf8PathBuf::from("\\\\?\\C:\\src\\lib.rs"),
            Utf8PathBuf::from("C:\\build\\liba.rmeta"),
        ]))
    );
}

#[test]
fn make_dep_info_accepts_a_leading_hash_in_targets() {
    let dep_info: MakeDepInfo = "\\#out/a.o: src/lib.rs\n".parse().unwrap();

    assert_eq!(dep_info, MakeDepInfo(IndexSet::from_iter([Utf8PathBuf::from("src/lib.rs")])));
}

#[test]
fn make_dep_info_accepts_a_leading_hash_in_file_rules() {
    let dep_info: MakeDepInfo = "a.o: #src/has#hash.rs\n\\#src/has\\#hash.rs:\n".parse().unwrap();

    assert_eq!(dep_info, MakeDepInfo(IndexSet::from_iter([Utf8PathBuf::from("#src/has#hash.rs")])));
}

#[test]
fn make_dep_info_keeps_a_backslash_before_a_hash() {
    let dep_info: MakeDepInfo = "a.o: src\\#hash.rs\n".parse().unwrap();

    assert_eq!(dep_info, MakeDepInfo(IndexSet::from_iter([Utf8PathBuf::from("src\\#hash.rs")])));
}

#[test]
fn make_dep_info_accepts_escaped_separators_in_targets() {
    let dep_info: MakeDepInfo = "out/a\\:\\ b.o: src/lib.rs src/c:\\ d.rs\n".parse().unwrap();

    assert_eq!(
        dep_info,
        MakeDepInfo(IndexSet::from_iter([
            Utf8PathBuf::from("src/lib.rs"),
            Utf8PathBuf::from("src/c: d.rs"),
        ]))
    );
}

#[test]
fn make_dep_info_ignores_checksum_comments() {
    let dep_info: MakeDepInfo =
        "a.o: src/lib.rs\n# checksum:blake3=00 file_len:1 src/lib.rs\n".parse().unwrap();

    assert_eq!(dep_info, MakeDepInfo(IndexSet::from_iter([Utf8PathBuf::from("src/lib.rs")])));
}

#[test]
fn make_dep_info_keeps_windows_paths_in_file_rules() {
    let dep_info: MakeDepInfo =
        "C:\\a.o: C:\\src\\my\\ lib.rs\nC:\\src\\my\\ lib.rs:\n".parse().unwrap();

    assert_eq!(
        dep_info,
        MakeDepInfo(IndexSet::from_iter([Utf8PathBuf::from("C:\\src\\my lib.rs")]))
    );
}

#[test]
fn make_dep_info_rejects_a_rule_without_a_separator() {
    assert!("src/lib.rs\n".parse::<MakeDepInfo>().is_err());
    assert!("src/lib.rs\\:\n".parse::<MakeDepInfo>().is_err());
}

#[test]
fn make_dep_info_round_trips_generated_paths() {
    fn target(path: &str) -> String {
        let mut escaped = String::new();
        let mut backslashes = 0;
        for character in path.chars() {
            match character {
                ' ' | '\t' | '#' | ':' => {
                    escaped.extend(std::iter::repeat_n('\\', backslashes + 1));
                }
                '$' => escaped.push('$'),
                _ => {}
            }
            backslashes = if character == '\\' { backslashes + 1 } else { 0 };
            escaped.push(character);
        }
        escaped.extend(std::iter::repeat_n('\\', backslashes));
        escaped
    }

    let mut paths = vec![String::new()];
    for start in 0.. {
        let Some(path) = paths.get(start).cloned() else { break };
        if path.chars().count() < 4 {
            paths.extend(['a', ' ', '\t', '#', ':', '$', '\\'].map(|next| format!("{path}{next}")));
        }
    }
    paths.retain(|path| !path.is_empty());

    for path in &paths {
        let target = target(path);
        let prerequisite = path.replace(' ', r"\ ");
        let input = format!(
            "{target}: {prerequisite} z.rs\n\n{target}:\nz.rs:\n\n\
             # env-dep:KEY=a: b\n# checksum:blake3=00 file_len:1 {prerequisite}\n"
        );
        assert_eq!(
            input.parse(),
            Ok(MakeDepInfo(IndexSet::from_iter([
                Utf8PathBuf::from(path),
                Utf8PathBuf::from("z.rs"),
            ]))),
            "{input:?}"
        );
    }
}
