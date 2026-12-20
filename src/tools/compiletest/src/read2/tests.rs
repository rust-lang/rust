use std::iter;

use expect_test::expect;

use super::TruncatingOutput;

#[test]
fn test_abbreviate_short_string() {
    let mut out = TruncatingOutput::new();
    out.extend(b"Hello world!");
    assert_eq!(b"Hello world!", &*out.into_bytes());
}

#[test]
fn test_abbreviate_short_string_multiple_steps() {
    let mut out = TruncatingOutput::new();

    out.extend(b"Hello ");
    out.extend(b"world!");

    assert_eq!(b"Hello world!", &*out.into_bytes());
}

#[test]
fn test_abbreviate_long_string() {
    let payload = iter::repeat_n(".\n", 1024).collect::<String>();

    let mut out = TruncatingOutput::new();
    for _ in 0..10 {
        out.extend(payload.as_bytes());
    }

    let out = out.into_bytes();
    let out_compact = String::from_utf8_lossy(&out).replace(&payload, "{{payload}}\n");

    let expected = expect![[r#"
        <<<<<< TRUNCATED, SHOWING THE FIRST 5120 LINES >>>>>>

        {{payload}}
        {{payload}}
        {{payload}}
        {{payload}}
        {{payload}}

        <<<<<< TRUNCATED, DROPPED 10240 BYTES >>>>>>"#]];
    expected.assert_eq(&out_compact);
}
