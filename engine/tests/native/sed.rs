use crate::common::{files, text};
use serde_json::json;

#[test]
fn sed_addresses_substitutions_and_boundaries() {
    for chunk in [1, 4, 65536] {
        assert_eq!(
            text(
                "sed",
                json!({"scripts":["2,3p"],"quiet":true}),
                "a\nb\nc\nd",
                chunk
            ),
            "b\nc\n"
        );
        assert_eq!(
            text(
                "sed",
                json!({"scripts":["s/a/X/g","/DEBUG/d"]}),
                "banana\nDEBUG\nlast",
                chunk
            ),
            "bXnXnX\nlXst"
        );
        assert_eq!(
            text(
                "sed",
                json!({"scripts":["s/(a)(b)/\\2\\1/g"]}),
                "ab ab\n",
                chunk
            ),
            "ba ba\n"
        );
        assert_eq!(
            files(
                "sed",
                json!({"scripts":["2p"],"quiet":true}),
                &[("a", "one"), ("b", "two")],
                chunk
            )
            .unwrap()
            .output,
            b"two"
        );
    }
}

#[test]
fn sed_zero_width_and_ranges_handle_terminal_records() {
    assert_eq!(
        text("sed", json!({"scripts":["s/^/x/g"]}), "ab\n", 1),
        "xab\n"
    );
    assert_eq!(text("sed", json!({"scripts":["s/$/x/g"]}), "ab", 1), "abx");
    assert_eq!(
        text(
            "sed",
            json!({"scripts":["/start/,/end/p"],"quiet":true}),
            "a\nstart\ninside\nend\nz",
            1
        ),
        "start\ninside\nend\n"
    );
    assert_eq!(
        text("sed", json!({"scripts":["2q"]}), "a\nb\nunread\n", 1),
        "a\nb\n"
    );
}

#[test]
fn sed_last_address_and_groups_span_record_and_file_boundaries() {
    for chunk in [1, 3, 65_536] {
        let quiet = |script: &str| json!({"scripts":[script],"quiet":true});
        assert_eq!(text("sed", quiet("2,$p"), "a\nb\nc", chunk), "b\nc");
        assert_eq!(text("sed", quiet("2,$p"), "a", chunk), "");
        assert_eq!(text("sed", quiet("$p"), "", chunk), "");
        assert_eq!(text("sed", quiet("1,2p;$p"), "a\nb", chunk), "a\nb\nb");
        assert_eq!(
            text("sed", quiet("2,3{=;p;}"), "a\nb\nc\nd\n", chunk),
            "2\nb\n3\nc\n"
        );
        assert_eq!(text("sed", quiet("2{1p;2{=;p}}"), "a\nb", chunk), "2\nb");
        assert_eq!(
            files(
                "sed",
                quiet("$p"),
                &[("a", "one\n"), ("b", "two"), ("c", "")],
                chunk
            )
            .unwrap()
            .output,
            b"two"
        );
    }
}
