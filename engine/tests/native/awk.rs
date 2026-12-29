use crate::common::{files, run_with, text};
use reme_engine::RemeOperationLimits;
use serde_json::json;

#[test]
fn awk_fields_aggregation_and_file_state() {
    for chunk in [1, 5, 65536] {
        assert_eq!(
            text(
                "awk",
                json!({"program":"$2 > 100 {sum += $2; print $1} END {print sum}","field_separator":","}),
                "a,101\nb,9\nc,200",
                chunk
            ),
            "a\nc\n301\n"
        );
        assert_eq!(
            text(
                "awk",
                json!({"program":"BEGIN {print \"start\"} {print NR, NF, $1} END {print \"end\"}"}),
                "a b\nc\n",
                chunk
            ),
            "start\n1 2 a\n2 1 c\nend\n"
        );
        assert_eq!(
            files(
                "awk",
                json!({"program":"{print FILENAME, NR, FNR, $1}"}),
                &[("a", "first"), ("b", "second\n")],
                chunk
            )
            .unwrap()
            .output,
            b"a 1 1 first\nb 2 1 second\n"
        );
    }
}

#[test]
fn awk_control_arrays_and_functions() {
    assert_eq!(
        text(
            "awk",
            json!({"program":"BEGIN {for (i=0; i<5; i++) {if (i==2) continue; if (i==4) break; print i}}"}),
            "",
            1
        ),
        "0\n1\n3\n"
    );
    assert_eq!(
        text(
            "awk",
            json!({"program":"{count[$1]++} END {for (k in count) print k, count[k]}"}),
            "b\na\nb\n",
            2
        ),
        "a 1\nb 2\n"
    );
    assert_eq!(
        text(
            "awk",
            json!({"program":"{gsub(/a/, \"X\"); print toupper($0)}"}),
            "banana\n",
            1
        ),
        "BXNXNX\n"
    );
    assert_eq!(
        text(
            "awk",
            json!({"program":"BEGIN {n=split(\"a,b,c\", a, \",\"); print n, a[2]; print substr(\"北京abc\",2,2); print index(\"北京abc\",\"a\")}"}),
            "",
            1
        ),
        "3 b\n京a\n3\n"
    );
    assert_eq!(
        text(
            "awk",
            json!({"program":"BEGIN {print \"begin\"; exit 7} END {print \"end\"}"}),
            "",
            1
        ),
        "begin\nend\n"
    );
}

#[test]
fn awk_short_circuits_updates_fields_and_preserves_input_numeric_strings() {
    assert_eq!(
        text(
            "awk",
            json!({"program":"BEGIN {x=0; if (0 && ++x) print \"bad\"; if (1 || ++x) print x} {NF=2; $2=\"next\"; print $0; $0=\"one two three\"; print NF, $3}"}),
            "001 old extra\n",
            1
        ),
        "0\n001 next\n3 three\n"
    );
    assert_eq!(
        text(
            "awk",
            json!({"program":"{if ($1) print \"yes\"; else print \"no\"; print $1 == \"001\", $1 == 1}"}),
            "001\n0\n",
            1
        ),
        "yes\n1 1\nno\n0 0\n"
    );
    assert_eq!(
        text(
            "awk",
            json!({"program":"{if ($1 == \"skip\") next; print NR, $0} END {print NR}"}),
            "skip\nkeep\n",
            1
        ),
        "2 keep\n2\n"
    );
}

#[test]
fn awk_printf_coerces_numeric_values_and_does_not_repeat() {
    assert_eq!(
        text(
            "awk",
            json!({"program":"BEGIN {printf \"%d|%.1f|%s\", 2.9, \"3.14x\", \"001\", \"ignored\"}"}),
            "",
            1
        ),
        "2|3.1|001"
    );
}

#[test]
fn awk_reuses_the_field_buffer_budget() {
    assert_eq!(
        text(
            "awk",
            json!({"program":"{$1=\"next\"; print NF, $0}"}),
            "a b c\n",
            1
        ),
        "3 next b c\n"
    );
    let result = run_with(
        "awk",
        json!({"program":"BEGIN {for(i=0;i<5000;i++) {NF=2; NF=0}; print \"ok\"}"}),
        b"",
        1,
        RemeOperationLimits {
            max_state_bytes: Some(262144),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(result.output, b"ok\n");
}

#[test]
fn awk_printf_preserves_decoded_backslashes() {
    for (program, expected) in [
        (r#"BEGIN {printf "\\n"}"#, r"\n"),
        (r#"BEGIN {printf "C:\\temp\\file"}"#, r"C:\temp\file"),
        (r#"BEGIN {printf "a\\\\b:%d", 7}"#, r"a\\b:7"),
    ] {
        assert_eq!(text("awk", json!({"program":program}), "", 1), expected);
    }
}

#[test]
fn awk_postfix_updates_the_field_unless_the_index_is_parenthesized() {
    for chunk in [1, 37, 65536] {
        for (program, expected) in [
            ("BEGIN {i=1} {print $i++, i; print $0}", "10 1\n11 20\n"),
            ("BEGIN {i=1} {print $i--, i; print $0}", "10 1\n9 20\n"),
            ("{print $1++; print $0}", "10\n11 20\n"),
            ("{print $1--; print $0}", "10\n9 20\n"),
            ("BEGIN {i=1} {print $(i++), i; print $0}", "10 2\n10 20\n"),
            ("BEGIN {i=1} {print ++$i, i; print $0}", "11 1\n11 20\n"),
        ] {
            assert_eq!(
                text("awk", json!({"program":program}), "10 20\n", chunk),
                expected
            );
        }
    }
}

#[test]
fn awk_empty_input_has_no_fields_for_any_separator() {
    for chunk in [1, 37, 65536] {
        for separator in [" ", "", ",", ",+"] {
            assert_eq!(
                text(
                    "awk",
                    json!({"program":"{print NF}","field_separator":separator}),
                    "\n",
                    chunk
                ),
                "0\n"
            );
            assert_eq!(
                text(
                    "awk",
                    json!({"program":"BEGIN {a[1]=9; print split(\"\",a,s), (1 in a)}", "assignments":{"s":separator}}),
                    "",
                    chunk
                ),
                "0 0\n"
            );
        }
        assert_eq!(
            text(
                "awk",
                json!({"program":"{print NF}","field_separator":","}),
                ",\n",
                chunk
            ),
            "2\n"
        );
    }
}

#[test]
fn awk_empty_fields_are_strings_and_uninitialized_values_keep_both_types() {
    for chunk in [1, 37, 65536] {
        assert_eq!(
            text(
                "awk",
                json!({"program":"{print ($1==0), ($1==\"\"), ($3==0)}","field_separator":","}),
                ",1\n",
                chunk
            ),
            "0 1 0\n"
        );
        assert_eq!(
            text(
                "awk",
                json!({"program":"BEGIN {split(\",1\",a,\",\"); print (a[1]==0), (a[1]==\"\"), (x==0), (x==\"\"), (a[3]==0), (a[3]==\"\")}"}),
                "",
                chunk
            ),
            "0 1 1 1 1 1\n"
        );
    }
}

#[test]
fn awk_regex_separators_ignore_zero_width_matches() {
    for chunk in [1, 37, 65536] {
        for (separator, input, expected) in [
            ("a*", "bbb\n", "1 [bbb] []\n"),
            ("a*", "bbabb\n", "2 [bb] [bb]\n"),
            ("^|,", "a,b\n", "2 [a] [b]\n"),
            (",+", ",a,\n", "3 [] [a]\n"),
        ] {
            assert_eq!(
                text(
                    "awk",
                    json!({"program":"{print NF, \"[\" $1 \"]\", \"[\" $2 \"]\"}","field_separator":separator}),
                    input,
                    chunk
                ),
                expected
            );
        }
        assert_eq!(
            text(
                "awk",
                json!({"program":"BEGIN {n=split(\"bbb\",a,/a*/); print n, a[1]}"}),
                "",
                chunk
            ),
            "1 bbb\n"
        );
    }
}
