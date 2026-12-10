mod common;
use common::*;
use reme_engine::*;
use serde_json::{Value, json};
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
fn jq(program: &str, input: &str, chunk: usize) -> Vec<Value> {
    let result = run(
        "jq",
        json!({"program":program,"compact":true}),
        input.as_bytes(),
        chunk,
    )
    .unwrap();
    serde_json::Deserializer::from_slice(&result.output)
        .into_iter::<Value>()
        .map(Result::unwrap)
        .collect()
}
#[test]
fn jq_value_stream_paths_and_pipes() {
    for chunk in [1, 3, 65536] {
        assert_eq!(
            jq(
                ".items[] | select(.enabled) | .name",
                r#"{"items":[{"name":"a","enabled":true},{"name":"b","enabled":false}]}"#,
                chunk
            ),
            vec![json!("a")]
        );
        assert_eq!(
            jq("[.[] | .n * 2]", r#"[{"n":1},{"n":2}]"#, chunk),
            vec![json!([2.0, 4.0])]
        );
        assert_eq!(
            jq(
                "{name, count: (.items | length)}",
                r#"{"name":"n","items":[1,2]}"#,
                chunk
            ),
            vec![json!({"name":"n","count":2})]
        );
        assert_eq!(
            jq(".x", "{\n\"x\": 1\n}\n{\"x\":2}", chunk),
            vec![json!(1), json!(2)]
        );
        assert_eq!(jq("empty // 7", "null", chunk), vec![json!(7)]);
    }
}
#[test]
fn jq_keyed_sort_group_and_variables() {
    assert_eq!(
        jq("sort_by(.n)", r#"[{"n":2},{"n":1}]"#, 2),
        vec![json!([{"n":1},{"n":2}])]
    );
    assert_eq!(
        jq(
            "group_by(.k)",
            r#"[{"k":"a","n":1},{"k":"b","n":2},{"k":"a","n":3}]"#,
            3
        ),
        vec![json!([[{"k":"a","n":1},{"k":"a","n":3}],[{"k":"b","n":2}]])]
    );
    assert_eq!(jq("unique", "[3,1,3,2]", 1), vec![json!([1, 2, 3])]);
    assert_eq!(
        text(
            "jq",
            json!({"program":"$who","variables":{"who":"ReMe"},"null_input":true,"raw_output":true}),
            "",
            1
        ),
        "ReMe\n"
    );
    assert_eq!(
        run(
            "jq",
            json!({"program":"empty","exit_status":true}),
            b"null",
            1
        )
        .unwrap()
        .status,
        4
    );
    assert_eq!(
        run(
            "jq",
            json!({"program":"false","exit_status":true}),
            b"null",
            1
        )
        .unwrap()
        .status,
        1
    );
}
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
fn programs_reject_host_access_and_bound_work() {
    let engine = RemeEngine::new(RemeEngineLimits::default()).unwrap();
    for (op, config) in [
        ("awk", json!({"program":"BEGIN {system(\"touch pwned\")}"})),
        ("jq", json!({"program":"env"})),
        ("sed", json!({"scripts":["w outside"]})),
        ("awk", json!({"program":"{print $0 > \"outside\"}"})),
    ] {
        assert!(
            engine
                .validate(
                    RemeOperation::parse(op).unwrap(),
                    config,
                    RemeOperationLimits::default()
                )
                .is_err()
        );
    }
    let limits = RemeOperationLimits {
        max_vm_steps: 100,
        ..Default::default()
    };
    let error = run_with(
        "awk",
        json!({"program":"BEGIN {while (1) {x++}}"}),
        b"",
        1,
        limits,
    )
    .err()
    .unwrap();
    assert_eq!(error.code, RemeErrorCode::LimitExceeded);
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
fn jq_optional_iteration_cartesian_values_and_conditionals() {
    assert_eq!(
        jq("[.[]? | .x?]", "[1,{\"x\":2},{}]", 1),
        vec![json!([2, null])]
    );
    assert_eq!(
        jq("[((1,2) + (10,20))]", "null", 1),
        vec![json!([11, 21, 12, 22])]
    );
    assert_eq!(
        jq("if .ok then .x else 0 end", "{\"ok\":false,\"x\":7}", 1),
        vec![json!(0)]
    );
    assert_eq!(jq("[false, null, 3] | .[] // 7", "null", 1), vec![json!(3)]);
    assert_eq!(jq("false and (1/0)", "null", 1), vec![json!(false)]);
    assert_eq!(
        jq("{a:(1,2), b:(3,4)}", "null", 1),
        vec![
            json!({"a":1,"b":3}),
            json!({"a":1,"b":4}),
            json!({"a":2,"b":3}),
            json!({"a":2,"b":4})
        ]
    );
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
fn jq_empty_object_fields_release_temporary_collectors() {
    for program in ["{a:empty,b:.}", "{a:.,b:empty,c:.}"] {
        let result = run_with(
            "jq",
            json!({"program":program}),
            "null\n".repeat(1000).as_bytes(),
            65536,
            RemeOperationLimits {
                max_state_bytes: Some(262144),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(result.output.is_empty());
    }
    let input = format!("[{}null]", "null,".repeat(1000));
    let result = run_with(
        "jq",
        json!({"program":"[.[] | {a:empty,b:.}]","compact":true}),
        input.as_bytes(),
        65536,
        RemeOperationLimits {
            max_state_bytes: Some(524288),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(result.output, b"[]\n");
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
