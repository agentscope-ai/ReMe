use crate::common::{files, run, run_with, text};
use reme_engine::{RemeErrorCode, RemeOperationLimits};
use serde_json::{Value, json};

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
fn jq_slurp_and_quoted_fields() {
    for chunk in [1, 3, 65536] {
        assert_eq!(
            jq(
                r#"."503"."with space""#,
                r#"{"503":{"with space":118}}"#,
                chunk
            ),
            vec![json!(118)]
        );
        let result = files(
            "jq",
            json!({"program":".","compact":true,"slurp":true}),
            &[("a", "{\"n\":1}\n{\"n\":2}"), ("b", "[3,4]")],
            chunk,
        )
        .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&result.output).unwrap(),
            json!([{"n":1},{"n":2},[3,4]])
        );
        assert_eq!(
            text(
                "jq",
                json!({"program":"length","compact":true,"slurp":true}),
                "",
                chunk
            ),
            "0\n"
        );
    }
    let limits = RemeOperationLimits {
        max_json_value_bytes: 10,
        ..Default::default()
    };
    assert!(
        run_with(
            "jq",
            json!({"program":".","slurp":true}),
            b"\"abcd\"\n\"efgh\"",
            2,
            limits
        )
        .is_err()
    );
}

#[test]
fn jq_slurp_reuses_parser_workspace_and_moves_the_array() {
    let input = "1\n".repeat(60_000);
    let config = json!({"program":"length","slurp":true});
    assert_eq!(text("jq", config.clone(), &input, 65536), "60000\n");

    // Even two copies of the retained values would exceed this budget.
    let result = run_with(
        "jq",
        config.clone(),
        input.as_bytes(),
        4093,
        RemeOperationLimits {
            max_state_bytes: Some(4 * 1024 * 1024),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(result.output, b"60000\n");

    for (data, limits) in [
        (
            input.as_bytes(),
            RemeOperationLimits {
                max_state_bytes: Some(131072),
                ..Default::default()
            },
        ),
        (
            b"[1]".as_slice(),
            RemeOperationLimits {
                max_value_depth: 1,
                ..Default::default()
            },
        ),
        (
            b"".as_slice(),
            RemeOperationLimits {
                max_json_value_bytes: 1,
                ..Default::default()
            },
        ),
    ] {
        let error = run_with("jq", config.clone(), data, 7, limits)
            .err()
            .unwrap();
        assert_eq!(error.code, RemeErrorCode::LimitExceeded);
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
fn jq_optional_iteration_cartesian_values_and_conditionals() {
    assert_eq!(
        jq("[.[]? | .x?]", "[1,{\"x\":2},{}]", 1),
        vec![json!([2, null])]
    );
    assert_eq!(
        jq("[((1,2) + (10,20))]", "null", 1),
        vec![json!([11, 12, 21, 22])]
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
fn jq_comma_binds_before_pipe_and_object_fields_stay_separate() {
    for chunk in [1, 37, 65536] {
        let input = r#"{"a":{"c":1},"b":{"c":2}}"#;
        assert_eq!(jq(".a, .b | .c", input, chunk), vec![json!(1), json!(2)]);
        assert_eq!(
            jq(".[] | .a, .b", r#"[{"a":1,"b":2},{"a":3,"b":4}]"#, chunk),
            vec![json!(1), json!(2), json!(3), json!(4)]
        );
        assert_eq!(
            jq("{a: .a | .c, b: .b | .c}", input, chunk),
            vec![json!({"a":1,"b":2})]
        );
        assert_eq!(
            jq("{a: (.a, .b) | .c, b: 9}", input, chunk),
            vec![json!({"a":1,"b":9}), json!({"a":2,"b":9})]
        );
    }
}

#[test]
fn jq_fallback_streams_many_results_without_using_one_stack_entry_per_result() {
    let input = serde_json::to_vec(&vec![1; 600]).unwrap();
    for chunk in [1, 37, 65536] {
        for stack in [16, 256, 512] {
            let result = run_with(
                "jq",
                json!({"program":".[] // 0","compact":true}),
                &input,
                chunk,
                RemeOperationLimits {
                    max_vm_stack: stack,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(result.output, "1\n".repeat(600).as_bytes());
        }
        assert_eq!(
            jq(".[] // 7", "[false,null,1,false,2]", chunk),
            vec![json!(1), json!(2)]
        );
        assert_eq!(jq(".[] // 7", "[false,null]", chunk), vec![json!(7)]);
        assert_eq!(jq("(.[] // false) // 7", "[]", chunk), vec![json!(7)]);
    }
}

#[test]
fn jq_wide_objects_do_not_use_one_stack_entry_per_field() {
    let fields = (0..600)
        .map(|i| format!("k{i}:{i}"))
        .collect::<Vec<_>>()
        .join(",");
    let program = format!("{{{fields}}}");
    let expected: serde_json::Map<String, Value> =
        (0..600).map(|i| (format!("k{i}"), json!(i))).collect();
    for chunk in [1, 37, 65536] {
        let result = run_with(
            "jq",
            json!({"program":program,"compact":true}),
            b"null",
            chunk,
            RemeOperationLimits {
                max_vm_stack: 16,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&result.output).unwrap(),
            Value::Object(expected.clone())
        );
    }
}

#[test]
fn jq_modulo_converts_operands_to_integers_without_overflow() {
    for chunk in [1, 37, 65536] {
        for (program, expected) in [
            ("5.9 % 2", 1),
            ("-5.9 % 2", -1),
            ("5 % 2.9", 1),
            ("1e30 % 3", 1),
            ("-1e30 % -1", 0),
        ] {
            assert_eq!(jq(program, "null", chunk), vec![json!(expected)]);
        }
        for program in ["5 % 0", "5 % 0.5", "5 % -0.5"] {
            assert_eq!(
                run("jq", json!({"program":program}), b"null", chunk)
                    .err()
                    .unwrap()
                    .code,
                RemeErrorCode::InvalidConfig
            );
        }
    }
}

#[test]
fn jq_identity_before_conditional_keywords_is_not_a_field_access() {
    for chunk in [1, 37, 65536] {
        assert_eq!(
            jq("if . then 1,2 else 3,4 end", "false", chunk),
            vec![json!(3), json!(4)]
        );
        assert_eq!(jq("if . then . else null end", "7", chunk), vec![json!(7)]);
        assert_eq!(
            jq("if . then null else . end", "false", chunk),
            vec![json!(false)]
        );
        assert_eq!(
            jq(".then.else.end", r#"{"then":{"else":{"end":9}}}"#, chunk),
            vec![json!(9)]
        );
    }
}

#[test]
fn jq_numeric_indexes_and_has_truncate_fractional_numbers() {
    for chunk in [1, 37, 65536] {
        assert_eq!(
            jq(".[1.0], .[1.5], .[-1.5]", "[10,20,30]", chunk),
            vec![json!(20), json!(20), json!(30)]
        );
        assert_eq!(
            jq(
                "has(1.0), has(1.5), has(-0.5), has(-1), has(1e30)",
                "[10,20,30]",
                chunk
            ),
            vec![
                json!(true),
                json!(true),
                json!(true),
                json!(false),
                json!(false)
            ]
        );
        assert_eq!(
            text(
                "jq",
                json!({"program":".[$i]","variables":{"i":-1.5},"compact":true}),
                "[10,20,30]",
                chunk
            ),
            "30\n"
        );
    }
}

#[test]
fn jq_sort_keys_remain_charged_until_sorting_finishes() {
    let configuration = json!({
        "program":"sort_by($keys[] | $v)",
        "variables":{"keys":vec![1;50],"v":0},
        "compact":true,
    });
    let input = serde_json::to_vec(&(0..50).rev().collect::<Vec<_>>()).unwrap();
    for chunk in [1, 37, 65536] {
        let limited = run_with(
            "jq",
            configuration.clone(),
            &input,
            chunk,
            RemeOperationLimits {
                max_state_bytes: Some(65536),
                max_vm_stack: 16,
                ..Default::default()
            },
        );
        assert_eq!(limited.err().unwrap().code, RemeErrorCode::LimitExceeded);
        let result = run_with(
            "jq",
            configuration.clone(),
            &input,
            chunk,
            RemeOperationLimits {
                max_state_bytes: Some(262144),
                max_vm_stack: 16,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&result.output).unwrap(),
            serde_json::from_slice::<Value>(&input).unwrap()
        );
    }
}

#[test]
fn jq_json_byte_limits_count_short_control_escapes_exactly() {
    for value in ["\n", "\t", "\r", "\u{8}", "\u{c}", "\u{1}", "北京", "\\"] {
        for data in [json!(value), json!({value: value})] {
            let input = serde_json::to_vec(&data).unwrap();
            for chunk in [1, 37, 65536] {
                let result = run_with(
                    "jq",
                    json!({"program":".","compact":true}),
                    &input,
                    chunk,
                    RemeOperationLimits {
                        max_json_value_bytes: input.len(),
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_eq!(&result.output[..result.output.len() - 1], input);
                assert_eq!(
                    run_with(
                        "jq",
                        json!({"program":"."}),
                        &input,
                        chunk,
                        RemeOperationLimits {
                            max_json_value_bytes: input.len() - 1,
                            ..Default::default()
                        }
                    )
                    .err()
                    .unwrap()
                    .code,
                    RemeErrorCode::LimitExceeded
                );
            }
        }
    }
}

#[test]
fn jq_empty_cartesian_inputs_skip_unreachable_expressions() {
    for chunk in [1, 37, 65536] {
        for program in [
            "{a:empty,b:(1/0)}",
            "{a:1,b:empty,c:.[]}",
            "(1/0) + empty",
            ".[] == empty",
        ] {
            assert!(jq(program, "null", chunk).is_empty());
        }
        assert_eq!(jq("((1/0) + empty) // 7", "null", chunk), vec![json!(7)]);
        assert_eq!(
            jq("(1,2) + (10,20)", "null", chunk),
            vec![json!(11), json!(12), json!(21), json!(22)]
        );
        assert_eq!(
            jq("(10,20) - (1,2)", "null", chunk),
            vec![json!(9.0), json!(19.0), json!(8.0), json!(18.0)]
        );
        assert_eq!(
            run("jq", json!({"program":"empty + (1/0)"}), b"null", chunk)
                .err()
                .unwrap()
                .code,
            RemeErrorCode::InvalidConfig
        );
    }
}
