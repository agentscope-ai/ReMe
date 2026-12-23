use crate::common::*;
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
