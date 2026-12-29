use crate::common::*;
use reme_engine::*;
use serde_json::json;

#[test]
fn diff_uses_lf_records_even_when_content_contains_carriage_returns() {
    for chunk in [1, 4, 65536] {
        assert!(multi("diff", empty(), &[b"\xff", b"\xff"], chunk).is_err());
        let result = multi("diff", empty(), &[b"a\rb\r", b"a\rc\r"], chunk).unwrap();
        assert_eq!(result.status, 1);
        assert_eq!(
            result.output,
            b"--- left\n+++ right\n@@ -1 +1 @@\n-a\rb\r\n\\ No newline at end of file\n+a\rc\r\n\\ No newline at end of file\n"
        );
        let result = multi("diff", empty(), &[b"a\r\nb\r\n", b"a\r\nc\r\n"], chunk).unwrap();
        assert_eq!(
            result.output,
            b"--- left\n+++ right\n@@ -1,2 +1,2 @@\n a\r\n-b\r\n+c\r\n"
        );
    }
}

#[test]
fn counts_do_not_depend_on_chunks_or_trailing_lf() {
    for chunk in [1, 2, 7, 65536] {
        let result = run("wc", empty(), b"hello\r\nworld \t\x0b\x0c\xff", chunk).unwrap();
        assert_eq!(
            result.events,
            vec![RemeEvent::Counts {
                lines: 1,
                words: 3,
                bytes: 17
            }]
        );
        assert!(result.output.is_empty());
    }
}
#[test]
fn selection_and_binary_tail() {
    for chunk in [1, 2, 9, 65536] {
        assert_eq!(
            text(
                "line_select",
                json!({"start":2,"end":3}),
                "a\r\nb\nc",
                chunk
            ),
            "b\nc"
        );
        assert_eq!(
            text("head", json!({"count":2}), "a\nb\nc\n", chunk),
            "a\nb\n"
        );
        assert_eq!(text("tail", json!({"count":2}), "a\nb\nc", chunk), "b\nc");
        assert_eq!(
            text(
                "tail",
                json!({"count":2,"from_start":true}),
                "a\nb\nc",
                chunk
            ),
            "b\nc"
        );
        assert_eq!(
            run(
                "tail",
                json!({"count":3,"unit":"bytes"}),
                b"ab\x00cd",
                chunk
            )
            .unwrap()
            .output,
            b"\x00cd"
        );
        assert_eq!(text("head", json!({"count":0}), "unread", chunk), "");
    }
}
#[test]
fn fields_and_adjacent_groups() {
    for chunk in [1, 3, 64] {
        assert_eq!(
            text(
                "cut",
                json!({"ranges":[[1,1],[3,null]],"delimiter":","}),
                "a,b,c,d\nplain\nx,y,z",
                chunk
            ),
            "a,c,d\nplain\nx,z"
        );
        assert_eq!(text("uniq", empty(), "a\na\nb\na\n", chunk), "a\nb\na\n");
        assert_eq!(
            text("uniq", json!({"count":true}), "a\na\nb", chunk),
            "      2 a\n      1 b"
        );
        assert_eq!(
            text("uniq", json!({"only_duplicates":true}), "a\na\nb\n", chunk),
            "a\n"
        );
        assert_eq!(
            text(
                "tr",
                json!({"set1":"[:lower:]","set2":"[:upper:]"}),
                "Hello 中\n",
                chunk
            ),
            "HELLO 中\n"
        );
        assert_eq!(
            text("tr", json!({"set1":" ","squeeze":true}), "a   b  c", chunk),
            "a b c"
        );
        assert_eq!(
            text(
                "nl",
                json!({"number_mode":"all","width":2}),
                "a\n\nb",
                chunk
            ),
            " 1\ta\n 2\t\n 3\tb"
        );
    }
}
#[test]
fn exact_numeric_and_field_sorting() {
    for chunk in [1, 5, 128] {
        assert_eq!(text("sort", empty(), "b\na\nb", chunk), "a\nb\nb\n");
        assert_eq!(
            text(
                "sort",
                json!({"numeric":true}),
                "9007199254740993\n9007199254740992\n-0.2\n-2\n",
                chunk
            ),
            "-2\n-0.2\n9007199254740992\n9007199254740993\n"
        );
        assert_eq!(
            text(
                "sort",
                json!({"delimiter":",","keys":[{"start_field":2,"end_field":2,"numeric":true}]}),
                "a,10\nb,2\nc,1\n",
                chunk
            ),
            "c,1\nb,2\na,10\n"
        );
        assert_eq!(
            text(
                "sort",
                json!({"numeric":true,"unique":true}),
                "2.0\n1\n2\n",
                chunk
            ),
            "1\n2.0\n"
        );
    }
}
#[test]
fn digest_vectors() {
    for chunk in [1, 3, 8192] {
        assert_eq!(
            text("digest", json!({"algorithm":"md5"}), "abc", chunk),
            "900150983cd24fb0d6963f7d28e17f72"
        );
        assert_eq!(
            text("digest", json!({"algorithm":"sha256"}), "abc", chunk),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
#[test]
fn source_generators_and_encoders() {
    assert_eq!(
        text("hex", json!({"columns":128,"group":1}), "a", 1),
        format!("00000000: {:<383}  a\n", "61")
    );
    assert_eq!(
        text(
            "sequence",
            json!({"start":3,"step":-1,"end":1,"separator":","}),
            "",
            1
        ),
        "3,2,1\n"
    );
    assert_eq!(
        text(
            "format",
            json!({"format":"%04d:%s\\n","arguments":["2","hello","3","world"]}),
            "",
            1
        ),
        "0002:hello\n0003:world\n"
    );
    for chunk in [1, 2, 7, 1024] {
        assert_eq!(
            text("base64", json!({"wrap_columns":0}), "hello", chunk),
            "aGVsbG8="
        );
        assert_eq!(
            text("base64", json!({"decode":true}), "aGVs\nbG8=", chunk),
            "hello"
        );
        assert_eq!(
            text("base64", json!({"wrap_columns":3}), "hello", chunk),
            "aGV\nsbG\n8=\n"
        );
        assert_eq!(
            text("hex", json!({"columns":4,"group":2}), "abcdef", chunk),
            "00000000: 6162 6364  abcd\n00000004: 6566       ef\n"
        );
        assert_eq!(text("hex", json!({"plain":true}), "abc", chunk), "616263\n");
        assert_eq!(
            text(
                "hex",
                json!({"plain":true,"reverse":true}),
                "61 62\n63",
                chunk
            ),
            "abc"
        );
    }
}
#[test]
fn demand_driven_merge() {
    for chunk in [1, 3, 128] {
        assert_eq!(
            multi(
                "paste",
                json!({"input_count":2}),
                &[b"a\nb\n", b"1\n"],
                chunk
            )
            .unwrap()
            .output,
            b"a\t1\nb\t\n"
        );
        assert_eq!(
            multi(
                "paste",
                json!({"input_count":2,"serial":true,"delimiters":",;"}),
                &[b"a\nb\nc\n", b"x\n"],
                chunk
            )
            .unwrap()
            .output,
            b"a,b;c\nx\n"
        );
        assert_eq!(
            multi("comm", empty(), &[b"a\nc\n", b"b\nc\n"], chunk)
                .unwrap()
                .output,
            b"a\n\tb\n\t\tc\n"
        );
        assert_eq!(
            multi(
                "comm",
                json!({"suppress_columns":[1,2]}),
                &[b"a\nc\n", b"b\nc\n"],
                chunk
            )
            .unwrap()
            .output,
            b"c\n"
        );
    }
}
#[test]
fn unified_diff_and_missing_newline() {
    let result = multi("diff", empty(), &[b"a\nb", b"a\nc\n"], 1).unwrap();
    assert_eq!(result.status, 1);
    let output = String::from_utf8(result.output).unwrap();
    assert!(output.contains("@@ -1,2 +1,2 @@"));
    assert!(output.contains("-b\n\\ No newline at end of file\n+c\n"));
    assert!(
        multi("diff", empty(), &[b"same", b"same"], 2)
            .unwrap()
            .output
            .is_empty()
    );
}
#[test]
fn search_context_counts_and_file_reset() {
    let result = files(
        "search",
        json!({"pattern":"hit","fixed":true,"context_before":1,"context_after":1}),
        &[("a.md", "before\nhit\nafter\n"), ("b.md", "other\nhit")],
        2,
    )
    .unwrap();
    assert_eq!(result.status, 0);
    assert!(result.events.contains(&RemeEvent::Match {
        path: "a.md".into(),
        line_number: 2,
        text: "hit".into()
    }));
    assert!(result.events.contains(&RemeEvent::Context {
        path: "b.md".into(),
        line_number: 1,
        text: "other".into()
    }));
    let result = files(
        "search",
        json!({"pattern":"x","invert":true,"count_only":true}),
        &[("a", "a\nx\nb")],
        1,
    )
    .unwrap();
    assert_eq!(
        result.events,
        vec![RemeEvent::SearchFile {
            path: "a".into(),
            selected_lines: 2,
            matched_parts: 0,
        }]
    );
}

#[test]
fn search_only_matching_preserves_lines_and_part_counts() {
    for chunk in [1, 4, 65536] {
        let result = files(
            "search",
            json!({"pattern":"ID[0-9]+","only_matching":true,"context_after":1}),
            &[("a", "ID1 ID2\ncontext\nID3"), ("b", "ID4")],
            chunk,
        )
        .unwrap();
        let parts: Vec<_> = result
            .events
            .iter()
            .filter_map(|event| match event {
                RemeEvent::Match {
                    line_number, text, ..
                } => Some((*line_number, text.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(parts, vec![(1, "ID1"), (1, "ID2"), (3, "ID3"), (1, "ID4")]);
        assert!(result.events.contains(&RemeEvent::Context {
            path: "a".into(),
            line_number: 2,
            text: "context".into()
        }));
        assert!(result.events.contains(&RemeEvent::SearchFile {
            path: "a".into(),
            selected_lines: 2,
            matched_parts: 3
        }));
        let counted = files(
            "search",
            json!({"pattern":"ID[0-9]+","only_matching":true,"count_only":true}),
            &[("a", "ID1 ID2\nID3")],
            chunk,
        )
        .unwrap();
        assert_eq!(
            counted.events,
            vec![RemeEvent::SearchFile {
                path: "a".into(),
                selected_lines: 2,
                matched_parts: 3
            }]
        );
    }
    let result = run(
        "search",
        json!({"pattern":"x","only_matching":true}),
        &[b'x'; 2000],
        65536,
    )
    .unwrap();
    assert_eq!(
        result
            .events
            .iter()
            .filter(|event| matches!(event, RemeEvent::Match { .. }))
            .count(),
        2000
    );
}

#[test]
fn search_only_matching_splits_inverted_context_and_bounds_after_context() {
    for (options, input, expected, selected_lines, matched_parts) in [
        (
            json!({"invert":true,"context_before":1,"context_after":1}),
            "ID1 ID2\nhello\nID3 then ID4\nworld\nID5 end",
            "1-ID1\n1-ID2\n2:hello\n3-ID3\n3-ID4\n4:world\n5-ID5\n",
            2,
            2,
        ),
        (
            json!({"max_count":1,"context_after":2}),
            "ID1 ID2\nID3 then ID4\nhello\nID5 end",
            "1:ID1\n1:ID2\n2:ID3\n2:ID4\n3-hello\n",
            2,
            4,
        ),
        (
            json!({"max_count":1,"context_after":2}),
            "ID1 ID2\nhello\nID3 then ID4\nID5 end",
            "1:ID1\n1:ID2\n2-hello\n3:ID3\n3:ID4\n",
            2,
            4,
        ),
    ] {
        for chunk in [1, 65536] {
            for count_only in [false, true] {
                let mut config = options.clone();
                config["pattern"] = json!("ID[0-9]+");
                config["only_matching"] = json!(true);
                config["count_only"] = json!(count_only);
                let result = files("search", config, &[("a", input)], chunk).unwrap();
                let (summary, events) = result.events.split_last().unwrap();
                assert_eq!(
                    summary,
                    &RemeEvent::SearchFile {
                        path: "a".into(),
                        selected_lines,
                        matched_parts,
                    }
                );
                let mut output = String::new();
                for event in events {
                    match event {
                        RemeEvent::Match {
                            line_number, text, ..
                        } => output.push_str(&format!("{line_number}:{text}\n")),
                        RemeEvent::Context {
                            line_number, text, ..
                        } => output.push_str(&format!("{line_number}-{text}\n")),
                        _ => panic!("unexpected search event"),
                    }
                }
                assert_eq!(output, if count_only { "" } else { expected });
            }
        }
    }
}

#[test]
fn search_empty_matches_follow_linux_ripgrep() {
    for (pattern, input, parts) in [
        ("a*", "abc\n", vec!["a", "", ""]),
        ("a*", "中文\n", vec![""; 7]),
        ("a*", "中文", vec![""; 6]),
        ("a*", "🍀\n", vec![""; 5]),
        ("a*", "a中", vec!["a", "", ""]),
        ("a*", "中a🍀\n", vec!["", "", "", "a", "", "", "", ""]),
        ("a*", "\n", vec![""]),
        ("$", "中文\n", vec![""]),
        ("$", "中文", vec!["中文"]),
        ("^|$", "中文", vec![""]),
        ("中|🍀", "中a🍀\n", vec!["中", "🍀"]),
    ] {
        for count_only in [false, true] {
            let mut expected = Vec::new();
            if !count_only {
                for part in &parts {
                    expected.push(RemeEvent::Match {
                        path: "a".into(),
                        line_number: 1,
                        text: (*part).into(),
                    });
                }
            }
            expected.push(RemeEvent::SearchFile {
                path: "a".into(),
                selected_lines: 1,
                matched_parts: parts.len() as u64,
            });
            for chunk in [1, 65536] {
                let result = files(
                    "search",
                    json!({"pattern":pattern,"only_matching":true,"count_only":count_only}),
                    &[("a", input)],
                    chunk,
                )
                .unwrap();
                assert_eq!(result.events, expected, "{pattern:?} on {input:?}");
            }
        }
    }
}

#[test]
fn empty_generators_idle_drains_and_serial_empty_sources() {
    assert_eq!(text("sequence", json!({"start":3,"end":1}), "", 1), "");
    assert_eq!(text("format", json!({"format":""}), "", 1), "");
    assert_eq!(
        multi(
            "paste",
            json!({"input_count":2,"serial":true}),
            &[b"", b"x\n"],
            1
        )
        .unwrap()
        .output,
        b"\nx\n"
    );
}

#[test]
fn printf_integer_precision_and_sign_padding() {
    assert_eq!(
        text(
            "format",
            json!({"format":"%+07.3d|%.0d|%-5.2d","arguments":[12,0,-2]}),
            "",
            1
        ),
        "   +012||-02  "
    );
}

#[test]
fn cut_characters_and_human_numeric_sort() {
    for chunk in [1, 3, 65_536] {
        assert_eq!(
            text(
                "cut",
                json!({"characters":true,"ranges":[[5,null],[1,2],[2,2]]}),
                "中文ab😄\nA\n\nhello",
                chunk
            ),
            "中文😄\nA\n\nheo"
        );
        assert_eq!(
            text(
                "sort",
                json!({"human_numeric":true}),
                "10M x\n1G\n-3K\n2.5M y\n900K\n0\n",
                chunk
            ),
            "-3K\n0\n900K\n2.5M y\n10M x\n1G\n"
        );
    }
}
