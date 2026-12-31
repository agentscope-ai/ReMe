use crate::common::*;
use reme_engine::*;
use serde_json::json;
use std::sync::{Arc, Barrier};

#[test]
fn structured_events_preserve_long_records_and_small_batch_targets() {
    for length in [12000, 262143] {
        let input = format!("{}\n", "x".repeat(length));
        let result = run("search", json!({"pattern":"x"}), input.as_bytes(), 65536).unwrap();
        assert!(matches!(&result.events[0], RemeEvent::Match { text, .. } if text.len() == length));
        assert_eq!(result.events.len(), 2);
    }
    let engine = RemeEngine::new(RemeEngineLimits {
        output_chunk_bytes: 1,
        ..Default::default()
    })
    .unwrap();
    let mut stream = open(&engine, "wc");
    stream.feed(b"a\n").unwrap();
    let batch = stream.finish().unwrap();
    assert_eq!(
        batch.events,
        vec![RemeEvent::Counts {
            lines: 1,
            words: 1,
            bytes: 2
        }]
    );
    assert_eq!(batch.status, Some(0));
}

fn open(engine: &RemeEngine, operation: &str) -> RemeStream {
    engine
        .open(
            RemeOperation::parse(operation).unwrap(),
            empty(),
            Default::default(),
        )
        .unwrap()
}
#[test]
fn partial_consumption_backpressure_and_once_only_eof() {
    let engine = RemeEngine::new(RemeEngineLimits {
        work_per_step: 2,
        output_chunk_bytes: 1,
        ..Default::default()
    })
    .unwrap();
    let mut stream = open(&engine, "head");
    let batch = stream.feed(b"abc\nmore").unwrap();
    assert_eq!(batch.consumed, 2);
    assert!(batch.output.is_empty());
    let batch = stream.feed(b"c\nmore").unwrap();
    assert_eq!(batch.consumed, 2);
    assert_eq!(batch.output, b"a");
    assert!(batch.busy);
    assert_eq!(
        stream.feed(b"new").unwrap_err().code,
        RemeErrorCode::InvalidState
    );
    let mut output = batch.output;
    while {
        let batch = stream.drain().unwrap();
        assert!(batch.output.len() <= 1);
        output.extend(batch.output);
        batch.busy
    } {}
    assert_eq!(output, b"abc\n");
    assert_eq!(stream.finish().unwrap().status, Some(0));
    assert!(stream.finish().is_err());
    assert!(stream.feed(b"late").is_err());
    stream.close();
    stream.close();
    assert_eq!(engine.allocated_bytes(), 0);
    assert_eq!(engine.active_streams(), 0);
}
#[test]
fn errors_drop_all_operation_state_and_failed_open_returns_slot() {
    let engine = RemeEngine::new(Default::default()).unwrap();
    for _ in 0..30 {
        assert!(
            engine
                .open(
                    RemeOperation::Search,
                    json!({"pattern":"["}),
                    Default::default()
                )
                .is_err()
        );
        assert_eq!(engine.active_streams(), 0);
        assert_eq!(engine.allocated_bytes(), 0);
    }
    let limits = RemeOperationLimits {
        max_record_bytes: 3,
        ..Default::default()
    };
    let mut stream = engine.open(RemeOperation::Uniq, empty(), limits).unwrap();
    assert_eq!(
        stream.feed(b"1234").unwrap_err().code,
        RemeErrorCode::LimitExceeded
    );
    assert_eq!(engine.active_streams(), 0);
    assert_eq!(engine.allocated_bytes(), 0);
    assert!(stream.drain().is_err());
}
#[test]
fn cancel_drop_and_engine_close_have_explicit_lifetimes() {
    let engine = RemeEngine::new(Default::default()).unwrap();
    {
        let mut stream = open(&engine, "sort");
        stream.feed(b"b\na\n").unwrap();
        assert!(engine.allocated_bytes() > 0);
        stream.cancel();
        assert_eq!(engine.allocated_bytes(), 0);
        assert_eq!(engine.active_streams(), 0);
        assert_eq!(stream.drain().unwrap_err().code, RemeErrorCode::Cancelled);
        stream.close();
    }
    assert_eq!(engine.active_streams(), 0);
    let mut stream = open(&engine, "wc");
    engine.close();
    engine.close();
    assert_eq!(
        stream.feed(b"x").unwrap_err().code,
        RemeErrorCode::EngineClosed
    );
    assert!(
        engine
            .open(RemeOperation::Wc, empty(), Default::default())
            .is_err()
    );
    stream.close();
    assert_eq!(engine.allocated_bytes(), 0);
}

#[test]
fn cancellation_returns_the_stream_slot_before_the_handle_is_closed() {
    let engine = RemeEngine::new(RemeEngineLimits {
        max_streams: 1,
        ..Default::default()
    })
    .unwrap();
    let mut cancelled = open(&engine, "sort");
    cancelled.cancel();
    let next = open(&engine, "wc");
    cancelled.close();
    assert_eq!(engine.active_streams(), 1);
    drop(next);
    assert_eq!(engine.active_streams(), 0);
}
#[test]
fn validate_compiles_but_does_not_run_begin_or_generators() {
    let engine = RemeEngine::new(Default::default()).unwrap();
    let limits = RemeOperationLimits {
        max_vm_steps: 1,
        ..Default::default()
    };
    engine
        .validate(
            RemeOperation::Awk,
            json!({"program":"BEGIN {while (1) print 42}"}),
            limits,
        )
        .unwrap();
    engine
        .validate(
            RemeOperation::Sequence,
            json!({"end":"10000000000000000000000000"}),
            Default::default(),
        )
        .unwrap();
    assert_eq!(engine.allocated_bytes(), 0);
    assert_eq!(engine.active_streams(), 0);
    assert!(
        engine
            .validate(
                RemeOperation::Wc,
                json!({"unknown":true}),
                Default::default()
            )
            .is_err()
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
fn output_record_sort_diff_and_program_limits_are_enforced() {
    for (operation, configuration, input, limits) in [
        (
            "head",
            empty(),
            b"abcd\n".as_slice(),
            RemeOperationLimits {
                max_output_bytes: 3,
                ..Default::default()
            },
        ),
        (
            "sort",
            empty(),
            b"abcd\n",
            RemeOperationLimits {
                max_sort_bytes: 3,
                ..Default::default()
            },
        ),
        (
            "sort",
            empty(),
            b"a\nb\n",
            RemeOperationLimits {
                max_sort_records: 1,
                ..Default::default()
            },
        ),
        (
            "sequence",
            json!({"end":3}),
            b"",
            RemeOperationLimits {
                max_generated_records: 2,
                ..Default::default()
            },
        ),
        (
            "jq",
            json!({"program":"."}),
            b"{\"a\":[1,2]}",
            RemeOperationLimits {
                max_value_depth: 1,
                ..Default::default()
            },
        ),
        (
            "awk",
            json!({"program":"BEGIN {for(i=0;i<100;i++) a[i]=i}"}),
            b"",
            RemeOperationLimits {
                max_state_bytes: Some(3000),
                ..Default::default()
            },
        ),
    ] {
        assert_eq!(
            run_with(operation, configuration, input, 1, limits)
                .err()
                .unwrap()
                .code,
            RemeErrorCode::LimitExceeded,
            "{operation}"
        );
    }
    let engine = RemeEngine::new(Default::default()).unwrap();
    let mut stream = engine
        .open(
            RemeOperation::Diff,
            empty(),
            RemeOperationLimits {
                max_diff_bytes: 3,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        stream.feed_input(0, b"abcd").unwrap_err().code,
        RemeErrorCode::LimitExceeded
    );
    assert_eq!(engine.allocated_bytes(), 0);
}
#[test]
fn aggregate_budget_and_stream_count_are_atomic_across_threads() {
    let engine = RemeEngine::new(RemeEngineLimits {
        max_streams: 2,
        ..Default::default()
    })
    .unwrap();
    let first = open(&engine, "wc");
    let second = open(&engine, "wc");
    assert!(
        engine
            .open(RemeOperation::Wc, empty(), Default::default())
            .is_err()
    );
    drop((first, second));
    assert_eq!(engine.allocated_bytes(), 0);

    let engine = RemeEngine::new(RemeEngineLimits {
        max_streams: 32,
        max_state_bytes: 1600,
        max_total_state_bytes: 1600,
        ..Default::default()
    })
    .unwrap();
    let barrier = Arc::new(Barrier::new(9));
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let engine = engine.clone();
            let barrier = barrier.clone();
            scope.spawn(move || {
                let stream = engine.open(RemeOperation::Wc, empty(), Default::default());
                barrier.wait();
                assert!(engine.allocated_bytes() <= 1600);
                barrier.wait();
                drop(stream);
            });
        }
        barrier.wait();
        assert!(engine.active_streams() < 8);
        assert!(engine.allocated_bytes() <= 1600);
        barrier.wait();
    });
    assert_eq!(engine.allocated_bytes(), 0);
    assert_eq!(engine.active_streams(), 0);
}
#[test]
fn logical_files_never_splice_unterminated_json_or_records() {
    assert!(
        files(
            "jq",
            json!({"program":"."}),
            &[("a", "{\"x\":"), ("b", "1}")],
            1
        )
        .is_err()
    );
    let result = files(
        "search",
        json!({"pattern":"x","files_with_matches":true}),
        &[("a", "x\nunread\n"), ("b", "x")],
        1,
    )
    .unwrap();
    assert_eq!(
        result.events,
        vec![
            RemeEvent::SearchFile {
                path: "a".into(),
                selected_lines: 1,
                matched_parts: 0,
            },
            RemeEvent::SearchFile {
                path: "b".into(),
                selected_lines: 1,
                matched_parts: 0,
            }
        ]
    );
    assert_eq!(
        files(
            "awk",
            json!({"program":"BEGIN {print \"b\"} END {print \"e\"}"}),
            &[("a", ""), ("b", "")],
            1
        )
        .unwrap()
        .output,
        b"b\ne\n"
    );
}
#[test]
fn small_tail_does_not_retain_a_large_input_chunk() {
    let engine = RemeEngine::new(Default::default()).unwrap();
    let mut stream = engine
        .open(
            RemeOperation::Tail,
            json!({"count":3,"unit":"bytes"}),
            RemeOperationLimits {
                max_state_bytes: Some(4096),
                ..Default::default()
            },
        )
        .unwrap();
    let input = vec![b'x'; 20000];
    assert_eq!(stream.feed(&input).unwrap().consumed, input.len());
    let batch = stream.finish().unwrap();
    assert_eq!(batch.output, b"xxx");
    assert_eq!(batch.status, Some(0));
    stream.close();
    assert_eq!(engine.allocated_bytes(), 0);
}

#[test]
fn programs_batch_records_without_losing_output_or_stop_boundaries() {
    fn collect_output(stream: &mut RemeStream, mut batch: RemeBatch, output: &mut Vec<u8>) {
        loop {
            output.extend_from_slice(&batch.output);
            if !batch.busy {
                break;
            }
            batch = stream.drain().unwrap();
        }
    }
    let engine = RemeEngine::new(Default::default()).unwrap();
    for (operation, configuration, record, expected) in [
        ("awk", json!({"program":"{print $2}"}), "a b\n", "b\n"),
        ("sed", json!({"scripts":["s/a/b/g"]}), "a\n", "b\n"),
        (
            "jq",
            json!({"program":"., . + 1","compact":true}),
            "1\n",
            "1\n2\n",
        ),
    ] {
        let mut stream = engine
            .open(
                RemeOperation::parse(operation).unwrap(),
                configuration,
                Default::default(),
            )
            .unwrap();
        let input = record.repeat(100);
        let mut result = Vec::new();
        let initial = stream.drain().unwrap();
        collect_output(&mut stream, initial, &mut result);
        let batch = stream.feed(input.as_bytes()).unwrap();
        assert!(batch.consumed > record.len(), "{operation}");
        let mut offset = batch.consumed;
        collect_output(&mut stream, batch, &mut result);
        while offset < input.len() {
            let batch = stream.feed(&input.as_bytes()[offset..]).unwrap();
            offset += batch.consumed;
            collect_output(&mut stream, batch, &mut result);
        }
        let batch = stream.finish().unwrap();
        collect_output(&mut stream, batch, &mut result);
        assert_eq!(result, expected.repeat(100).as_bytes());
        stream.close();
    }
    for (operation, configuration) in [
        ("sed", json!({"scripts":["q"]})),
        ("awk", json!({"program":"{print; exit}"})),
    ] {
        let mut stream = engine
            .open(
                RemeOperation::parse(operation).unwrap(),
                configuration,
                Default::default(),
            )
            .unwrap();
        let initial = stream.drain().unwrap();
        collect_output(&mut stream, initial, &mut Vec::new());
        let batch = stream.feed(b"first\nunread\n").unwrap();
        assert_eq!(batch.consumed, 6);
        assert_eq!(batch.output, b"first\n");
        assert_eq!(batch.stop_scope, Some(RemeStopScope::Operation));
        stream.close();
    }
    assert_eq!(engine.allocated_bytes(), 0);
}

#[test]
fn nested_sort_resumes_with_a_single_work_unit() {
    let engine = RemeEngine::new(RemeEngineLimits {
        work_per_step: 1,
        output_chunk_bytes: 1,
        ..Default::default()
    })
    .unwrap();
    for (operation, configuration, input, expected) in [
        (
            "jq",
            json!({"program":"sort","compact":true}),
            "[3,1,2]\n",
            "[1,2,3]\n",
        ),
        ("sort", empty(), "3\n1\n2\n", "1\n2\n3\n"),
    ] {
        let mut stream = engine
            .open(
                RemeOperation::parse(operation).unwrap(),
                configuration,
                Default::default(),
            )
            .unwrap();
        let mut output = Vec::new();
        let mut offset = 0;
        let mut finishing = false;
        let mut batch = stream.drain().unwrap();
        for _ in 0..1000 {
            assert!(batch.output.len() <= 1);
            output.extend_from_slice(&batch.output);
            if batch.busy {
                batch = stream.drain().unwrap();
            } else if finishing {
                assert_eq!(batch.status, Some(0));
                break;
            } else if offset < input.len() {
                batch = stream.feed(&input.as_bytes()[offset..]).unwrap();
                assert!(batch.consumed <= 1);
                offset += batch.consumed;
            } else {
                finishing = true;
                batch = stream.finish().unwrap();
            }
        }
        assert_eq!(batch.status, Some(0));
        assert_eq!(output, expected.as_bytes());
        stream.close();
    }
    assert_eq!(engine.allocated_bytes(), 0);
}
#[test]
fn malformed_programs_and_data_return_errors_without_panics() {
    for program in [
        "(",
        ".a |",
        "[1,",
        "if true then 1",
        "import \"x\"",
        ".[] | input",
        "$ENV",
        "recurse",
    ] {
        assert!(
            run("jq", json!({"program":program}), b"{}", 1).is_err(),
            "{program}"
        );
    }
    for input in [
        b"[".as_slice(),
        b"{\"x\":}",
        b"\"\xff\"",
        b"1e9999",
        b"true false nonsense",
    ] {
        assert!(run("jq", json!({"program":"."}), input, 1).is_err());
    }
    for (operation, configuration, input) in [
        ("base64", json!({"decode":true}), "a==="),
        ("base64", json!({"decode":true}), "aGVsbG8=garbage"),
        ("hex", json!({"reverse":true,"plain":true}), "0"),
        ("sed", json!({"scripts":["s/[/x/"]}), "a\n"),
        ("awk", json!({"program":"BEGIN {print 1 / 0}"}), ""),
    ] {
        assert!(
            run(operation, configuration, input.as_bytes(), 1).is_err(),
            "{operation}"
        );
    }
}

#[test]
fn advertised_operations_are_all_constructible_and_preflight_only() {
    let engine = RemeEngine::new(Default::default()).unwrap();
    let info = engine_info();
    for name in info.supported_operations {
        let operation = RemeOperation::parse(name).unwrap();
        assert_eq!(operation.name(), name);
        let configuration = if name == "tr" {
            json!({"set1":"a","set2":"b"})
        } else {
            empty()
        };
        engine
            .validate(operation, configuration, Default::default())
            .unwrap();
    }
    assert_eq!(engine.active_streams(), 0);
    assert_eq!(engine.allocated_bytes(), 0);
    assert!(
        engine
            .validate(
                RemeOperation::Awk,
                json!({"assignments":{"1bad":"value"}}),
                Default::default()
            )
            .is_err()
    );
}
