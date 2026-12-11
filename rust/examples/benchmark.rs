//! Benchmark the Rust API against the CLI references prepared by benchmarks/run.py.
use reme_engine::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, fs, time::Instant};

fn run(
    case: &Value,
    inputs: &[Vec<u8>],
    chunk: usize,
) -> (Vec<u8>, Vec<RemeEvent>, usize, i32, u64) {
    let engine = RemeEngine::new(RemeEngineLimits::default()).unwrap();
    let started = Instant::now();
    let mut stream = engine
        .open(
            RemeOperation::parse(case["operation"].as_str().unwrap()).unwrap(),
            case["configuration"].clone(),
            RemeOperationLimits {
                max_vm_steps: 100_000_000,
                ..Default::default()
            },
        )
        .unwrap();
    let mut output = Vec::new();
    let mut events = Vec::new();
    let mut calls = 1;
    let mut batch = stream.drain().unwrap();
    let mut offsets = vec![0; inputs.len()];
    let mut finishing = false;
    let status;
    loop {
        output.extend_from_slice(&batch.output);
        events.append(&mut batch.events);
        if batch.busy {
            calls += 1;
            batch = stream.drain().unwrap();
        } else if finishing {
            status = batch.status.unwrap();
            break;
        } else if inputs.len() > 1
            && let Some(i) = stream.wants().unwrap()
        {
            calls += 2;
            let offset = offsets[i];
            if offset == inputs[i].len() {
                batch = stream.end_input(i).unwrap();
            } else {
                let windows: Vec<_> = inputs
                    .iter()
                    .zip(&offsets)
                    .map(|(bytes, &pos)| &bytes[pos..(pos + chunk).min(bytes.len())])
                    .collect();
                let (consumed, next) = stream.feed_inputs(&windows).unwrap();
                assert!(next.consumed > 0);
                batch = next;
                for (pos, n) in offsets.iter_mut().zip(consumed) {
                    *pos += n;
                }
            }
        } else if inputs.len() == 1 && offsets[0] < inputs[0].len() && !batch.done {
            calls += 1;
            let offset = offsets[0];
            let end = (offset + chunk).min(inputs[0].len());
            batch = stream.feed(&inputs[0][offset..end]).unwrap();
            assert!(batch.consumed > 0 || batch.busy || batch.done);
            offsets[0] += batch.consumed;
        } else {
            calls += 1 + usize::from(inputs.len() > 1);
            finishing = true;
            batch = stream.finish().unwrap();
        }
    }
    stream.close();
    let ns = started.elapsed().as_nanos() as u64;
    assert_eq!(engine.active_streams(), 0);
    assert_eq!(engine.allocated_bytes(), 0);
    (output, events, calls, status, ns)
}

fn canonical(case: &Value, mut output: Vec<u8>, events: Vec<RemeEvent>) -> Vec<u8> {
    match case["canonical"].as_str().unwrap_or("bytes") {
        "counts" => {
            for event in events {
                if let RemeEvent::Counts {
                    lines,
                    words,
                    bytes,
                } = event
                {
                    output = format!("{lines} {words} {bytes}\n").into_bytes();
                }
            }
        }
        "search_count" => {
            for event in events {
                if let RemeEvent::SearchFile { selected_lines, .. } = event {
                    output = format!("{selected_lines}\n").into_bytes();
                }
            }
        }
        "search_lines" => {
            for event in events {
                if let RemeEvent::Match { text, .. } = event {
                    output.extend_from_slice(text.as_bytes());
                    output.push(b'\n');
                }
            }
        }
        _ => {}
    }
    output
}

fn main() {
    let arguments: Vec<_> = env::args().collect();
    let manifest: Value = serde_json::from_slice(&fs::read(&arguments[1]).unwrap()).unwrap();
    let repetitions: usize = arguments.get(2).map(|s| s.parse().unwrap()).unwrap_or(5);
    let chunk: usize = arguments
        .get(3)
        .map(|s| s.parse().unwrap())
        .unwrap_or(65536);
    assert!(repetitions > 0 && chunk > 0 && chunk <= 65536);
    let mut rows = Vec::new();
    for case in manifest.as_array().unwrap() {
        let inputs: Vec<_> = case["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| fs::read(p.as_str().unwrap()).unwrap())
            .collect();
        let expected = fs::read(case["expected"].as_str().unwrap()).unwrap();
        let expected_status = case["status"].as_i64().unwrap() as i32;
        let _ = run(case, &inputs, chunk);
        let mut times = Vec::new();
        let mut calls = 0;
        let mut digest = String::new();
        let mut status = 0;
        let mut length = 0;
        for _ in 0..repetitions {
            let (bytes, events, count, code, ns) = run(case, &inputs, chunk);
            let output = canonical(case, bytes, events);
            assert_eq!(output, expected, "{}", case["name"]);
            assert_eq!(code, expected_status, "{}", case["name"]);
            digest = format!("{:x}", Sha256::digest(&output));
            length = output.len();
            calls = count;
            status = code;
            times.push(ns);
        }
        times.sort_unstable();
        let row = json!({"name":case["name"], "input_bytes":inputs.iter().map(Vec::len).sum::<usize>(), "output_bytes":length,
            "median_ms":times[times.len()/2] as f64/1e6, "times_ns":times, "calls":calls,
            "sha256":digest, "status":status, "chunk":chunk});
        rows.push(row);
    }
    println!("{}", serde_json::to_string_pretty(&rows).unwrap());
}
