#![allow(dead_code)]
use reme_engine::*;
use serde_json::{Value, json};
pub struct Collected {
    pub output: Vec<u8>,
    pub events: Vec<RemeEvent>,
    pub status: i32,
}
fn consume(
    stream: &mut RemeStream,
    mut batch: RemeBatch,
    result: &mut Collected,
) -> RemeResult<RemeBatch> {
    loop {
        result.output.extend_from_slice(&batch.output);
        result.events.append(&mut batch.events);
        if !batch.busy {
            return Ok(batch);
        }
        batch = stream.drain()?;
    }
}
pub fn run(
    operation: &str,
    configuration: Value,
    input: &[u8],
    chunk: usize,
) -> RemeResult<Collected> {
    run_with(
        operation,
        configuration,
        input,
        chunk,
        RemeOperationLimits::default(),
    )
}
pub fn run_with(
    operation: &str,
    configuration: Value,
    input: &[u8],
    chunk: usize,
    limits: RemeOperationLimits,
) -> RemeResult<Collected> {
    let engine = RemeEngine::new(RemeEngineLimits::default())?;
    let mut stream = engine.open(RemeOperation::parse(operation)?, configuration, limits)?;
    let mut result = Collected {
        output: vec![],
        events: vec![],
        status: -1,
    };
    let first = stream.drain()?;
    let mut batch = consume(&mut stream, first, &mut result)?;
    let mut offset = 0;
    while offset < input.len() && !batch.done {
        let end = (offset + chunk).min(input.len());
        let next = stream.feed(&input[offset..end])?;
        let consumed = next.consumed;
        assert!(consumed <= end - offset);
        assert!(consumed > 0 || next.busy || next.done, "operation stalled");
        offset += consumed;
        batch = consume(&mut stream, next, &mut result)?;
    }
    let final_batch = stream.finish()?;
    let final_batch = consume(&mut stream, final_batch, &mut result)?;
    result.status = final_batch.status.expect("finished status");
    stream.close();
    assert_eq!(engine.active_streams(), 0);
    assert_eq!(engine.allocated_bytes(), 0);
    Ok(result)
}
pub fn text(operation: &str, configuration: Value, input: &str, chunk: usize) -> String {
    String::from_utf8(
        run(operation, configuration, input.as_bytes(), chunk)
            .unwrap()
            .output,
    )
    .unwrap()
}
pub fn multi(
    operation: &str,
    configuration: Value,
    sources: &[&[u8]],
    chunk: usize,
) -> RemeResult<Collected> {
    let engine = RemeEngine::new(RemeEngineLimits::default())?;
    let mut stream = engine.open(
        RemeOperation::parse(operation)?,
        configuration,
        RemeOperationLimits::default(),
    )?;
    let mut result = Collected {
        output: vec![],
        events: vec![],
        status: -1,
    };
    let mut offsets = vec![0; sources.len()];
    let mut ended = vec![false; sources.len()];
    while let Some(index) = stream.wants()? {
        let input = sources[index];
        let offset = offsets[index];
        let batch = if offset == input.len() {
            assert!(!ended[index]);
            ended[index] = true;
            stream.end_input(index)?
        } else {
            let end = (offset + chunk).min(input.len());
            let batch = stream.feed_input(index, &input[offset..end])?;
            offsets[index] += batch.consumed;
            batch
        };
        consume(&mut stream, batch, &mut result)?;
    }
    assert!(ended.iter().all(|e| *e));
    let batch = stream.finish()?;
    let batch = consume(&mut stream, batch, &mut result)?;
    result.status = batch.status.expect("final status");
    stream.close();
    assert_eq!(engine.allocated_bytes(), 0);
    assert_eq!(engine.active_streams(), 0);
    Ok(result)
}
pub fn files(
    operation: &str,
    configuration: Value,
    sources: &[(&str, &str)],
    chunk: usize,
) -> RemeResult<Collected> {
    let engine = RemeEngine::new(RemeEngineLimits::default())?;
    let mut stream = engine.open(
        RemeOperation::parse(operation)?,
        configuration,
        RemeOperationLimits::default(),
    )?;
    let mut result = Collected {
        output: vec![],
        events: vec![],
        status: -1,
    };
    let initial = stream.drain()?;
    let initial = consume(&mut stream, initial, &mut result)?;
    let mut stop = initial.stop_scope == Some(RemeStopScope::Operation);
    for (path, text) in sources {
        if stop {
            break;
        }
        stream.begin_file(path)?;
        let batch = stream.drain()?;
        let mut batch = consume(&mut stream, batch, &mut result)?;
        let mut offset = 0;
        while offset < text.len() && !batch.done {
            let end = (offset + chunk).min(text.len());
            let next = stream.feed(&text.as_bytes()[offset..end])?;
            assert!(next.consumed > 0 || next.busy || next.done);
            offset += next.consumed;
            batch = consume(&mut stream, next, &mut result)?;
        }
        stop = batch.stop_scope == Some(RemeStopScope::Operation);
        let batch = stream.end_file()?;
        let batch = consume(&mut stream, batch, &mut result)?;
        stop |= batch.stop_scope == Some(RemeStopScope::Operation);
    }
    let batch = stream.finish()?;
    let batch = consume(&mut stream, batch, &mut result)?;
    result.status = batch.status.expect("final status");
    stream.close();
    assert_eq!(engine.allocated_bytes(), 0);
    Ok(result)
}
pub fn empty() -> Value {
    json!({})
}
