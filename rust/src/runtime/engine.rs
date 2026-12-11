use super::operation::OperationContext;
use super::output::Output;
use super::{ActiveStream, EngineState, MemoryAccount};
use crate::api::*;
use serde_json::Value;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

#[derive(Clone)]
pub struct RemeEngine {
    pub(crate) state: Arc<EngineState>,
    pub(crate) limits: RemeEngineLimits,
}
impl RemeEngine {
    pub fn new(engine_limits: RemeEngineLimits) -> RemeResult<Self> {
        engine_limits.validate()?;
        Ok(Self {
            state: Arc::new(EngineState {
                closed: AtomicBool::new(false),
                active_streams: AtomicUsize::new(0),
                allocated_bytes: AtomicUsize::new(0),
                max_total_bytes: engine_limits.max_total_state_bytes,
            }),
            limits: engine_limits,
        })
    }
    pub fn open(
        &self,
        operation: RemeOperation,
        configuration: Value,
        operation_limits: RemeOperationLimits,
    ) -> RemeResult<super::RemeStream> {
        self.state.check()?;
        operation_limits.validate()?;
        if !super::bounded_add(&self.state.active_streams, 1, self.limits.max_streams) {
            return Err(RemeError::limit("active streams"));
        }
        let active = ActiveStream(self.state.clone());
        let maximum = operation_limits
            .max_state_bytes
            .unwrap_or(self.limits.max_state_bytes)
            .min(self.limits.max_state_bytes);
        let memory = MemoryAccount::new(self.state.clone(), maximum);
        let context = OperationContext {
            output: Output::new(
                memory.clone(),
                operation_limits.max_output_bytes,
                self.limits.output_chunk_bytes,
            ),
            memory,
            limits: operation_limits,
            engine_limits: self.limits.clone(),
            stop_scope: None,
            work_left: 0,
        };
        let configuration_bytes =
            configuration_size(&configuration, 0, context.limits.max_value_depth)?;
        let configuration_memory = context.memory.reserve(
            configuration_bytes
                .checked_mul(4)
                .ok_or_else(|| RemeError::limit("configuration"))?,
        )?;
        let config = RemeOperationConfig::parse(operation, configuration)?;
        let stream = super::RemeStream::new(config, context, active, configuration_memory)?;
        self.state.check()?;
        Ok(stream)
    }
    pub fn validate(
        &self,
        operation: RemeOperation,
        configuration: Value,
        operation_limits: RemeOperationLimits,
    ) -> RemeResult<()> {
        let mut stream = self.open(operation, configuration, operation_limits)?;
        stream.close();
        Ok(())
    }
    pub fn close(&self) {
        self.state.closed.store(true, Ordering::Release);
    }
    pub fn allocated_bytes(&self) -> usize {
        self.state.allocated_bytes.load(Ordering::Acquire)
    }
    pub fn active_streams(&self) -> usize {
        self.state.active_streams.load(Ordering::Acquire)
    }
}

fn configuration_size(value: &Value, depth: usize, maximum: usize) -> RemeResult<usize> {
    if depth > maximum {
        return Err(RemeError::config("configuration nesting is too deep"));
    }
    let mut size = 64usize;
    match value {
        Value::String(text) => {
            size = size
                .checked_add(text.len())
                .ok_or_else(|| RemeError::limit("configuration"))?
        }
        Value::Array(values) => {
            for value in values {
                size = size
                    .checked_add(configuration_size(value, depth + 1, maximum)?)
                    .ok_or_else(|| RemeError::limit("configuration"))?;
            }
        }
        Value::Object(values) => {
            for (key, value) in values {
                size = size
                    .checked_add(key.len() + 64)
                    .and_then(|n| {
                        n.checked_add(configuration_size(value, depth + 1, maximum).ok()?)
                    })
                    .ok_or_else(|| RemeError::limit("configuration"))?;
            }
        }
        _ => {}
    }
    Ok(size)
}
