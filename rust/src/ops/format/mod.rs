//! Compile a restricted printf format and generate bounded output steps.

mod parser;
mod render;
use crate::{
    api::{config::*, *},
    runtime::operation::{OperationContext, Operator},
};
pub(crate) use parser::{FormatSyntax, RemeFormatPart, compile};
pub(crate) use render::render_conversion;
use serde_json::Value;

pub(crate) struct Format {
    parts: Vec<RemeFormatPart>,
    arguments: Vec<Value>,
    position: usize,
    argument: usize,
    done: bool,
    conversions: usize,
    repeat: bool,
}
pub(crate) fn create(
    configuration: RemeFormatConfig,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    Ok(Box::new(Format::new(
        configuration.format,
        configuration.arguments,
        context,
    )?))
}
impl Format {
    pub fn new(
        format: String,
        arguments: Vec<Value>,
        context: &OperationContext,
    ) -> RemeResult<Self> {
        let parts = compile(&format, &context.limits, FormatSyntax::Shell)?;
        Self::from_parts(parts, arguments, true)
    }
    pub fn once(parts: Vec<RemeFormatPart>, arguments: Vec<Value>) -> RemeResult<Self> {
        Self::from_parts(parts, arguments, false)
    }
    fn from_parts(
        parts: Vec<RemeFormatPart>,
        arguments: Vec<Value>,
        repeat: bool,
    ) -> RemeResult<Self> {
        if arguments
            .iter()
            .any(|value| !matches!(value, Value::Null | Value::String(_) | Value::Number(_)))
        {
            return Err(RemeError::config(
                "printf requires string or number arguments",
            ));
        }
        let conversions = parts
            .iter()
            .filter(|p| matches!(p, RemeFormatPart::Conversion { .. }))
            .count();
        Ok(Self {
            parts,
            arguments,
            position: 0,
            argument: 0,
            done: false,
            conversions,
            repeat,
        })
    }
    pub fn step(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        if self.done {
            return Ok(());
        }
        if self.parts.is_empty() {
            self.done = true;
            return Ok(());
        }
        match &self.parts[self.position] {
            RemeFormatPart::Literal(bytes) => context.emit(bytes)?,
            RemeFormatPart::Conversion { .. } => {
                let value = self.arguments.get(self.argument).unwrap_or(&Value::Null);
                let rendered =
                    render_conversion(&self.parts[self.position], value, &context.limits)?;
                context.emit(&rendered)?;
                self.argument += 1;
            }
        }
        self.position += 1;
        if self.position == self.parts.len() {
            if !self.repeat || self.conversions == 0 || self.argument >= self.arguments.len() {
                self.done = true
            } else {
                self.position = 0
            }
        }
        Ok(())
    }
    pub fn done(&self) -> bool {
        self.done
    }
}
impl Operator for Format {
    fn busy(&self) -> bool {
        !self.done
    }
    fn drain(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        self.step(context)
    }
}
