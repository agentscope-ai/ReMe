use crate::{
    api::{config::*, *},
    runtime::operation::{OperationContext, Operator},
};
use base64::{Engine, engine::general_purpose::STANDARD};
struct Base64 {
    configuration: RemeBase64Config,
    held: Vec<u8>,
    column: usize,
    padded: bool,
    wrote: bool,
}
pub(crate) fn create(
    configuration: RemeBase64Config,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    if configuration.wrap_columns > context.limits.max_format_width {
        return Err(RemeError::limit("base64 width"));
    }
    Ok(Box::new(Base64 {
        configuration,
        held: Vec::with_capacity(4),
        column: 0,
        padded: false,
        wrote: false,
    }))
}
impl Base64 {
    fn encoded(&mut self, bytes: &[u8], context: &mut OperationContext) -> RemeResult<()> {
        let mut output = Vec::with_capacity(
            bytes.len() + bytes.len() / self.configuration.wrap_columns.max(1) + 1,
        );
        for &byte in bytes {
            output.push(byte);
            self.column += 1;
            self.wrote = true;
            if self.configuration.wrap_columns > 0 && self.column == self.configuration.wrap_columns
            {
                output.push(b'\n');
                self.column = 0;
            }
        }
        context.emit(&output)
    }
}
impl Operator for Base64 {
    fn feed(&mut self, input: &[u8], context: &mut OperationContext) -> RemeResult<usize> {
        if self.configuration.decode {
            let mut output = Vec::with_capacity(input.len());
            for &byte in input {
                if byte.is_ascii_whitespace() {
                    continue;
                }
                if self.padded {
                    return Err(RemeError::config("base64 data follows padding"));
                }
                self.held.push(byte);
                if self.held.len() == 4 {
                    let decoded = STANDARD
                        .decode(&self.held)
                        .map_err(|_| RemeError::config("invalid base64 input"))?;
                    self.padded = self.held.contains(&b'=');
                    self.held.clear();
                    output.extend_from_slice(&decoded);
                }
            }
            context.emit(&output)?;
        } else {
            let mut offset = 0;
            if !self.held.is_empty() {
                let n = (3 - self.held.len()).min(input.len());
                self.held.extend_from_slice(&input[..n]);
                offset = n;
                if self.held.len() == 3 {
                    let encoded = STANDARD.encode(&self.held);
                    self.held.clear();
                    self.encoded(encoded.as_bytes(), context)?
                }
            }
            let aligned = (input.len() - offset) / 3 * 3;
            if aligned > 0 {
                let encoded = STANDARD.encode(&input[offset..offset + aligned]);
                self.encoded(encoded.as_bytes(), context)?;
                offset += aligned
            }
            self.held.extend_from_slice(&input[offset..]);
        }
        Ok(input.len())
    }
    fn finish(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        if self.configuration.decode {
            if !self.held.is_empty() {
                return Err(RemeError::config("incomplete base64 quartet"));
            }
        } else {
            if !self.held.is_empty() {
                let encoded = STANDARD.encode(&self.held);
                self.held.clear();
                self.encoded(encoded.as_bytes(), context)?
            }
            if self.configuration.wrap_columns > 0 && self.wrote && self.column > 0 {
                context.emit(b"\n")?
            }
        }
        Ok(())
    }
}
