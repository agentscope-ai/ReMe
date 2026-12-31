use crate::{
    api::*,
    runtime::operation::{OperationContext, Operator},
};
#[derive(Default)]
pub(crate) struct Wc {
    lines: u64,
    words: u64,
    bytes: u64,
    in_word: bool,
}
impl Operator for Wc {
    fn feed(&mut self, input: &[u8], _: &mut OperationContext) -> RemeResult<usize> {
        for &byte in input {
            if byte == b'\n' {
                self.lines += 1
            }
            let whitespace = matches!(byte, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c);
            if !whitespace && !self.in_word {
                self.words += 1
            }
            self.in_word = !whitespace;
        }
        self.bytes = self
            .bytes
            .checked_add(input.len() as u64)
            .ok_or_else(|| RemeError::limit("byte count"))?;
        Ok(input.len())
    }
    fn finish(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        context.output.event(RemeEvent::Counts {
            lines: self.lines,
            words: self.words,
            bytes: self.bytes,
        })
    }
}
