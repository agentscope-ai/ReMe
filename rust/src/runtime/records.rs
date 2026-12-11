use super::{MemoryAccount, OwnedBytes};
use crate::api::{RemeError, RemeResult};

pub(crate) struct Records {
    partial: Option<OwnedBytes>,
    maximum: usize,
}
impl Records {
    pub fn new(maximum: usize) -> Self {
        Self {
            partial: None,
            maximum,
        }
    }
    pub fn accept(
        &mut self,
        input: &[u8],
        memory: &MemoryAccount,
    ) -> RemeResult<(usize, Option<OwnedBytes>)> {
        let newline = memchr::memchr(b'\n', input);
        let n = newline.map_or(input.len(), |i| i + 1);
        if n == 0 {
            return Ok((0, None));
        }
        let held = self.partial.as_ref().map_or(0, |p| p.bytes.len());
        if n > self.maximum - held {
            return Err(RemeError::limit("record bytes"));
        }
        if let Some(partial) = &mut self.partial {
            partial.append(&input[..n])?;
        } else {
            self.partial = Some(OwnedBytes::copy(&input[..n], memory)?);
        }
        Ok((n, newline.and_then(|_| self.partial.take())))
    }
    pub fn eof(&mut self) -> Option<OwnedBytes> {
        self.partial.take()
    }
}
pub(crate) fn content(record: &[u8]) -> &[u8] {
    record.strip_suffix(b"\n").unwrap_or(record)
}
