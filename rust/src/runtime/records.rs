use super::{MemoryAccount, OwnedBytes};
use crate::api::{RemeError, RemeResult};
pub(crate) struct Records {
    held: OwnedBytes,
    maximum: usize,
}
impl Records {
    pub fn new(memory: &MemoryAccount, maximum: usize) -> RemeResult<Self> {
        Ok(Self {
            held: OwnedBytes::empty(memory)?,
            maximum,
        })
    }
    pub fn accept(
        &mut self,
        input: &[u8],
        memory: &MemoryAccount,
    ) -> RemeResult<(usize, Option<OwnedBytes>)> {
        let n = memchr::memchr(b'\n', input).map_or(input.len(), |i| i + 1);
        if self
            .held
            .bytes
            .len()
            .checked_add(n)
            .is_none_or(|n| n > self.maximum)
        {
            return Err(RemeError::limit("record bytes"));
        }
        self.held.append(&input[..n])?;
        if n > 0 && input[n - 1] == b'\n' {
            let ready = std::mem::replace(&mut self.held, OwnedBytes::empty(memory)?);
            Ok((n, Some(ready)))
        } else {
            Ok((n, None))
        }
    }
    pub fn eof(&mut self, memory: &MemoryAccount) -> RemeResult<Option<OwnedBytes>> {
        if self.held.bytes.is_empty() {
            Ok(None)
        } else {
            Ok(Some(std::mem::replace(
                &mut self.held,
                OwnedBytes::empty(memory)?,
            )))
        }
    }
}
pub(crate) fn content(record: &[u8]) -> &[u8] {
    record.strip_suffix(b"\n").unwrap_or(record)
}
