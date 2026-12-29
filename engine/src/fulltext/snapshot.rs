//! A bounded, checksummed cache format. Source documents remain the source of truth.
use super::{
    RemeIndex,
    index::{Posting, PreparedDocument},
};
use crate::api::{RemeError, RemeResult};
use sha2::{Digest, Sha256};

const MAGIC: &[u8; 8] = b"REMEIDX\0";
const FORMAT: u32 = 2;

struct Encoder {
    data: Vec<u8>,
    limit: usize,
}
impl Encoder {
    fn put(&mut self, bytes: &[u8]) -> RemeResult<()> {
        if bytes.len() > self.limit.saturating_sub(self.data.len()) {
            return Err(RemeError::limit("snapshot bytes"));
        }
        self.data.extend_from_slice(bytes);
        Ok(())
    }
    fn number(&mut self, value: usize) -> RemeResult<()> {
        let value = u32::try_from(value).map_err(|_| RemeError::limit("snapshot count"))?;
        self.put(&value.to_le_bytes())
    }
    fn string(&mut self, value: &str) -> RemeResult<()> {
        self.number(value.len())?;
        self.put(value.as_bytes())
    }
}
struct Decoder<'a> {
    data: &'a [u8],
    offset: usize,
}
impl<'a> Decoder<'a> {
    fn take(&mut self, length: usize) -> RemeResult<&'a [u8]> {
        let end = self
            .offset
            .checked_add(length)
            .filter(|end| *end <= self.data.len())
            .ok_or_else(|| RemeError::config("truncated index snapshot"))?;
        let bytes = &self.data[self.offset..end];
        self.offset = end;
        Ok(bytes)
    }
    fn number(&mut self) -> RemeResult<usize> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("four bytes")) as usize)
    }
    fn string(&mut self, limit: usize) -> RemeResult<&'a str> {
        let length = self.number()?;
        if length > limit {
            return Err(RemeError::limit("snapshot string"));
        }
        std::str::from_utf8(self.take(length)?)
            .map_err(|_| RemeError::config("invalid snapshot UTF-8"))
    }
}
impl RemeIndex {
    pub fn export_bytes(&self) -> RemeResult<Vec<u8>> {
        self.check()?;
        self.encode_documents(self.documents.iter().map(|(&id, doc)| (id, doc)).collect())
    }

    pub fn export_documents(&self, keys: &[String]) -> RemeResult<Vec<u8>> {
        self.check()?;
        self.validate_keys(keys)?;
        let mut documents = Vec::with_capacity(keys.len());
        let mut seen = std::collections::HashSet::new();
        for key in keys {
            if let Some(id) = self.keys.get(key.as_str())
                && seen.insert(*id)
            {
                documents.push((*id, &self.documents[id]));
            }
        }
        self.encode_documents(documents)
    }

    fn encode_documents(
        &self,
        mut documents: Vec<(u64, &super::index::Document)>,
    ) -> RemeResult<Vec<u8>> {
        let mut out = Encoder {
            data: Vec::new(),
            limit: self.limits.max_snapshot_bytes,
        };
        out.put(MAGIC)?;
        out.number(FORMAT as usize)?;
        out.put(&self.fingerprint)?;
        out.number(documents.len())?;
        // Keys and terms, rather than transient numeric IDs, make snapshots deterministic.
        documents.sort_unstable_by(|a, b| a.1.key.cmp(&b.1.key));
        for (id, document) in documents {
            out.string(&document.key)?;
            out.put(&document.length.to_le_bytes())?;
            out.number(document.terms.len())?;
            let mut terms: Vec<_> = document.terms.iter().collect();
            terms.sort_unstable();
            for word in terms {
                let posting = &self.terms[word][&id];
                out.string(word)?;
                out.number(posting.tf as usize)?;
                out.number(posting.lines.len())?;
                for line in &posting.lines {
                    out.put(&line.to_le_bytes())?;
                }
            }
        }
        let digest = Sha256::digest(&out.data);
        out.put(&digest)?;
        Ok(out.data)
    }

    /// Replace the index only after the entire snapshot passes validation.
    pub fn import_bytes(&mut self, bytes: &[u8]) -> RemeResult<()> {
        self.check()?;
        if bytes.len() > self.limits.max_snapshot_bytes {
            return Err(RemeError::limit("snapshot bytes"));
        }
        if bytes.len() < MAGIC.len() + 4 + 32 {
            return Err(RemeError::config("truncated index snapshot"));
        }
        let (payload, checksum) = bytes.split_at(bytes.len() - 32);
        if Sha256::digest(payload).as_slice() != checksum {
            return Err(RemeError::config("index snapshot checksum mismatch"));
        }
        let mut input = Decoder {
            data: payload,
            offset: 0,
        };
        if input.take(8)? != MAGIC || input.number()? != FORMAT as usize {
            return Err(RemeError::config("unsupported index snapshot format"));
        }
        if input.take(32)? != self.fingerprint {
            return Err(RemeError::config(
                "snapshot configuration differs from this index",
            ));
        }
        let count = input.number()?;
        if count > self.limits.max_documents {
            return Err(RemeError::limit("snapshot documents"));
        }
        // The old index remains live until success, so account both copies during restore.
        let available = self
            .limits
            .max_index_bytes
            .saturating_sub(self.allocated_bytes);
        let mut restored = Self::empty(
            self.config.clone(),
            self.fingerprint,
            self.limits.clone(),
            self.tokenizer.clone(),
        );
        for _ in 0..count {
            let key = input.string(super::MAX_KEY_BYTES)?;
            Self::validate_key(key)?;
            if restored.keys.contains_key(key) {
                return Err(RemeError::config("duplicate snapshot document"));
            }
            let length = u64::from_le_bytes(input.take(8)?.try_into().expect("eight bytes"));
            let term_count = input.number()?;
            if length == 0
                || length > self.limits.max_tokens_per_document as u64
                || term_count == 0
                || term_count as u64 > length
            {
                return Err(RemeError::config("invalid snapshot document length"));
            }
            let mut prepared = PreparedDocument::empty(key);
            let remaining = available.saturating_sub(restored.allocated_bytes);
            for _ in 0..term_count {
                let word = input.string(self.limits.max_token_bytes)?;
                let tf = input.number()?;
                let line_count = input.number()?;
                if word.is_empty()
                    || tf == 0
                    || line_count == 0
                    || line_count > tf
                    || tf > self.limits.max_tokens_per_document
                    || prepared.terms.contains_key(word)
                {
                    return Err(RemeError::config("invalid snapshot posting"));
                }
                prepared.length = prepared
                    .length
                    .checked_add(tf as u64)
                    .filter(|value| *value <= length)
                    .ok_or_else(|| RemeError::config("invalid snapshot token count"))?;
                prepared.bytes = prepared
                    .bytes
                    .checked_add(word.len() * 2 + 256)
                    .and_then(|value| value.checked_add((line_count - 1).checked_mul(8)?))
                    .filter(|value| *value <= remaining)
                    .ok_or_else(|| RemeError::limit("index and restore state"))?;
                let mut lines = Vec::new();
                for _ in 0..line_count {
                    let line = input.number()?;
                    if line == 0
                        || line > self.limits.max_document_bytes + 1
                        || lines.last().is_some_and(|last| *last >= line as u32)
                    {
                        return Err(RemeError::config("invalid snapshot line number"));
                    }
                    lines.push(line as u32);
                }
                prepared.terms.insert(
                    word.to_owned(),
                    Posting {
                        tf: tf as u32,
                        lines,
                    },
                );
            }
            if prepared.length != length {
                return Err(RemeError::config("snapshot token count mismatch"));
            }
            restored.commit(key, prepared)?;
        }
        if input.offset != payload.len() {
            return Err(RemeError::config("trailing index snapshot data"));
        }
        *self = restored;
        Ok(())
    }
}
