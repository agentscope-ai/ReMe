use super::{RemeIndexConfig, RemeIndexLimits, tokenizer::Tokenizer};
use crate::api::{RemeError, RemeResult};
use encoding_rs::Encoding;
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

pub(super) type DocId = u64;

#[derive(Debug, Clone)]
pub(super) struct Posting {
    pub tf: u32,
    pub lines: Vec<u32>,
}
pub(super) struct Document {
    pub key: Arc<str>,
    pub length: u64,
    pub terms: Vec<Arc<str>>,
    pub bytes: usize,
}
pub(super) struct PreparedDocument {
    pub length: u64,
    pub terms: BTreeMap<String, Posting>,
    pub bytes: usize,
}
impl PreparedDocument {
    pub fn empty(key: &str) -> Self {
        Self {
            length: 0,
            terms: BTreeMap::new(),
            bytes: key.len() + 256,
        }
    }
    pub fn add(
        &mut self,
        word: Cow<'_, str>,
        line: u32,
        limits: &RemeIndexLimits,
        available: usize,
    ) -> RemeResult<()> {
        if self.length >= limits.max_tokens_per_document as u64 {
            return Err(RemeError::limit("document tokens"));
        }
        let extra = if let Some(posting) = self.terms.get(word.as_ref()) {
            if posting.lines.last() == Some(&line) {
                0
            } else {
                8
            }
        } else {
            word.len() * 2 + 256
        };
        self.bytes = self
            .bytes
            .checked_add(extra)
            .filter(|bytes| *bytes <= available)
            .ok_or_else(|| RemeError::limit("index and update state"))?;
        if let Some(posting) = self.terms.get_mut(word.as_ref()) {
            posting.tf += 1;
            if posting.lines.last() != Some(&line) {
                posting.lines.push(line);
            }
        } else {
            self.terms.insert(
                word.into_owned(),
                Posting {
                    tf: 1,
                    lines: vec![line],
                },
            );
        }
        self.length += 1;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct RemeIndexStats {
    pub documents: usize,
    pub terms: usize,
    pub tokens: u64,
    pub allocated_bytes: usize,
}

/// No filesystem access or Python callbacks. Document keys are opaque caller-owned identifiers.
pub struct RemeIndex {
    pub(super) config: RemeIndexConfig,
    pub(super) limits: RemeIndexLimits,
    pub(super) tokenizer: Arc<Tokenizer>,
    pub(super) keys: HashMap<Arc<str>, DocId>,
    pub(super) documents: BTreeMap<DocId, Document>,
    pub(super) terms: HashMap<Arc<str>, BTreeMap<DocId, Posting>>,
    next_document: DocId,
    pub(super) total_tokens: u64,
    pub(super) allocated_bytes: usize,
    closed: bool,
}
impl RemeIndex {
    pub fn new(configuration: RemeIndexConfig, limits: RemeIndexLimits) -> RemeResult<Self> {
        limits.validate()?;
        let config = configuration.normalized()?;
        let tokenizer = Tokenizer::new(&config)?;
        Ok(Self::empty(config, limits, tokenizer))
    }
    pub(super) fn empty(
        config: RemeIndexConfig,
        limits: RemeIndexLimits,
        tokenizer: Arc<Tokenizer>,
    ) -> Self {
        Self {
            config,
            limits,
            tokenizer,
            keys: HashMap::new(),
            documents: BTreeMap::new(),
            terms: HashMap::new(),
            next_document: 0,
            total_tokens: 0,
            allocated_bytes: 0,
            closed: false,
        }
    }
    pub(super) fn check(&self) -> RemeResult<()> {
        if self.closed {
            Err(RemeError::state("ReMe index is closed"))
        } else {
            Ok(())
        }
    }
    pub(super) fn validate_key(key: &str) -> RemeResult<()> {
        if key.is_empty() || key.len() > 4096 || key.contains('\0') {
            return Err(RemeError::config(
                "document key must contain 1..4096 UTF-8 bytes and no NUL",
            ));
        }
        Ok(())
    }
    pub fn upsert(&mut self, document: &str, content: &[u8]) -> RemeResult<()> {
        self.check()?;
        Self::validate_key(document)?;
        if content.len() > self.limits.max_document_bytes {
            return Err(RemeError::limit("document bytes"));
        }
        let encoding = Encoding::for_label_no_replacement(self.config.encoding.as_bytes())
            .expect("validated encoding");
        let text = encoding
            .decode_without_bom_handling_and_without_replacement(content)
            .ok_or_else(|| {
                RemeError::config("document cannot be decoded with configured encoding")
            })?;
        self.upsert_text(document, text.trim_start_matches('\u{feff}'))
    }
    /// Unicode text has already been decoded, so the configured byte encoding does not apply.
    pub fn upsert_text(&mut self, document: &str, text: &str) -> RemeResult<()> {
        self.check()?;
        Self::validate_key(document)?;
        if text.len() > self.limits.max_document_bytes {
            return Err(RemeError::limit("decoded document bytes"));
        }
        let available = self
            .limits
            .max_index_bytes
            .saturating_sub(self.allocated_bytes);
        let mut prepared = PreparedDocument::empty(document);
        self.tokenizer.scan(text, &self.limits, |word, line| {
            prepared.add(word, line, &self.limits, available)
        })?;
        self.commit(document, prepared)
    }
    pub(super) fn commit(&mut self, key: &str, prepared: PreparedDocument) -> RemeResult<()> {
        if prepared.length == 0 {
            self.remove(key);
            return Ok(());
        }
        // Check all fallible limits before removing the previous document.
        if prepared.bytes
            > self
                .limits
                .max_index_bytes
                .saturating_sub(self.allocated_bytes)
        {
            return Err(RemeError::limit("index and update state"));
        }
        let id = if let Some(id) = self.keys.get(key) {
            *id
        } else {
            if self.documents.len() >= self.limits.max_documents {
                return Err(RemeError::limit("documents"));
            }
            self.next_document
                .checked_add(1)
                .ok_or_else(|| RemeError::limit("document IDs"))?
        };
        self.remove(key);
        let key: Arc<str> = Arc::from(key);
        let mut document = Document {
            key: key.clone(),
            length: prepared.length,
            terms: Vec::with_capacity(prepared.terms.len()),
            bytes: prepared.bytes,
        };
        for (word, posting) in prepared.terms {
            let word = self
                .terms
                .get_key_value(word.as_str())
                .map(|(word, _)| word.clone())
                .unwrap_or_else(|| Arc::from(word));
            self.terms
                .entry(word.clone())
                .or_default()
                .insert(id, posting);
            document.terms.push(word);
        }
        self.next_document = self.next_document.max(id);
        self.total_tokens += document.length;
        self.allocated_bytes += document.bytes;
        self.keys.insert(key, id);
        self.documents.insert(id, document);
        Ok(())
    }
    fn remove(&mut self, key: &str) -> bool {
        let Some(id) = self.keys.remove(key) else {
            return false;
        };
        let document = self.documents.remove(&id).expect("live document");
        self.total_tokens -= document.length;
        self.allocated_bytes -= document.bytes;
        for word in document.terms {
            let postings = self.terms.get_mut(&word).expect("live term");
            postings.remove(&id);
            if postings.is_empty() {
                self.terms.remove(&word);
            }
        }
        true
    }
    pub fn delete(&mut self, document: &str) -> RemeResult<bool> {
        self.check()?;
        Self::validate_key(document)?;
        Ok(self.remove(document))
    }
    pub fn stats(&self) -> RemeResult<RemeIndexStats> {
        self.check()?;
        Ok(RemeIndexStats {
            documents: self.documents.len(),
            terms: self.terms.len(),
            tokens: self.total_tokens,
            allocated_bytes: self.allocated_bytes,
        })
    }
    pub fn configuration(&self) -> &RemeIndexConfig {
        &self.config
    }
    pub fn limits(&self) -> &RemeIndexLimits {
        &self.limits
    }
    pub fn close(&mut self) {
        self.keys = HashMap::new();
        self.documents.clear();
        self.terms = HashMap::new();
        self.total_tokens = 0;
        self.allocated_bytes = 0;
        self.closed = true;
    }
}
