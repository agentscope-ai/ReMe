use super::{MAX_STOPWORD_BYTES, MAX_STOPWORD_LIST_BYTES, MAX_STOPWORDS};
use crate::api::{RemeError, RemeResult};
use encoding_rs::Encoding;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RemeTokenizer {
    #[default]
    Regex,
    Jieba,
}

/// Immutable analysis rules: indexing and querying always use the same tokenizer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RemeIndexConfig {
    pub tokenizer: RemeTokenizer,
    pub encoding: String,
    pub lowercase: bool,
    pub split_identifiers: bool,
    pub stopwords: Vec<String>,
    pub k1: f64,
    pub b: f64,
}
impl Default for RemeIndexConfig {
    fn default() -> Self {
        Self {
            tokenizer: RemeTokenizer::Regex,
            encoding: "utf-8".into(),
            lowercase: true,
            split_identifiers: true,
            stopwords: Vec::new(),
            k1: 1.2,
            b: 0.75,
        }
    }
}
impl RemeIndexConfig {
    pub(crate) fn normalized(mut self) -> RemeResult<Self> {
        let encoding = Encoding::for_label_no_replacement(self.encoding.as_bytes())
            .ok_or_else(|| RemeError::config("unsupported index encoding"))?;
        self.encoding = encoding.name().to_ascii_lowercase();
        if !self.k1.is_finite()
            || self.k1 <= 0.0
            || !self.b.is_finite()
            || !(0.0..=1.0).contains(&self.b)
        {
            return Err(RemeError::config(
                "BM25 requires finite k1 > 0 and 0 <= b <= 1",
            ));
        }
        if self.stopwords.len() > MAX_STOPWORDS
            || self
                .stopwords
                .iter()
                .any(|word| word.len() > MAX_STOPWORD_BYTES)
            || self.stopwords.iter().map(String::len).sum::<usize>() > MAX_STOPWORD_LIST_BYTES
        {
            return Err(RemeError::limit("stopwords"));
        }
        self.stopwords = self
            .stopwords
            .into_iter()
            .map(|word| {
                let word = word.trim();
                if self.lowercase {
                    word.to_lowercase()
                } else {
                    word.to_owned()
                }
            })
            .filter(|word| !word.is_empty())
            .collect();
        self.stopwords.sort_unstable();
        self.stopwords.dedup();
        if self
            .stopwords
            .iter()
            .any(|word| word.len() > MAX_STOPWORD_BYTES)
            || self.stopwords.iter().map(String::len).sum::<usize>() > MAX_STOPWORD_LIST_BYTES
        {
            return Err(RemeError::limit("normalized stopwords"));
        }
        Ok(self)
    }
}

/// Accounted index data is bounded separately from transient command Streams.
/// These limits are not a process RSS limit or a hard execution deadline.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RemeIndexLimits {
    pub max_documents: usize,
    pub max_document_bytes: usize,
    pub max_tokens_per_document: usize,
    pub max_token_bytes: usize,
    pub max_index_bytes: usize,
    pub max_query_bytes: usize,
    pub max_results: usize,
    pub max_lines_per_hit: usize,
    pub max_snapshot_bytes: usize,
}
impl Default for RemeIndexLimits {
    fn default() -> Self {
        Self {
            max_documents: 1_000_000,
            max_document_bytes: 8 * 1024 * 1024,
            max_tokens_per_document: 1_000_000,
            max_token_bytes: 4096,
            max_index_bytes: 256 * 1024 * 1024,
            max_query_bytes: 65536,
            max_results: 1000,
            max_lines_per_hit: 1000,
            max_snapshot_bytes: 256 * 1024 * 1024,
        }
    }
}
impl RemeIndexLimits {
    pub(crate) fn validate(&self) -> RemeResult<()> {
        if [
            self.max_documents,
            self.max_document_bytes,
            self.max_tokens_per_document,
            self.max_token_bytes,
            self.max_index_bytes,
            self.max_query_bytes,
            self.max_results,
            self.max_lines_per_hit,
            self.max_snapshot_bytes,
        ]
        .contains(&0)
        {
            return Err(RemeError::config("index limits must be positive"));
        }
        if self.max_documents > u32::MAX as usize
            || self.max_tokens_per_document > u32::MAX as usize
            || self.max_document_bytes >= u32::MAX as usize
        {
            return Err(RemeError::config(
                "index document and token limits must fit in u32",
            ));
        }
        Ok(())
    }
}
