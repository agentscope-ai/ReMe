use super::{RemeIndexConfig, RemeIndexLimits, RemeTokenizer};
use crate::api::{RemeError, RemeResult};
use jieba_rs::Jieba;
use regex::Regex;
use std::{
    borrow::Cow,
    collections::HashSet,
    sync::{Arc, OnceLock},
};

static JIEBA: OnceLock<Arc<Jieba>> = OnceLock::new();

pub(super) struct Tokenizer {
    pattern: Regex,
    jieba: Option<Arc<Jieba>>,
    stopwords: HashSet<String>,
    lowercase: bool,
    split_identifiers: bool,
}
impl Tokenizer {
    pub fn new(config: &RemeIndexConfig) -> RemeResult<Arc<Self>> {
        // Keep Latin identifiers and versions intact, and never merge them with Han text.
        let han = if config.tokenizer == RemeTokenizer::Jieba {
            r"\p{Han}+"
        } else {
            r"\p{Han}"
        };
        let pattern = Regex::new(&format!(
            r"(?P<han>{han})|[\w&&[^\p{{Han}}]]+(?:\.[\w&&[^\p{{Han}}]]+)*(?:\+\+|#)?"
        ))
        .map_err(|error| RemeError::config(error.to_string()))?;
        Ok(Arc::new(Self {
            pattern,
            jieba: (config.tokenizer == RemeTokenizer::Jieba)
                .then(|| JIEBA.get_or_init(|| Arc::new(Jieba::new())).clone()),
            stopwords: config.stopwords.iter().cloned().collect(),
            lowercase: config.lowercase,
            split_identifiers: config.split_identifiers,
        }))
    }

    pub fn scan<'a>(
        &self,
        text: &'a str,
        limits: &RemeIndexLimits,
        mut emit: impl FnMut(Cow<'a, str>, u32) -> RemeResult<()>,
    ) -> RemeResult<()> {
        for (line_index, line) in text.split('\n').enumerate() {
            let number =
                u32::try_from(line_index + 1).map_err(|_| RemeError::limit("line number"))?;
            for matched in self.pattern.captures_iter(line) {
                let word = matched.get(0).expect("whole match").as_str();
                if let Some(jieba) = &self.jieba
                    && matched.name("han").is_some()
                {
                    for token in jieba.cut(word, true) {
                        self.emit(token.word, number, limits, &mut emit)?;
                    }
                    continue;
                }
                self.emit(word, number, limits, &mut emit)?;
            }
        }
        Ok(())
    }

    fn emit<'a>(
        &self,
        word: &'a str,
        line: u32,
        limits: &RemeIndexLimits,
        emit: &mut impl FnMut(Cow<'a, str>, u32) -> RemeResult<()>,
    ) -> RemeResult<()> {
        if word.len() > limits.max_token_bytes {
            return Err(RemeError::limit("token bytes"));
        }
        let normalized = self.normalize(word);
        if self.split_identifiers {
            for part in identifier_parts(word) {
                let part = self.normalize(part);
                if part != normalized {
                    self.emit_normalized(part, line, limits, emit)?;
                }
            }
        }
        self.emit_normalized(normalized, line, limits, emit)
    }
    fn normalize<'a>(&self, word: &'a str) -> Cow<'a, str> {
        if self.lowercase
            && word
                .chars()
                .any(|ch| !ch.to_lowercase().eq(std::iter::once(ch)))
        {
            Cow::Owned(word.to_lowercase())
        } else {
            Cow::Borrowed(word)
        }
    }
    fn emit_normalized<'a>(
        &self,
        word: Cow<'a, str>,
        line: u32,
        limits: &RemeIndexLimits,
        emit: &mut impl FnMut(Cow<'a, str>, u32) -> RemeResult<()>,
    ) -> RemeResult<()> {
        if word.len() > limits.max_token_bytes {
            return Err(RemeError::limit("normalized token bytes"));
        }
        if word.chars().any(char::is_alphanumeric) && !self.stopwords.contains(word.as_ref()) {
            emit(word, line)?;
        }
        Ok(())
    }
}

/// Borrow original slices: whole identifiers are indexed alongside their subwords.
fn identifier_parts(word: &str) -> impl Iterator<Item = &str> {
    let mut characters = word.char_indices().peekable();
    let mut previous: Option<char> = None;
    let mut start = 0;
    std::iter::from_fn(move || {
        while let Some((offset, ch)) = characters.next() {
            let separator = matches!(ch, '_' | '.');
            let boundary = ch.is_uppercase()
                && previous.is_some_and(|prev| {
                    prev.is_lowercase()
                        || prev.is_numeric()
                        || (prev.is_uppercase()
                            && characters
                                .peek()
                                .is_some_and(|(_, next)| next.is_lowercase()))
                });
            previous = Some(ch);
            if separator || boundary {
                let part = &word[start..offset];
                start = if separator {
                    offset + ch.len_utf8()
                } else {
                    offset
                };
                if !part.is_empty() {
                    return Some(part);
                }
            }
        }
        let tail = &word[start..];
        start = word.len();
        (!tail.is_empty()).then_some(tail)
    })
}
