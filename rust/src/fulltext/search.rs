use super::{RemeIndex, index::DocId};
use crate::api::{RemeError, RemeResult};
use std::{
    cmp::{Ordering, Reverse},
    collections::{BTreeSet, BinaryHeap, HashMap, HashSet},
};

#[derive(Debug, Clone, PartialEq)]
pub struct RemeIndexHit {
    pub document: String,
    pub score: f64,
    pub lines: Vec<u32>,
    pub lines_truncated: bool,
}
struct Ranked<'a> {
    id: DocId,
    key: &'a str,
    score: f64,
}
impl PartialEq for Ranked<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Ranked<'_> {}
impl PartialOrd for Ranked<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Ranked<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.key.cmp(self.key))
    }
}
impl RemeIndex {
    pub fn search(
        &self,
        query: &str,
        limit: usize,
        allowed_documents: Option<&[String]>,
    ) -> RemeResult<Vec<RemeIndexHit>> {
        self.check()?;
        if query.trim().is_empty() {
            return Err(RemeError::config("query cannot be empty"));
        }
        if query.len() > self.limits.max_query_bytes {
            return Err(RemeError::limit("query bytes"));
        }
        if limit == 0 || limit > self.limits.max_results {
            return Err(RemeError::config("limit outside configured result range"));
        }
        let mut query_terms = BTreeSet::new();
        self.tokenizer.scan(query, &self.limits, |word, _| {
            if let Some((word, _)) = self.terms.get_key_value(word.as_ref()) {
                query_terms.insert(word.clone());
            }
            Ok(())
        })?;
        if let Some(keys) = allowed_documents {
            if keys.len() > self.limits.max_documents {
                return Err(RemeError::limit("allowed documents"));
            }
            let mut bytes = 0usize;
            for key in keys {
                Self::validate_key(key)?;
                bytes = bytes
                    .checked_add(key.len())
                    .filter(|n| *n <= self.limits.max_index_bytes)
                    .ok_or_else(|| RemeError::limit("allowed document bytes"))?;
            }
        }
        let allowed = allowed_documents.map(|keys| {
            keys.iter()
                .filter_map(|key| self.keys.get(key.as_str()).copied())
                .collect::<HashSet<_>>()
        });
        if self.documents.is_empty() || allowed.as_ref().is_some_and(HashSet::is_empty) {
            return Ok(Vec::new());
        }
        let limit = limit.min(self.documents.len());
        let n = self.documents.len() as f64;
        let average = self.total_tokens as f64 / n;
        let mut scores: HashMap<DocId, f64> = HashMap::new();
        for word in &query_terms {
            let postings = &self.terms[word];
            let df = postings.len() as f64;
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            for (&id, posting) in postings {
                if allowed.as_ref().is_some_and(|ids| !ids.contains(&id)) {
                    continue;
                }
                let length = self.documents[&id].length as f64;
                let tf = posting.tf as f64;
                let norm = 1.0 - self.config.b + self.config.b * length / average;
                // Scale by k1 when it is large, avoiding overflow for finite parameters.
                let weight = if self.config.k1 >= 1.0 {
                    tf * (1.0 + 1.0 / self.config.k1) / (tf / self.config.k1 + norm)
                } else {
                    tf * (self.config.k1 + 1.0) / (tf + self.config.k1 * norm)
                };
                *scores.entry(id).or_default() += idf * weight;
            }
        }
        // Rank only documents reached through postings; never allocate a whole-corpus score array.
        let mut top = BinaryHeap::with_capacity(limit.min(scores.len()));
        for (id, score) in scores {
            let candidate = Reverse(Ranked {
                id,
                key: &self.documents[&id].key,
                score,
            });
            if top.len() < limit {
                top.push(candidate);
            } else if let Some(mut worst) = top.peek_mut()
                && candidate < *worst
            {
                *worst = candidate;
            }
        }
        let mut ranked: Vec<_> = top.into_iter().map(|Reverse(hit)| hit).collect();
        ranked.sort_unstable_by(|a, b| b.cmp(a));
        Ok(ranked
            .into_iter()
            .map(|hit| {
                let mut lines = BTreeSet::new();
                let mut truncated = false;
                for word in &query_terms {
                    if let Some(posting) = self.terms[word].get(&hit.id) {
                        for &line in &posting.lines {
                            lines.insert(line);
                            if lines.len() > self.limits.max_lines_per_hit {
                                truncated = true;
                                if lines.pop_last() == Some(line) {
                                    // Later lines in this posting cannot enter the earliest K.
                                    break;
                                }
                            }
                        }
                    }
                }
                RemeIndexHit {
                    document: hit.key.into(),
                    score: hit.score,
                    lines: lines.into_iter().collect(),
                    lines_truncated: truncated,
                }
            })
            .collect())
    }
}
